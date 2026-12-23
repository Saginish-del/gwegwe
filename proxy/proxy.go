package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"net"
	"net/http"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"gemini-router/pool"
)

const (
	geminiBaseURL           = "https://generativelanguage.googleapis.com"
	stalledCancelThreshold  = 3 * time.Second
	streamingHeaderTimeout  = 60 * time.Second
	flashRetryHeaderTimeout = 25 * time.Second
	defaultRetryBudget      = 3 * time.Minute
	maxRetryAttempts        = 40
)

// isDialOrProxyError reports whether err is a transport/dial/proxy failure (as opposed to
// an upstream response-header timeout on a slow thinking request).
func isDialOrProxyError(err error) bool {
	if err == nil {
		return false
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) && opErr.Op == "dial" {
		return true
	}
	if errors.Is(err, syscall.ECONNREFUSED) || errors.Is(err, syscall.ENETUNREACH) || errors.Is(err, syscall.EHOSTUNREACH) {
		return true
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "proxyconnect") ||
		strings.Contains(msg, "socks") ||
		strings.Contains(msg, "connection refused") ||
		strings.Contains(msg, "no such host") ||
		strings.Contains(msg, "network is unreachable")
}

// Handler routes native Gemini (/v1beta/) and OpenAI-compatible (/v1/) requests through the pool.
type Handler struct {
	Pool    *pool.Pool
	routing routingState
	// AttemptHeaderTimeout overrides per-attempt upstream header wait when > 0 (primarily for tests).
	AttemptHeaderTimeout time.Duration
	// StreamIdleTimeout overrides DefaultStreamIdleTimeout (180s) for open SSE streams when > 0.
	StreamIdleTimeout time.Duration
}

// NewHandler creates a new proxy Handler backed by the given Pool.
func NewHandler(p *pool.Pool) *Handler {
	return &Handler{
		Pool:    p,
		routing: defaultRoutingState(),
	}
}

func replaceModel(s string) string {
	chain := FallbackChain(s)
	if len(chain) <= 1 {
		return chain[0]
	}
	return chain[1]
}

func replaceModelInPath(path string, steps int) string {
	idx := strings.Index(path, "/models/")
	if idx < 0 {
		return path
	}
	prefix := path[:idx+len("/models/")]
	rest := path[idx+len("/models/"):]

	var model, suffix string
	if colonIdx := strings.IndexByte(rest, ':'); colonIdx >= 0 {
		model = rest[:colonIdx]
		suffix = rest[colonIdx:]
	} else if slashIdx := strings.IndexByte(rest, '/'); slashIdx >= 0 {
		model = rest[:slashIdx]
		suffix = rest[slashIdx:]
	} else {
		model = rest
	}

	newModel := ModelAtFallbackStep(model, steps)
	return prefix + newModel + suffix
}

func backoffWithJitter(baseSec float64) time.Duration {
	// ±20% jitter
	factor := 0.8 + rand.Float64()*0.4
	return time.Duration(baseSec * factor * float64(time.Second))
}

func (h *Handler) headerTimeoutForAttempt(req *http.Request, activeModel string, attemptNum int) time.Duration {
	if h.AttemptHeaderTimeout > 0 {
		return h.AttemptHeaderTimeout
	}
	if pool.HasCustomResponseHeaderTimeout() {
		return pool.ResponseHeaderTimeout()
	}
	if req != nil && req.URL != nil && strings.Contains(req.URL.Path, ":streamGenerateContent") {
		return streamingHeaderTimeout
	}
	// Non-streaming (:generateContent): thinking models (helium / hydrogen) only send HTTP
	// headers after thinking completes (~55-120s+), so never squeeze their header budget below
	// the transport ceiling; HTTP/2 PING health checks handle dead sockets separately.
	base, _ := ParseModelAndEffort(activeModel)
	switch base {
	case ModelHelium, "gemini-4-helium", ModelHydrogen:
		return 0 // use transport DefaultResponseHeaderTimeout (3m)
	default:
		if attemptNum >= 2 {
			return flashRetryHeaderTimeout
		}
		return 0
	}
}

func (h *Handler) doWithRetry(ctx context.Context, modelName string, buildReq func(slot *pool.Slot) (*http.Request, error)) (*http.Response, *pool.Slot, func(), error) {
	return h.doWithRetrySession(ctx, modelName, pool.SessionHint{}, buildReq)
}

func (h *Handler) doWithRetrySession(ctx context.Context, modelName string, hint pool.SessionHint, buildReq func(slot *pool.Slot) (*http.Request, error)) (*http.Response, *pool.Slot, func(), error) {
	modelName = CanonicalizeModel(modelName)
	tried := make(map[int]bool)
	consecutive503 := 0
	fallbackLevel := 0
	attemptNum := 0
	retryDeadline := time.Now().Add(defaultRetryBudget)

	// Exponential backoff with jitter (2s to 15s) when all keys are exhausted/cooling down.
	backoffSec := 2.0

	advanceFallback := func(reason string) {
		chain := FallbackChain(modelName)
		if fallbackLevel+1 < len(chain) {
			fallbackLevel++
			tried = make(map[int]bool)
			log.Printf("[FALLBACK] 2 consecutive %s received, downgrading model to %s (step %d)", reason, chain[fallbackLevel], fallbackLevel)
		} else if len(chain) > 1 && fallbackLevel > 0 {
			// Tail of fallback chain (e.g. gemini-3.6-flash) is also failing; cycle back to
			// primary model while keeping failed keys excluded/cooling so healthy keys can serve primary.
			fallbackLevel = 0
			log.Printf("[FALLBACK] fallback tail %s also failing (%s), cycling back to %s (step 0)", chain[len(chain)-1], reason, chain[0])
		}
		consecutive503 = 0
	}

	var (
		cachedBaseBody    []byte
		cachedEffort      string
		cachedBodyRead    bool
		cachedRewritten   map[string][]byte
	)

	mb := h.Pool.ModelBreaker()

	for {
		if err := ctx.Err(); err != nil {
			return nil, nil, nil, err
		}
		if attemptNum >= maxRetryAttempts || (attemptNum > 0 && time.Now().After(retryDeadline)) {
			return nil, nil, nil, fmt.Errorf("%w: retry budget exhausted after %d attempts", pool.ErrAllKeysExhausted, attemptNum)
		}

		// Skip models whose circuit breaker is currently open across the router.
		chain := FallbackChain(modelName)
		for fallbackLevel+1 < len(chain) && !mb.Allow(chain[fallbackLevel]) {
			log.Printf("[BREAKER] model %s is open, skipping directly to %s", chain[fallbackLevel], chain[fallbackLevel+1])
			fallbackLevel++
			tried = make(map[int]bool)
		}

		currentModel := ModelAtFallbackStep(modelName, fallbackLevel)
		slot, release, err := h.Pool.AcquireSlotForSessionAndModel(ctx, hint, currentModel, tried)
		if err != nil {
			if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) ||
				errors.Is(err, pool.ErrNoKeysAvailable) || errors.Is(err, pool.ErrPermanentPoolExhausted) {
				return nil, nil, nil, err
			}
			// If all keys are in temporary cooldown, wait with backoff + jitter instead of failing.
			sleepDur := backoffWithJitter(backoffSec)
			log.Printf("[WAIT] All keys busy/cooling down, waiting %.2fs...", sleepDur.Seconds())
			select {
			case <-ctx.Done():
				return nil, nil, nil, ctx.Err()
			case <-time.After(sleepDur):
			}
			backoffSec = backoffSec * 1.5
			if backoffSec > 15.0 {
				backoffSec = 15.0
			}
			// Reset tried map so we retry all keys after waiting.
			tried = make(map[int]bool)
			continue
		}

		// Successfully acquired a slot, reset backoff
		backoffSec = 2.0
		attemptNum++
		req, err := buildReq(slot)
		if err != nil {
			release()
			return nil, nil, nil, err
		}

		activeModel := modelName
		if fallbackLevel > 0 && req.URL != nil {
			newPath := replaceModelInPath(req.URL.Path, fallbackLevel)
			if newPath != req.URL.Path {
				u := *req.URL
				u.Path = newPath
				u.RawPath = ""
				req.URL = &u
				if m := parseModelFromPath(newPath); m != "" {
					activeModel = CanonicalizeModel(m)
				}
			}
		} else if req.URL != nil {
			if m := parseModelFromPath(req.URL.Path); m != "" {
				activeModel = CanonicalizeModel(m)
			}
		}

		log.Printf("[LEASE] Request -> Key #%d (%s)", slot.Index, activeModel)

		// Re-apply thinkingConfig for the active fallback model when an effort header is set,
		// caching rewritten payloads per activeModel so retries do not re-marshal large bodies.
		// Strip internal router headers before sending upstream to Google.
		if effort := ResolveEffortFromHeader(req.Header); effort != "" && req.Body != nil {
			if !cachedBodyRead {
				if bodyBytes, readErr := io.ReadAll(req.Body); readErr == nil {
					_ = req.Body.Close()
					cachedBaseBody = bodyBytes
					cachedEffort = effort
					cachedRewritten = make(map[string][]byte)
					cachedBodyRead = true
				}
			}
			if cachedBodyRead {
				rewritten, ok := cachedRewritten[activeModel]
				if !ok {
					rewritten = ApplyReasoningToGeminiBody(cachedBaseBody, activeModel, cachedEffort, fallbackLevel > 0)
					cachedRewritten[activeModel] = rewritten
				}
				req.Body = io.NopCloser(bytes.NewReader(rewritten))
				req.ContentLength = int64(len(rewritten))
			}
		}
		req.Header.Del("X-Reasoning-Effort")
		req.Header.Del("X-Thinking-Level")

		var (
			attemptCtx     context.Context
			cancelAttempt  context.CancelFunc
			headerTimer    *time.Timer
			headerTimedOut atomic.Bool
		)
		if hdrTimeout := h.headerTimeoutForAttempt(req, activeModel, attemptNum); hdrTimeout > 0 {
			attemptCtx, cancelAttempt = context.WithCancel(ctx)
			req = req.WithContext(attemptCtx)
			headerTimer = time.AfterFunc(hdrTimeout, func() {
				headerTimedOut.Store(true)
				cancelAttempt()
			})
		}

		attemptStart := time.Now()
		resp, err := slot.Client.Do(req)
		if headerTimer != nil {
			headerTimer.Stop()
		}
		attemptElapsed := time.Since(attemptStart)

		if err != nil {
			if cancelAttempt != nil {
				cancelAttempt()
			}
			if ctx.Err() != nil {
				if attemptElapsed >= stalledCancelThreshold {
					log.Printf("[CANCEL] Key #%d client canceled after %s awaiting upstream headers, detaching lease...",
						slot.Index, attemptElapsed.Round(100*time.Millisecond))
					h.Pool.MarkStalledCancel(slot, attemptElapsed)
				}
				release()
				return nil, nil, nil, ctx.Err()
			}
			if headerTimedOut.Load() {
				timeoutErr := fmt.Errorf("upstream header timeout after %s", attemptElapsed.Round(100*time.Millisecond))
				log.Printf("[RETRY] Key #%d %v (%s), switching to next key...", slot.Index, timeoutErr, activeModel)
				// Header timeout on a slow thinking request must not kill idle connections
				// or park the proxy shared with other healthy slots.
				h.Pool.MarkHeaderTimeout(slot, timeoutErr)
				release()
				tried[slot.Index] = true
				consecutive503++
				if consecutive503 >= 2 {
					advanceFallback("header timeouts")
				}
				continue
			}
			log.Printf("[RETRY] Key #%d network error: %v, switching to next key...", slot.Index, err)
			if isDialOrProxyError(err) {
				h.Pool.MarkProxyError(slot, err) // Park dead proxy + slot BEFORE unlocking slot.InUse
			} else {
				h.Pool.MarkNetworkError(slot, err) // Apply cooldown BEFORE unlocking slot.InUse
			}
			release()
			tried[slot.Index] = true
			consecutive503 = 0
			continue
		}

		releaseAttempt := func() {
			if cancelAttempt != nil {
				cancelAttempt()
			}
			release()
		}

		// 100% retryable statuses: 423, 429, 500, 502, 503, 504
		status := resp.StatusCode
		if status == http.StatusTooManyRequests { // 429
			errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
			respHeader := resp.Header.Clone()
			retryAfter := strings.TrimSpace(respHeader.Get("Retry-After"))
			resp.Body.Close()
			cdInfo := h.Pool.Handle429ForModel(slot, activeModel, respHeader, errBody)
			releaseAttempt()
			snippet := strings.Join(strings.Fields(string(errBody)), " ")
			if len(snippet) > 200 {
				snippet = snippet[:200] + "..."
			}
			pauseKind := "rpm_cooldown"
			if cdInfo.Daily {
				pauseKind = "daily_quota_ban"
			}
			pauseUntil := cdInfo.Until.UTC().Format(time.RFC3339)
			pauseDur := time.Until(cdInfo.Until).Round(time.Second)
			if pauseDur < 0 {
				pauseDur = 0
			}
			log.Printf("[RETRY] Key #%d (%s) HTTP %d | Retry-After: %q | Pause: %s (%s, until %s) | Body: %s | switching to next key...",
				slot.Index, pool.MaskKey(slot.Key), status, retryAfter, pauseKind, pauseDur, pauseUntil, snippet)
			tried[slot.Index] = true
			consecutive503++
			if consecutive503 >= 2 {
				advanceFallback("429/503s")
			}
			continue
		}

		if status == http.StatusServiceUnavailable || status == http.StatusLocked {
			errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 32*1024))
			resp.Body.Close()
			consecutive503++
			log.Printf("[RETRY] Key #%d returned %d, switching to next key...", slot.Index, status)
			h.Pool.MarkShortCooldown(slot, status, string(errBody))
			if pool.IsModelUnavailableStatus(status) {
				mb.RecordModelFailure(activeModel, slot.Index, false)
			}
			releaseAttempt()
			tried[slot.Index] = true
			if consecutive503 >= 2 {
				advanceFallback("503s")
			}
			continue
		}

		if status == http.StatusNotFound {
			errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
			resp.Body.Close()
			chain := FallbackChain(modelName)
			if fallbackLevel+1 < len(chain) {
				mb.RecordModelFailure(activeModel, slot.Index, pool.ShouldTripImmediate(status, errBody))
				releaseAttempt()
				advanceFallback("404 model unavailable")
				continue
			}
			resp.Body = io.NopCloser(bytes.NewReader(errBody))
			return resp, slot, releaseAttempt, nil
		}

		if status == http.StatusInternalServerError || status == http.StatusBadGateway ||
			status == http.StatusGatewayTimeout {
			_, _ = io.ReadAll(io.LimitReader(resp.Body, 32*1024))
			resp.Body.Close()
			if cancelAttempt != nil {
				cancelAttempt()
			}
			consecutive503 = 0
			log.Printf("[RETRY] Key #%d returned %d, switching to next key...", slot.Index, status)
			// 500/502/504 get a tiny micro cooldown (200ms) instead of default 1250ms release()
			h.Pool.ReleaseSlot(slot, 200*time.Millisecond)
			tried[slot.Index] = true
			continue
		}

		if status == http.StatusForbidden || status == http.StatusBadRequest {
			errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
			resp.Body.Close()
			if isInvalidKeyError(status, errBody) {
				log.Printf("[RETRY] Key #%d HTTP %d invalid key, marking dead and switching...", slot.Index, status)
				h.Pool.MarkDead(slot, fmt.Sprintf("HTTP %d: invalid or disabled API key", status))
				releaseAttempt()
				tried[slot.Index] = true
				consecutive503 = 0
				continue
			}
			// Malformed user prompt or unrecoverable client error; return response as-is.
			resp.Body = io.NopCloser(bytes.NewReader(errBody))
			return resp, slot, releaseAttempt, nil
		}

		// Successful response (200 OK or other 2xx)
		if status >= 200 && status < 300 {
			h.Pool.MarkSuccessForModel(slot, activeModel)
			mb.RecordSuccess(activeModel)
		}
		return resp, slot, releaseAttempt, nil
	}
}

func isInvalidKeyError(statusCode int, body []byte) bool {
	if statusCode == http.StatusForbidden {
		return true
	}
	s := string(body)
	return strings.Contains(s, "API_KEY_INVALID") ||
		strings.Contains(s, "API key not valid") ||
		strings.Contains(s, "API key expired")
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	grpcStatus := "INTERNAL"
	switch status {
	case http.StatusBadRequest:
		grpcStatus = "INVALID_ARGUMENT"
	case http.StatusForbidden:
		grpcStatus = "PERMISSION_DENIED"
	case http.StatusNotFound:
		grpcStatus = "NOT_FOUND"
	case http.StatusTooManyRequests:
		grpcStatus = "RESOURCE_EXHAUSTED"
	case http.StatusServiceUnavailable:
		grpcStatus = "UNAVAILABLE"
	case http.StatusGatewayTimeout:
		grpcStatus = "DEADLINE_EXCEEDED"
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    "router_error",
			"status":  grpcStatus,
			"code":    status,
		},
	})
}

func writePoolExhaustedError(w http.ResponseWriter, err error) {
	if errors.Is(err, pool.ErrNoKeysAvailable) {
		writeJSONError(w, http.StatusServiceUnavailable, "no Gemini API keys configured in keys.txt")
		return
	}
	if errors.Is(err, pool.ErrAllKeysExhausted) {
		writeJSONError(w, http.StatusTooManyRequests, "all Gemini API keys are currently in cooldown or dead")
		return
	}
	if errors.Is(err, context.Canceled) {
		return
	}
	if errors.Is(err, context.DeadlineExceeded) {
		writeJSONError(w, http.StatusGatewayTimeout, err.Error())
		return
	}
	writeJSONError(w, http.StatusBadGateway, err.Error())
}
