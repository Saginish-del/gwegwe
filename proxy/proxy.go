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
	"net/http"
	"strings"
	"time"

	"gemini-router/pool"
)

const geminiBaseURL = "https://generativelanguage.googleapis.com"

// Handler routes native Gemini (/v1beta/) and OpenAI-compatible (/v1/) requests through the pool.
type Handler struct {
	Pool *pool.Pool
}

// NewHandler creates a new proxy Handler backed by the given Pool.
func NewHandler(p *pool.Pool) *Handler {
	return &Handler{Pool: p}
}

func replaceModel(s string) string {
	switch s {
	case "gemini-helium":
		return "gemini-4-hydrogen"
	case "gemini-4-hydrogen":
		return "gemini-3.6-flash"
	case "gemini-3.8-flash":
		return "gemini-3.6-flash"
	case "gemini-3.6-flash":
		return "gemini-3.5-flash-lite"
	case "gemini-3-flash-preview":
		return "gemini-3.5-flash-lite"
	case "gemini-3.5-flash-lite":
		return "gemini-3.1-flash-lite"
	default:
		return s
	}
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

	newModel := model
	for i := 0; i < steps; i++ {
		newModel = replaceModel(newModel)
	}
	return prefix + newModel + suffix
}

func backoffWithJitter(baseSec float64) time.Duration {
	// ±20% jitter
	factor := 0.8 + rand.Float64()*0.4
	return time.Duration(baseSec * factor * float64(time.Second))
}

func (h *Handler) doWithRetry(ctx context.Context, modelName string, buildReq func(slot *pool.Slot) (*http.Request, error)) (*http.Response, *pool.Slot, func(), error) {
	return h.doWithRetrySession(ctx, modelName, pool.SessionHint{}, buildReq)
}

func (h *Handler) doWithRetrySession(ctx context.Context, modelName string, hint pool.SessionHint, buildReq func(slot *pool.Slot) (*http.Request, error)) (*http.Response, *pool.Slot, func(), error) {
	tried := make(map[int]bool)
	consecutive503 := 0
	fallbackLevel := 0
	attemptNum := 0

	// Exponential backoff with jitter (2s to 15s) when all keys are exhausted/cooling down.
	backoffSec := 2.0

	for {
		if err := ctx.Err(); err != nil {
			return nil, nil, nil, err
		}

		slot, release, err := h.Pool.AcquireSlotForSession(ctx, hint, tried)
		if err != nil {
			if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, pool.ErrNoKeysAvailable) {
				return nil, nil, nil, err
			}
			// If all keys are in cooldown or dead, wait with backoff + jitter instead of failing.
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
		log.Printf("[LEASE] Request -> Key #%d (%s)", slot.Index, modelName)

		req, err := buildReq(slot)
		if err != nil {
			release()
			return nil, nil, nil, err
		}

		if fallbackLevel > 0 && req.URL != nil {
			newPath := replaceModelInPath(req.URL.Path, fallbackLevel)
			if newPath != req.URL.Path {
				u := *req.URL
				u.Path = newPath
				u.RawPath = ""
				req.URL = &u
			}
		}

		resp, err := slot.Client.Do(req)
		if err != nil {
			release()
			if ctx.Err() != nil {
				return nil, nil, nil, ctx.Err()
			}
			log.Printf("[RETRY] Key #%d network error: %v, switching to next key...", slot.Index, err)
			h.Pool.MarkNetworkError(slot, err) // Brief network cooldown
			tried[slot.Index] = true
			consecutive503 = 0
			continue
		}

		// 100% retrysable statuses: 423, 429, 500, 502, 503, 504
		status := resp.StatusCode
		if status == http.StatusTooManyRequests { // 429
			errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
			resp.Body.Close()
			release()
			log.Printf("[RETRY] Key #%d returned 429 (rate limited), cooling down for 50s and switching...", slot.Index)
			h.Pool.Handle429(slot, errBody)
			tried[slot.Index] = true
			consecutive503 = 0
			continue
		}

		if status == http.StatusServiceUnavailable || status == http.StatusLocked {
			errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 32*1024))
			resp.Body.Close()
			release()
			consecutive503++
			log.Printf("[RETRY] Key #%d returned %d, switching to next key...", slot.Index, status)
			h.Pool.MarkShortCooldown(slot, status, string(errBody))
			tried[slot.Index] = true
			if consecutive503 >= 2 {
				fallbackLevel++
				consecutive503 = 0
				tried = make(map[int]bool)
				log.Printf("[FALLBACK] 2 consecutive 503s received, downgrading model (step %d)", fallbackLevel)
			}
			continue
		}

		if status == http.StatusInternalServerError || status == http.StatusBadGateway ||
			status == http.StatusGatewayTimeout {
			_, _ = io.ReadAll(io.LimitReader(resp.Body, 32*1024))
			resp.Body.Close()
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
				release()
				log.Printf("[RETRY] Key #%d HTTP %d invalid key, marking dead and switching...", slot.Index, status)
				h.Pool.MarkDead(slot, fmt.Sprintf("HTTP %d: invalid or disabled API key", status))
				tried[slot.Index] = true
				consecutive503 = 0
				continue
			}
			// Malformed user prompt or unrecoverable client error; release slot and return response as-is.
			resp.Body = io.NopCloser(bytes.NewReader(errBody))
			return resp, slot, release, nil
		}

		// Successful response (200 OK or other 2xx)
		if status >= 200 && status < 300 {
			h.Pool.MarkSuccess(slot)
		}
		return resp, slot, release, nil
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
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    "router_error",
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
	writeJSONError(w, http.StatusBadGateway, err.Error())
}
