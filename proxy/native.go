package proxy

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"

	"gemini-router/pool"
)

const maxRequestBodyBytes = 32 << 20 // 32 MiB

// ServeNative handles /v1beta/* requests for Zed and official Google Gemini SDKs.
func (h *Handler) ServeNative(w http.ResponseWriter, r *http.Request) {
	var bodyBytes []byte
	if r.Body != nil {
		var err error
		r.Body = http.MaxBytesReader(w, r.Body, maxRequestBodyBytes)
		bodyBytes, err = io.ReadAll(r.Body)
		r.Body.Close()
		if err != nil {
			var maxBytesErr *http.MaxBytesError
			if errors.As(err, &maxBytesErr) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds 32 MiB limit")
				return
			}
			writeJSONError(w, http.StatusBadRequest, "failed to read request body: "+err.Error())
			return
		}
	}

	q := r.URL.Query()
	q.Del("key")
	targetURL := geminiBaseURL + r.URL.Path
	if encoded := q.Encode(); encoded != "" {
		targetURL += "?" + encoded
	}

	// Extract model name from path (and optional effort suffix like gemini-helium-high)
	rawModel := parseModelFromPath(r.URL.Path)
	cfg := h.GetRoutingConfig()
	modelName := rawModel
	parsedEffort := ""
	if rawModel != "" {
		base, eff := ParseModelAndEffort(rawModel)
		modelName = base
		parsedEffort = eff
		if base != rawModel {
			// Rewrite path to the canonical upstream model ID without the effort suffix.
			rewritten := strings.Replace(r.URL.Path, "/models/"+rawModel, "/models/"+base, 1)
			targetURL = geminiBaseURL + rewritten
			if encoded := q.Encode(); encoded != "" {
				targetURL += "?" + encoded
			}
		}
	}
	if modelName == "" {
		modelName = cfg.DefaultModel
	}

	effort := ResolveEffortFromHeader(r.Header)
	overrideEffort := effort != ""
	if effort == "" && parsedEffort != "" {
		effort = parsedEffort
		overrideEffort = true
	}
	if effort == "" {
		effort = cfg.ReasoningEffort
	}

	clientHasThinking := !overrideEffort && hasExplicitThinkingConfig(bodyBytes)
	if len(bodyBytes) > 0 && effort != "" && !clientHasThinking {
		bodyBytes = ApplyReasoningToGeminiBody(bodyBytes, modelName, effort, overrideEffort)
	}

	hint := extractSessionHintFromGemini(r.Method, r.URL.Path, r.Header, bodyBytes)

	resp, slot, release, err := h.doWithRetrySession(r.Context(), modelName, hint, func(slot *pool.Slot) (*http.Request, error) {
		var bodyReader io.Reader
		if len(bodyBytes) > 0 {
			bodyReader = bytes.NewReader(bodyBytes)
		}
		req, err := http.NewRequestWithContext(r.Context(), r.Method, targetURL, bodyReader)
		if err != nil {
			return nil, err
		}
		copyRequestHeaders(req.Header, r.Header)
		if effort != "" && !clientHasThinking {
			req.Header.Set("X-Reasoning-Effort", effort)
		}
		req.Header.Set("x-goog-api-key", slot.Key)
		return req, nil
	})
	if err != nil {
		writePoolExhaustedError(w, err)
		return
	}
	defer release()
	defer resp.Body.Close()

	activeModel := modelName
	if resp.Request != nil && resp.Request.URL != nil {
		if m := parseModelFromPath(resp.Request.URL.Path); m != "" {
			activeModel = CanonicalizeModel(m)
		}
	}
	isSSE := strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream") ||
		strings.Contains(r.URL.Path, ":streamGenerateContent")

	copyResponseHeaders(w.Header(), resp.Header)
	w.WriteHeader(resp.StatusCode)

	h.streamNativeBody(w, resp.Body, slot, activeModel, isSSE)
}

func hasExplicitThinkingConfig(body []byte) bool {
	if len(body) == 0 {
		return false
	}
	var payload struct {
		GenerationConfig map[string]json.RawMessage `json:"generationConfig"`
	}
	if err := json.Unmarshal(body, &payload); err != nil || payload.GenerationConfig == nil {
		return false
	}
	raw, ok := payload.GenerationConfig["thinkingConfig"]
	return ok && len(bytes.TrimSpace(raw)) > 0 && string(bytes.TrimSpace(raw)) != "null"
}

const maxSSEInspectLineBytes = 4 << 20 // 4 MiB

func streamBody(w http.ResponseWriter, src io.Reader) {
	var h Handler
	h.streamNativeBody(w, src, nil, "", false)
}

func (h *Handler) streamNativeBody(w http.ResponseWriter, src io.Reader, slot *pool.Slot, activeModel string, isSSE bool) {
	flusher, canFlush := w.(http.Flusher)
	if canFlush {
		flusher.Flush()
	}

	idleTimeout := h.streamIdleTimeout()
	timedOut := func() bool { return false }
	touch := func() {}
	if closer, ok := src.(io.Closer); ok {
		var stop func()
		touch, stop, timedOut = watchIdleStream(idleTimeout, closer)
		defer stop()
	}

	var pendingLine []byte
	checkSSELine := func(line []byte) bool {
		trimmed := bytes.TrimSpace(line)
		if !bytes.HasPrefix(trimmed, []byte("data:")) {
			return false
		}
		payload := bytes.TrimSpace(trimmed[len("data:"):])
		if len(payload) == 0 || bytes.Equal(payload, []byte("[DONE]")) {
			return false
		}
		if ibErr, ok := DetectInBandSSEError(payload); ok {
			h.applyInBandSSECooldown(slot, activeModel, ibErr)
			return true
		}
		return false
	}

	buf := make([]byte, 32*1024)
	for {
		n, err := src.Read(buf)
		if n > 0 {
			touch()
			chunk := buf[:n]
			if _, wErr := w.Write(chunk); wErr != nil {
				return
			}
			if canFlush {
				flusher.Flush()
			}
			if isSSE {
				for len(chunk) > 0 {
					nl := bytes.IndexByte(chunk, '\n')
					if nl < 0 {
						if len(pendingLine)+len(chunk) <= maxSSEInspectLineBytes {
							pendingLine = append(pendingLine, chunk...)
						} else {
							pendingLine = pendingLine[:0]
						}
						break
					}
					var line []byte
					if len(pendingLine) > 0 {
						if len(pendingLine)+nl <= maxSSEInspectLineBytes {
							pendingLine = append(pendingLine, chunk[:nl]...)
							line = pendingLine
						}
						chunk = chunk[nl+1:]
						if line != nil && checkSSELine(line) {
							return
						}
						pendingLine = pendingLine[:0]
						continue
					}
					line = chunk[:nl]
					chunk = chunk[nl+1:]
					if checkSSELine(line) {
						return
					}
				}
			}
		}
		if err != nil {
			if timedOut() {
				h.applyStreamIdleCooldown(slot, activeModel, idleTimeout)
			} else if isSSE && len(pendingLine) > 0 {
				checkSSELine(pendingLine)
			}
			return
		}
	}
}

func copyRequestHeaders(dst, src http.Header) {
	for k, vals := range src {
		lk := strings.ToLower(k)
		if isHopByHop(lk) || lk == "host" || lk == "x-goog-api-key" || lk == "authorization" || lk == "content-length" {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func copyResponseHeaders(dst, src http.Header) {
	for k, vals := range src {
		lk := strings.ToLower(k)
		if isHopByHop(lk) || lk == "content-length" {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func isHopByHop(lowerKey string) bool {
	switch lowerKey {
	case "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
		"te", "trailers", "transfer-encoding", "upgrade":
		return true
	default:
		return false
	}
}
