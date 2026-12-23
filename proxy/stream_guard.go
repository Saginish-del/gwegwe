package proxy

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"strings"
	"sync/atomic"
	"time"

	"gemini-router/pool"
)

// DefaultStreamIdleTimeout bounds how long an open SSE/stream response may stay completely
// silent (no bytes received) before the router closes the upstream body and releases the slot.
// Kept at 180s so long thinking phases are never cut off prematurely.
const DefaultStreamIdleTimeout = 180 * time.Second

// InBandStreamError represents a structured error frame delivered inside an HTTP 200 SSE stream.
type InBandStreamError struct {
	Code    int
	Status  string
	Message string
	Raw     []byte
}

var errorJSONKey = []byte(`"error"`)

// DetectInBandSSEError checks a single SSE data payload for an embedded JSON error object.
// Uses a cheap bytes.Contains pre-check so normal streaming chunks pay zero JSON overhead.
func DetectInBandSSEError(payload []byte) (InBandStreamError, bool) {
	trimmed := bytes.TrimSpace(payload)
	if len(trimmed) < 8 || trimmed[0] != '{' {
		return InBandStreamError{}, false
	}
	if !bytes.Contains(trimmed, errorJSONKey) {
		return InBandStreamError{}, false
	}

	var env struct {
		Type  string          `json:"type"`
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(trimmed, &env); err != nil {
		return InBandStreamError{}, false
	}
	errRaw := bytes.TrimSpace(env.Error)
	if len(errRaw) == 0 || string(errRaw) == "null" {
		return InBandStreamError{}, false
	}
	if env.Type != "" && env.Type != "error" {
		return InBandStreamError{}, false
	}

	var out InBandStreamError
	out.Raw = trimmed
	switch errRaw[0] {
	case '{':
		var detail struct {
			Code    int    `json:"code"`
			Status  string `json:"status"`
			Message string `json:"message"`
		}
		if err := json.Unmarshal(errRaw, &detail); err != nil {
			return InBandStreamError{}, false
		}
		out.Code = detail.Code
		out.Status = strings.ToUpper(strings.TrimSpace(detail.Status))
		out.Message = detail.Message
		if out.Code == 0 {
			switch out.Status {
			case "RESOURCE_EXHAUSTED":
				out.Code = 429
			case "UNAVAILABLE":
				out.Code = 503
			case "DEADLINE_EXCEEDED":
				out.Code = 504
			case "PERMISSION_DENIED", "UNAUTHENTICATED":
				out.Code = 403
			}
		}
	case '"':
		var msg string
		if err := json.Unmarshal(errRaw, &msg); err != nil || msg == "" {
			return InBandStreamError{}, false
		}
		out.Message = msg
	default:
		return InBandStreamError{}, false
	}
	if out.Message == "" && out.Status == "" && out.Code == 0 {
		return InBandStreamError{}, false
	}
	return out, true
}

// watchIdleStream resets an inactivity timer on every touch call.
// If no bytes arrive within timeout, it marks timedOut and closes closer to unblock the stalled Read.
func watchIdleStream(timeout time.Duration, closer io.Closer) (touch func(), stop func(), timedOut func() bool) {
	if timeout <= 0 || closer == nil {
		return func() {}, func() {}, func() bool { return false }
	}
	var fired atomic.Bool
	timer := time.AfterFunc(timeout, func() {
		fired.Store(true)
		_ = closer.Close()
	})
	touch = func() {
		timer.Reset(timeout)
	}
	stop = func() {
		timer.Stop()
	}
	timedOut = fired.Load
	return touch, stop, timedOut
}

type idleTouchReader struct {
	r     io.Reader
	touch func()
}

func (tr idleTouchReader) Read(p []byte) (int, error) {
	n, err := tr.r.Read(p)
	if n > 0 && tr.touch != nil {
		tr.touch()
	}
	return n, err
}

func (h *Handler) streamIdleTimeout() time.Duration {
	if h != nil && h.StreamIdleTimeout > 0 {
		return h.StreamIdleTimeout
	}
	return DefaultStreamIdleTimeout
}

func (h *Handler) applyInBandSSECooldown(slot *pool.Slot, activeModel string, ibErr InBandStreamError) {
	if h == nil || h.Pool == nil || slot == nil {
		return
	}
	msg := ibErr.Message
	if msg == "" {
		msg = ibErr.Status
	}
	switch ibErr.Code {
	case 429:
		h.Pool.Handle429ForModel(slot, activeModel, nil, ibErr.Raw)
	case 403:
		h.Pool.MarkDead(slot, fmt.Sprintf("in-band SSE %d: %s", ibErr.Code, msg))
	case 503, 504:
		h.Pool.MarkShortCooldown(slot, ibErr.Code, msg)
		h.Pool.ModelBreaker().RecordModelFailure(activeModel, slot.Index, false)
	default:
		if isInvalidKeyError(ibErr.Code, ibErr.Raw) {
			h.Pool.MarkDead(slot, fmt.Sprintf("in-band SSE %d: %s", ibErr.Code, msg))
		} else {
			status := ibErr.Code
			if status == 0 {
				status = 502
			}
			h.Pool.MarkShortCooldown(slot, status, msg)
		}
	}
	log.Printf("[SSE-ERR] Key #%d (%s) in-band error code=%d status=%q msg=%q (cooldown applied)",
		slot.Index, activeModel, ibErr.Code, ibErr.Status, msg)
}

func (h *Handler) applyStreamIdleCooldown(slot *pool.Slot, activeModel string, timeout time.Duration) {
	if h == nil || h.Pool == nil || slot == nil {
		return
	}
	err := fmt.Errorf("stream idle timeout after %s (%s)", timeout, activeModel)
	h.Pool.MarkHeaderTimeout(slot, err)
	log.Printf("[SSE-IDLE] Key #%d (%s) %v (cooldown applied)", slot.Index, activeModel, err)
}
