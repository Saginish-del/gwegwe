package proxy

import (
	"io"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestDetectInBandSSEError(t *testing.T) {
	t.Run("detects gemini 429 RESOURCE_EXHAUSTED object", func(t *testing.T) {
		payload := []byte(`{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"quota exceeded"}}`)
		got, ok := DetectInBandSSEError(payload)
		if !ok {
			t.Fatalf("expected in-band error to be detected")
		}
		if got.Code != 429 || got.Status != "RESOURCE_EXHAUSTED" || got.Message != "quota exceeded" {
			t.Fatalf("unexpected error: %+v", got)
		}
	})

	t.Run("maps UNAVAILABLE without code to 503", func(t *testing.T) {
		payload := []byte(`{"error":{"status":"unavailable","message":"overloaded"}}`)
		got, ok := DetectInBandSSEError(payload)
		if !ok {
			t.Fatalf("expected in-band error to be detected")
		}
		if got.Code != 503 || got.Status != "UNAVAILABLE" {
			t.Fatalf("unexpected error: %+v", got)
		}
	})

	t.Run("ignores normal streaming chunk", func(t *testing.T) {
		payload := []byte(`{"candidates":[{"content":{"parts":[{"text":"hello world"}]}}]}`)
		if _, ok := DetectInBandSSEError(payload); ok {
			t.Fatalf("did not expect normal chunk to match error")
		}
	})

	t.Run("ignores non-error typed event containing error key", func(t *testing.T) {
		payload := []byte(`{"type":"content_block_delta","error":{"message":"ignored"}}`)
		if _, ok := DetectInBandSSEError(payload); ok {
			t.Fatalf("did not expect non-error type to match")
		}
	})
}

func TestStreamGeminiAsOpenAIInBandErrorCooldownNoDone(t *testing.T) {
	p := newTestPool(t, "AIzaSyInBandOpenAI0001\n")
	h := NewHandler(p)
	slot := p.SnapshotSlots()[0]

	stream := strings.Join([]string{
		`data: {"candidates":[{"content":{"parts":[{"text":"partial"}]}}]}`,
		``,
		`data: {"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"rate limited mid-stream"}}`,
		``,
	}, "\n")

	w := httptest.NewRecorder()
	h.streamGeminiAsOpenAIWithSlot(w, io.NopCloser(strings.NewReader(stream)), slot, "gemini-3.6-flash", false)
	out := w.Body.String()

	if !strings.Contains(out, `"content":"partial"`) {
		t.Fatalf("expected partial content to be forwarded, got: %s", out)
	}
	if !strings.Contains(out, `"type":"upstream_error"`) {
		t.Fatalf("expected upstream_error frame, got: %s", out)
	}
	if strings.Contains(out, "data: [DONE]") {
		t.Fatalf("did not expect [DONE] after in-band error, got: %s", out)
	}
	mc := slot.ModelCooldowns["gemini-3.6-flash"]
	if mc == nil || time.Until(mc.Until) <= 0 {
		t.Fatalf("expected per-model cooldown to be set for gemini-3.6-flash after in-band 429, ModelCooldowns=%+v", slot.ModelCooldowns)
	}
}

func TestStreamNativeBodyInBandErrorSplitAcrossChunks(t *testing.T) {
	p := newTestPool(t, "AIzaSyInBandNative0001\n")
	h := NewHandler(p)
	slot := p.SnapshotSlots()[0]

	pr, pw := io.Pipe()
	go func() {
		_, _ = io.WriteString(pw, "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]}}]}\n\n")
		_, _ = io.WriteString(pw, `data: {"error":{"code":503,"status":`)
		_, _ = io.WriteString(pw, `"UNAVAILABLE","message":"backend died"}}`+"\n\n")
		_ = pw.Close()
	}()

	w := httptest.NewRecorder()
	h.streamNativeBody(w, pr, slot, "gemini-3.6-flash", true)

	if time.Until(slot.CooldownUntil) <= 0 {
		t.Fatalf("expected slot cooldown after split in-band 503, CooldownUntil=%v", slot.CooldownUntil)
	}
	if !strings.Contains(w.Body.String(), `"text":"hi"`) {
		t.Fatalf("expected content to be forwarded, got: %s", w.Body.String())
	}
}

func TestStreamIdleTimeoutClosesStreamAndCoolsSlot(t *testing.T) {
	if DefaultStreamIdleTimeout < 180*time.Second {
		t.Fatalf("DefaultStreamIdleTimeout = %v, want >= 180s", DefaultStreamIdleTimeout)
	}

	t.Run("openai stream idle timeout", func(t *testing.T) {
		p := newTestPool(t, "AIzaSyIdleOpenAI00001\n")
		h := NewHandler(p)
		h.StreamIdleTimeout = 50 * time.Millisecond
		slot := p.SnapshotSlots()[0]

		pr, pw := io.Pipe()
		defer pw.Close()

		w := httptest.NewRecorder()
		start := time.Now()
		h.streamGeminiAsOpenAIWithSlot(w, pr, slot, "gemini-3.6-flash", false)
		elapsed := time.Since(start)

		if elapsed > 2*time.Second {
			t.Fatalf("expected stream idle timeout to fire quickly, took %v", elapsed)
		}
		if time.Until(slot.CooldownUntil) <= 0 {
			t.Fatalf("expected slot cooldown after idle timeout, CooldownUntil=%v", slot.CooldownUntil)
		}
		if strings.Contains(w.Body.String(), "data: [DONE]") {
			t.Fatalf("did not expect [DONE] after idle timeout, got: %s", w.Body.String())
		}
	})

	t.Run("native stream idle timeout", func(t *testing.T) {
		p := newTestPool(t, "AIzaSyIdleNative00001\n")
		h := NewHandler(p)
		h.StreamIdleTimeout = 50 * time.Millisecond
		slot := p.SnapshotSlots()[0]

		pr, pw := io.Pipe()
		defer pw.Close()

		w := httptest.NewRecorder()
		start := time.Now()
		h.streamNativeBody(w, pr, slot, "gemini-3.6-flash", true)
		elapsed := time.Since(start)

		if elapsed > 2*time.Second {
			t.Fatalf("expected native idle timeout to fire quickly, took %v", elapsed)
		}
		if time.Until(slot.CooldownUntil) <= 0 {
			t.Fatalf("expected slot cooldown after native idle timeout, CooldownUntil=%v", slot.CooldownUntil)
		}
	})
}
