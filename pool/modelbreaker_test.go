package pool

import (
	"testing"
	"time"
)

func TestModelBreakerNilAndEmptySafety(t *testing.T) {
	var nilMB *ModelBreaker
	if !nilMB.Allow("gemini-3.6-flash") {
		t.Fatalf("nil ModelBreaker.Allow must return true")
	}
	if st := nilMB.State("gemini-3.6-flash"); st != BreakerClosed {
		t.Fatalf("nil ModelBreaker.State = %q, want %q", st, BreakerClosed)
	}
	nilMB.RecordSuccess("gemini-3.6-flash")
	nilMB.RecordModelFailure("gemini-3.6-flash", 0, true)
	nilMB.Reset()

	mb := NewModelBreaker()
	if !mb.Allow("") {
		t.Fatalf("empty model Allow must return true")
	}
	mb.RecordModelFailure("", 0, true)
	if st := mb.State(""); st != BreakerClosed {
		t.Fatalf("empty model State = %q, want %q", st, BreakerClosed)
	}
}

func TestModelBreakerThresholdsAndImmediate(t *testing.T) {
	now := time.Date(2026, 12, 21, 12, 0, 0, 0, time.UTC)
	mb := NewModelBreaker()
	mb.now = func() time.Time { return now }

	// Same key needs threshold*2 (6) failures to open.
	for i := 0; i < 5; i++ {
		mb.RecordModelFailure("models/Gemini-3.6-Flash", 0, false)
		if mb.State("gemini-3.6-flash") != BreakerClosed {
			t.Fatalf("expected closed after %d failures on single key", i+1)
		}
	}
	mb.RecordModelFailure("gemini-3.6-flash", 0, false)
	if mb.State("gemini-3.6-flash") != BreakerCooling {
		t.Fatalf("expected cooling after 6 failures on single key")
	}
	if mb.Allow("gemini-3.6-flash") {
		t.Fatalf("expected cooling breaker to deny requests")
	}

	// Distinct keys open at threshold (3).
	mb.RecordModelFailure("gemini-helium", 0, false)
	mb.RecordModelFailure("gemini-helium", 1, false)
	if mb.State("gemini-helium") != BreakerClosed {
		t.Fatalf("expected closed after 2 distinct keys")
	}
	mb.RecordModelFailure("gemini-helium", 2, false)
	if mb.State("gemini-helium") != BreakerCooling {
		t.Fatalf("expected cooling after 3 distinct keys")
	}

	// Immediate failure opens immediately.
	mb.RecordModelFailure("gemini-missing", 0, true)
	if mb.State("gemini-missing") != BreakerCooling {
		t.Fatalf("expected immediate failure to open breaker")
	}
	if mb.Allow("gemini-missing") {
		t.Fatalf("expected immediately opened breaker to deny requests")
	}
}

func TestModelBreakerHalfOpenProbeAndEscalation(t *testing.T) {
	now := time.Date(2026, 12, 21, 12, 0, 0, 0, time.UTC)
	mb := NewModelBreaker()
	mb.now = func() time.Time { return now }

	// Cycle 1: 30s cooldown.
	mb.RecordModelFailure("gemini-pro", 0, true)
	if mb.Allow("gemini-pro") {
		t.Fatalf("expected denied during 30s cooldown")
	}

	now = now.Add(30 * time.Second)
	if mb.State("gemini-pro") != BreakerHalfOpen {
		t.Fatalf("expected half_open after 30s cooldown")
	}
	if !mb.Allow("gemini-pro") {
		t.Fatalf("expected first half_open call to be admitted as probe")
	}
	if mb.Allow("gemini-pro") {
		t.Fatalf("expected second concurrent half_open call to be denied")
	}

	// Probe fails -> escalates to 60s.
	mb.RecordModelFailure("gemini-pro", 1, false)
	if mb.State("gemini-pro") != BreakerCooling {
		t.Fatalf("expected cooling after failed probe")
	}
	now = now.Add(59 * time.Second)
	if mb.Allow("gemini-pro") {
		t.Fatalf("expected denied before escalated 60s cooldown elapses")
	}
	now = now.Add(1 * time.Second)
	if !mb.Allow("gemini-pro") {
		t.Fatalf("expected probe allowed after 60s cooldown")
	}

	// Success closes breaker and resets escalation cycle.
	mb.RecordSuccess("gemini-pro")
	if mb.State("gemini-pro") != BreakerClosed {
		t.Fatalf("expected closed after RecordSuccess")
	}

	// Next trip starts back at 30s.
	mb.RecordModelFailure("gemini-pro", 0, true)
	now = now.Add(30 * time.Second)
	if !mb.Allow("gemini-pro") {
		t.Fatalf("expected probe allowed after reset 30s cooldown")
	}

	mb.Reset()
	if mb.State("gemini-pro") != BreakerClosed {
		t.Fatalf("expected closed after Reset")
	}
}

func TestModelBreakerCooldownCap(t *testing.T) {
	now := time.Date(2026, 12, 21, 12, 0, 0, 0, time.UTC)
	mb := NewModelBreaker()
	mb.now = func() time.Time { return now }

	// 1: 30s, 2: 60s, 3: 120s, 4: 240s, 5: 300s (cap), 6: 300s (cap)
	want := []time.Duration{
		30 * time.Second,
		60 * time.Second,
		120 * time.Second,
		240 * time.Second,
		5 * time.Minute,
		5 * time.Minute,
	}
	for i, w := range want {
		mb.RecordModelFailure("gemini-cap", i, true)
		if mb.cooldownFor(i+1) != w {
			t.Fatalf("cycle %d: cooldownFor = %v, want %v", i+1, mb.cooldownFor(i+1), w)
		}
	}
}

func TestModelBreakerStatusHelpers(t *testing.T) {
	if !IsModelUnavailableStatus(404) || !IsModelUnavailableStatus(503) {
		t.Fatalf("expected 404 and 503 to be model unavailable statuses")
	}
	for _, code := range []int{200, 400, 401, 403, 429, 500} {
		if IsModelUnavailableStatus(code) {
			t.Fatalf("expected %d NOT to be model unavailable status", code)
		}
	}

	if !ShouldTripImmediate(404, nil) {
		t.Fatalf("expected 404 to trip immediate")
	}
	if !ShouldTripImmediate(400, []byte(`{"error":{"message":"Model not found"}}`)) {
		t.Fatalf("expected 400 model not found to trip immediate")
	}
	if !ShouldTripImmediate(400, []byte(`{"error":{"message":"This model does not exist"}}`)) {
		t.Fatalf("expected 400 model does not exist to trip immediate")
	}
	if !ShouldTripImmediate(400, []byte(`{"error":{"message":"model is not supported for generateContent"}}`)) {
		t.Fatalf("expected 400 model not supported to trip immediate")
	}
	if ShouldTripImmediate(400, []byte(`{"error":{"message":"API key not valid"}}`)) {
		t.Fatalf("expected 400 invalid API key NOT to trip immediate")
	}
	if ShouldTripImmediate(503, []byte(`{"error":{"message":"model not found"}}`)) {
		t.Fatalf("expected 503 NOT to trip immediate")
	}
}
