package pool

import (
	"net/http"
	"testing"
	"time"
)

func TestClassify429_PlainRPMAndResourceExhausted(t *testing.T) {
	now := time.Date(2026, 12, 20, 10, 0, 0, 0, time.UTC)
	cases := []struct {
		name string
		body string
	}{
		{"empty body", ""},
		{"plain RESOURCE_EXHAUSTED", `{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Resource has been exhausted (e.g. check quota)."}}`},
		{"RPM limit text", `{"error":{"code":429,"message":"Requests per minute limit exceeded"}}`},
		{"TPM limit text", `{"error":{"code":429,"message":"Tokens per minute quota exceeded"}}`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := Classify429(nil, []byte(tc.body), 0, now)
			if res.Kind != RateLimitRPM {
				t.Fatalf("expected RateLimitRPM, got %v (reason=%q)", res.Kind, res.Reason)
			}
			if res.Cooldown != 15*time.Second {
				t.Fatalf("expected 15s initial cooldown, got %v", res.Cooldown)
			}
			if res.Cooldown >= time.Hour {
				t.Fatalf("expected short cooldown, not long ban: %v", res.Cooldown)
			}
			if !res.DailyResetAt.IsZero() {
				t.Fatalf("expected zero DailyResetAt for RPM limit, got %v", res.DailyResetAt)
			}
		})
	}
}

func TestClassify429_RetryAfterHeaderAndRetryInfo(t *testing.T) {
	now := time.Date(2026, 12, 20, 10, 0, 0, 0, time.UTC)

	t.Run("Retry-After integer seconds", func(t *testing.T) {
		h := http.Header{}
		h.Set("Retry-After", "37")
		res := Classify429(h, []byte(`{"error":{"status":"RESOURCE_EXHAUSTED"}}`), 3, now)
		if res.Kind != RateLimitRPM {
			t.Fatalf("expected RateLimitRPM, got %v", res.Kind)
		}
		if res.Cooldown != 37*time.Second {
			t.Fatalf("expected exact 37s cooldown, got %v", res.Cooldown)
		}
		if res.RetryAfter != "37" {
			t.Fatalf("expected RetryAfter=%q, got %q", "37", res.RetryAfter)
		}
	})

	t.Run("google.rpc.RetryInfo retryDelay", func(t *testing.T) {
		body := []byte(`{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"42.5s"}]}}`)
		res := Classify429(nil, body, 4, now)
		if res.Kind != RateLimitRPM {
			t.Fatalf("expected RateLimitRPM, got %v", res.Kind)
		}
		if res.Cooldown != 42500*time.Millisecond {
			t.Fatalf("expected exact 42.5s cooldown, got %v", res.Cooldown)
		}
		if res.RetryAfter != "42.5s" {
			t.Fatalf("expected RetryAfter=%q, got %q", "42.5s", res.RetryAfter)
		}
	})

	t.Run("Retry-After takes precedence over RetryInfo", func(t *testing.T) {
		h := http.Header{}
		h.Set("Retry-After", "18")
		body := []byte(`{"error":{"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"90s"}]}}`)
		res := Classify429(h, body, 0, now)
		if res.Kind != RateLimitRPM || res.Cooldown != 18*time.Second {
			t.Fatalf("expected Retry-After 18s to win, got kind=%v cooldown=%v", res.Kind, res.Cooldown)
		}
	})
}

func TestClassify429_DailyQuotaWithoutShortRetryAfter(t *testing.T) {
	cases := []struct {
		name      string
		now       time.Time
		body      string
		wantReset time.Time
	}{
		{
			name:      "GenerateRequestsPerDay after 08:05 UTC",
			now:       time.Date(2026, 12, 20, 10, 0, 0, 0, time.UTC),
			body:      `{"error":{"message":"Quota exceeded for quota metric 'GenerateRequestsPerDay'"}}`,
			wantReset: time.Date(2026, 12, 21, 8, 5, 0, 0, time.UTC),
		},
		{
			name:      "PerDay before 08:05 UTC",
			now:       time.Date(2026, 12, 20, 6, 30, 0, 0, time.UTC),
			body:      `{"error":{"message":"Limit PerDay reached"}}`,
			wantReset: time.Date(2026, 12, 20, 8, 5, 0, 0, time.UTC),
		},
		{
			name:      "daily keyword with long Retry-After",
			now:       time.Date(2026, 12, 20, 10, 0, 0, 0, time.UTC),
			body:      `{"error":{"message":"daily quota exceeded"}}`,
			wantReset: time.Date(2026, 12, 21, 8, 5, 0, 0, time.UTC),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var h http.Header
			if tc.name == "daily keyword with long Retry-After" {
				h = http.Header{}
				h.Set("Retry-After", "3600")
			}
			res := Classify429(h, []byte(tc.body), 0, tc.now)
			if res.Kind != RateLimitDaily {
				t.Fatalf("expected RateLimitDaily, got %v (reason=%q)", res.Kind, res.Reason)
			}
			if !res.DailyResetAt.Equal(tc.wantReset) {
				t.Fatalf("expected DailyResetAt=%v, got %v", tc.wantReset, res.DailyResetAt)
			}
			if res.Cooldown != tc.wantReset.Sub(tc.now) {
				t.Fatalf("expected Cooldown=%v, got %v", tc.wantReset.Sub(tc.now), res.Cooldown)
			}
		})
	}
}

func TestClassify429_DailyTextWithShortRetryAfterIsRPM(t *testing.T) {
	now := time.Date(2026, 12, 20, 10, 0, 0, 0, time.UTC)
	dailyBody := []byte(`{"error":{"message":"Quota exceeded: GenerateRequestsPerDay daily limit"}}`)

	t.Run("short Retry-After header", func(t *testing.T) {
		h := http.Header{}
		h.Set("Retry-After", "25")
		res := Classify429(h, dailyBody, 0, now)
		if res.Kind != RateLimitRPM {
			t.Fatalf("expected RateLimitRPM when short Retry-After present, got %v", res.Kind)
		}
		if res.Cooldown != 25*time.Second {
			t.Fatalf("expected 25s cooldown, got %v", res.Cooldown)
		}
	})

	t.Run("short RetryInfo retryDelay", func(t *testing.T) {
		body := []byte(`{"error":{"message":"GenerateRequestsPerDay daily limit","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"30s"}]}}`)
		res := Classify429(nil, body, 0, now)
		if res.Kind != RateLimitRPM {
			t.Fatalf("expected RateLimitRPM when short retryDelay present, got %v", res.Kind)
		}
		if res.Cooldown != 30*time.Second {
			t.Fatalf("expected 30s cooldown, got %v", res.Cooldown)
		}
	})
}

func TestClassify429_BackoffCap(t *testing.T) {
	now := time.Date(2026, 12, 20, 10, 0, 0, 0, time.UTC)
	want := []time.Duration{
		15 * time.Second,
		30 * time.Second,
		60 * time.Second,
		120 * time.Second,
		5 * time.Minute,
		5 * time.Minute,
		5 * time.Minute,
	}

	for step, exp := range want {
		res := Classify429(nil, []byte(`{"error":{"status":"RESOURCE_EXHAUSTED"}}`), step, now)
		if res.Kind != RateLimitRPM {
			t.Fatalf("step %d: expected RateLimitRPM, got %v", step, res.Kind)
		}
		if res.Cooldown != exp {
			t.Fatalf("step %d: expected %v, got %v", step, exp, res.Cooldown)
		}
	}
}

func TestIsDailyQuotaBody_NoBareDailyFalsePositive(t *testing.T) {
	now := time.Date(2026, 12, 20, 10, 0, 0, 0, time.UTC)

	falsePositives := []string{
		`{"error":{"code":429,"message":"Please check your daily usage dashboard later"}}`,
		`{"error":{"code":429,"message":"Too many requests; see daily docs"}}`,
	}
	for _, body := range falsePositives {
		res := Classify429(nil, []byte(body), 0, now)
		if res.Kind != RateLimitRPM {
			t.Fatalf("expected RateLimitRPM (no false daily ban) for %s, got %v (reason=%q)", body, res.Kind, res.Reason)
		}
	}

	// Structured QuotaFailure violation must still trigger daily ban.
	structured := `{"error":{"code":429,"message":"Quota exceeded","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}`
	res := Classify429(nil, []byte(structured), 0, now)
	if res.Kind != RateLimitDaily {
		t.Fatalf("expected RateLimitDaily for structured QuotaFailure, got %v (reason=%q)", res.Kind, res.Reason)
	}
}

func TestApplyCooldownJitter(t *testing.T) {
	base := 30 * time.Second
	minWant := time.Duration(float64(base) * 0.85)
	maxWant := time.Duration(float64(base) * 1.15)
	seen := make(map[time.Duration]bool)
	for i := 0; i < 40; i++ {
		got := ApplyCooldownJitter(base)
		if got < minWant || got > maxWant {
			t.Fatalf("jittered duration %v out of [%v, %v]", got, minWant, maxWant)
		}
		seen[got] = true
	}
	if len(seen) < 5 {
		t.Fatalf("expected jittered values to vary, got only %d distinct values", len(seen))
	}
	// Clamping respected.
	if got := ApplyCooldownJitter(1 * time.Second); got < minRetryCooldown {
		t.Fatalf("expected clamped >= %v, got %v", minRetryCooldown, got)
	}
	if got := ApplyCooldownJitter(10 * time.Minute); got > maxRetryCooldown {
		t.Fatalf("expected clamped <= %v, got %v", maxRetryCooldown, got)
	}
}

func TestResetBansClearsBothCooldownAndDaily(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-0-000000001", "key-1-000000002", "key-2-000000003"})

	// Slot 0: short RPM cooldown
	p.Handle429Ex(p.slots[0], nil, []byte(`{"error":{"status":"RESOURCE_EXHAUSTED"}}`))
	// Slot 1: daily quota ban
	p.Handle429Ex(p.slots[1], nil, []byte(`{"error":{"message":"GenerateRequestsPerDay"}}`))
	// Slot 2: dead key
	p.MarkDead(p.slots[2], "HTTP 403: invalid key")

	before := p.Stats()
	if before.CooldownKeys != 1 || before.DailyBlocked != 1 || before.DeadKeys != 1 {
		t.Fatalf("unexpected pre-reset stats: %+v", before)
	}

	cleared := p.ResetBans()
	if cleared != 3 {
		t.Fatalf("expected ResetBans to clear 3 slots, got %d", cleared)
	}

	after := p.Stats()
	if after.CooldownKeys != 0 || after.DailyBlocked != 0 || after.DeadKeys != 0 || after.FreeKeys != 3 {
		t.Fatalf("expected all slots free after ResetBans, got %+v", after)
	}
	for _, s := range p.SnapshotSlots() {
		if s.DailyBlocked || s.Dead || s.Consecutive429 != 0 || s.BanKind != "" || s.LastError != "" {
			t.Fatalf("slot #%d not fully cleared after ResetBans: %+v", s.Index, s)
		}
	}
}
