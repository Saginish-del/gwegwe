package pool

import (
	"context"
	"net/http"
	"strings"
	"testing"
	"time"
)

func TestMaskProxy(t *testing.T) {
	tests := []struct {
		name string
		raw  string
		want string
	}{
		{
			name: "empty",
			raw:  "",
			want: "",
		},
		{
			name: "http with password",
			raw:  "http://alice:s3cr3t@1.2.3.4:8080",
			want: "http://***:***@1.2.3.4:8080",
		},
		{
			name: "socks5 with password",
			raw:  "socks5://bob:hunter2@proxy.example.com:1080",
			want: "socks5://***:***@proxy.example.com:1080",
		},
		{
			name: "without password",
			raw:  "http://1.2.3.4:8080",
			want: "http://1.2.3.4:8080",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := MaskProxy(tc.raw)
			if got != tc.want {
				t.Fatalf("MaskProxy(%q) = %q, want %q", tc.raw, got, tc.want)
			}
		})
	}
}

func TestReserveSpecificSlotRespectsLeaseAndCooldowns(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-0-000000001", "key-1-000000002", "key-2-000000003"})

	// Active lease blocks ReserveSpecificSlot.
	slot0, rel0, err := p.AcquireSlotForSession(context.Background(), SessionHint{
		ExplicitID: "sess-1",
		PinAllowed: true,
	}, nil)
	if err != nil {
		t.Fatalf("AcquireSlotForSession: %v", err)
	}
	rel0()

	p.mu.Lock()
	p.slots[slot0.Index].MicroCooldownUntil = time.Time{}
	p.slots[slot0.Index].CooldownUntil = time.Time{}
	p.mu.Unlock()

	if got, ok := p.ReserveSpecificSlot(slot0.Index, "agent-1"); ok || got != nil {
		t.Fatalf("expected leased slot #%d not to be reserved, got slot=%v ok=%v", slot0.Index, got, ok)
	}

	// Expired lease is cleaned up so slot becomes reservable.
	p.mu.Lock()
	sid := p.slots[slot0.Index].LeaseSessionID
	p.sessions[sid].ExpiresAt = time.Now().Add(-time.Second)
	p.mu.Unlock()

	if got, ok := p.ReserveSpecificSlot(slot0.Index, "agent-1"); !ok || got == nil || got.Index != slot0.Index {
		t.Fatalf("expected expired-lease slot #%d to be reserved, got slot=%v ok=%v", slot0.Index, got, ok)
	} else {
		p.ReleaseReservedSlot(got, 0)
	}

	// MicroCooldownUntil blocks ReserveSpecificSlot even if CooldownUntil is zero.
	p.mu.Lock()
	p.slots[1].CooldownUntil = time.Time{}
	p.slots[1].ErrorCooldownUntil = time.Time{}
	p.slots[1].MicroCooldownUntil = time.Now().Add(2 * time.Second)
	p.mu.Unlock()

	if got, ok := p.ReserveSpecificSlot(1, "agent-2"); ok || got != nil {
		t.Fatalf("expected slot #1 in MicroCooldownUntil not to be reserved, got slot=%v ok=%v", got, ok)
	}

	// ErrorCooldownUntil blocks ReserveSpecificSlot even if CooldownUntil is zero.
	p.mu.Lock()
	p.slots[2].CooldownUntil = time.Time{}
	p.slots[2].MicroCooldownUntil = time.Time{}
	p.slots[2].ErrorCooldownUntil = time.Now().Add(5 * time.Second)
	p.mu.Unlock()

	if got, ok := p.ReserveSpecificSlot(2, "agent-3"); ok || got != nil {
		t.Fatalf("expected slot #2 in ErrorCooldownUntil not to be reserved, got slot=%v ok=%v", got, ok)
	}
}

func TestHandle429RetryDelay(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-0-000000001", "key-1-000000002", "key-2-000000003", "key-3-000000004"})

	// 1. Valid retryDelay ("12.5s").
	bodyWithDelay := []byte(`{"error":{"code":429,"message":"Resource exhausted","details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"12.5s"}]}}`)
	before := time.Now()
	p.Handle429(p.slots[0], bodyWithDelay)
	gotDur := p.slots[0].ErrorCooldownUntil.Sub(before)
	if gotDur < 11*time.Second || gotDur > 14*time.Second {
		t.Fatalf("expected ~12.5s cooldown from retryDelay, got %v", gotDur)
	}
	if !strings.Contains(p.slots[0].LastError, "12.5s") {
		t.Fatalf("expected LastError to mention 12.5s, got %q", p.slots[0].LastError)
	}

	// 2. Below minimum clamps to 5s.
	bodyTooShort := []byte(`{"error":{"details":[{"retryDelay":"1s"}]}}`)
	before = time.Now()
	p.Handle429(p.slots[1], bodyTooShort)
	gotDur = p.slots[1].ErrorCooldownUntil.Sub(before)
	if gotDur < 4*time.Second || gotDur > 7*time.Second {
		t.Fatalf("expected clamped ~5s cooldown, got %v", gotDur)
	}

	// 3. Above maximum clamps to 5m.
	bodyTooLong := []byte(`{"error":{"details":[{"retryDelay":"900s"}]}}`)
	before = time.Now()
	p.Handle429(p.slots[2], bodyTooLong)
	gotDur = p.slots[2].ErrorCooldownUntil.Sub(before)
	if gotDur < 4*time.Minute+55*time.Second || gotDur > 5*time.Minute+5*time.Second {
		t.Fatalf("expected clamped ~5m cooldown, got %v", gotDur)
	}

	// 4. Without retryDelay falls back to exponential backoff starting at 15s.
	bodyNoDelay := []byte(`{"error":{"code":429,"message":"Rate limit exceeded"}}`)
	before = time.Now()
	p.Handle429(p.slots[3], bodyNoDelay)
	gotDur = p.slots[3].ErrorCooldownUntil.Sub(before)
	if gotDur < 13*time.Second || gotDur > 17*time.Second {
		t.Fatalf("expected fallback ~15s backoff cooldown, got %v", gotDur)
	}
	if p.slots[3].DailyBlocked {
		t.Fatalf("expected non-daily 429 not to set DailyBlocked")
	}
}

func TestClassify429AndResetBans(t *testing.T) {
	now := time.Date(2026, 12, 20, 10, 0, 0, 0, time.UTC)

	// 1. Retry-After seconds header overrides daily keyword.
	h := http.Header{}
	h.Set("Retry-After", "22")
	res := Classify429(h, []byte(`{"error":{"message":"Quota exceeded: GenerateRequestsPerDay"}}`), 0, now)
	if res.Kind != RateLimitRPM {
		t.Fatalf("expected short Retry-After to prevent daily ban, got %v", res.Kind)
	}
	if res.Cooldown != 22*time.Second {
		t.Fatalf("expected 22s cooldown, got %v", res.Cooldown)
	}

	// 2. Retry-After HTTP-date header.
	hDate := http.Header{}
	hDate.Set("Retry-After", now.Add(45*time.Second).UTC().Format(http.TimeFormat))
	resDate := Classify429(hDate, []byte(`{"error":{"message":"RESOURCE_EXHAUSTED"}}`), 0, now)
	if resDate.Kind != RateLimitRPM || resDate.Cooldown != 45*time.Second {
		t.Fatalf("expected HTTP-date 45s cooldown, got kind=%v dur=%v", resDate.Kind, resDate.Cooldown)
	}

	// 3. Explicit daily quota without short Retry-After triggers daily ban until 08:05 UTC.
	for _, body := range []string{
		`GenerateRequestsPerDay`,
		`quota metric PerDay exceeded`,
		`daily request limit reached`,
		`limit per day exceeded`,
		`FREE_TIER_REQUESTS_PER_DAY`,
	} {
		r := Classify429(nil, []byte(body), 0, now)
		if r.Kind != RateLimitDaily {
			t.Fatalf("expected daily ban for %q, got %v", body, r.Kind)
		}
		if r.DailyResetAt.Hour() != 8 || r.DailyResetAt.Minute() != 5 {
			t.Fatalf("expected 08:05 UTC reset, got %v", r.DailyResetAt)
		}
	}

	// 4. Plain RESOURCE_EXHAUSTED / RPM / TPM does NOT trigger daily ban; backoff steps 15s->30s->60s->120s->5m.
	want := []time.Duration{15 * time.Second, 30 * time.Second, 60 * time.Second, 120 * time.Second, 5 * time.Minute, 5 * time.Minute}
	for i, w := range want {
		r := Classify429(nil, []byte(`{"error":{"status":"RESOURCE_EXHAUSTED"}}`), i, now)
		if r.Kind != RateLimitRPM || r.Cooldown != w {
			t.Fatalf("step %d: got kind=%v dur=%v, want rpm/%v", i, r.Kind, r.Cooldown, w)
		}
	}

	// 5. Stats exposes ban_kind/ban_until/ban_reason and ResetBans clears everything.
	p := newSessionTestPool(t, []string{"key-0-000000001", "key-1-000000002", "key-2-000000003"})
	p.Handle429Ex(p.slots[0], nil, []byte(`{"error":{"status":"RESOURCE_EXHAUSTED"}}`))
	p.Handle429Ex(p.slots[1], nil, []byte(`{"error":{"message":"GenerateRequestsPerDay"}}`))
	p.MarkDead(p.slots[2], "HTTP 403: invalid key")

	st := p.Stats()
	if st.Slots[0].BanKind != "cooldown" || st.Slots[0].BanUntil == "" || st.Slots[0].BanReason == "" {
		t.Fatalf("expected cooldown ban fields on slot 0, got %+v", st.Slots[0])
	}
	if st.Slots[1].BanKind != "daily" || st.Slots[1].BanUntil == "" || st.Slots[1].BanReason == "" {
		t.Fatalf("expected daily ban fields on slot 1, got %+v", st.Slots[1])
	}
	if st.Slots[2].BanKind != "dead" || st.Slots[2].BanReason == "" {
		t.Fatalf("expected dead ban fields on slot 2, got %+v", st.Slots[2])
	}

	reset := p.ResetBans()
	if reset != 3 {
		t.Fatalf("expected ResetBans to reset 3 slots, got %d", reset)
	}
	st = p.Stats()
	if st.FreeKeys != 3 || st.CooldownKeys != 0 || st.DailyBlocked != 0 || st.DeadKeys != 0 {
		t.Fatalf("expected all 3 slots free after ResetBans, got %+v", st)
	}
}

func TestDirectSlotsHaveDistinctClientsAndTransports(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-0-000000001", "key-1-000000002"})
	slots := p.SnapshotSlots()
	if len(slots) != 2 {
		t.Fatalf("expected 2 slots, got %d", len(slots))
	}
	if slots[0].Client == slots[1].Client {
		t.Fatalf("expected distinct *http.Client instances for direct slots")
	}
	if slots[0].Client.Transport == slots[1].Client.Transport {
		t.Fatalf("expected distinct *http.Transport instances for direct slots")
	}
	if slots[0].OrchestratorClient == slots[1].OrchestratorClient {
		t.Fatalf("expected distinct OrchestratorClient instances for direct slots")
	}
	if slots[0].OrchestratorClient.Transport == slots[1].OrchestratorClient.Transport {
		t.Fatalf("expected distinct OrchestratorClient.Transport instances for direct slots")
	}
}

func TestMarkSuccessClearsLastError(t *testing.T) {
	p := newSessionTestPool(t, []string{"key-0-000000001", "key-1-000000002"})
	slots := p.SnapshotSlots()

	// Alive slot: LastError is cleared, other fields untouched.
	p.mu.Lock()
	slots[0].LastError = "temporary timeout"
	slots[0].DailyBlocked = true
	p.mu.Unlock()

	p.MarkSuccess(slots[0])

	p.mu.Lock()
	gotErr := slots[0].LastError
	gotDaily := slots[0].DailyBlocked
	p.mu.Unlock()
	if gotErr != "" {
		t.Fatalf("expected LastError to be cleared, got %q", gotErr)
	}
	if !gotDaily {
		t.Fatalf("expected MarkSuccess not to modify DailyBlocked")
	}

	// Dead slot: MarkSuccess must leave LastError untouched.
	p.MarkDead(slots[1], "HTTP 403: invalid key")
	p.MarkSuccess(slots[1])

	p.mu.Lock()
	deadErr := slots[1].LastError
	p.mu.Unlock()
	if deadErr != "HTTP 403: invalid key" {
		t.Fatalf("expected dead slot LastError to remain untouched, got %q", deadErr)
	}
}
