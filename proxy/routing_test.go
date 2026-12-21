package proxy

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"gemini-router/pool"
)

func TestFallbackChainsOrder(t *testing.T) {
	tests := []struct {
		start string
		want  []string
	}{
		{
			start: ModelHelium,
			want:  []string{ModelHelium, ModelHydrogen, ModelFlash38, ModelFlash36},
		},
		{
			start: "gemini-helium-high",
			want:  []string{ModelHelium, ModelHydrogen, ModelFlash38, ModelFlash36},
		},
		{
			start: ModelHydrogen,
			want:  []string{ModelHydrogen, ModelFlash38, ModelFlash36},
		},
		{
			start: ModelFlash38,
			want:  []string{ModelFlash38, ModelFlash36},
		},
		{
			start: ModelFlash36,
			want:  []string{ModelFlash36},
		},
	}

	for _, tc := range tests {
		t.Run(tc.start, func(t *testing.T) {
			got := FallbackChain(tc.start)
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("FallbackChain(%q) = %v, want %v", tc.start, got, tc.want)
			}
			// Ensure no clamping/cycling past the end.
			last := tc.want[len(tc.want)-1]
			if step := ModelAtFallbackStep(tc.start, len(tc.want)+5); step != last {
				t.Fatalf("expected clamping to %q, got %q", last, step)
			}
		})
	}
}

func TestFallbackChainsHaveNoCycles(t *testing.T) {
	for _, start := range PrimaryModels {
		chain := FallbackChain(start)
		seen := make(map[string]bool, len(chain))
		for _, m := range chain {
			if seen[m] {
				t.Fatalf("cycle detected in fallback chain for %q: %v", start, chain)
			}
			seen[m] = true
		}
		if chain[len(chain)-1] != ModelFlash36 {
			t.Fatalf("expected chain for %q to terminate at %q, got %v", start, ModelFlash36, chain)
		}
		// Walking replaceModel() repeatedly must reach a fixed point at gemini-3.6-flash without looping.
		cur := start
		for i := 0; i < 10; i++ {
			next := replaceModel(cur)
			if next == cur {
				break
			}
			if next == start {
				t.Fatalf("replaceModel cycle back to %q from %q", start, cur)
			}
			cur = next
		}
		if cur != ModelFlash36 {
			t.Fatalf("expected replaceModel walk from %q to settle at %q, got %q", start, ModelFlash36, cur)
		}
	}
}

func TestMapReasoningForModel(t *testing.T) {
	// Primary family models receive thinkingLevel directly.
	for _, m := range PrimaryModels {
		for _, eff := range SupportedEfforts {
			gotEff, cfg := MapReasoningForModel(m, eff)
			if gotEff != eff {
				t.Fatalf("model %s effort %s: got %q", m, eff, gotEff)
			}
			wantLevel := map[string]string{"low": "LOW", "medium": "MEDIUM", "high": "HIGH"}[eff]
			if cfg["thinkingLevel"] != wantLevel {
				t.Fatalf("model %s effort %s: thinkingLevel=%v, want %s", m, eff, cfg["thinkingLevel"], wantLevel)
			}
		}
	}

	// Lite model softly maps effort to thinkingBudget (no thinkingLevel -> avoids 400).
	gotEff, cfg := MapReasoningForModel("gemini-3.5-flash-lite", "high")
	if gotEff != "medium" {
		t.Fatalf("expected high -> medium soft mapping for lite model, got %q", gotEff)
	}
	if _, hasLevel := cfg["thinkingLevel"]; hasLevel {
		t.Fatalf("expected no thinkingLevel for lite model, got %+v", cfg)
	}
	if cfg["thinkingBudget"] != 4096 {
		t.Fatalf("expected thinkingBudget=4096, got %v", cfg["thinkingBudget"])
	}

	// Unknown model omits thinkingConfig safely.
	if eff, cfg := MapReasoningForModel("custom-unknown-model", "high"); eff != "" || cfg != nil {
		t.Fatalf("expected unknown model to omit thinkingConfig, got eff=%q cfg=%+v", eff, cfg)
	}
}

func TestReasoningPreservedAcrossFallbackOn429(t *testing.T) {
	p := newTestPool(t, "k1\nk2\nk3\nk4\n")
	h := NewHandler(p)

	type seenReq struct {
		path          string
		thinkingLevel string
	}
	var seen []seenReq

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var payload struct {
			GenerationConfig struct {
				ThinkingConfig struct {
					ThinkingLevel string `json:"thinkingLevel"`
				} `json:"thinkingConfig"`
			} `json:"generationConfig"`
		}
		_ = json.Unmarshal(body, &payload)
		seen = append(seen, seenReq{
			path:          r.URL.Path,
			thinkingLevel: payload.GenerationConfig.ThinkingConfig.ThinkingLevel,
		})
		if len(seen) <= 2 {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"status":"RESOURCE_EXHAUSTED"}}`))
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	for _, s := range p.SnapshotSlots() {
		s.Client = srv.Client()
	}

	reqBody := `{"contents":[{"parts":[{"text":"hi"}]}]}`
	origURL := srv.URL + "/v1beta/models/gemini-helium:generateContent"

	resp, _, release, err := h.doWithRetry(context.Background(), ModelHelium, func(s *pool.Slot) (*http.Request, error) {
		req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, origURL, io.NopCloser(
			jsonReader(reqBody),
		))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Reasoning-Effort", "high")
		return req, nil
	})
	if err != nil {
		t.Fatalf("expected fallback success, got %v", err)
	}
	resp.Body.Close()
	release()

	if len(seen) != 3 {
		t.Fatalf("expected 3 attempts, got %d: %+v", len(seen), seen)
	}
	if seen[0].path != "/v1beta/models/gemini-helium:generateContent" || seen[1].path != "/v1beta/models/gemini-helium:generateContent" {
		t.Fatalf("unexpected initial attempts: %+v", seen)
	}
	if seen[2].path != "/v1beta/models/gemini-4-hydrogen:generateContent" {
		t.Fatalf("expected fallback to gemini-4-hydrogen on attempt 3, got %+v", seen[2])
	}
	for i, sr := range seen {
		if sr.thinkingLevel != "HIGH" {
			t.Fatalf("attempt %d: expected thinkingLevel=HIGH, got %q", i+1, sr.thinkingLevel)
		}
	}
}

func jsonReader(s string) io.Reader {
	return &strReader{s: s}
}

type strReader struct {
	s string
	i int
}

func (r *strReader) Read(p []byte) (int, error) {
	if r.i >= len(r.s) {
		return 0, io.EOF
	}
	n := copy(p, r.s[r.i:])
	r.i += n
	return n, nil
}
