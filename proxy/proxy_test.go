package proxy

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"gemini-router/pool"
)

func TestProxyRetryAndFallback(t *testing.T) {
	tmpDir := t.TempDir()
	keysFile := filepath.Join(tmpDir, "keys.txt")
	proxiesFile := filepath.Join(tmpDir, "proxies.txt")

	_ = os.WriteFile(keysFile, []byte("key1\nkey2\nkey3\n"), 0600)
	_ = os.WriteFile(proxiesFile, []byte(""), 0600)

	p, err := pool.NewPool(keysFile, proxiesFile)
	if err != nil {
		t.Fatalf("failed to create pool: %v", err)
	}

	handler := NewHandler(p)

	t.Run("retry 502 503 504 without banning key", func(t *testing.T) {
		var attemptCount int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			count := atomic.AddInt32(&attemptCount, 1)
			if count == 1 {
				w.WriteHeader(http.StatusBadGateway) // 502
				return
			}
			if count == 2 {
				w.WriteHeader(http.StatusGatewayTimeout) // 504
				return
			}
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		for _, s := range p.SnapshotSlots() {
			s.Client = server.Client()
		}

		resp, slot, release, err := handler.doWithRetry(context.Background(), "test-model", func(s *pool.Slot) (*http.Request, error) {
			return http.NewRequest("GET", server.URL, nil)
		})
		if err != nil {
			t.Fatalf("expected success, got err: %v", err)
		}
		defer release()
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			t.Errorf("expected status 200, got %d", resp.StatusCode)
		}
		if atomic.LoadInt32(&attemptCount) != 3 {
			t.Errorf("expected 3 attempts, got %d", attemptCount)
		}

		stats := p.Stats()
		if stats.DeadKeys > 0 {
			t.Errorf("expected 0 dead/cooldown keys, got dead=%d cooldown=%d", stats.DeadKeys, stats.CooldownKeys)
		}
		_ = slot
	})

	t.Run("fallback model after 2 consecutive 503s", func(t *testing.T) {
		var requestURLs []string
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			requestURLs = append(requestURLs, r.URL.Path)
			if len(requestURLs) <= 2 {
				w.WriteHeader(http.StatusServiceUnavailable) // 503
				return
			}
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		for _, s := range p.SnapshotSlots() {
			s.Client = server.Client()
		}

		origURL := server.URL + "/v1beta/models/gemini-4-hydrogen:generateContent"
		resp, _, release, err := handler.doWithRetry(context.Background(), "gemini-4-hydrogen", func(s *pool.Slot) (*http.Request, error) {
			return http.NewRequest("POST", origURL, nil)
		})
		if err != nil {
			t.Fatalf("expected success, got err: %v", err)
		}
		defer release()
		defer resp.Body.Close()

		if len(requestURLs) != 3 {
			t.Fatalf("expected 3 attempts, got %d", len(requestURLs))
		}

		if requestURLs[0] != "/v1beta/models/gemini-4-hydrogen:generateContent" {
			t.Errorf("attempt 1 path mismatch: %s", requestURLs[0])
		}
		if requestURLs[1] != "/v1beta/models/gemini-4-hydrogen:generateContent" {
			t.Errorf("attempt 2 path mismatch: %s", requestURLs[1])
		}
		if requestURLs[2] != "/v1beta/models/gemini-3.8-flash:generateContent" {
			t.Errorf("attempt 3 path expected fallback gemini-3.8-flash, got %s", requestURLs[2])
		}
	})

	t.Run("fallback model gemini-3.8-flash -> gemini-3.6-flash", func(t *testing.T) {
		var requestURLs []string
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			requestURLs = append(requestURLs, r.URL.Path)
			if len(requestURLs) <= 2 {
				w.WriteHeader(http.StatusServiceUnavailable) // 503
				return
			}
			w.WriteHeader(http.StatusOK)
		}))
		defer server.Close()

		for _, s := range p.SnapshotSlots() {
			s.Client = server.Client()
		}

		origURL := server.URL + "/v1beta/models/gemini-3.8-flash:streamGenerateContent"
		resp, _, release, err := handler.doWithRetry(context.Background(), "gemini-3.8-flash", func(s *pool.Slot) (*http.Request, error) {
			return http.NewRequest("POST", origURL, nil)
		})
		if err != nil {
			t.Fatalf("expected success, got err: %v", err)
		}
		defer release()
		defer resp.Body.Close()

		if len(requestURLs) != 3 {
			t.Fatalf("expected 3 attempts, got %d", len(requestURLs))
		}

		if requestURLs[2] != "/v1beta/models/gemini-3.6-flash:streamGenerateContent" {
			t.Errorf("attempt 3 path expected fallback gemini-3.6-flash, got %s", requestURLs[2])
		}
	})
}

func TestDoWithRetryClearsLastErrorOn2xx(t *testing.T) {
	tmpDir := t.TempDir()
	keysFile := filepath.Join(tmpDir, "keys.txt")
	proxiesFile := filepath.Join(tmpDir, "proxies.txt")
	_ = os.WriteFile(keysFile, []byte("key1\n"), 0600)
	_ = os.WriteFile(proxiesFile, []byte(""), 0600)

	p, err := pool.NewPool(keysFile, proxiesFile)
	if err != nil {
		t.Fatalf("failed to create pool: %v", err)
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	slots := p.SnapshotSlots()
	slots[0].Client = server.Client()
	slots[0].LastError = "previous transient error"

	handler := NewHandler(p)
	resp, slot, release, err := handler.doWithRetry(context.Background(), "gemini-3.6-flash", func(s *pool.Slot) (*http.Request, error) {
		return http.NewRequest(http.MethodPost, server.URL, nil)
	})
	if err != nil {
		t.Fatalf("expected success, got err: %v", err)
	}
	resp.Body.Close()
	release()

	if slot.LastError != "" {
		t.Fatalf("expected LastError to be cleared on 2xx, got %q", slot.LastError)
	}
}

func TestParallelSalvoRotation429TimeoutAndSamePromptFanout(t *testing.T) {
	var keyLines strings.Builder
	for i := 0; i < 14; i++ {
		fmt.Fprintf(&keyLines, "AIzaSySalvoKey%010d\n", i)
	}
	p := newTestPool(t, keyLines.String())
	handler := NewHandler(p)
	handler.AttemptHeaderTimeout = 80 * time.Millisecond

	var leakedEffortHeader atomic.Bool
	var distinctKeys sync.Map

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Reasoning-Effort") != "" || r.Header.Get("X-Thinking-Level") != "" {
			leakedEffortHeader.Store(true)
		}
		key := r.Header.Get("x-goog-api-key")
		distinctKeys.Store(key, true)
		switch {
		case strings.HasSuffix(key, "00"):
			// Simulate wedged upstream awaiting response headers -> triggers AttemptHeaderTimeout rotation.
			select {
			case <-r.Context().Done():
				return
			case <-time.After(500 * time.Millisecond):
				return
			}
		case strings.HasSuffix(key, "01"):
			w.Header().Set("Retry-After", "5")
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = io.WriteString(w, `{"error":{"status":"RESOURCE_EXHAUSTED","message":"RPM exceeded"}}`)
			return
		case strings.HasSuffix(key, "02"):
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = io.WriteString(w, `{"error":{"status":"UNAVAILABLE"}}`)
			return
		}
		// Hold briefly so concurrent identical Turn-1 requests overlap in flight.
		time.Sleep(25 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"candidates":[{"content":{"parts":[{"text":"thought","thought":true},{"text":"{\"ok.txt\":\"ok\"}"}]},"finishReason":"STOP"}]}`)
	}))
	defer srv.Close()

	for _, s := range p.SnapshotSlots() {
		s.Client = srv.Client()
	}

	const salvo = 8
	var wg sync.WaitGroup
	errs := make(chan error, salvo)
	body := `{"systemInstruction":{"parts":[{"text":"worker"}]},"contents":[{"role":"user","parts":[{"text":"identical prompt"}]}]}`

	for i := 0; i < salvo; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			hint := extractSessionHintFromGemini(http.MethodPost, "/v1beta/models/gemini-hydrogen:generateContent", make(http.Header), []byte(body))
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()

			resp, _, rel, err := handler.doWithRetrySession(ctx, "gemini-hydrogen", hint, func(s *pool.Slot) (*http.Request, error) {
				req, err := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/v1beta/models/gemini-4-hydrogen:generateContent", bytes.NewReader([]byte(body)))
				if err != nil {
					return nil, err
				}
				req.Header.Set("Content-Type", "application/json")
				req.Header.Set("X-Reasoning-Effort", "high")
				req.Header.Set("x-goog-api-key", s.Key)
				return req, nil
			})
			if err != nil {
				errs <- fmt.Errorf("req %d failed: %w", idx, err)
				return
			}
			_, _ = io.ReadAll(resp.Body)
			resp.Body.Close()
			rel()
			if resp.StatusCode != http.StatusOK {
				errs <- fmt.Errorf("req %d status=%d", idx, resp.StatusCode)
			}
		}(i)
	}
	wg.Wait()
	close(errs)

	for err := range errs {
		t.Fatal(err)
	}
	if leakedEffortHeader.Load() {
		t.Fatalf("internal X-Reasoning-Effort header leaked upstream")
	}

	usedCount := 0
	distinctKeys.Range(func(_, _ any) bool {
		usedCount++
		return true
	})
	if usedCount < salvo {
		t.Fatalf("expected parallel salvo to fan out across >= %d keys, used only %d", salvo, usedCount)
	}

	st := p.Stats()
	if st.CooldownKeys < 3 {
		t.Fatalf("expected timed-out, 429, and 503 keys to be in cooldown, got cooldown_keys=%d", st.CooldownKeys)
	}
}

func TestHydrogenAliasAndStalledCancelDetachesLease(t *testing.T) {
	base, eff := ParseModelAndEffort("gemini-hydrogen-high")
	if base != ModelHydrogen || eff != "high" {
		t.Fatalf("ParseModelAndEffort(gemini-hydrogen-high) = (%q, %q), want (%q, high)", base, eff, ModelHydrogen)
	}
	if basePlain, effPlain := ParseModelAndEffort("gemini-hydrogen"); basePlain != ModelHydrogen || effPlain != "" {
		t.Fatalf("ParseModelAndEffort(gemini-hydrogen) = (%q, %q)", basePlain, effPlain)
	}

	p := newTestPool(t, "AIzaSyStallKey0000001\nAIzaSyFreshKey0000002\n")
	hint := pool.SessionHint{ExplicitID: "swarm-worker-1", PinAllowed: true}

	s0, rel0, err := p.AcquireSlotForSession(context.Background(), hint, nil)
	if err != nil {
		t.Fatalf("initial acquire: %v", err)
	}
	p.MarkStalledCancel(s0, 5*time.Second)
	rel0()

	s1, rel1, err := p.AcquireSlotForSession(context.Background(), hint, nil)
	if err != nil {
		t.Fatalf("retry acquire after stalled cancel: %v", err)
	}
	rel1()
	if s1.Index == s0.Index {
		t.Fatalf("expected retry after stalled cancel to move away from slot #%d", s0.Index)
	}
}
