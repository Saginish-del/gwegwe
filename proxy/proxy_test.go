package proxy

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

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
		if requestURLs[2] != "/v1beta/models/gemini-3.6-flash:generateContent" {
			t.Errorf("attempt 3 path expected fallback gemini-3.6-flash, got %s", requestURLs[2])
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
