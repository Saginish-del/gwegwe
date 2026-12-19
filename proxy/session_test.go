package proxy

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"gemini-router/pool"
)

func TestExtractSessionHint(t *testing.T) {
	t.Run("gemini generateContent with systemInstruction and label", func(t *testing.T) {
		body := []byte(`{
			"systemInstruction": {"parts": [{"text": "Be helpful"}]},
			"contents": [
				{"role": "user", "parts": [{"text": "Hello\nworld\tfrom\r\nagent"}]},
				{"role": "model", "parts": [{"text": "Hi there!"}]}
			]
		}`)
		h := make(http.Header)
		hint := extractSessionHintFromGemini(http.MethodPost, "/v1beta/models/gemini-3.6-flash:streamGenerateContent", h, body)
		if !hint.PinAllowed {
			t.Errorf("expected PinAllowed=true")
		}
		if hint.Turn1Hash == "" || hint.Turn2Hash == "" {
			t.Errorf("expected non-empty Turn1Hash and Turn2Hash: %+v", hint)
		}
		if hint.MsgCount != 2 {
			t.Errorf("expected MsgCount=2, got %d", hint.MsgCount)
		}
		if hint.Label != "Hello world from agent" {
			t.Errorf("unexpected label: %q", hint.Label)
		}
	})

	t.Run("gemini countTokens sets PinAllowed=false", func(t *testing.T) {
		body := []byte(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`)
		hint := extractSessionHintFromGemini(http.MethodPost, "/v1beta/models/gemini-3.6-flash:countTokens", make(http.Header), body)
		if hint.PinAllowed {
			t.Errorf("expected PinAllowed=false for countTokens")
		}
	})

	t.Run("malformed JSON does not fail", func(t *testing.T) {
		hint := extractSessionHintFromGemini(http.MethodPost, "/v1beta/models/gemini-3.6-flash:generateContent", make(http.Header), []byte("{bad"))
		if hint.Turn1Hash != "" {
			t.Errorf("expected empty Turn1Hash on malformed JSON")
		}
	})

	t.Run("explicit X-Session-Id header", func(t *testing.T) {
		h := make(http.Header)
		h.Set("X-Session-Id", "conv-42")
		hint := extractSessionHintFromGemini(http.MethodPost, "/v1beta/models/gemini-3.6-flash:generateContent", h, []byte(`{}`))
		if hint.ExplicitID != "conv-42" {
			t.Errorf("expected ExplicitID=conv-42, got %q", hint.ExplicitID)
		}
	})

	t.Run("openai messages extraction", func(t *testing.T) {
		req := openAIChatRequest{
			Model: "gemini-3.6-flash",
			Messages: []openAIMessage{
				{Role: "system", Content: json.RawMessage(`"sys"`)},
				{Role: "user", Content: json.RawMessage(`"First user prompt"`)},
				{Role: "assistant", Content: json.RawMessage(`"First assistant reply"`)},
			},
		}
		hint := extractSessionHintFromOpenAI(make(http.Header), req)
		if !hint.PinAllowed || hint.Turn1Hash == "" || hint.Turn2Hash == "" || hint.MsgCount != 3 {
			t.Errorf("unexpected OpenAI hint: %+v", hint)
		}
	})

	t.Run("gemini functionCall-only model turn gives stable Turn2Hash ignoring thought", func(t *testing.T) {
		bodyWithoutThought := []byte(`{
			"contents": [
				{"role": "user", "parts": [{"text": "Read main.go"}]},
				{"role": "model", "parts": [{"functionCall": {"name": "read_file", "args": {"path": "main.go", "line": 1}}}]}
			]
		}`)
		bodyWithThought := []byte(`{
			"contents": [
				{"role": "user", "parts": [{"text": "Read main.go"}]},
				{"role": "model", "parts": [
					{"text": "Let me think about reading the file", "thought": true},
					{"functionCall": {"name": "read_file", "args": {"line": 1, "path": "main.go"}}}
				]}
			]
		}`)
		h1 := extractSessionHintFromGemini(http.MethodPost, "/v1beta/models/gemini-3.6-flash:streamGenerateContent", make(http.Header), bodyWithoutThought)
		h2 := extractSessionHintFromGemini(http.MethodPost, "/v1beta/models/gemini-3.6-flash:streamGenerateContent", make(http.Header), bodyWithThought)
		if h1.Turn2Hash == "" {
			t.Fatalf("expected non-empty Turn2Hash for functionCall-only model turn, got %+v", h1)
		}
		if h1.Turn2Hash != h2.Turn2Hash {
			t.Fatalf("expected thought part and key order not to change Turn2Hash: %q vs %q", h1.Turn2Hash, h2.Turn2Hash)
		}
	})

	t.Run("openai tool_calls-only assistant turn gives stable Turn2Hash", func(t *testing.T) {
		req := openAIChatRequest{
			Model: "gemini-3.6-flash",
			Messages: []openAIMessage{
				{Role: "user", Content: json.RawMessage(`"Check status"`)},
				{
					Role:    "assistant",
					Content: json.RawMessage(`null`),
					ToolCalls: []openAIToolCall{
						{
							ID:   "call_1",
							Type: "function",
							Function: openAIToolCallFunction{
								Name:      "run_command",
								Arguments: `{"cmd":"git status"}`,
							},
						},
					},
				},
			},
		}
		h1 := extractSessionHintFromOpenAI(make(http.Header), req)
		req.Messages[1].Content = json.RawMessage(`""`)
		h2 := extractSessionHintFromOpenAI(make(http.Header), req)
		if h1.Turn2Hash == "" {
			t.Fatalf("expected non-empty Turn2Hash for tool_calls-only assistant turn, got %+v", h1)
		}
		if h1.Turn2Hash != h2.Turn2Hash {
			t.Fatalf("expected stable Turn2Hash for null vs empty content: %q vs %q", h1.Turn2Hash, h2.Turn2Hash)
		}
	})
}

func TestE2ESessionLeaseAnd429Migration(t *testing.T) {
	dir := t.TempDir()
	keys := []string{"AIzaSySecretKey00000001", "AIzaSySecretKey00000002", "AIzaSySecretKey00000003"}
	keysFile := filepath.Join(dir, "keys.txt")
	proxiesFile := filepath.Join(dir, "proxies.txt")
	_ = os.WriteFile(keysFile, []byte(strings.Join(keys, "\n")+"\n"), 0600)
	_ = os.WriteFile(proxiesFile, []byte(""), 0600)

	p, err := pool.NewPool(keysFile, proxiesFile)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	handler := NewHandler(p)

	var mu sync.Mutex
	failKey := ""
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := r.Header.Get("x-goog-api-key")
		mu.Lock()
		shouldFail := failKey != "" && key == failKey
		mu.Unlock()
		if shouldFail {
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = io.WriteString(w, `{"error":{"message":"rate limit"}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]}}]}\n\n")
	}))
	defer srv.Close()

	for _, s := range p.SnapshotSlots() {
		s.Client = srv.Client()
	}

	call := func(body string) string {
		t.Helper()
		hint := extractSessionHintFromGemini(http.MethodPost, "/v1beta/models/gemini-3.6-flash:streamGenerateContent", make(http.Header), []byte(body))
		resp, slot, release, err := handler.doWithRetrySession(context.Background(), "gemini-3.6-flash", hint, func(s *pool.Slot) (*http.Request, error) {
			req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, srv.URL+"/v1beta/models/gemini-3.6-flash:streamGenerateContent?alt=sse", strings.NewReader(body))
			if err != nil {
				return nil, err
			}
			req.Header.Set("x-goog-api-key", s.Key)
			return req, nil
		})
		if err != nil {
			t.Fatalf("doWithRetrySession: %v", err)
		}
		_, _ = io.ReadAll(resp.Body)
		resp.Body.Close()
		release()
		return slot.Key
	}

	// Conversation 1 turn 1
	k1 := call(`{"contents":[{"role":"user","parts":[{"text":"alpha task"}]}]}`)
	// Conversation 2 turn 1 (must get a DIFFERENT key)
	k2 := call(`{"contents":[{"role":"user","parts":[{"text":"beta task"}]}]}`)
	if k1 == k2 {
		t.Fatalf("expected different keys for parallel conversations, both got same key")
	}

	// Conversation 1 turn 2 (must stay on k1)
	k1Turn2 := call(`{"contents":[{"role":"user","parts":[{"text":"alpha task"}]},{"role":"model","parts":[{"text":"reply"}]},{"role":"user","parts":[{"text":"next"}]}]}`)
	if k1Turn2 != k1 {
		t.Fatalf("expected conversation 1 turn 2 to stay on same key")
	}

	// Trigger 429 on k1 -> conversation 1 must migrate to k3 (not k1, not k2).
	mu.Lock()
	failKey = k1
	mu.Unlock()
	k1Migrated := call(`{"contents":[{"role":"user","parts":[{"text":"alpha task"}]},{"role":"model","parts":[{"text":"reply"}]},{"role":"user","parts":[{"text":"after 429"}]}]}`)
	if k1Migrated == k1 || k1Migrated == k2 {
		t.Fatalf("expected migration to third free key after 429, got same as k1 or k2")
	}

	// Verify no raw API keys leak into Stats JSON.
	rawStats, _ := json.Marshal(p.Stats())
	for _, k := range keys {
		if strings.Contains(string(rawStats), k) {
			t.Fatalf("raw API key %s leaked into Stats JSON!", k)
		}
	}
}
