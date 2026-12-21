package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"gemini-router/pool"
)

func newTestPool(t *testing.T, keys string) *pool.Pool {
	t.Helper()
	tmpDir := t.TempDir()
	keysFile := filepath.Join(tmpDir, "keys.txt")
	proxiesFile := filepath.Join(tmpDir, "proxies.txt")
	if err := os.WriteFile(keysFile, []byte(keys), 0600); err != nil {
		t.Fatalf("write keys: %v", err)
	}
	if err := os.WriteFile(proxiesFile, []byte(""), 0600); err != nil {
		t.Fatalf("write proxies: %v", err)
	}
	p, err := pool.NewPool(keysFile, proxiesFile)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	return p
}

func Test502And504CooldownIs200ms(t *testing.T) {
	for _, status := range []int{http.StatusInternalServerError, http.StatusBadGateway, http.StatusGatewayTimeout} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			p := newTestPool(t, "key1\nkey2\n")
			h := NewHandler(p)

			first := true
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if first {
					first = false
					w.WriteHeader(status)
					return
				}
				w.WriteHeader(http.StatusOK)
			}))
			defer srv.Close()

			var firstSlot *pool.Slot
			for _, s := range p.SnapshotSlots() {
				s.Client = srv.Client()
			}

			start := time.Now()
			resp, _, release, err := h.doWithRetry(context.Background(), "gemini-3.6-flash", func(s *pool.Slot) (*http.Request, error) {
				if firstSlot == nil {
					firstSlot = s
				}
				return http.NewRequest(http.MethodGet, srv.URL, nil)
			})
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			release()
			resp.Body.Close()

			if firstSlot == nil {
				t.Fatal("expected firstSlot to be set")
			}
			remaining := time.Until(firstSlot.CooldownUntil)
			if remaining > 400*time.Millisecond {
				t.Errorf("expected ~200ms cooldown for HTTP %d, got %v (1250ms release bug?)", status, remaining)
			}
			if firstSlot.CooldownUntil.Before(start.Add(100 * time.Millisecond)) {
				t.Errorf("expected cooldown at least ~200ms from start, got %v", firstSlot.CooldownUntil.Sub(start))
			}
		})
	}
}

func TestNoKeysAvailableReturnsImmediately(t *testing.T) {
	p := newTestPool(t, "")
	h := NewHandler(p)

	start := time.Now()
	_, _, _, err := h.doWithRetry(context.Background(), "gemini-3.6-flash", func(s *pool.Slot) (*http.Request, error) {
		return http.NewRequest(http.MethodGet, "http://example.com", nil)
	})
	elapsed := time.Since(start)

	if !errors.Is(err, pool.ErrNoKeysAvailable) {
		t.Fatalf("expected ErrNoKeysAvailable, got %v", err)
	}
	if elapsed > 200*time.Millisecond {
		t.Errorf("expected immediate return, took %v", elapsed)
	}

	w := httptest.NewRecorder()
	writePoolExhaustedError(w, err)
	if w.Code != http.StatusServiceUnavailable {
		t.Errorf("expected HTTP 503, got %d", w.Code)
	}
}

func TestReplaceModelInPathDoesNotTouchQuery(t *testing.T) {
	got := replaceModelInPath("/v1beta/models/gemini-3.8-flash:generateContent", 1)
	if got != "/v1beta/models/gemini-3.6-flash:generateContent" {
		t.Errorf("unexpected path: %s", got)
	}
	// gemini-3.6-flash stays on gemini-3.6-flash (no cycle / upward jump)
	stay := replaceModelInPath("/v1beta/models/gemini-3.6-flash:generateContent", 1)
	if stay != "/v1beta/models/gemini-3.6-flash:generateContent" {
		t.Errorf("expected gemini-3.6-flash to stay at itself, got %s", stay)
	}
	// Model name outside /models/ should remain untouched
	unchanged := replaceModelInPath("/v1beta/other/gemini-3.6-flash", 1)
	if unchanged != "/v1beta/other/gemini-3.6-flash" {
		t.Errorf("expected path without /models/ to remain unchanged, got %s", unchanged)
	}
}

func TestConvertOpenAIToolsAndResponseFormat(t *testing.T) {
	req := openAIChatRequest{
		Model: "gemini-3.6-flash",
		Messages: []openAIMessage{
			{Role: "user", Content: json.RawMessage(`"What is the weather?"`)},
			{
				Role:    "assistant",
				Content: json.RawMessage(`null`),
				ToolCalls: []openAIToolCall{
					{
						ID:   "call_1",
						Type: "function",
						Function: openAIToolCallFunction{
							Name:      "get_weather",
							Arguments: `{"city":"Moscow"}`,
						},
					},
				},
			},
			{
				Role:       "tool",
				ToolCallID: "call_1",
				Content:    json.RawMessage(`"{\"temp\":20}"`),
			},
		},
		Tools: []openAITool{
			{
				Type: "function",
				Function: openAIToolFunction{
					Name:        "get_weather",
					Description: "Get weather by city",
					Parameters:  json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}}}`),
				},
			},
		},
		ToolChoice:     json.RawMessage(`{"type":"function","function":{"name":"get_weather"}}`),
		ResponseFormat: &openAIResponseFormat{Type: "json_object"},
	}

	gem := convertOpenAIToGemini(req)

	if len(gem.Tools) != 1 || len(gem.Tools[0].FunctionDeclarations) != 1 {
		t.Fatalf("expected 1 functionDeclaration, got %+v", gem.Tools)
	}
	if gem.Tools[0].FunctionDeclarations[0].Name != "get_weather" {
		t.Errorf("unexpected function declaration name: %s", gem.Tools[0].FunctionDeclarations[0].Name)
	}
	if gem.ToolConfig == nil || gem.ToolConfig.FunctionCallingConfig == nil {
		t.Fatalf("expected ToolConfig.FunctionCallingConfig")
	}
	if gem.ToolConfig.FunctionCallingConfig.Mode != "ANY" {
		t.Errorf("expected mode ANY, got %s", gem.ToolConfig.FunctionCallingConfig.Mode)
	}
	if len(gem.ToolConfig.FunctionCallingConfig.AllowedFunctionNames) != 1 || gem.ToolConfig.FunctionCallingConfig.AllowedFunctionNames[0] != "get_weather" {
		t.Errorf("unexpected allowedFunctionNames: %+v", gem.ToolConfig.FunctionCallingConfig.AllowedFunctionNames)
	}
	if gem.GenerationConfig == nil || gem.GenerationConfig.ResponseMimeType != "application/json" {
		t.Errorf("expected responseMimeType application/json, got %+v", gem.GenerationConfig)
	}
	if len(gem.Contents) != 3 {
		t.Fatalf("expected 3 contents, got %d", len(gem.Contents))
	}
	fc := gem.Contents[1].Parts[0].FunctionCall
	if fc == nil || fc.Name != "get_weather" || fc.Args["city"] != "Moscow" {
		t.Errorf("unexpected functionCall: %+v", fc)
	}
	fr := gem.Contents[2].Parts[0].FunctionResponse
	if fr == nil || fr.Name != "get_weather" {
		t.Errorf("expected resolved functionResponse name get_weather, got %+v", fr)
	}
	if fr.Response["temp"] != float64(20) {
		t.Errorf("unexpected functionResponse payload: %+v", fr.Response)
	}
}

func TestWriteGeminiAsOpenAIThoughtAndToolCalls(t *testing.T) {
	h := &Handler{}
	body := `{
		"candidates": [{
			"content": {
				"parts": [
					{"text": "thinking...", "thought": true},
					{"text": "final answer"},
					{"functionCall": {"name": "lookup", "args": {"id": 42}}}
				]
			},
			"finishReason": "STOP"
		}],
		"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}
	}`
	w := httptest.NewRecorder()
	h.writeGeminiAsOpenAI(w, strings.NewReader(body), "gemini-3.6-flash")

	var resp map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	choices := resp["choices"].([]any)
	choice := choices[0].(map[string]any)
	if choice["finish_reason"] != "tool_calls" {
		t.Errorf("expected finish_reason tool_calls, got %v", choice["finish_reason"])
	}
	msg := choice["message"].(map[string]any)
	if msg["reasoning_content"] != "thinking..." {
		t.Errorf("expected reasoning_content 'thinking...', got %v", msg["reasoning_content"])
	}
	if msg["content"] != "final answer" {
		t.Errorf("expected content 'final answer', got %v", msg["content"])
	}
	tcs := msg["tool_calls"].([]any)
	if len(tcs) != 1 {
		t.Fatalf("expected 1 tool_call, got %d", len(tcs))
	}
}

type errReader struct {
	data []byte
	read bool
	err  error
}

func (e *errReader) Read(p []byte) (int, error) {
	if !e.read {
		e.read = true
		n := copy(p, e.data)
		return n, nil
	}
	return 0, e.err
}

func TestStreamGeminiAsOpenAIErrorDoesNotSendStop(t *testing.T) {
	h := &Handler{}
	stream := &errReader{
		data: []byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"think\",\"thought\":true},{\"text\":\"hi\"}]}}]}\n\n"),
		err:  io.ErrUnexpectedEOF,
	}

	w := httptest.NewRecorder()
	h.streamGeminiAsOpenAI(w, stream, "gemini-3.6-flash", false)
	out := w.Body.String()

	if !strings.Contains(out, `"reasoning_content":"think"`) {
		t.Errorf("expected reasoning_content in stream, got: %s", out)
	}
	if !strings.Contains(out, `"content":"hi"`) {
		t.Errorf("expected content in stream, got: %s", out)
	}
	if strings.Contains(out, `"finish_reason":"stop"`) {
		t.Errorf("did not expect fake finish_reason stop on stream error, got: %s", out)
	}
	if strings.Contains(out, "data: [DONE]") {
		t.Errorf("did not expect [DONE] on stream error, got: %s", out)
	}
}

func TestStreamGeminiAsOpenAIIncludeUsage(t *testing.T) {
	h := &Handler{}
	body := "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":4,\"totalTokenCount\":7}}\n\n"
	w := httptest.NewRecorder()
	h.streamGeminiAsOpenAI(w, strings.NewReader(body), "gemini-3.6-flash", true)
	out := w.Body.String()
	if !strings.Contains(out, `"total_tokens":7`) {
		t.Errorf("expected usage chunk with total_tokens 7, got: %s", out)
	}
	if !strings.Contains(out, "data: [DONE]") {
		t.Errorf("expected [DONE], got: %s", out)
	}
}

func TestResolveAutoModel(t *testing.T) {
	shortReq := openAIChatRequest{
		Model:    "router-auto",
		Messages: []openAIMessage{{Role: "user", Content: json.RawMessage(`"hello"`)}},
	}
	if got := resolveAutoModel(shortReq); got != "gemini-3.5-flash-lite" {
		t.Errorf("expected gemini-3.5-flash-lite for short request, got %s", got)
	}

	toolReq := openAIChatRequest{
		Model:    "router-auto",
		Messages: []openAIMessage{{Role: "user", Content: json.RawMessage(`"hello"`)}},
		Tools:    []openAITool{{Type: "function", Function: openAIToolFunction{Name: "fn"}}},
	}
	if got := resolveAutoModel(toolReq); got != "gemini-3.6-flash" {
		t.Errorf("expected gemini-3.6-flash for tool request, got %s", got)
	}

	longContent := `"` + strings.Repeat("a", 4100) + `"`
	longReq := openAIChatRequest{
		Model:    "router-auto",
		Messages: []openAIMessage{{Role: "user", Content: json.RawMessage(longContent)}},
	}
	if got := resolveAutoModel(longReq); got != "gemini-3.6-flash" {
		t.Errorf("expected gemini-3.6-flash for long request, got %s", got)
	}
}
