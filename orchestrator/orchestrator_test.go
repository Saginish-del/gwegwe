package orchestrator

import (
	"context"
	"encoding/json"
	"errors"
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

func newTestPoolAndManager(t *testing.T, keys []string, srv *httptest.Server) (*pool.Pool, *Manager) {
	t.Helper()
	dir := t.TempDir()
	keysFile := filepath.Join(dir, "keys.txt")
	proxiesFile := filepath.Join(dir, "proxies.txt")

	if err := os.WriteFile(keysFile, []byte(strings.Join(keys, "\n")+"\n"), 0600); err != nil {
		t.Fatalf("write keys: %v", err)
	}
	if err := os.WriteFile(proxiesFile, []byte(""), 0600); err != nil {
		t.Fatalf("write proxies: %v", err)
	}

	p, err := pool.NewPool(keysFile, proxiesFile)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	for _, s := range p.SnapshotSlots() {
		s.Client = srv.Client()
		s.OrchestratorClient = srv.Client()
	}

	mgr := NewManager(p)
	mgr.SetBaseURL(srv.URL)
	return p, mgr
}

func sseChunk(text string) string {
	b, _ := json.Marshal(map[string]any{
		"candidates": []map[string]any{
			{
				"content": map[string]any{
					"parts": []map[string]any{{"text": text}},
				},
			},
		},
	})
	return "data: " + string(b) + "\n\n"
}

func TestParallelAgentsUniqueSlotsAndModels(t *testing.T) {
	var inFlightKeys sync.Map
	var maxOverlap atomic.Int32
	var currentOverlap atomic.Int32
	var mu sync.Mutex
	seenModels := make(map[string]string)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := r.Header.Get("x-goog-api-key")
		if _, loaded := inFlightKeys.LoadOrStore(key, true); loaded {
			t.Errorf("concurrent collision detected for API key %s", key)
		}
		defer inFlightKeys.Delete(key)

		cur := currentOverlap.Add(1)
		for {
			prev := maxOverlap.Load()
			if cur <= prev || maxOverlap.CompareAndSwap(prev, cur) {
				break
			}
		}
		defer currentOverlap.Add(-1)

		mu.Lock()
		seenModels[r.URL.Path] = key
		mu.Unlock()

		time.Sleep(60 * time.Millisecond)

		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseChunk("hello "))
		_, _ = io.WriteString(w, sseChunk("from "+r.URL.Path))
	}))
	defer srv.Close()

	keys := []string{
		"AIzaSyTestKey0000000001",
		"AIzaSyTestKey0000000002",
		"AIzaSyTestKey0000000003",
		"AIzaSyTestKey0000000004",
	}
	p, mgr := newTestPoolAndManager(t, keys, srv)

	snap, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Title: "Parallel test",
		Wait:  true,
		Agents: []AgentSpec{
			{ID: "arch", Role: "Architect", Model: "gemini-helium", Prompt: "Design A"},
			{ID: "coder", Role: "Coder", Model: "gemini-3.6-flash", Prompt: "Code B"},
			{ID: "rev", Role: "Reviewer", Model: "gemini-3.5-flash-lite", Prompt: "Review C"},
		},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	if snap.Status != RunDone {
		t.Fatalf("expected RunDone, got %s", snap.Status)
	}
	if len(snap.Agents) != 3 {
		t.Fatalf("expected 3 agents, got %d", len(snap.Agents))
	}

	usedSlots := make(map[int]bool)
	for _, ag := range snap.Agents {
		if ag.Status != AgentDone {
			t.Errorf("agent %s status = %s, err = %s", ag.ID, ag.Status, ag.Error)
		}
		if ag.SlotIndex < 0 {
			t.Errorf("agent %s has invalid slot_index %d", ag.ID, ag.SlotIndex)
		}
		if usedSlots[ag.SlotIndex] {
			t.Errorf("duplicate slot_index %d across parallel agents", ag.SlotIndex)
		}
		usedSlots[ag.SlotIndex] = true
		if !strings.Contains(ag.Output, "hello from /v1beta/models/"+ag.Model+":streamGenerateContent") {
			t.Errorf("agent %s unexpected output: %q", ag.ID, ag.Output)
		}
	}

	if maxOverlap.Load() < 2 {
		t.Errorf("expected parallel execution overlap >= 2, got %d", maxOverlap.Load())
	}

	// Ensure no raw keys appear anywhere in JSON serialization.
	rawJSON, err := json.Marshal(snap)
	if err != nil {
		t.Fatalf("marshal snapshot: %v", err)
	}
	for _, k := range keys {
		if strings.Contains(string(rawJSON), k) {
			t.Fatalf("raw API key %s leaked into RunSnapshot JSON!", k)
		}
	}

	// Ensure all reservations were released.
	stats := p.Stats()
	if stats.ReservedKeys != 0 {
		t.Errorf("expected 0 reserved keys after run finished, got %d", stats.ReservedKeys)
	}
}

func TestKeyRotationOn429And403WithoutCrossingActiveAgent(t *testing.T) {
	key1 := "AIzaSyBad429Key00000001"
	key2 := "AIzaSyBad403Key00000002"
	key3 := "AIzaSyGoodKey0000000003"
	key4 := "AIzaSyGoodKey0000000004"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key := r.Header.Get("x-goog-api-key")
		switch key {
		case key1:
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = io.WriteString(w, `{"error":{"message":"RPM limit"}}`)
		case key2:
			w.WriteHeader(http.StatusForbidden)
			_, _ = io.WriteString(w, `{"error":{"message":"API_KEY_INVALID"}}`)
		case key3:
			t.Errorf("rotator agent must NOT use key3 while it is reserved by another agent!")
			w.WriteHeader(http.StatusInternalServerError)
		case key4:
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, sseChunk("rotated-to-key4"))
		}
	}))
	defer srv.Close()

	p, mgr := newTestPoolAndManager(t, []string{key1, key2, key3, key4}, srv)
	reservedSlot, ok := p.ReserveSpecificSlot(2, "other-active-agent")
	if !ok {
		t.Fatalf("expected to reserve slot 2")
	}
	defer p.ReleaseReservedSlot(reservedSlot, 0)

	snap, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Title: "Rotation test",
		Wait:  true,
		Agents: []AgentSpec{
			{ID: "rotator", Model: "gemini-3.6-flash", Prompt: "rotate"},
		},
	})
	if err != nil {
		t.Fatalf("CreateRun rotator: %v", err)
	}

	ag := snap.Agents[0]
	if ag.Status != AgentDone {
		t.Fatalf("expected AgentDone, got %s (err=%s)", ag.Status, ag.Error)
	}
	if ag.SlotIndex != 3 {
		t.Errorf("expected rotator to land on slot 3 (key4), got slot %d", ag.SlotIndex)
	}
	if ag.Attempts != 3 {
		t.Errorf("expected 3 attempts (key1 429 -> key2 403 -> key4 200), got %d", ag.Attempts)
	}
	if ag.Output != "rotated-to-key4" {
		t.Errorf("unexpected output: %q", ag.Output)
	}

	stats := p.Stats()
	if stats.Slots[0].Status != "cooldown" {
		t.Errorf("expected slot 0 (key1) status=cooldown, got %s", stats.Slots[0].Status)
	}
	if stats.Slots[1].Status != "dead" {
		t.Errorf("expected slot 1 (key2) status=dead, got %s", stats.Slots[1].Status)
	}
	if stats.Slots[2].Status != "reserved" {
		t.Errorf("expected slot 2 (key3) status=reserved, got %s", stats.Slots[2].Status)
	}
	if stats.ReservedKeys != 1 {
		t.Errorf("expected 1 reserved key (other-active-agent on slot 2), got %d", stats.ReservedKeys)
	}
}

func TestFollowUpPreservesHistory(t *testing.T) {
	var capturedBodies []string
	var mu sync.Mutex

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		capturedBodies = append(capturedBodies, string(body))
		turn := len(capturedBodies)
		mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseChunk(fmt.Sprintf("reply-%d", turn)))
	}))
	defer srv.Close()

	_, mgr := newTestPoolAndManager(t, []string{"AIzaSyFollowUpKey00001"}, srv)

	runSnap, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Wait: true,
		Agents: []AgentSpec{
			{ID: "a1", Model: "gemini-3.6-flash", System: "Be concise", Prompt: "First question"},
		},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if runSnap.Agents[0].Output != "reply-1" {
		t.Fatalf("expected reply-1, got %q", runSnap.Agents[0].Output)
	}

	followSnap, err := mgr.SendMessage(context.Background(), runSnap.ID, "a1", FollowUpRequest{
		Prompt: "Second question",
		Wait:   true,
	})
	if err != nil {
		t.Fatalf("SendMessage: %v", err)
	}
	if followSnap.Status != AgentDone || followSnap.Output != "reply-2" {
		t.Fatalf("expected AgentDone reply-2, got %s %q", followSnap.Status, followSnap.Output)
	}
	if len(followSnap.History) != 4 {
		t.Fatalf("expected 4 history turns (user, model, user, model), got %d", len(followSnap.History))
	}

	mu.Lock()
	defer mu.Unlock()
	if len(capturedBodies) != 2 {
		t.Fatalf("expected 2 upstream requests, got %d", len(capturedBodies))
	}
	if !strings.Contains(capturedBodies[1], "First question") ||
		!strings.Contains(capturedBodies[1], "reply-1") ||
		!strings.Contains(capturedBodies[1], "Second question") {
		t.Errorf("second request did not preserve full conversation history: %s", capturedBodies[1])
	}
}

func TestCancelSingleAgentReleasesSlotWithoutStoppingOthers(t *testing.T) {
	slowStarted := make(chan struct{})
	releaseFast := make(chan struct{})

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if strings.Contains(string(body), "slow-task") {
			close(slowStarted)
			<-r.Context().Done()
			return
		}
		<-releaseFast
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseChunk("fast-done"))
	}))
	defer srv.Close()

	p, mgr := newTestPoolAndManager(t, []string{
		"AIzaSyCancelKey0000001",
		"AIzaSyCancelKey0000002",
	}, srv)

	runSnap, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Title: "Cancel one",
		Agents: []AgentSpec{
			{ID: "slow", Model: "gemini-3.6-flash", Prompt: "slow-task"},
			{ID: "fast", Model: "gemini-3.6-flash", Prompt: "fast-task"},
		},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	<-slowStarted

	if _, err := mgr.CancelAgent(runSnap.ID, "slow"); err != nil {
		t.Fatalf("CancelAgent: %v", err)
	}

	// Give slow goroutine a moment to exit and release its slot.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		ag, err := mgr.getAgentSnapshot(runSnap.ID, "slow")
		if err == nil && ag.Status == AgentCanceled {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}

	close(releaseFast)
	finalSnap, err := mgr.WaitRun(context.Background(), runSnap.ID, 5)
	if err != nil {
		t.Fatalf("WaitRun: %v", err)
	}

	if finalSnap.Status != RunDone {
		t.Errorf("expected RunDone (since fast succeeded), got %s", finalSnap.Status)
	}

	var slowAg, fastAg AgentSnapshot
	for _, a := range finalSnap.Agents {
		if a.ID == "slow" {
			slowAg = a
		} else if a.ID == "fast" {
			fastAg = a
		}
	}
	if slowAg.Status != AgentCanceled {
		t.Errorf("expected slow agent canceled, got %s", slowAg.Status)
	}
	if fastAg.Status != AgentDone || fastAg.Output != "fast-done" {
		t.Errorf("expected fast agent done with 'fast-done', got %s %q", fastAg.Status, fastAg.Output)
	}

	stats := p.Stats()
	if stats.ReservedKeys != 0 {
		t.Errorf("expected 0 reserved keys after completion, got %d", stats.ReservedKeys)
	}
}

func TestHTTPWaitAndNoRawKeys(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseChunk("http-wait-ok"))
	}))
	defer srv.Close()

	secretKey := "AIzaSySuperSecretKey9999"
	_, mgr := newTestPoolAndManager(t, []string{secretKey}, srv)

	mux := http.NewServeMux()
	mgr.RegisterRoutes(mux, []byte("<html>ok</html>"))
	apiSrv := httptest.NewServer(mux)
	defer apiSrv.Close()

	resp, err := http.Post(apiSrv.URL+"/api/orchestrator/runs?wait=true&timeout_sec=5", "application/json", strings.NewReader(`{
		"title": "HTTP wait test",
		"count": 1,
		"model": "gemini-3.6-flash",
		"prompt": "hi"
	}`))
	if err != nil {
		t.Fatalf("POST /api/orchestrator/runs: %v", err)
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", resp.StatusCode, string(body))
	}
	if strings.Contains(string(body), secretKey) {
		t.Fatalf("raw API key leaked in HTTP response!")
	}

	var snap RunSnapshot
	if err := json.Unmarshal(body, &snap); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}
	if snap.Status != RunDone || len(snap.Agents) != 1 || snap.Agents[0].Output != "http-wait-ok" {
		t.Fatalf("unexpected RunSnapshot: %+v", snap)
	}
}

func TestMaskProxyInSnapshotAndEvents(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseChunk("masked-ok"))
	}))
	defer srv.Close()

	dir := t.TempDir()
	keysFile := filepath.Join(dir, "keys.txt")
	proxiesFile := filepath.Join(dir, "proxies.txt")
	rawProxy := "http://secretUser:secretPass@proxy.example.com:8080"

	if err := os.WriteFile(keysFile, []byte("AIzaSyProxyMaskKey0001\n"), 0600); err != nil {
		t.Fatalf("write keys: %v", err)
	}
	if err := os.WriteFile(proxiesFile, []byte(rawProxy+"\n"), 0600); err != nil {
		t.Fatalf("write proxies: %v", err)
	}

	p, err := pool.NewPool(keysFile, proxiesFile)
	if err != nil {
		t.Fatalf("NewPool: %v", err)
	}
	for _, s := range p.SnapshotSlots() {
		s.Client = srv.Client()
		s.OrchestratorClient = srv.Client()
	}

	mgr := NewManager(p)
	mgr.SetBaseURL(srv.URL)

	ch, unsub := mgr.Subscribe()
	defer unsub()

	snap, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Wait: true,
		Agents: []AgentSpec{
			{ID: "a1", Model: "gemini-3.6-flash", Prompt: "hello"},
		},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	ag := snap.Agents[0]
	if strings.Contains(ag.Proxy, "secretUser") || strings.Contains(ag.Proxy, "secretPass") {
		t.Fatalf("proxy credentials leaked in snapshot: %q", ag.Proxy)
	}
	if !strings.Contains(ag.Proxy, "proxy.example.com:8080") {
		t.Fatalf("expected masked proxy to keep host:port, got %q", ag.Proxy)
	}

	sawProxyEvent := false
	for {
		select {
		case ev := <-ch:
			if strings.Contains(ev.Proxy, "secretUser") || strings.Contains(ev.Proxy, "secretPass") {
				t.Fatalf("proxy credentials leaked in event %+v", ev)
			}
			if ev.Proxy != "" {
				sawProxyEvent = true
			}
		default:
			if !sawProxyEvent {
				t.Fatalf("expected at least one SSE event with masked Proxy field")
			}
			return
		}
	}
}

func TestInvalidModelRejected(t *testing.T) {
	var upstreamHits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseChunk("should-not-happen"))
	}))
	defer srv.Close()

	_, mgr := newTestPoolAndManager(t, []string{"AIzaSyModelValKey0001"}, srv)

	badModels := []string{
		"../../admin",
		"gemini-3.6-flash/../secret",
		"gemini 3.6",
		"gemini-3.6-flash?foo=bar",
	}

	for _, bad := range badModels {
		if _, err := mgr.CreateRun(context.Background(), CreateRunRequest{
			Agents: []AgentSpec{{ID: "a1", Model: bad, Prompt: "hi"}},
		}); !errors.Is(err, ErrInvalidInput) {
			t.Errorf("CreateRun(agents, %q): expected ErrInvalidInput, got %v", bad, err)
		}

		if _, err := mgr.CreateRun(context.Background(), CreateRunRequest{
			Count:  1,
			Model:  bad,
			Prompt: "hi",
		}); !errors.Is(err, ErrInvalidInput) {
			t.Errorf("CreateRun(template, %q): expected ErrInvalidInput, got %v", bad, err)
		}
	}

	// Also verify RetryAgent rejects invalid model.
	snap, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Wait:   true,
		Count:  1,
		Model:  "gemini-3.6-flash",
		Prompt: "ok",
	})
	if err != nil {
		t.Fatalf("CreateRun valid: %v", err)
	}
	if _, err := mgr.RetryAgent(context.Background(), snap.ID, "agent-1", RetryAgentRequest{
		Model: "../../evil",
	}); !errors.Is(err, ErrInvalidInput) {
		t.Errorf("RetryAgent invalid model: expected ErrInvalidInput, got %v", err)
	}

	if upstreamHits.Load() != 1 {
		t.Errorf("expected exactly 1 upstream hit (valid run only), got %d", upstreamHits.Load())
	}
}

func TestRetryAfterDoneRemovesPreviousModelTurn(t *testing.T) {
	var callCount atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := callCount.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseChunk(fmt.Sprintf("answer-%d", n)))
	}))
	defer srv.Close()

	_, mgr := newTestPoolAndManager(t, []string{"AIzaSyRetryDoneKey0001"}, srv)

	runSnap, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Wait: true,
		Agents: []AgentSpec{
			{ID: "a1", Model: "gemini-3.6-flash", Prompt: "hello"},
		},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if runSnap.Agents[0].Status != AgentDone || len(runSnap.Agents[0].History) != 2 {
		t.Fatalf("expected done with [user, model], got status=%s hist=%+v", runSnap.Agents[0].Status, runSnap.Agents[0].History)
	}

	retrySnap, err := mgr.RetryAgent(context.Background(), runSnap.ID, "a1", RetryAgentRequest{
		Wait: true,
	})
	if err != nil {
		t.Fatalf("RetryAgent: %v", err)
	}
	if retrySnap.Status != AgentDone {
		t.Fatalf("expected AgentDone after retry, got %s (err=%s)", retrySnap.Status, retrySnap.Error)
	}
	if len(retrySnap.History) != 2 {
		t.Fatalf("expected history length 2 [user, model] after retry, got %d: %+v", len(retrySnap.History), retrySnap.History)
	}
	if retrySnap.History[0].Role != "user" || retrySnap.History[1].Role != "model" {
		t.Fatalf("unexpected history roles: %+v", retrySnap.History)
	}
	if retrySnap.Output != "answer-2" {
		t.Fatalf("expected answer-2, got %q", retrySnap.Output)
	}
}

func TestCancelAgentBeforeExecuteTurn(t *testing.T) {
	var upstreamHits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseChunk("should-not-run"))
	}))
	defer srv.Close()

	_, mgr := newTestPoolAndManager(t, []string{"AIzaSyCancelRaceKey001"}, srv)

	runCtx, runCancel := context.WithCancel(context.Background())
	defer runCancel()

	ag := &agentState{
		id:        "a1",
		role:      "Agent 1",
		model:     "gemini-3.6-flash",
		prompt:    "hello",
		status:    AgentQueued,
		slotIndex: -1,
		history: []GeminiContent{
			{Role: "user", Parts: []GeminiPart{{Text: "hello"}}},
		},
		doneCh: make(chan struct{}),
	}
	run := &runState{
		id:        "run-cancel-race",
		title:     "Cancel before runAgent",
		status:    RunRunning,
		createdAt: time.Now().UTC(),
		agents:    []*agentState{ag},
		agentByID: map[string]*agentState{"a1": ag},
		ctx:       runCtx,
		cancel:    runCancel,
		doneCh:    make(chan struct{}),
	}

	mgr.mu.Lock()
	mgr.runs[run.id] = run
	mgr.runOrder = append(mgr.runOrder, run.id)
	mgr.mu.Unlock()

	// Cancel BEFORE runAgent even starts and assigns ag.cancel.
	if _, err := mgr.CancelAgent(run.id, ag.id); err != nil {
		t.Fatalf("CancelAgent: %v", err)
	}

	go mgr.runAgent(run, ag, -1)

	snap, err := mgr.WaitRun(context.Background(), run.id, 5)
	if err != nil {
		t.Fatalf("WaitRun: %v", err)
	}
	if snap.Agents[0].Status != AgentCanceled {
		t.Fatalf("expected AgentCanceled, got %s (err=%s)", snap.Agents[0].Status, snap.Agents[0].Error)
	}
	if upstreamHits.Load() != 0 {
		t.Fatalf("expected 0 upstream calls after pre-start cancel, got %d", upstreamHits.Load())
	}
}

func TestHTTPMaxBytesAndRetryDecodeError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseChunk("ok"))
	}))
	defer srv.Close()

	_, mgr := newTestPoolAndManager(t, []string{"AIzaSyHTTPBodyKey00001"}, srv)
	mux := http.NewServeMux()
	mgr.RegisterRoutes(mux, []byte("<html>ok</html>"))
	apiSrv := httptest.NewServer(mux)
	defer apiSrv.Close()

	// 1. Oversized body (> 4 MiB) rejected on POST /api/orchestrator/runs.
	big := `{"prompt":"` + strings.Repeat("a", (4<<20)+1024) + `"}`
	resp, err := http.Post(apiSrv.URL+"/api/orchestrator/runs", "application/json", strings.NewReader(big))
	if err != nil {
		t.Fatalf("POST oversized run: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("expected 400 for oversized create run body, got %d", resp.StatusCode)
	}

	// 2. Malformed JSON on retry returns 400 instead of silently ignoring.
	resp, err = http.Post(apiSrv.URL+"/api/orchestrator/runs/nonexistent/agents/a1/retry", "application/json", strings.NewReader(`{invalid`))
	if err != nil {
		t.Fatalf("POST malformed retry: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("expected 400 for malformed retry JSON, got %d", resp.StatusCode)
	}

	// 3. Empty body on retry is allowed (io.EOF ignored -> reaches domain lookup 404).
	resp, err = http.Post(apiSrv.URL+"/api/orchestrator/runs/nonexistent/agents/a1/retry", "application/json", nil)
	if err != nil {
		t.Fatalf("POST empty retry: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Errorf("expected 404 for empty retry body on missing run, got %d", resp.StatusCode)
	}
}

func TestOrchestratorSkipsThoughtPartsAndCanonicalizesHydrogen(t *testing.T) {
	var seenPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenPath = r.URL.Path
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"internal reasoning\",\"thought\":true},{\"text\":\"final answer\"}]}}]}\n\n")
	}))
	defer srv.Close()

	_, mgr := newTestPoolAndManager(t, []string{"AIzaSyThoughtKey0000001"}, srv)
	snap, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Wait:   true,
		Model:  "gemini-hydrogen",
		Prompt: "solve",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if !strings.Contains(seenPath, "/models/gemini-4-hydrogen:") {
		t.Fatalf("expected gemini-hydrogen to canonicalize to gemini-4-hydrogen, got path %q", seenPath)
	}
	if got := snap.Agents[0].Output; got != "final answer" {
		t.Fatalf("expected thought parts to be excluded from output, got %q", got)
	}
}

func TestModelBreakerTripsOn404And503(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		if strings.Contains(r.URL.Path, "missing-model") {
			w.WriteHeader(http.StatusNotFound)
			_, _ = io.WriteString(w, `{"error":{"code":404,"message":"model not found"}}`)
			return
		}
		if strings.Contains(r.URL.Path, "flaky-503") {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = io.WriteString(w, `{"error":{"code":503,"message":"overloaded"}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, sseChunk("ok"))
	}))
	defer srv.Close()

	keys := []string{
		"AIzaSyBreakerKey0000001",
		"AIzaSyBreakerKey0000002",
		"AIzaSyBreakerKey0000003",
		"AIzaSyBreakerKey0000004",
	}
	p, mgr := newTestPoolAndManager(t, keys, srv)

	// 404 trips breaker immediately; subsequent run must fail fast without hitting upstream.
	snap1, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Wait:   true,
		Model:  "missing-model",
		Prompt: "ping",
	})
	if err != nil {
		t.Fatalf("CreateRun missing-model: %v", err)
	}
	if snap1.Agents[0].Status != AgentFailed {
		t.Fatalf("expected AgentFailed on 404, got %s", snap1.Agents[0].Status)
	}
	if st := p.ModelBreaker().State("missing-model"); st != pool.BreakerCooling {
		t.Fatalf("expected breaker cooling for missing-model, got %s", st)
	}
	hitsAfterFirst := hits.Load()

	snap2, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Wait:   true,
		Model:  "missing-model",
		Prompt: "ping again",
	})
	if err != nil {
		t.Fatalf("CreateRun missing-model second: %v", err)
	}
	if snap2.Agents[0].Status != AgentFailed || !strings.Contains(snap2.Agents[0].Error, "circuit breaker open") {
		t.Fatalf("expected fast-fail circuit breaker error, got status=%s err=%q", snap2.Agents[0].Status, snap2.Agents[0].Error)
	}
	if hits.Load() != hitsAfterFirst {
		t.Fatalf("expected no upstream hit while breaker is open, before=%d after=%d", hitsAfterFirst, hits.Load())
	}

	// 503 trips breaker after 3 distinct keys and stops retrying on the 4th key.
	hits.Store(0)
	snap3, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Wait:   true,
		Model:  "flaky-503",
		Prompt: "ping 503",
	})
	if err != nil {
		t.Fatalf("CreateRun flaky-503: %v", err)
	}
	if snap3.Agents[0].Status != AgentFailed {
		t.Fatalf("expected AgentFailed on repeated 503, got %s", snap3.Agents[0].Status)
	}
	if st := p.ModelBreaker().State("flaky-503"); st != pool.BreakerCooling {
		t.Fatalf("expected breaker cooling for flaky-503, got %s", st)
	}
	if hits.Load() != 3 {
		t.Fatalf("expected exactly 3 upstream 503 hits before breaker opened, got %d", hits.Load())
	}
}

func TestInBandSSEErrorRotatesAndDoesNotMarkDone(t *testing.T) {
	key1 := "AIzaSyInBand429Key00001"
	key2 := "AIzaSyInBandOKKey000002"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		if r.Header.Get("x-goog-api-key") == key1 {
			_, _ = io.WriteString(w, "data: {\"error\":{\"code\":429,\"status\":\"RESOURCE_EXHAUSTED\",\"message\":\"quota exceeded\"}}\n\n")
			return
		}
		_, _ = io.WriteString(w, sseChunk("recovered-ok"))
	}))
	defer srv.Close()

	p, mgr := newTestPoolAndManager(t, []string{key1, key2}, srv)
	snap, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Wait:   true,
		Model:  "gemini-3.6-flash",
		Prompt: "hello",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	ag := snap.Agents[0]
	if ag.Status != AgentDone || ag.Output != "recovered-ok" {
		t.Fatalf("expected AgentDone recovered-ok after in-band 429 rotation, got status=%s output=%q err=%q", ag.Status, ag.Output, ag.Error)
	}
	if ag.Attempts != 2 {
		t.Fatalf("expected 2 attempts (in-band 429 -> rotate -> 200), got %d", ag.Attempts)
	}
	if got := p.Stats().Slots[0].Status; got != "cooldown" {
		t.Fatalf("expected slot 0 in cooldown after in-band 429, got %s", got)
	}
}

func TestStreamIdleTimeoutDefaultsAndCutsStalledStream(t *testing.T) {
	key1 := "AIzaSyIdleKey000000001"
	key2 := "AIzaSyIdleOKKey0000002"
	stalled := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		if r.Header.Get("x-goog-api-key") == key1 {
			w.(http.Flusher).Flush()
			select {
			case <-stalled:
			case <-r.Context().Done():
			}
			return
		}
		_, _ = io.WriteString(w, sseChunk("idle-recovered"))
	}))
	defer func() {
		close(stalled)
		srv.Close()
	}()

	p, mgr := newTestPoolAndManager(t, []string{key1, key2}, srv)
	if got := mgr.getStreamIdleTimeout(); got < 180*time.Second {
		t.Fatalf("expected default streamIdleTimeout >= 180s, got %s", got)
	}

	mgr.streamIdleTimeout = 80 * time.Millisecond
	start := time.Now()
	snap, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Wait:       true,
		TimeoutSec: 5,
		Model:      "gemini-3.6-flash",
		Prompt:     "hang",
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("expected stalled stream to abort quickly via idle timeout, took %s", elapsed)
	}
	ag := snap.Agents[0]
	if ag.Status != AgentDone || ag.Output != "idle-recovered" {
		t.Fatalf("expected AgentDone idle-recovered after idle timeout rotation, got status=%s output=%q err=%q", ag.Status, ag.Output, ag.Error)
	}
	if ag.Attempts != 2 {
		t.Fatalf("expected 2 attempts (idle timeout -> rotate -> 200), got %d", ag.Attempts)
	}
	if got := p.Stats().Slots[0].Status; got != "cooldown" {
		t.Fatalf("expected slot 0 in cooldown after idle timeout, got %s", got)
	}
}

func TestSendMessageAndRetryDoNotOverwriteRunningDoneCh(t *testing.T) {
	a2Started := make(chan struct{})
	a2Release := make(chan struct{})
	a1Calls := atomic.Int32{}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		if strings.Contains(string(body), "slow-a2") {
			select {
			case <-a2Started:
			default:
				close(a2Started)
			}
			<-a2Release
			_, _ = io.WriteString(w, sseChunk("a2-done"))
			return
		}
		n := a1Calls.Add(1)
		if n == 2 {
			// Pause briefly so SendMessage/Retry overlaps with running a2.
			time.Sleep(40 * time.Millisecond)
		}
		_, _ = io.WriteString(w, sseChunk(fmt.Sprintf("a1-%d", n)))
	}))
	defer srv.Close()

	_, mgr := newTestPoolAndManager(t, []string{"AIzaSyDoneChKey000001", "AIzaSyDoneChKey000002"}, srv)
	runSnap, err := mgr.CreateRun(context.Background(), CreateRunRequest{
		Agents: []AgentSpec{
			{ID: "a1", Model: "gemini-3.6-flash", Prompt: "fast-a1"},
			{ID: "a2", Model: "gemini-3.6-flash", Prompt: "slow-a2"},
		},
	})
	if err != nil {
		t.Fatalf("CreateRun: %v", err)
	}

	<-a2Started
	// Wait for a1 to finish while a2 is still running.
	deadline := time.Now().Add(2 * time.Second)
	for {
		snap, err := mgr.GetRun(runSnap.ID)
		if err != nil {
			t.Fatalf("GetRun: %v", err)
		}
		if snap.Agents[0].Status == AgentDone {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for a1 to finish")
		}
		time.Sleep(10 * time.Millisecond)
	}

	waitCh := make(chan RunSnapshot, 1)
	go func() {
		snap, err := mgr.WaitRun(context.Background(), runSnap.ID, 3)
		if err != nil {
			t.Errorf("WaitRun: %v", err)
		}
		waitCh <- snap
	}()
	time.Sleep(20 * time.Millisecond)

	// SendMessage on a1 while a2 is still running MUST NOT orphan the doneCh WaitRun is blocked on.
	if _, err := mgr.SendMessage(context.Background(), runSnap.ID, "a1", FollowUpRequest{
		Prompt: "followup-a1",
		Wait:   true,
	}); err != nil {
		t.Fatalf("SendMessage: %v", err)
	}

	// RetryAgent on a1 while a2 is still running MUST NOT orphan doneCh either.
	if _, err := mgr.RetryAgent(context.Background(), runSnap.ID, "a1", RetryAgentRequest{
		Wait: true,
	}); err != nil {
		t.Fatalf("RetryAgent: %v", err)
	}

	// WaitRun must still be waiting until a2 finishes.
	select {
	case premature := <-waitCh:
		t.Fatalf("WaitRun exited prematurely while a2 was still running (status=%s)", premature.Status)
	case <-time.After(30 * time.Millisecond):
	}

	close(a2Release)

	select {
	case final := <-waitCh:
		if final.Status != RunDone {
			t.Fatalf("expected RunDone from WaitRun, got %s", final.Status)
		}
		for _, ag := range final.Agents {
			if ag.Status != AgentDone {
				t.Fatalf("expected agent %s done, got %s", ag.ID, ag.Status)
			}
		}
	case <-time.After(2 * time.Second):
		t.Fatalf("WaitRun hung after a2 finished (r.doneCh was likely overwritten)")
	}
}
