package orchestrator

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"gemini-router/pool"
	"gemini-router/proxy"
)

const (
	defaultGeminiBaseURL = "https://generativelanguage.googleapis.com"
	defaultModel         = "gemini-3.6-flash"
	maxStoredRuns        = 30
	maxAgentAttempts     = 4 // 1 initial + up to 3 key-rotation retries
	defaultWaitTimeout   = 180 * time.Second
	modelsCacheTTL       = 5 * time.Minute
)

var validModelRe = regexp.MustCompile(`^[a-zA-Z0-9._-]+$`)

var (
	ErrRunNotFound   = errors.New("run not found")
	ErrAgentNotFound = errors.New("agent not found")
	ErrInvalidInput  = errors.New("invalid request")
	ErrAgentBusy     = errors.New("agent is currently active")
)

var FallbackModels = []string{
	"gemini-helium",
	"gemini-4-hydrogen",
	"gemini-3.8-flash",
	"gemini-3.6-flash",
	"gemini-3-flash-preview",
	"gemini-3.5-flash-lite",
}

type subscriber struct {
	id uint64
	ch chan Event
}

type agentState struct {
	id          string
	role        string
	model       string
	system      string
	prompt      string
	temperature *float64
	maxTokens   *int

	status     AgentStatus
	slotIndex  int
	maskedKey  string
	proxy      string
	attempts   int
	output     strings.Builder
	errMsg     string
	history    []GeminiContent
	startedAt  *time.Time
	finishedAt *time.Time

	cancel          context.CancelFunc
	cancelRequested bool
	doneCh          chan struct{}
}

type runState struct {
	id         string
	title      string
	status     RunStatus
	createdAt  time.Time
	finishedAt *time.Time
	agents     []*agentState
	agentByID  map[string]*agentState

	ctx    context.Context
	cancel          context.CancelFunc
	cancelRequested bool
	doneCh          chan struct{}
}

// Manager orchestrates parallel Gemini agents with exclusive key reservations and SSE events.
type Manager struct {
	pool    *pool.Pool
	baseURL string

	mu       sync.RWMutex
	runs     map[string]*runState
	runOrder []string // oldest -> newest
	runSeq   atomic.Uint64

	subMu  sync.RWMutex
	subs   map[uint64]*subscriber
	subSeq atomic.Uint64

	modelsMu      sync.Mutex
	cachedModels  []string
	modelsUpdated time.Time

	streamIdleTimeout time.Duration
}

// NewManager creates a new orchestrator Manager backed by the given key pool.
func NewManager(p *pool.Pool) *Manager {
	return &Manager{
		pool:              p,
		baseURL:           defaultGeminiBaseURL,
		runs:              make(map[string]*runState),
		subs:              make(map[uint64]*subscriber),
		streamIdleTimeout: proxy.DefaultStreamIdleTimeout,
	}
}

func (m *Manager) getStreamIdleTimeout() time.Duration {
	m.mu.RLock()
	d := m.streamIdleTimeout
	m.mu.RUnlock()
	if d <= 0 {
		return proxy.DefaultStreamIdleTimeout
	}
	return d
}

// SetBaseURL overrides the Gemini API base URL (used for testing with httptest.Server).
func (m *Manager) SetBaseURL(u string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.baseURL = strings.TrimRight(u, "/")
}

func (m *Manager) getBaseURL() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.baseURL
}

// Subscribe registers a non-blocking SSE event listener.
func (m *Manager) Subscribe() (<-chan Event, func()) {
	id := m.subSeq.Add(1)
	sub := &subscriber{
		id: id,
		ch: make(chan Event, 128),
	}

	m.subMu.Lock()
	m.subs[id] = sub
	m.subMu.Unlock()

	unsub := func() {
		m.subMu.Lock()
		if _, ok := m.subs[id]; ok {
			delete(m.subs, id)
			close(sub.ch)
		}
		m.subMu.Unlock()
	}

	return sub.ch, unsub
}

func (m *Manager) publish(ev Event) {
	if ev.Timestamp.IsZero() {
		ev.Timestamp = time.Now().UTC()
	}

	m.subMu.RLock()
	defer m.subMu.RUnlock()

	for _, sub := range m.subs {
		select {
		case sub.ch <- ev:
		default:
			// Slow consumer: drop event so agents are never blocked.
		}
	}
}

// GetModels returns available Gemini models (cached from API with fallback) plus pool key counts.
func (m *Manager) GetModels(ctx context.Context) ModelsResponse {
	stats := m.pool.Stats()
	models := m.fetchModelsCached(ctx)
	return ModelsResponse{
		Models:       models,
		FreeKeys:     stats.FreeKeys,
		LiveKeys:     stats.LiveKeys,
		ReservedKeys: stats.ReservedKeys,
		TotalKeys:    stats.TotalKeys,
	}
}

func (m *Manager) fetchModelsCached(ctx context.Context) []string {
	m.modelsMu.Lock()
	if len(m.cachedModels) > 0 && time.Since(m.modelsUpdated) < modelsCacheTTL {
		cp := make([]string, len(m.cachedModels))
		copy(cp, m.cachedModels)
		m.modelsMu.Unlock()
		return cp
	}
	m.modelsMu.Unlock()

	// Try a quick non-blocking slot acquisition so we don't stall UI when all keys are busy.
	slot, err := m.pool.TryReserveSlot("models-probe", nil)
	if err != nil || slot == nil {
		return append([]string(nil), FallbackModels...)
	}
	defer m.pool.ReleaseReservedSlot(slot, 0)

	probeCtx, cancel := context.WithTimeout(ctx, 8*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, m.getBaseURL()+"/v1beta/models", nil)
	if err != nil {
		return append([]string(nil), FallbackModels...)
	}
	req.Header.Set("x-goog-api-key", slot.Key)

	resp, err := m.clientForSlot(slot).Do(req)
	if err != nil {
		return append([]string(nil), FallbackModels...)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return append([]string(nil), FallbackModels...)
	}

	var parsed struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1024*1024)).Decode(&parsed); err != nil {
		return append([]string(nil), FallbackModels...)
	}

	seen := make(map[string]bool, len(FallbackModels)+len(parsed.Models))
	out := make([]string, 0, len(FallbackModels)+len(parsed.Models))
	for _, id := range FallbackModels {
		seen[id] = true
		out = append(out, id)
	}
	for _, item := range parsed.Models {
		id := strings.TrimPrefix(item.Name, "models/")
		if !strings.Contains(id, "gemini") || seen[id] {
			continue
		}
		seen[id] = true
		out = append(out, id)
	}

	m.modelsMu.Lock()
	m.cachedModels = make([]string, len(out))
	copy(m.cachedModels, out)
	m.modelsUpdated = time.Now()
	m.modelsMu.Unlock()

	return out
}

// CreateRun validates the request, creates a run, launches agent goroutines, and optionally waits.
func (m *Manager) CreateRun(ctx context.Context, req CreateRunRequest) (RunSnapshot, error) {
	specs, err := expandAgentSpecs(req)
	if err != nil {
		return RunSnapshot{}, err
	}

	seq := m.runSeq.Add(1)
	runID := fmt.Sprintf("run-%d-%d", time.Now().Unix(), seq)
	title := strings.TrimSpace(req.Title)
	if title == "" {
		title = fmt.Sprintf("Run #%d (%d agents)", seq, len(specs))
	}

	runCtx, runCancel := context.WithCancel(context.Background())
	run := &runState{
		id:        runID,
		title:     title,
		status:    RunRunning,
		createdAt: time.Now().UTC(),
		agents:    make([]*agentState, 0, len(specs)),
		agentByID: make(map[string]*agentState, len(specs)),
		ctx:       runCtx,
		cancel:    runCancel,
		doneCh:    make(chan struct{}),
	}

	for _, spec := range specs {
		ag := &agentState{
			id:          spec.ID,
			role:        spec.Role,
			model:       spec.Model,
			system:      spec.System,
			prompt:      spec.Prompt,
			temperature: spec.Temperature,
			maxTokens:   spec.MaxTokens,
			status:      AgentQueued,
			slotIndex:   -1,
			history: []GeminiContent{
				{
					Role:  "user",
					Parts: []GeminiPart{{Text: spec.Prompt}},
				},
			},
			doneCh: make(chan struct{}),
		}
		run.agents = append(run.agents, ag)
		run.agentByID[ag.id] = ag
	}

	m.mu.Lock()
	m.runs[run.id] = run
	m.runOrder = append(m.runOrder, run.id)
	m.evictOldRunsLocked()
	summary := m.buildRunSummaryLocked(run)
	m.mu.Unlock()

	m.publish(Event{
		Type:  "run_created",
		RunID: run.id,
		Run:   &summary,
	})

	for _, ag := range run.agents {
		go m.runAgent(run, ag, 0)
	}

	if req.Wait {
		return m.WaitRun(ctx, run.id, req.TimeoutSec)
	}

	return m.GetRun(run.id)
}

func canonicalizeOrchModel(raw string) string {
	s := strings.TrimPrefix(strings.TrimSpace(raw), "models/")
	if strings.EqualFold(s, "gemini-hydrogen") {
		return "gemini-4-hydrogen"
	}
	return s
}

func expandAgentSpecs(req CreateRunRequest) ([]AgentSpec, error) {
	if len(req.Agents) > 0 {
		out := make([]AgentSpec, 0, len(req.Agents))
		seenIDs := make(map[string]bool, len(req.Agents))
		for i, a := range req.Agents {
			prompt := strings.TrimSpace(a.Prompt)
			if prompt == "" {
				return nil, fmt.Errorf("%w: agent[%d] prompt is required", ErrInvalidInput, i)
			}
			id := strings.TrimSpace(a.ID)
			if id == "" {
				id = fmt.Sprintf("agent-%d", i+1)
			}
			if seenIDs[id] {
				id = fmt.Sprintf("%s-%d", id, i+1)
			}
			seenIDs[id] = true

			role := strings.TrimSpace(a.Role)
			if role == "" {
				role = id
			}
			model := canonicalizeOrchModel(a.Model)
			if model == "" {
				model = canonicalizeOrchModel(req.Model)
			}
			if model == "" {
				model = defaultModel
			}
			if !validModelRe.MatchString(model) {
				return nil, fmt.Errorf("%w: invalid model name %q", ErrInvalidInput, model)
			}
			sys := strings.TrimSpace(a.System)
			if sys == "" {
				sys = strings.TrimSpace(req.System)
			}
			temp := a.Temperature
			if temp == nil {
				temp = req.Temperature
			}
			maxTok := a.MaxTokens
			if maxTok == nil {
				maxTok = req.MaxTokens
			}

			out = append(out, AgentSpec{
				ID:          id,
				Role:        role,
				Model:       model,
				System:      sys,
				Prompt:      prompt,
				Temperature: temp,
				MaxTokens:   maxTok,
			})
		}
		return out, nil
	}

	// Quick template mode: count + model/models + prompt/prompts
	count := req.Count
	if count <= 0 {
		if len(req.Prompts) > 0 {
			count = len(req.Prompts)
		} else if len(req.Models) > 0 {
			count = len(req.Models)
		} else if strings.TrimSpace(req.Prompt) != "" {
			count = 1
		}
	}
	if count <= 0 {
		return nil, fmt.Errorf("%w: either agents[] or count + prompt is required", ErrInvalidInput)
	}
	if count > 100 {
		return nil, fmt.Errorf("%w: count cannot exceed 100", ErrInvalidInput)
	}

	out := make([]AgentSpec, 0, count)
	for i := 0; i < count; i++ {
		prompt := strings.TrimSpace(req.Prompt)
		if len(req.Prompts) > 0 {
			if i < len(req.Prompts) && strings.TrimSpace(req.Prompts[i]) != "" {
				prompt = strings.TrimSpace(req.Prompts[i])
			} else if prompt == "" {
				prompt = strings.TrimSpace(req.Prompts[i%len(req.Prompts)])
			}
		}
		if prompt == "" {
			return nil, fmt.Errorf("%w: prompt is required for agent %d", ErrInvalidInput, i+1)
		}

		model := canonicalizeOrchModel(req.Model)
		if len(req.Models) > 0 {
			m := canonicalizeOrchModel(req.Models[i%len(req.Models)])
			if m != "" {
				model = m
			}
		}
		if model == "" {
			model = defaultModel
		}
		if !validModelRe.MatchString(model) {
			return nil, fmt.Errorf("%w: invalid model name %q", ErrInvalidInput, model)
		}

		id := fmt.Sprintf("agent-%d", i+1)
		out = append(out, AgentSpec{
			ID:          id,
			Role:        fmt.Sprintf("Agent %d", i+1),
			Model:       model,
			System:      strings.TrimSpace(req.System),
			Prompt:      prompt,
			Temperature: req.Temperature,
			MaxTokens:   req.MaxTokens,
		})
	}

	return out, nil
}

func (m *Manager) evictOldRunsLocked() {
	if len(m.runOrder) <= maxStoredRuns {
		return
	}
	// Prefer evicting oldest non-running runs first.
	for len(m.runOrder) > maxStoredRuns {
		evictIdx := -1
		for i, id := range m.runOrder {
			if r, ok := m.runs[id]; ok && r.status != RunRunning {
				evictIdx = i
				break
			}
		}
		if evictIdx == -1 {
			evictIdx = 0
		}
		victimID := m.runOrder[evictIdx]
		m.runOrder = append(m.runOrder[:evictIdx], m.runOrder[evictIdx+1:]...)
		if victim, ok := m.runs[victimID]; ok {
			victim.cancel()
			delete(m.runs, victimID)
		}
	}
}

// ListRuns returns summaries of stored runs, newest first.
func (m *Manager) ListRuns() []RunSummary {
	m.mu.RLock()
	defer m.mu.RUnlock()

	out := make([]RunSummary, 0, len(m.runOrder))
	for i := len(m.runOrder) - 1; i >= 0; i-- {
		if r, ok := m.runs[m.runOrder[i]]; ok {
			out = append(out, m.buildRunSummaryLocked(r))
		}
	}
	return out
}

// GetRun returns the full snapshot of a single run.
func (m *Manager) GetRun(runID string) (RunSnapshot, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	r, ok := m.runs[runID]
	if !ok {
		return RunSnapshot{}, ErrRunNotFound
	}
	return m.buildRunSnapshotLocked(r), nil
}

// WaitRun blocks until the run completes or ctx/timeout expires.
func (m *Manager) WaitRun(ctx context.Context, runID string, timeoutSec int) (RunSnapshot, error) {
	m.mu.RLock()
	r, ok := m.runs[runID]
	if !ok {
		m.mu.RUnlock()
		return RunSnapshot{}, ErrRunNotFound
	}
	doneCh := r.doneCh
	m.mu.RUnlock()

	timeout := defaultWaitTimeout
	if timeoutSec > 0 {
		timeout = time.Duration(timeoutSec) * time.Second
	}

	timer := time.NewTimer(timeout)
	defer timer.Stop()

	select {
	case <-doneCh:
	case <-ctx.Done():
	case <-timer.C:
	}

	return m.GetRun(runID)
}

// SendMessage appends a follow-up user message to an agent and runs a new turn.
func (m *Manager) SendMessage(ctx context.Context, runID, agentID string, req FollowUpRequest) (AgentSnapshot, error) {
	msg := strings.TrimSpace(req.Prompt)
	if msg == "" {
		msg = strings.TrimSpace(req.Message)
	}
	if msg == "" {
		return AgentSnapshot{}, fmt.Errorf("%w: prompt is required", ErrInvalidInput)
	}

	m.mu.Lock()
	r, ok := m.runs[runID]
	if !ok {
		m.mu.Unlock()
		return AgentSnapshot{}, ErrRunNotFound
	}
	ag, ok := r.agentByID[agentID]
	if !ok {
		m.mu.Unlock()
		return AgentSnapshot{}, ErrAgentNotFound
	}
	if isAgentActive(ag.status) {
		m.mu.Unlock()
		return AgentSnapshot{}, ErrAgentBusy
	}

	// If the run was previously canceled, recreate its context.
	if r.ctx.Err() != nil {
		r.ctx, r.cancel = context.WithCancel(context.Background())
	}

	preferredSlot := ag.slotIndex
	ag.prompt = msg
	ag.history = append(ag.history, GeminiContent{
		Role:  "user",
		Parts: []GeminiPart{{Text: msg}},
	})
	ag.output.Reset()
	ag.errMsg = ""
	ag.status = AgentQueued
	ag.finishedAt = nil
	ag.cancel = nil
	ag.cancelRequested = false
	ag.doneCh = make(chan struct{})

	if r.status != RunRunning {
		r.status = RunRunning
		r.finishedAt = nil
		r.doneCh = make(chan struct{})
	}
	doneCh := ag.doneCh
	m.mu.Unlock()

	go m.runAgent(r, ag, preferredSlot)

	if req.Wait {
		return m.waitAgent(ctx, runID, agentID, doneCh, req.TimeoutSec)
	}
	return m.getAgentSnapshot(runID, agentID)
}

// RetryAgent re-runs a failed or canceled agent, optionally with a new model.
func (m *Manager) RetryAgent(ctx context.Context, runID, agentID string, req RetryAgentRequest) (AgentSnapshot, error) {
	m.mu.Lock()
	r, ok := m.runs[runID]
	if !ok {
		m.mu.Unlock()
		return AgentSnapshot{}, ErrRunNotFound
	}
	ag, ok := r.agentByID[agentID]
	if !ok {
		m.mu.Unlock()
		return AgentSnapshot{}, ErrAgentNotFound
	}
	if isAgentActive(ag.status) {
		m.mu.Unlock()
		return AgentSnapshot{}, ErrAgentBusy
	}

	if r.ctx.Err() != nil {
		r.ctx, r.cancel = context.WithCancel(context.Background())
	}

	if newModel := canonicalizeOrchModel(req.Model); newModel != "" {
		if !validModelRe.MatchString(newModel) {
			m.mu.Unlock()
			return AgentSnapshot{}, fmt.Errorf("%w: invalid model name %q", ErrInvalidInput, newModel)
		}
		ag.model = newModel
	}
	if ag.status == AgentDone && len(ag.history) > 0 && ag.history[len(ag.history)-1].Role == "model" {
		ag.history = ag.history[:len(ag.history)-1]
	}
	ag.output.Reset()
	ag.errMsg = ""
	ag.status = AgentQueued
	ag.finishedAt = nil
	ag.cancel = nil
	ag.cancelRequested = false
	ag.doneCh = make(chan struct{})

	if r.status != RunRunning {
		r.status = RunRunning
		r.finishedAt = nil
		r.doneCh = make(chan struct{})
	}
	doneCh := ag.doneCh
	m.mu.Unlock()

	go m.runAgent(r, ag, -1)

	if req.Wait {
		return m.waitAgent(ctx, runID, agentID, doneCh, req.TimeoutSec)
	}
	return m.getAgentSnapshot(runID, agentID)
}

// CancelAgent cancels a single agent and releases its reserved slot.
func (m *Manager) CancelAgent(runID, agentID string) (AgentSnapshot, error) {
	m.mu.Lock()
	r, ok := m.runs[runID]
	if !ok {
		m.mu.Unlock()
		return AgentSnapshot{}, ErrRunNotFound
	}
	ag, ok := r.agentByID[agentID]
	if !ok {
		m.mu.Unlock()
		return AgentSnapshot{}, ErrAgentNotFound
	}
	ag.cancelRequested = true
	if ag.cancel != nil {
		ag.cancel()
	}
	snap := m.buildAgentSnapshotLocked(ag)
	m.mu.Unlock()
	return snap, nil
}

// CancelRun cancels all active agents in a run.
func (m *Manager) CancelRun(runID string) (RunSnapshot, error) {
	m.mu.Lock()
	r, ok := m.runs[runID]
	if !ok {
		m.mu.Unlock()
		return RunSnapshot{}, ErrRunNotFound
	}
	r.cancel()
	snap := m.buildRunSnapshotLocked(r)
	m.mu.Unlock()
	return snap, nil
}

func (m *Manager) waitAgent(ctx context.Context, runID, agentID string, doneCh <-chan struct{}, timeoutSec int) (AgentSnapshot, error) {
	timeout := defaultWaitTimeout
	if timeoutSec > 0 {
		timeout = time.Duration(timeoutSec) * time.Second
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()

	select {
	case <-doneCh:
	case <-ctx.Done():
	case <-timer.C:
	}

	return m.getAgentSnapshot(runID, agentID)
}

func (m *Manager) getAgentSnapshot(runID, agentID string) (AgentSnapshot, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	r, ok := m.runs[runID]
	if !ok {
		return AgentSnapshot{}, ErrRunNotFound
	}
	ag, ok := r.agentByID[agentID]
	if !ok {
		return AgentSnapshot{}, ErrAgentNotFound
	}
	return m.buildAgentSnapshotLocked(ag), nil
}

func (m *Manager) runAgent(r *runState, ag *agentState, preferredSlot int) {
	m.mu.Lock()
	agCtx, agCancel := context.WithCancel(r.ctx)
	ag.cancel = agCancel
	if ag.cancelRequested {
		agCancel()
	}
	now := time.Now().UTC()
	if ag.startedAt == nil {
		ag.startedAt = &now
	}
	doneCh := ag.doneCh
	model := ag.model
	agentLabel := fmt.Sprintf("%s/%s", r.id, ag.id)
	m.mu.Unlock()

	mb := m.pool.ModelBreaker()

	var currentSlot *pool.Slot
	releaseCurrent := func(cooldown time.Duration) {
		if currentSlot != nil {
			m.pool.ReleaseReservedSlot(currentSlot, cooldown)
			currentSlot = nil
		}
	}

	defer func() {
		releaseCurrent(pool.MicroCooldownDuration)
		agCancel()

		m.mu.Lock()
		select {
		case <-doneCh:
		default:
			close(doneCh)
		}
		finishEv := m.maybeFinishRunLocked(r)
		m.mu.Unlock()
		if finishEv != nil {
			m.publish(*finishEv)
		}
	}()

	tried := make(map[int]bool)

	// Allow agent to try up to 10 distinct keys (or at least maxAgentAttempts) instead of failing
	// after only 4 keys when a 20-key pool hits transient 429s.
	maxAttempts := maxAgentAttempts
	if poolSize := len(m.pool.SnapshotSlots()); poolSize > maxAttempts {
		maxAttempts = poolSize
		if maxAttempts > 12 {
			maxAttempts = 12
		}
	}

	for attempt := 1; attempt <= maxAttempts; attempt++ {
		if agCtx.Err() != nil {
			m.setAgentTerminal(r, ag, AgentCanceled, "canceled")
			return
		}

		if !mb.Allow(model) {
			m.setAgentTerminal(r, ag, AgentFailed, fmt.Sprintf("model circuit breaker open for %s", model))
			return
		}

		m.setAgentWaitingKey(r, ag, attempt)

		var slot *pool.Slot
		if attempt == 1 && preferredSlot >= 0 && !tried[preferredSlot] {
			if s, ok := m.pool.ReserveSpecificSlotForModel(preferredSlot, agentLabel, model); ok {
				slot = s
			}
		}
		if slot == nil {
			var err error
			slot, err = m.pool.ReserveFreeSlotForModel(agCtx, agentLabel, model, tried)
			if err != nil && errors.Is(err, pool.ErrAllKeysExhausted) && !errors.Is(err, pool.ErrPermanentPoolExhausted) && len(tried) > 0 {
				// All live keys were already tried in this agent's cycle; clear tried and wait for short cooldowns.
				tried = make(map[int]bool)
				slot, err = m.pool.ReserveFreeSlotForModel(agCtx, agentLabel, model, tried)
			}
			if err != nil {
				if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
					m.setAgentTerminal(r, ag, AgentCanceled, "canceled")
					return
				}
				m.setAgentTerminal(r, ag, AgentFailed, err.Error())
				return
			}
		}
		currentSlot = slot

		m.setAgentRunning(r, ag, slot, attempt)

		turnText, retryable, cooldown, errMsg := m.executeTurn(agCtx, r.id, ag, slot)
		if errMsg == "" {
			// Success! Reset consecutive 429 count and model breaker for this slot and model.
			m.pool.MarkSuccessForModel(slot, model)
			mb.RecordSuccess(model)
			releaseCurrent(pool.MicroCooldownDuration)

			m.mu.Lock()
			ag.history = append(ag.history, GeminiContent{
				Role:  "model",
				Parts: []GeminiPart{{Text: turnText}},
			})
			now := time.Now().UTC()
			ag.status = AgentDone
			ag.finishedAt = &now
			ag.errMsg = ""
			slotIdx := ag.slotIndex
			masked := ag.maskedKey
			prx := ag.proxy
			model := ag.model
			attempts := ag.attempts
			m.mu.Unlock()

			m.publish(Event{
				Type:      "agent_status",
				RunID:     r.id,
				AgentID:   ag.id,
				Status:    string(AgentDone),
				SlotIndex: &slotIdx,
				MaskedKey: masked,
				Proxy:     prx,
				Model:     model,
				Attempts:  attempts,
			})
			return
		}

		// Failure on this attempt.
		releaseCurrent(cooldown)
		tried[slot.Index] = true

		if agCtx.Err() != nil {
			m.setAgentTerminal(r, ag, AgentCanceled, "canceled")
			return
		}

		if !retryable || attempt == maxAttempts {
			m.setAgentTerminal(r, ag, AgentFailed, errMsg)
			return
		}

		log.Printf("[ORCH] %s attempt %d failed on slot #%d (%s), rotating key...", agentLabel, attempt, slot.Index, errMsg)
	}
}

func (m *Manager) executeTurn(ctx context.Context, runID string, ag *agentState, slot *pool.Slot) (turnText string, retryable bool, cooldown time.Duration, errMsg string) {
	m.mu.RLock()
	model := ag.model
	system := ag.system
	temp := ag.temperature
	maxTok := ag.maxTokens
	history := make([]GeminiContent, len(ag.history))
	copy(history, ag.history)
	m.mu.RUnlock()

	payload := struct {
		SystemInstruction *GeminiContent `json:"systemInstruction,omitempty"`
		Contents          []GeminiContent `json:"contents"`
		GenerationConfig  *struct {
			Temperature     *float64 `json:"temperature,omitempty"`
			MaxOutputTokens *int     `json:"maxOutputTokens,omitempty"`
		} `json:"generationConfig,omitempty"`
	}{
		Contents: history,
	}
	if system != "" {
		payload.SystemInstruction = &GeminiContent{
			Parts: []GeminiPart{{Text: system}},
		}
	}
	if temp != nil || maxTok != nil {
		payload.GenerationConfig = &struct {
			Temperature     *float64 `json:"temperature,omitempty"`
			MaxOutputTokens *int     `json:"maxOutputTokens,omitempty"`
		}{
			Temperature:     temp,
			MaxOutputTokens: maxTok,
		}
	}

	bodyBytes, err := json.Marshal(payload)
	if err != nil {
		return "", false, 0, "marshal request: " + err.Error()
	}

	if !validModelRe.MatchString(model) {
		return "", false, 0, "invalid model name"
	}
	endpoint := fmt.Sprintf("%s/v1beta/models/%s:streamGenerateContent?alt=sse", m.getBaseURL(), url.PathEscape(model))
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(bodyBytes))
	if err != nil {
		return "", false, 0, "build request: " + err.Error()
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", slot.Key)

	resp, err := m.clientForSlot(slot).Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return "", false, 0, ctx.Err().Error()
		}
		m.pool.MarkNetworkError(slot, err)
		return "", true, pool.NetworkCooldownDuration, "network error: " + err.Error()
	}
	defer resp.Body.Close()

	status := resp.StatusCode
	if status == http.StatusTooManyRequests {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
		respHeader := resp.Header.Clone()
		retryAfter := strings.TrimSpace(respHeader.Get("Retry-After"))
		cdInfo := m.pool.Handle429ForModel(slot, model, respHeader, errBody)
		snippet := strings.Join(strings.Fields(string(errBody)), " ")
		if len(snippet) > 200 {
			snippet = snippet[:200] + "..."
		}
		pauseKind := "rpm_cooldown"
		if cdInfo.Daily {
			pauseKind = "daily_quota_ban"
		}
		pauseUntil := cdInfo.Until.UTC().Format(time.RFC3339)
		pauseDur := time.Until(cdInfo.Until).Round(time.Second)
		if pauseDur < 0 {
			pauseDur = 0
		}
		log.Printf("[ORCH RETRY] Key #%d (%s) HTTP %d | Retry-After: %q | Pause: %s (%s, until %s) | Body: %s | switching to next key...",
			slot.Index, pool.MaskKey(slot.Key), status, retryAfter, pauseKind, pauseDur, pauseUntil, snippet)
		return "", true, 0, fmt.Sprintf("HTTP %d %s (%s, until %s): %s", status, pauseKind, pauseDur, pauseUntil, snippet)
	}

	if status == http.StatusServiceUnavailable || status == http.StatusLocked {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 32*1024))
		m.pool.MarkShortCooldown(slot, status, string(errBody))
		if pool.IsModelUnavailableStatus(status) {
			m.pool.ModelBreaker().RecordModelFailure(model, slot.Index, false)
		}
		return "", true, 0, fmt.Sprintf("HTTP %d", status)
	}

	if status == http.StatusInternalServerError || status == http.StatusBadGateway || status == http.StatusGatewayTimeout {
		_, _ = io.ReadAll(io.LimitReader(resp.Body, 32*1024))
		return "", true, 200 * time.Millisecond, fmt.Sprintf("HTTP %d", status)
	}

	if status == http.StatusForbidden || status == http.StatusBadRequest {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
		if isInvalidKeyError(status, errBody) {
			m.pool.MarkDead(slot, fmt.Sprintf("HTTP %d: invalid or disabled API key", status))
			return "", true, 0, fmt.Sprintf("HTTP %d invalid key", status)
		}
		if pool.ShouldTripImmediate(status, errBody) {
			m.pool.ModelBreaker().RecordModelFailure(model, slot.Index, true)
		}
		snippet := strings.TrimSpace(string(errBody))
		if len(snippet) > 400 {
			snippet = snippet[:400] + "..."
		}
		return "", false, pool.MicroCooldownDuration, fmt.Sprintf("HTTP %d: %s", status, snippet)
	}

	if status < 200 || status >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
		if pool.IsModelUnavailableStatus(status) {
			m.pool.ModelBreaker().RecordModelFailure(model, slot.Index, pool.ShouldTripImmediate(status, errBody))
		}
		return "", false, pool.MicroCooldownDuration, fmt.Sprintf("HTTP %d: %s", status, strings.TrimSpace(string(errBody)))
	}

	// Stream SSE chunks with idle timeout protection.
	idleTimeout := m.getStreamIdleTimeout()
	var timedOut atomic.Bool
	idleTimer := time.AfterFunc(idleTimeout, func() {
		timedOut.Store(true)
		_ = resp.Body.Close()
	})
	defer idleTimer.Stop()

	var turnBuf strings.Builder
	var rawFallback strings.Builder
	sawDataPrefix := false

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	for scanner.Scan() {
		idleTimer.Reset(idleTimeout)
		if ctx.Err() != nil {
			return "", false, pool.MicroCooldownDuration, ctx.Err().Error()
		}
		line := scanner.Text()
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "data:") {
			if !sawDataPrefix && trimmed != "" {
				rawFallback.WriteString(trimmed)
			}
			continue
		}
		sawDataPrefix = true
		dataStr := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
		if dataStr == "" || dataStr == "[DONE]" {
			continue
		}

		if inBandErr, ok := proxy.DetectInBandSSEError([]byte(dataStr)); ok {
			return m.handleInBandSSEError(slot, model, inBandErr, turnBuf.Len() == 0)
		}

		delta := extractTextFromGeminiJSON([]byte(dataStr))
		if delta == "" {
			continue
		}

		turnBuf.WriteString(delta)

		m.mu.Lock()
		ag.output.WriteString(delta)
		m.mu.Unlock()

		m.publish(Event{
			Type:    "agent_chunk",
			RunID:   runID,
			AgentID: ag.id,
			Chunk:   delta,
		})
	}

	if timedOut.Load() {
		m.pool.MarkNetworkError(slot, errors.New("stream idle timeout"))
		return "", turnBuf.Len() == 0, pool.NetworkCooldownDuration, fmt.Sprintf("stream idle timeout after %s", idleTimeout)
	}

	if err := scanner.Err(); err != nil {
		if ctx.Err() != nil {
			return "", false, pool.MicroCooldownDuration, ctx.Err().Error()
		}
		m.pool.MarkNetworkError(slot, err)
		return "", turnBuf.Len() == 0, pool.NetworkCooldownDuration, "stream read error: " + err.Error()
	}

	// Fallback if mock or upstream returned plain JSON instead of SSE
	if !sawDataPrefix && rawFallback.Len() > 0 {
		if text := extractTextFromGeminiJSON([]byte(rawFallback.String())); text != "" {
			turnBuf.WriteString(text)
			m.mu.Lock()
			ag.output.WriteString(text)
			m.mu.Unlock()
			m.publish(Event{
				Type:    "agent_chunk",
				RunID:   runID,
				AgentID: ag.id,
				Chunk:   text,
			})
		}
	}

	return turnBuf.String(), false, pool.MicroCooldownDuration, ""
}

func (m *Manager) handleInBandSSEError(slot *pool.Slot, model string, inBandErr proxy.InBandStreamError, canRetry bool) (string, bool, time.Duration, string) {
	msg := strings.TrimSpace(inBandErr.Message)
	if msg == "" {
		msg = inBandErr.Status
	}
	errMsg := fmt.Sprintf("in-band SSE error (code=%d status=%s): %s", inBandErr.Code, inBandErr.Status, msg)

	switch inBandErr.Code {
	case http.StatusTooManyRequests:
		m.pool.Handle429ForModel(slot, model, nil, inBandErr.Raw)
		return "", canRetry, 0, errMsg
	case http.StatusServiceUnavailable:
		m.pool.MarkShortCooldown(slot, inBandErr.Code, msg)
		m.pool.ModelBreaker().RecordModelFailure(model, slot.Index, false)
		return "", canRetry, 0, errMsg
	case http.StatusNotFound:
		m.pool.ModelBreaker().RecordModelFailure(model, slot.Index, true)
		return "", false, pool.MicroCooldownDuration, errMsg
	case http.StatusForbidden:
		if isInvalidKeyError(inBandErr.Code, inBandErr.Raw) {
			m.pool.MarkDead(slot, errMsg)
		}
		return "", canRetry, 0, errMsg
	case http.StatusInternalServerError, http.StatusBadGateway, http.StatusGatewayTimeout:
		return "", canRetry, 200 * time.Millisecond, errMsg
	default:
		if pool.ShouldTripImmediate(inBandErr.Code, inBandErr.Raw) {
			m.pool.ModelBreaker().RecordModelFailure(model, slot.Index, true)
		}
		return "", false, pool.MicroCooldownDuration, errMsg
	}
}

func (m *Manager) clientForSlot(slot *pool.Slot) *http.Client {
	if slot.OrchestratorClient != nil {
		return slot.OrchestratorClient
	}
	if slot.Client != nil {
		return slot.Client
	}
	return http.DefaultClient
}

func (m *Manager) setAgentWaitingKey(r *runState, ag *agentState, attempt int) {
	m.mu.Lock()
	ag.status = AgentWaitingKey
	ag.attempts = attempt
	model := ag.model
	m.mu.Unlock()

	m.publish(Event{
		Type:     "agent_status",
		RunID:    r.id,
		AgentID:  ag.id,
		Status:   string(AgentWaitingKey),
		Model:    model,
		Attempts: attempt,
	})
}

func (m *Manager) setAgentRunning(r *runState, ag *agentState, slot *pool.Slot, attempt int) {
	masked := pool.MaskKey(slot.Key)
	slotIdx := slot.Index
	prx := pool.MaskProxy(slot.Proxy)

	m.mu.Lock()
	ag.status = AgentRunning
	ag.slotIndex = slotIdx
	ag.maskedKey = masked
	ag.proxy = prx
	ag.attempts = attempt
	model := ag.model
	m.mu.Unlock()

	m.publish(Event{
		Type:      "agent_status",
		RunID:     r.id,
		AgentID:   ag.id,
		Status:    string(AgentRunning),
		SlotIndex: &slotIdx,
		MaskedKey: masked,
		Proxy:     prx,
		Model:     model,
		Attempts:  attempt,
	})
}

func (m *Manager) setAgentTerminal(r *runState, ag *agentState, status AgentStatus, errMsg string) {
	m.mu.Lock()
	now := time.Now().UTC()
	ag.status = status
	ag.finishedAt = &now
	ag.errMsg = errMsg
	slotIdx := ag.slotIndex
	masked := ag.maskedKey
	prx := ag.proxy
	model := ag.model
	attempts := ag.attempts
	m.mu.Unlock()

	m.publish(Event{
		Type:      "agent_status",
		RunID:     r.id,
		AgentID:   ag.id,
		Status:    string(status),
		SlotIndex: &slotIdx,
		MaskedKey: masked,
		Proxy:     prx,
		Model:     model,
		Attempts:  attempts,
		Error:     errMsg,
	})
}

func (m *Manager) maybeFinishRunLocked(r *runState) *Event {
	if r.status != RunRunning {
		return nil
	}
	doneCount := 0
	failCount := 0
	cancelCount := 0
	for _, ag := range r.agents {
		if isAgentActive(ag.status) {
			return nil
		}
		switch ag.status {
		case AgentDone:
			doneCount++
		case AgentFailed:
			failCount++
		case AgentCanceled:
			cancelCount++
		}
	}

	now := time.Now().UTC()
	r.finishedAt = &now
	switch {
	case cancelCount == len(r.agents):
		r.status = RunCanceled
	case failCount > 0 && doneCount == 0:
		r.status = RunFailed
	default:
		r.status = RunDone
	}

	select {
	case <-r.doneCh:
	default:
		close(r.doneCh)
	}

	summary := m.buildRunSummaryLocked(r)
	return &Event{
		Type:   "run_finished",
		RunID:  r.id,
		Status: string(r.status),
		Run:    &summary,
	}
}

func (m *Manager) buildRunSummaryLocked(r *runState) RunSummary {
	var done, failed, active int
	for _, ag := range r.agents {
		switch ag.status {
		case AgentDone:
			done++
		case AgentFailed:
			failed++
		case AgentQueued, AgentWaitingKey, AgentRunning:
			active++
		}
	}

	var durMs int64
	if r.finishedAt != nil {
		durMs = r.finishedAt.Sub(r.createdAt).Milliseconds()
	} else {
		durMs = time.Since(r.createdAt).Milliseconds()
	}

	return RunSummary{
		ID:           r.id,
		Title:        r.title,
		Status:       r.status,
		CreatedAt:    r.createdAt,
		FinishedAt:   r.finishedAt,
		DurationMs:   durMs,
		TotalAgents:  len(r.agents),
		DoneAgents:   done,
		FailedAgents: failed,
		ActiveAgents: active,
	}
}

func (m *Manager) buildRunSnapshotLocked(r *runState) RunSnapshot {
	agents := make([]AgentSnapshot, 0, len(r.agents))
	for _, ag := range r.agents {
		agents = append(agents, m.buildAgentSnapshotLocked(ag))
	}
	var durMs int64
	if r.finishedAt != nil {
		durMs = r.finishedAt.Sub(r.createdAt).Milliseconds()
	} else {
		durMs = time.Since(r.createdAt).Milliseconds()
	}
	return RunSnapshot{
		ID:         r.id,
		Title:      r.title,
		Status:     r.status,
		CreatedAt:  r.createdAt,
		FinishedAt: r.finishedAt,
		DurationMs: durMs,
		Agents:     agents,
	}
}

func (m *Manager) buildAgentSnapshotLocked(ag *agentState) AgentSnapshot {
	hist := make([]GeminiContent, len(ag.history))
	for i, c := range ag.history {
		parts := make([]GeminiPart, len(c.Parts))
		copy(parts, c.Parts)
		hist[i] = GeminiContent{
			Role:  c.Role,
			Parts: parts,
		}
	}

	var durMs int64
	if ag.startedAt != nil {
		if ag.finishedAt != nil {
			durMs = ag.finishedAt.Sub(*ag.startedAt).Milliseconds()
		} else {
			durMs = time.Since(*ag.startedAt).Milliseconds()
		}
	}

	return AgentSnapshot{
		ID:          ag.id,
		Role:        ag.role,
		Model:       ag.model,
		System:      ag.system,
		Prompt:      ag.prompt,
		Temperature: ag.temperature,
		MaxTokens:   ag.maxTokens,
		Status:      ag.status,
		SlotIndex:   ag.slotIndex,
		MaskedKey:   ag.maskedKey,
		Proxy:       ag.proxy,
		Attempts:    ag.attempts,
		Output:      ag.output.String(),
		Error:       ag.errMsg,
		History:     hist,
		StartedAt:   ag.startedAt,
		FinishedAt:  ag.finishedAt,
		DurationMs:  durMs,
	}
}

func isAgentActive(st AgentStatus) bool {
	return st == AgentQueued || st == AgentWaitingKey || st == AgentRunning
}

func isInvalidKeyError(statusCode int, body []byte) bool {
	if statusCode == http.StatusForbidden {
		return true
	}
	s := string(body)
	return strings.Contains(s, "API_KEY_INVALID") ||
		strings.Contains(s, "API key not valid") ||
		strings.Contains(s, "API key expired")
}

func extractTextFromGeminiJSON(raw []byte) string {
	var parsed struct {
		Candidates []struct {
			Content struct {
				Parts []struct {
					Text    string `json:"text"`
					Thought bool   `json:"thought,omitempty"`
				} `json:"parts"`
			} `json:"content"`
		} `json:"candidates"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return ""
	}
	if len(parsed.Candidates) == 0 {
		return ""
	}
	var sb strings.Builder
	for _, p := range parsed.Candidates[0].Content.Parts {
		if p.Thought {
			continue
		}
		sb.WriteString(p.Text)
	}
	return sb.String()
}
