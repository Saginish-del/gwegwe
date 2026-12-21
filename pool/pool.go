package pool

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

var (
	ErrNoKeysAvailable  = errors.New("no keys configured in pool")
	ErrAllKeysExhausted = errors.New("all keys are currently in cooldown or dead")
)

const (
	RPMCooldownDuration     = 50 * time.Second
	NetworkCooldownDuration = 15 * time.Second
	MicroCooldownDuration   = 1250 * time.Millisecond
	minRetryCooldown        = 5 * time.Second
	maxRetryCooldown        = 5 * time.Minute
)

// Slot represents a single Gemini API key deterministically bound to a proxy.
type Slot struct {
	Index              int
	Key                string
	Proxy              string
	Client             *http.Client
	OrchestratorClient *http.Client
	CooldownUntil      time.Time // Effective cooldown (max of MicroCooldownUntil and ErrorCooldownUntil)
	MicroCooldownUntil time.Time // Short inter-request pacing pause (does not break session lease)
	ErrorCooldownUntil time.Time // Real error cooldown (429 / 503 / network error; detaches session lease)
	DailyBlocked       bool
	Dead               bool
	BanKind            string // "", "cooldown", "daily", "dead"
	BanReason          string
	LastError          string
	Consecutive429     int       // Consecutive 429 RPM occurrences for exponential backoff
	InUse              bool
	ReservedBy         string
	LeaseSessionID     string
	mu                 sync.Mutex
}

// SlotStatus is a JSON-safe snapshot of a slot for the web dashboard.
type SlotStatus struct {
	Index             int    `json:"index"`
	MaskedKey         string `json:"masked_key"`
	Proxy             string `json:"proxy"`
	Status            string `json:"status"` // "alive", "in_use", "leased", "reserved", "cooldown", "daily_blocked", "dead"
	InUse             bool   `json:"in_use"`
	ReservedBy        string `json:"reserved_by,omitempty"`
	SessionID         string `json:"session_id,omitempty"`
	SessionLabel      string `json:"session_label,omitempty"`
	LeaseUntil        string `json:"lease_until,omitempty"`
	LeaseRemainingSec    int    `json:"lease_remaining_sec,omitempty"`
	CooldownUntil        string `json:"cooldown_until,omitempty"`
	CooldownRemainingSec int    `json:"cooldown_remaining_sec,omitempty"`
	BanKind              string `json:"ban_kind,omitempty"` // "", "cooldown", "daily", "dead"
	BanUntil             string `json:"ban_until,omitempty"`
	BanReason            string `json:"ban_reason,omitempty"`
	LastError            string `json:"last_error,omitempty"`
}

// Stats represents aggregated pool metrics for the web dashboard.
type Stats struct {
	TotalKeys       int          `json:"total_keys"`
	LiveKeys        int          `json:"live_keys"`
	FreeKeys        int          `json:"free_keys"`
	LeasedKeys      int          `json:"leased_keys"`
	ReservedKeys    int          `json:"reserved_keys"`
	CooldownKeys    int          `json:"cooldown_keys"`
	DailyBlocked    int          `json:"daily_blocked"`
	DeadKeys        int          `json:"dead_keys"`
	ActiveProxies   int          `json:"active_proxies"`
	TotalRequests   int64        `json:"total_requests"`
	SessionLeaseTTL string       `json:"session_lease_ttl"`
	Slots           []SlotStatus `json:"slots"`
}

// Pool manages API keys, sticky proxy bindings, and thread-safe round-robin selection.
type Pool struct {
	keysPath    string
	proxiesPath string

	mu            sync.Mutex
	slots         []*Slot
	proxies       []string
	nextIdx       int
	leaseTTL      time.Duration
	sessions      map[string]*SessionLease
	totalRequests atomic.Int64
}

// NewPool initializes a Pool from keys.txt and proxies.txt.
// Missing files are created as empty files so the UI can populate them.
func NewPool(keysPath, proxiesPath string) (*Pool, error) {
	p := &Pool{
		keysPath:    keysPath,
		proxiesPath: proxiesPath,
		leaseTTL:    loadSessionLeaseTTL(),
		sessions:    make(map[string]*SessionLease),
	}
	if err := p.ensureFile(keysPath); err != nil {
		return nil, err
	}
	if err := p.ensureFile(proxiesPath); err != nil {
		return nil, err
	}
	if err := p.Reload(); err != nil {
		return nil, err
	}
	return p, nil
}

func (p *Pool) ensureFile(path string) error {
	if _, err := os.Stat(path); errors.Is(err, os.ErrNotExist) {
		return os.WriteFile(path, []byte(""), 0600)
	}
	return nil
}

// parseLines splits text into non-empty lines, ignoring blank lines and '#' comments.
func parseLines(raw string) []string {
	lines := strings.Split(raw, "\n")
	out := make([]string, 0, len(lines))
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		out = append(out, line)
	}
	return out
}

// Reload reads keys.txt and proxies.txt from disk and rebuilds the slot list.
func (p *Pool) Reload() error {
	keysRaw, err := os.ReadFile(p.keysPath)
	if err != nil {
		return fmt.Errorf("read %s: %w", p.keysPath, err)
	}
	proxiesRaw, err := os.ReadFile(p.proxiesPath)
	if err != nil {
		return fmt.Errorf("read %s: %w", p.proxiesPath, err)
	}

	keys := parseLines(string(keysRaw))
	proxies := parseLines(string(proxiesRaw))

	slots, err := buildSlots(keys, proxies)
	if err != nil {
		return err
	}

	p.mu.Lock()
	oldSlots := p.slots
	p.reconcileSessionsOnReloadLocked(slots)
	p.slots = slots
	p.proxies = proxies
	p.nextIdx = 0
	p.mu.Unlock()

	closeIdleSlotConnections(oldSlots)
	return nil
}

// SaveAndReload writes new raw contents to keys.txt and proxies.txt and reloads the pool.
func (p *Pool) SaveAndReload(keysText, proxiesText string) error {
	keys := parseLines(keysText)
	proxies := parseLines(proxiesText)

	// Validate proxy URLs before persisting to disk.
	slots, err := buildSlots(keys, proxies)
	if err != nil {
		return err
	}

	if err := os.WriteFile(p.keysPath, []byte(normalizeText(keysText)), 0600); err != nil {
		return fmt.Errorf("write %s: %w", p.keysPath, err)
	}
	if err := os.WriteFile(p.proxiesPath, []byte(normalizeText(proxiesText)), 0600); err != nil {
		return fmt.Errorf("write %s: %w", p.proxiesPath, err)
	}

	p.mu.Lock()
	oldSlots := p.slots
	p.reconcileSessionsOnReloadLocked(slots)
	p.slots = slots
	p.proxies = proxies
	p.nextIdx = 0
	p.mu.Unlock()

	closeIdleSlotConnections(oldSlots)
	return nil
}

func closeIdleSlotConnections(slots []*Slot) {
	if len(slots) == 0 {
		return
	}
	seen := make(map[*http.Client]bool, len(slots)*2)
	for _, s := range slots {
		if s == nil {
			continue
		}
		if s.Client != nil && !seen[s.Client] {
			seen[s.Client] = true
			s.Client.CloseIdleConnections()
		}
		if s.OrchestratorClient != nil && !seen[s.OrchestratorClient] {
			seen[s.OrchestratorClient] = true
			s.OrchestratorClient.CloseIdleConnections()
		}
	}
}

func (p *Pool) reconcileSessionsOnReloadLocked(newSlots []*Slot) {
	if p.sessions == nil {
		p.sessions = make(map[string]*SessionLease)
		return
	}
	for sid, l := range p.sessions {
		if l.SlotIndex < 0 || l.SlotIndex >= len(p.slots) || l.SlotIndex >= len(newSlots) {
			delete(p.sessions, sid)
			continue
		}
		oldSlot := p.slots[l.SlotIndex]
		newSlot := newSlots[l.SlotIndex]
		if oldSlot.Key != newSlot.Key {
			delete(p.sessions, sid)
			continue
		}
		newSlot.LeaseSessionID = sid
	}
}

func normalizeText(s string) string {
	s = strings.ReplaceAll(s, "\r\n", "\n")
	if s != "" && !strings.HasSuffix(s, "\n") {
		s += "\n"
	}
	return s
}

func buildSlots(keys, proxies []string) ([]*Slot, error) {
	clientsByProxy := make(map[string]*http.Client)
	orchClientsByProxy := make(map[string]*http.Client)

	for _, proxyAddr := range proxies {
		if proxyAddr == "" {
			continue
		}
		if _, exists := clientsByProxy[proxyAddr]; exists {
			continue
		}
		c, err := NewHTTPClient(proxyAddr)
		if err != nil {
			return nil, err
		}
		oc, err := NewOrchestratorHTTPClient(proxyAddr)
		if err != nil {
			return nil, err
		}
		clientsByProxy[proxyAddr] = c
		orchClientsByProxy[proxyAddr] = oc
	}

	slots := make([]*Slot, 0, len(keys))
	for i, key := range keys {
		proxyAddr := ""
		if len(proxies) > 0 {
			// Sticky IP: deterministic binding of key index to proxy index.
			proxyAddr = proxies[i%len(proxies)]
		}
		var c, oc *http.Client
		if proxyAddr == "" {
			var err error
			c, err = NewHTTPClient("")
			if err != nil {
				return nil, err
			}
			oc, err = NewOrchestratorHTTPClient("")
			if err != nil {
				return nil, err
			}
		} else {
			c = clientsByProxy[proxyAddr]
			oc = orchClientsByProxy[proxyAddr]
		}
		slots = append(slots, &Slot{
			Index:              i,
			Key:                key,
			Proxy:              proxyAddr,
			Client:             c,
			OrchestratorClient: oc,
		})
	}
	return slots, nil
}

// GetRawFiles returns the raw contents of keys.txt and proxies.txt.
func (p *Pool) GetRawFiles() (string, string, error) {
	keysRaw, err := os.ReadFile(p.keysPath)
	if err != nil {
		return "", "", err
	}
	proxiesRaw, err := os.ReadFile(p.proxiesPath)
	if err != nil {
		return "", "", err
	}
	return string(keysRaw), string(proxiesRaw), nil
}

// AcquireSlot picks an available, free (not in-use) and non-cooldown slot.
// If all valid slots are currently in-use or in cooldown, it polls every 150-200ms
// until a slot becomes available or ctx is canceled.
func (p *Pool) AcquireSlot(ctx context.Context, excluded map[int]bool) (*Slot, func(), error) {
	ticker := time.NewTicker(175 * time.Millisecond)
	defer ticker.Stop()

	lastWaitLog := time.Time{}

	for {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}

		slot, acquireErr := p.tryAcquire(excluded)
		if slot != nil {
			return slot, p.releaseOnce(slot), nil
		}

		if acquireErr != nil {
			return nil, nil, acquireErr
		}

		if time.Since(lastWaitLog) > 3*time.Second {
			log.Printf("[WAIT] All keys busy/cooling down, waiting 3s...")
			lastWaitLog = time.Now()
		}

		select {
		case <-ctx.Done():
			return nil, nil, ctx.Err()
		case <-ticker.C:
		}
	}
}

// releaseOnce returns an idempotent release func for an acquired slot. A second call must
// never clear InUse on a slot that meanwhile was handed to another request.
func (p *Pool) releaseOnce(slot *Slot) func() {
	var once sync.Once
	return func() {
		once.Do(func() { p.ReleaseSlot(slot, MicroCooldownDuration) })
	}
}

func (p *Pool) tryAcquire(excluded map[int]bool) (*Slot, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	now := time.Now()
	p.cleanupExpiredSessionsLocked(now)

	slot, err := p.pickSlotForAcquireLocked(now, excluded, true)
	if slot != nil {
		slot.InUse = true
		p.totalRequests.Add(1)
		return slot, nil
	}
	return nil, err
}

// ReserveFreeSlot exclusively reserves a free slot for an orchestrator agent.
// Unlike AcquireSlot, it marks ReservedBy so neither other agents nor regular /v1beta/ or /v1/
// requests can use this key until ReleaseReservedSlot is called.
func (p *Pool) ReserveFreeSlot(ctx context.Context, agentID string, excluded map[int]bool) (*Slot, error) {
	ticker := time.NewTicker(175 * time.Millisecond)
	defer ticker.Stop()

	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		slot, err := p.TryReserveSlot(agentID, excluded)
		if slot != nil {
			return slot, nil
		}
		if err != nil {
			return nil, err
		}

		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-ticker.C:
		}
	}
}

// TryReserveSlot attempts a single non-blocking reservation of a free slot for agentID.
// Returns (nil, nil) if live eligible keys exist but are currently busy or in cooldown.
func (p *Pool) TryReserveSlot(agentID string, excluded map[int]bool) (*Slot, error) {
	if agentID == "" {
		agentID = "agent"
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	n := len(p.slots)
	if n == 0 {
		return nil, ErrNoKeysAvailable
	}

	now := time.Now()
	p.cleanupExpiredSessionsLocked(now)
	liveCount := 0
	dailyBlockedCount := 0
	eligibleCount := 0

	// Pass 1: prefer slots without any active session lease.
	for i := 0; i < n; i++ {
		idx := (p.nextIdx + i) % n
		slot := p.slots[idx]

		if slot.Dead {
			continue
		}
		liveCount++
		if slot.DailyBlocked && now.Before(slot.ErrorCooldownUntil) {
			dailyBlockedCount++
		}

		if excluded != nil && excluded[slot.Index] {
			continue
		}
		eligibleCount++

		if now.Before(p.slotCooldownUntilLocked(slot)) {
			continue
		}

		if slot.InUse || slot.ReservedBy != "" || slot.LeaseSessionID != "" {
			continue
		}

		if slot.DailyBlocked {
			slot.DailyBlocked = false
		}

		slot.ReservedBy = agentID
		p.nextIdx = (idx + 1) % n
		p.totalRequests.Add(1)
		return slot, nil
	}

	if liveCount == 0 || dailyBlockedCount == liveCount {
		return nil, fmt.Errorf("%w: %w", ErrAllKeysExhausted, ErrPermanentPoolExhausted)
	}
	if eligibleCount == 0 {
		return nil, ErrAllKeysExhausted
	}

	// Pass 2: fallback to oldest idle leased slot if no unleased slot is available.
	var victimSlot *Slot
	var victimLease *SessionLease
	for i := 0; i < n; i++ {
		slot := p.slots[i]
		if slot.Dead || slot.InUse || slot.ReservedBy != "" {
			continue
		}
		if excluded != nil && excluded[slot.Index] {
			continue
		}
		if now.Before(p.slotCooldownUntilLocked(slot)) {
			continue
		}
		if slot.LeaseSessionID == "" {
			continue
		}
		l := p.sessions[slot.LeaseSessionID]
		if l == nil {
			slot.LeaseSessionID = ""
			victimSlot = slot
			break
		}
		if victimLease == nil || l.LastUsed.Before(victimLease.LastUsed) {
			victimLease = l
			victimSlot = slot
		}
	}
	if victimSlot != nil {
		if victimLease != nil {
			log.Printf("[LEASE] evicted idle session=%s from slot #%d", victimLease.SessionID, victimSlot.Index)
			log.Printf("[LEASE] session=%s released (evicted)", victimLease.SessionID)
			delete(p.sessions, victimLease.SessionID)
			victimSlot.LeaseSessionID = ""
		}
		if victimSlot.DailyBlocked {
			victimSlot.DailyBlocked = false
		}
		victimSlot.ReservedBy = agentID
		p.nextIdx = (victimSlot.Index + 1) % n
		p.totalRequests.Add(1)
		return victimSlot, nil
	}
	return nil, nil
}

// ReserveSpecificSlot attempts to reserve a specific slot by index if it is currently free and alive.
func (p *Pool) ReserveSpecificSlot(slotIndex int, agentID string) (*Slot, bool) {
	if agentID == "" {
		agentID = "agent"
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	now := time.Now()
	p.cleanupExpiredSessionsLocked(now)

	if slotIndex < 0 || slotIndex >= len(p.slots) {
		return nil, false
	}
	slot := p.slots[slotIndex]
	if slot.Dead || slot.InUse || slot.ReservedBy != "" || slot.LeaseSessionID != "" || now.Before(p.slotCooldownUntilLocked(slot)) {
		return nil, false
	}
	if slot.DailyBlocked {
		slot.DailyBlocked = false
	}
	slot.ReservedBy = agentID
	p.totalRequests.Add(1)
	return slot, true
}

// ReleaseReservedSlot releases an agent's exclusive reservation on a slot and applies an optional cooldown.
func (p *Pool) ReleaseReservedSlot(slot *Slot, cooldown time.Duration) {
	if slot == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	slot.ReservedBy = ""
	if cooldown > 0 {
		minCooldown := time.Now().Add(cooldown)
		if minCooldown.After(slot.MicroCooldownUntil) {
			slot.MicroCooldownUntil = minCooldown
		}
		if minCooldown.After(slot.CooldownUntil) {
			slot.CooldownUntil = minCooldown
		}
	}
}

// ReleaseSlot unlocks the slot and applies an optional micro-cooldown duration.
// It intentionally preserves any active session lease bound to the slot.
func (p *Pool) ReleaseSlot(slot *Slot, cooldown time.Duration) {
	p.mu.Lock()
	defer p.mu.Unlock()

	now := time.Now()
	p.cleanupExpiredSessionsLocked(now)
	slot.InUse = false
	if cooldown > 0 {
		minCooldown := now.Add(cooldown)
		if minCooldown.After(slot.MicroCooldownUntil) {
			slot.MicroCooldownUntil = minCooldown
		}
		if minCooldown.After(slot.CooldownUntil) {
			slot.CooldownUntil = minCooldown
		}
	}
}

// NextSlot picks the next available live slot using thread-safe round-robin (legacy helper).
func (p *Pool) NextSlot() (*Slot, error) {
	return p.NextSlotExcluding(nil)
}

// NextSlotExcluding picks the next available live slot not in the excluded index set.
func (p *Pool) NextSlotExcluding(excluded map[int]bool) (*Slot, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	n := len(p.slots)
	if n == 0 {
		return nil, ErrNoKeysAvailable
	}

	now := time.Now()
	for i := 0; i < n; i++ {
		idx := (p.nextIdx + i) % n
		slot := p.slots[idx]

		if excluded != nil && excluded[slot.Index] {
			continue
		}
		if slot.Dead || slot.InUse || slot.ReservedBy != "" {
			continue
		}
		if now.Before(p.slotCooldownUntilLocked(slot)) {
			continue
		}

		// Cooldown expired; clear daily block flag if it was set.
		if slot.DailyBlocked {
			slot.DailyBlocked = false
		}

		p.nextIdx = (idx + 1) % n
		p.totalRequests.Add(1)
		return slot, nil
	}

	return nil, ErrAllKeysExhausted
}

// NextDailyResetUTC returns the next occurrence of 08:05 UTC.
func NextDailyResetUTC(now time.Time) time.Time {
	utc := now.UTC()
	target := time.Date(utc.Year(), utc.Month(), utc.Day(), 8, 5, 0, 0, time.UTC)
	if !utc.Before(target) {
		target = target.Add(24 * time.Hour)
	}
	return target
}

// CooldownInfo is a lock-safe snapshot of the cooldown applied to a slot. Callers must use it
// instead of reading Slot fields directly (those are guarded by Pool.mu).
type CooldownInfo struct {
	Daily bool
	Until time.Time
}

// Handle429Ex classifies HTTP 429 response, logs exact details, and applies smart cooldown/ban.
// It accepts optional http.Header (or nil) and returns a snapshot of the applied cooldown.
func (p *Pool) Handle429Ex(slot *Slot, header http.Header, body []byte) CooldownInfo {
	if slot == nil {
		return CooldownInfo{}
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	now := time.Now()
	res := Classify429(header, body, slot.Consecutive429, now)

	if res.Kind == RateLimitDaily {
		slot.DailyBlocked = true
		slot.BanKind = "daily"
		slot.BanReason = res.Reason
		slot.ErrorCooldownUntil = res.DailyResetAt
		slot.CooldownUntil = res.DailyResetAt
		slot.LastError = fmt.Sprintf("429 daily quota exhausted (frozen until %s UTC): %s", res.DailyResetAt.Format("15:04"), res.Reason)
		p.detachSlotLeaseLocked(slot, "429 daily quota")
		log.Printf("[429 BAN] Slot #%d (%s): DAILY QUOTA EXHAUSTED | Until: %s UTC | Reason: %s | Body: %s",
			slot.Index, maskKey(slot.Key), res.DailyResetAt.Format("15:04"), res.Reason, res.Snippet)
		return CooldownInfo{Daily: true, Until: slot.CooldownUntil}
	}
	slot.DailyBlocked = false
	slot.BanKind = "cooldown"
	slot.BanReason = res.Reason
	slot.Consecutive429++
	until := now.Add(res.Cooldown)
	slot.ErrorCooldownUntil = until
	slot.CooldownUntil = until
	slot.LastError = fmt.Sprintf("429 RPM/TPM rate limit (cooldown %s): %s", res.Cooldown.Round(time.Second), res.Reason)
	p.detachSlotLeaseLocked(slot, "429 rate limit")
	log.Printf("[429 COOLDOWN] Slot #%d (%s): SHORT COOLDOWN (%s) | Step: %d | Retry-After: %q | Reason: %s | Body: %s",
		slot.Index, maskKey(slot.Key), res.Cooldown.Round(time.Second), slot.Consecutive429, res.RetryAfter, res.Reason, res.Snippet)
	return CooldownInfo{Until: until}
}

// Handle429 is a backward-compatible wrapper without headers.
func (p *Pool) Handle429(slot *Slot, body []byte) {
	p.Handle429Ex(slot, nil, body)
}

// MarkShortCooldown puts a slot into a brief cooldown (e.g. 7s) on 503 / 423 errors.
func (p *Pool) MarkShortCooldown(slot *Slot, status int, msg string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	until := time.Now().Add(7 * time.Second)
	slot.ErrorCooldownUntil = until
	slot.CooldownUntil = until
	slot.BanKind = "cooldown"
	slot.BanReason = fmt.Sprintf("HTTP %d", status)
	slot.LastError = fmt.Sprintf("HTTP %d: %s (cooldown 7s)", status, msg)
	p.detachSlotLeaseLocked(slot, fmt.Sprintf("HTTP %d", status))
}

// MarkDead permanently marks a key as dead (e.g., 400/403 invalid key) until pool reload or re-check.
func (p *Pool) MarkDead(slot *Slot, reason string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	slot.Dead = true
	slot.DailyBlocked = false
	slot.BanKind = "dead"
	slot.BanReason = reason
	slot.LastError = reason
	p.detachSlotLeaseLocked(slot, "dead")
}

// MarkNetworkError puts a slot into a brief cooldown after a proxy/network failure
// and purges idle pooled connections so poisoned sockets are not reused.
func (p *Pool) MarkNetworkError(slot *Slot, err error) {
	if slot == nil {
		return
	}
	p.mu.Lock()
	until := time.Now().Add(NetworkCooldownDuration)
	slot.ErrorCooldownUntil = until
	slot.CooldownUntil = until
	slot.BanKind = "cooldown"
	if err != nil {
		slot.BanReason = err.Error()
		slot.LastError = err.Error()
	} else {
		slot.BanReason = "network error"
	}
	p.detachSlotLeaseLocked(slot, "network error")
	c := slot.Client
	oc := slot.OrchestratorClient
	p.mu.Unlock()

	if c != nil {
		c.CloseIdleConnections()
	}
	if oc != nil {
		oc.CloseIdleConnections()
	}
}

// MarkStalledCancel detaches any pinned session lease from a slot whose upstream
// request hung awaiting headers until the client canceled, applies a brief cooldown,
// and purges idle connections so an immediate client retry lands on a fresh key.
func (p *Pool) MarkStalledCancel(slot *Slot, waited time.Duration) {
	if slot == nil {
		return
	}
	p.mu.Lock()
	until := time.Now().Add(7 * time.Second)
	if until.After(slot.ErrorCooldownUntil) {
		slot.ErrorCooldownUntil = until
	}
	if until.After(slot.CooldownUntil) {
		slot.CooldownUntil = until
	}
	slot.BanKind = "cooldown"
	reason := fmt.Sprintf("client canceled after %s awaiting headers", waited.Round(100*time.Millisecond))
	slot.BanReason = reason
	slot.LastError = reason
	p.detachSlotLeaseLocked(slot, reason)
	c := slot.Client
	oc := slot.OrchestratorClient
	p.mu.Unlock()

	if c != nil {
		c.CloseIdleConnections()
	}
	if oc != nil {
		oc.CloseIdleConnections()
	}
}

// MarkSuccess clears LastError and consecutive 429 count for a slot after a successful request without
// modifying other fields (or touching a slot already marked dead).
func (p *Pool) MarkSuccess(slot *Slot) {
	if slot == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if slot.Dead {
		return
	}
	slot.Consecutive429 = 0
	slot.LastError = ""
}

// MarkAlive resets error/cooldown/dead flags for a slot.
func (p *Pool) MarkAlive(slot *Slot) {
	p.mu.Lock()
	defer p.mu.Unlock()
	slot.Dead = false
	slot.DailyBlocked = false
	slot.BanKind = ""
	slot.BanReason = ""
	slot.Consecutive429 = 0
	slot.CooldownUntil = time.Time{}
	slot.MicroCooldownUntil = time.Time{}
	slot.ErrorCooldownUntil = time.Time{}
	slot.LastError = ""
}

// ResetBans clears all cooldowns, daily blocks, and dead flags for all slots in memory.
func (p *Pool) ResetBans() int {
	p.mu.Lock()
	defer p.mu.Unlock()

	resetCount := 0
	now := time.Now()
	for _, slot := range p.slots {
		if slot.DailyBlocked || slot.Dead || slot.Consecutive429 > 0 || slot.BanKind != "" ||
			now.Before(slot.CooldownUntil) || now.Before(slot.ErrorCooldownUntil) || now.Before(slot.MicroCooldownUntil) {
			resetCount++
		}
		slot.Dead = false
		slot.DailyBlocked = false
		slot.BanKind = ""
		slot.BanReason = ""
		slot.Consecutive429 = 0
		slot.CooldownUntil = time.Time{}
		slot.MicroCooldownUntil = time.Time{}
		slot.ErrorCooldownUntil = time.Time{}
		slot.LastError = ""
	}
	log.Printf("[RESET BANS] Reset %d slots out of %d", resetCount, len(p.slots))
	return resetCount
}

// SnapshotSlots returns a copy of the current slot slice for concurrent operations like CheckAll.
func (p *Pool) SnapshotSlots() []*Slot {
	p.mu.Lock()
	defer p.mu.Unlock()
	cp := make([]*Slot, len(p.slots))
	copy(cp, p.slots)
	return cp
}

// Stats returns aggregated metrics and per-slot status for the web UI.
func (p *Pool) Stats() Stats {
	p.mu.Lock()
	defer p.mu.Unlock()

	now := time.Now()
	p.cleanupExpiredSessionsLocked(now)
	st := Stats{
		TotalKeys:       len(p.slots),
		ActiveProxies:   len(p.proxies),
		TotalRequests:   p.totalRequests.Load(),
		SessionLeaseTTL: p.effectiveTTLLocked().String(),
		Slots:           make([]SlotStatus, 0, len(p.slots)),
	}

	for _, s := range p.slots {
		status := "alive"
		cooldownStr := ""
		var sessionID, sessionLabel, leaseUntilStr string
		var leaseRemaining int
		var activeLease *SessionLease

		if s.LeaseSessionID != "" {
			if l, ok := p.sessions[s.LeaseSessionID]; ok && now.Before(l.ExpiresAt) {
				activeLease = l
				sessionID = l.SessionID
				sessionLabel = l.Label
				leaseUntilStr = l.ExpiresAt.UTC().Format(time.RFC3339)
				rem := int(l.ExpiresAt.Sub(now).Seconds())
				if rem < 0 {
					rem = 0
				}
				leaseRemaining = rem
			}
		}

		errCooling := now.Before(s.ErrorCooldownUntil)
		anyCooling := now.Before(p.slotCooldownUntilLocked(s))
		var cooldownRemainingSec int
		if anyCooling {
			cdUntil := p.slotCooldownUntilLocked(s)
			if s.ErrorCooldownUntil.After(cdUntil) {
				cdUntil = s.ErrorCooldownUntil
			}
			cooldownStr = cdUntil.UTC().Format(time.RFC3339)
			rem := int(cdUntil.Sub(now).Seconds())
			if rem < 0 {
				rem = 0
			}
			cooldownRemainingSec = rem
		}

		switch {
		case s.Dead:
			status = "dead"
			st.DeadKeys++
		case s.ReservedBy != "":
			status = "reserved"
			st.ReservedKeys++
			st.LiveKeys++
		case s.InUse:
			status = "in_use"
			st.LiveKeys++
			if activeLease != nil {
				st.LeasedKeys++
			}
		case errCooling:
			if s.DailyBlocked {
				status = "daily_blocked"
				st.DailyBlocked++
			} else {
				status = "cooldown"
				st.CooldownKeys++
			}
		case activeLease != nil:
			status = "leased"
			st.LeasedKeys++
			st.LiveKeys++
		case anyCooling:
			if s.DailyBlocked {
				status = "daily_blocked"
				st.DailyBlocked++
			} else {
				status = "cooldown"
				st.CooldownKeys++
			}
		default:
			st.LiveKeys++
			st.FreeKeys++
		}

		var banKind, banUntil, banReason string
		if s.Dead {
			banKind = "dead"
			banReason = s.BanReason
			if banReason == "" {
				banReason = s.LastError
			}
		} else if errCooling || (anyCooling && s.DailyBlocked) {
			if s.DailyBlocked {
				banKind = "daily"
			} else {
				banKind = "cooldown"
			}
			banUntil = cooldownStr
			banReason = s.BanReason
			if banReason == "" {
				banReason = s.LastError
			}
		}

		st.Slots = append(st.Slots, SlotStatus{
			Index:                s.Index,
			MaskedKey:            maskKey(s.Key),
			Proxy:                MaskProxy(s.Proxy),
			Status:               status,
			InUse:                s.InUse,
			ReservedBy:           s.ReservedBy,
			SessionID:            sessionID,
			SessionLabel:         sessionLabel,
			LeaseUntil:           leaseUntilStr,
			LeaseRemainingSec:    leaseRemaining,
			CooldownUntil:        cooldownStr,
			CooldownRemainingSec: cooldownRemainingSec,
			BanKind:              banKind,
			BanUntil:             banUntil,
			BanReason:            banReason,
			LastError:            s.LastError,
		})
	}

	return st
}

// MaskProxy masks user/password credentials in a proxy URL, preserving scheme and host:port.
func MaskProxy(raw string) string {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return ""
	}
	u, err := url.Parse(raw)
	if err != nil {
		return "***"
	}
	if u.User == nil {
		return raw
	}
	_, hasPass := u.User.Password()
	creds := "***"
	if hasPass {
		creds = "***:***"
	}
	var b strings.Builder
	if u.Scheme != "" {
		b.WriteString(u.Scheme)
		b.WriteString("://")
	}
	b.WriteString(creds)
	b.WriteByte('@')
	b.WriteString(u.Host)
	if path := u.EscapedPath(); path != "" {
		b.WriteString(path)
	}
	if u.RawQuery != "" {
		b.WriteByte('?')
		b.WriteString(u.RawQuery)
	}
	if u.Fragment != "" {
		b.WriteByte('#')
		b.WriteString(u.Fragment)
	}
	return b.String()
}

// MaskKey returns a masked representation of an API key safe for logs and JSON responses.
func MaskKey(k string) string {
	return maskKey(k)
}

func maskKey(k string) string {
	if len(k) <= 10 {
		return "***"
	}
	return k[:6] + "..." + k[len(k)-4:]
}
