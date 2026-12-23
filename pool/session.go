package pool

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"log"
	"os"
	"strings"
	"time"
	"unicode"
)

var (
	// ErrPermanentPoolExhausted indicates all configured keys are dead or frozen in daily quota ban,
	// so callers should fail fast with HTTP 429 instead of looping indefinitely.
	ErrPermanentPoolExhausted = errors.New("all configured keys are dead or have exhausted daily quota")
)

const (
	DefaultSessionLeaseTTL = 10 * time.Minute
	sameTurnRetryWindow    = 60 * time.Second
)

// SessionHint carries conversation identity signals extracted from an incoming HTTP request.
type SessionHint struct {
	ExplicitID string
	Turn1Hash  string
	Turn2Hash  string
	MsgCount   int
	Label      string
	PinAllowed bool
}

// SessionLease binds a conversation/agent to a specific API key slot across multiple turns.
type SessionLease struct {
	SessionID    string
	ExplicitID   string
	SlotIndex    int
	Label        string
	Turn1Hash    string
	Turn2Hash    string
	LastMsgCount int
	LastUsed     time.Time
	ExpiresAt    time.Time
}

// HasIdentity returns true if the hint contains enough information to identify a conversation.
func (h SessionHint) HasIdentity() bool {
	return h.ExplicitID != "" || h.Turn1Hash != ""
}

func loadSessionLeaseTTL() time.Duration {
	raw := strings.TrimSpace(os.Getenv("SESSION_LEASE_TTL"))
	if raw == "" {
		return DefaultSessionLeaseTTL
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d <= 0 {
		log.Printf("[LEASE] invalid SESSION_LEASE_TTL=%q, falling back to %s", raw, DefaultSessionLeaseTTL)
		return DefaultSessionLeaseTTL
	}
	return d
}

// SetSessionLeaseTTL overrides the lease TTL (useful for tests).
func (p *Pool) SetSessionLeaseTTL(d time.Duration) {
	if d <= 0 {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.leaseTTL = d
}

// SessionLeaseTTL returns the active session lease TTL.
func (p *Pool) SessionLeaseTTL() time.Duration {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.leaseTTL <= 0 {
		return DefaultSessionLeaseTTL
	}
	return p.leaseTTL
}

// AcquireSlotForSession acquires a slot for the given conversation hint.
// For PinAllowed requests with identity, the slot remains leased to this session
// even after the returned release function finishes the HTTP call.
func (p *Pool) AcquireSlotForSession(ctx context.Context, hint SessionHint, excluded map[int]bool) (*Slot, func(), error) {
	return p.AcquireSlotForSessionAndModel(ctx, hint, "", excluded)
}

// AcquireSlotForSessionAndModel acquires a slot respecting session affinity, per-model
// cooldowns, and per-proxy health. Uses broadcast waiter channel for instant wakeup.
func (p *Pool) AcquireSlotForSessionAndModel(ctx context.Context, hint SessionHint, model string, excluded map[int]bool) (*Slot, func(), error) {
	if !hint.PinAllowed || !hint.HasIdentity() {
		return p.AcquireSlotForModel(ctx, model, excluded)
	}

	timer := time.NewTimer(175 * time.Millisecond)
	defer timer.Stop()

	lastWaitLog := time.Time{}

	for {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}

		waitCh := p.waiterChan()
		slot, _, acquireErr := p.tryAcquireForSessionAndModel(hint, model, excluded)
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

		if !timer.Stop() {
			select {
			case <-timer.C:
			default:
			}
		}
		timer.Reset(175 * time.Millisecond)

		select {
		case <-ctx.Done():
			return nil, nil, ctx.Err()
		case <-waitCh:
		case <-timer.C:
		}
	}
}

func (p *Pool) tryAcquireForSession(hint SessionHint, excluded map[int]bool) (*Slot, string, error) {
	return p.tryAcquireForSessionAndModel(hint, "", excluded)
}

func (p *Pool) tryAcquireForSessionAndModel(hint SessionHint, model string, excluded map[int]bool) (*Slot, string, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	now := time.Now()
	p.cleanupExpiredSessionsLocked(now)

	n := len(p.slots)
	if n == 0 {
		return nil, "", ErrNoKeysAvailable
	}

	normModel := normalizeModelKey(model)
	ttl := p.effectiveTTLLocked()
	lease := p.findMatchingSessionLocked(hint, now)

	// 1. Existing session: prefer staying pinned to its current slot.
	if lease != nil && lease.SlotIndex >= 0 && lease.SlotIndex < n {
		slot := p.slots[lease.SlotIndex]
		isExcluded := excluded != nil && excluded[slot.Index]
		errCooling := now.Before(slot.ErrorCooldownUntil) || p.isProxyCoolingLocked(slot.Proxy, now)
		if !errCooling && normModel != "" && slot.ModelCooldowns != nil {
			if mc := slot.ModelCooldowns[normModel]; mc != nil && now.Before(mc.Until) {
				errCooling = true
			}
		}

		if !slot.Dead && slot.ReservedBy == "" && !isExcluded && !errCooling {
			if slot.InUse {
				// Our key already serves another in-flight request of the SAME session (parallel
				// salvo with an identical conversation prefix, or parallel calls of one agent).
				// Waiting here serialized the whole salvo on one key (request N waited for N-1
				// plus a micro-cooldown each). Borrow another key for this call instead; the
				// lease itself stays pinned to its slot.
				skip := make(map[int]bool, len(excluded)+1)
				for k, v := range excluded {
					skip[k] = v
				}
				skip[slot.Index] = true
				if other, _ := p.pickSlotForAcquireModelLocked(model, now, skip, true); other != nil {
					other.InUse = true
					lease.LastUsed = now
					lease.ExpiresAt = now.Add(ttl)
					p.totalRequests.Add(1)
					log.Printf("[LEASE] session=%s slot #%d busy, parallel request -> slot #%d (overflow)", lease.SessionID, slot.Index, other.Index)
					return other, lease.SessionID, nil
				}
				// No other key free right now: wait for any key (including ours) to free up.
				return nil, lease.SessionID, nil
			}
			// Our own key just finished (micro-cooldown is ~1s): wait for it to keep stickiness.
			if now.Before(slot.MicroCooldownUntil) {
				return nil, lease.SessionID, nil
			}
			p.clearExpiredDailyFlagLocked(slot, normModel, now)
			slot.InUse = true
			slot.LeaseSessionID = lease.SessionID
			p.updateLeaseLocked(lease, hint, now, ttl)
			p.totalRequests.Add(1)
			return slot, lease.SessionID, nil
		}

		// Bound slot is unusable (dead, reserved, excluded, or in real error cooldown).
		reason := "unavailable"
		switch {
		case slot.Dead:
			reason = "dead"
		case slot.ReservedBy != "":
			reason = "reserved"
		case errCooling:
			reason = "cooldown"
		case isExcluded:
			reason = "excluded"
		}
		oldIdx := slot.Index
		p.detachLeaseFromSlotLocked(lease)

		// Find a new slot for this existing session.
		newSlot, err := p.pickSlotForAcquireModelLocked(model, now, excluded, true)
		if newSlot == nil {
			// Re-check if there are eligible live keys at all.
			if err != nil {
				delete(p.sessions, lease.SessionID)
				return nil, "", err
			}
			// Keep session detached so it will grab a free slot on next poll.
			lease.SlotIndex = -1
			return nil, lease.SessionID, nil
		}

		newSlot.InUse = true
		newSlot.LeaseSessionID = lease.SessionID
		lease.SlotIndex = newSlot.Index
		p.updateLeaseLocked(lease, hint, now, ttl)
		p.totalRequests.Add(1)
		log.Printf("[LEASE] session=%s rebound slot #%d -> slot #%d (%s)", lease.SessionID, oldIdx, newSlot.Index, reason)
		return newSlot, lease.SessionID, nil
	}

	// 2. New session (or previously detached session awaiting a slot).
	slot, err := p.pickSlotForAcquireModelLocked(model, now, excluded, true)
	if slot == nil {
		return nil, "", err
	}

	if lease == nil {
		lease = &SessionLease{
			SessionID:  newSessionID(),
			ExplicitID: hint.ExplicitID,
			SlotIndex:  slot.Index,
			Label:      SanitizeLeaseLabel(hint.Label),
			Turn1Hash:  hint.Turn1Hash,
			Turn2Hash:  hint.Turn2Hash,
		}
		p.sessions[lease.SessionID] = lease
		log.Printf("[LEASE] session=%s bound to slot #%d (new)", lease.SessionID, slot.Index)
	} else {
		lease.SlotIndex = slot.Index
		log.Printf("[LEASE] session=%s bound to slot #%d (rebound)", lease.SessionID, slot.Index)
	}

	slot.InUse = true
	slot.LeaseSessionID = lease.SessionID
	p.updateLeaseLocked(lease, hint, now, ttl)
	p.totalRequests.Add(1)
	return slot, lease.SessionID, nil
}

// pickSlotForAcquireLocked chooses a slot under p.mu:
// Pass 1: round-robin over completely free slots (no active session lease).
// Pass 2: if allowEvict is true, evict the oldest idle (!InUse) leased slot.
func (p *Pool) pickSlotForAcquireLocked(now time.Time, excluded map[int]bool, allowEvict bool) (*Slot, error) {
	return p.pickSlotForAcquireModelLocked("", now, excluded, allowEvict)
}

func (p *Pool) pickSlotForAcquireModelLocked(model string, now time.Time, excluded map[int]bool, allowEvict bool) (*Slot, error) {
	n := len(p.slots)
	if n == 0 {
		return nil, ErrNoKeysAvailable
	}

	normModel := normalizeModelKey(model)
	liveCount := 0
	dailyBlockedCount := 0
	eligibleCount := 0

	// Count active in-flight requests per proxy so parallel bursts prefer idle egress IPs.
	busyProxies := make(map[string]int)
	for _, s := range p.slots {
		if s.Proxy != "" && (s.InUse || s.ReservedBy != "") {
			busyProxies[s.Proxy]++
		}
	}

	// Pass 1: prefer slots without any active session lease and on the least-busy proxy.
	var bestSlot *Slot
	bestProxyLoad := 0
	for i := 0; i < n; i++ {
		idx := (p.nextIdx + i) % n
		slot := p.slots[idx]

		if slot.Dead {
			continue
		}
		// Reserved (orchestrator) slots are live keys that will come back: counting them as
		// "not live" made regular requests fail instantly with ErrNoKeysAvailable ("no keys
		// configured") whenever the orchestrator held every key.
		liveCount++
		if p.isSlotDailyBlockedForModelLocked(slot, normModel, now) {
			dailyBlockedCount++
		}

		if excluded != nil && excluded[slot.Index] {
			continue
		}
		eligibleCount++

		if p.isSlotUnavailableForModelLocked(slot, normModel, now) {
			continue
		}
		if slot.InUse || slot.ReservedBy != "" {
			continue
		}
		if slot.LeaseSessionID != "" {
			continue
		}

		load := 0
		if slot.Proxy != "" {
			load = busyProxies[slot.Proxy]
		}
		if bestSlot == nil || load < bestProxyLoad {
			bestSlot = slot
			bestProxyLoad = load
			if load == 0 {
				break
			}
		}
	}
	if bestSlot != nil {
		p.clearExpiredDailyFlagLocked(bestSlot, normModel, now)
		p.nextIdx = (bestSlot.Index + 1) % n
		return bestSlot, nil
	}

	if liveCount == 0 || dailyBlockedCount == liveCount {
		return nil, fmt.Errorf("%w: %w", ErrAllKeysExhausted, ErrPermanentPoolExhausted)
	}
	if eligibleCount == 0 {
		return nil, ErrAllKeysExhausted
	}

	// Pass 2: LRU eviction of an idle leased slot.
	if !allowEvict {
		return nil, nil
	}

	var victimSlot *Slot
	var victimLease *SessionLease
	for i := 0; i < n; i++ {
		slot := p.slots[i]
		if slot.Dead || slot.ReservedBy != "" || slot.InUse {
			continue
		}
		if excluded != nil && excluded[slot.Index] {
			continue
		}
		if p.isSlotUnavailableForModelLocked(slot, normModel, now) {
			continue
		}
		if slot.LeaseSessionID == "" {
			continue
		}
		l := p.sessions[slot.LeaseSessionID]
		if l == nil {
			// Stale pointer; reclaim immediately.
			slot.LeaseSessionID = ""
			p.clearExpiredDailyFlagLocked(slot, normModel, now)
			p.nextIdx = (i + 1) % n
			return slot, nil
		}
		if victimLease == nil || l.LastUsed.Before(victimLease.LastUsed) {
			victimLease = l
			victimSlot = slot
		}
	}

	if victimSlot != nil && victimLease != nil {
		log.Printf("[LEASE] evicted idle session=%s from slot #%d", victimLease.SessionID, victimSlot.Index)
		log.Printf("[LEASE] session=%s released (evicted)", victimLease.SessionID)
		delete(p.sessions, victimLease.SessionID)
		victimSlot.LeaseSessionID = ""
		p.clearExpiredDailyFlagLocked(victimSlot, normModel, now)
		p.nextIdx = (victimSlot.Index + 1) % n
		return victimSlot, nil
	}

	return nil, nil
}

func (p *Pool) findMatchingSessionLocked(hint SessionHint, now time.Time) *SessionLease {
	if hint.ExplicitID != "" {
		for _, l := range p.sessions {
			if l.ExplicitID == hint.ExplicitID {
				return l
			}
		}
		return nil
	}

	if hint.Turn1Hash == "" {
		return nil
	}

	if hint.Turn2Hash != "" {
		var pendingCandidate *SessionLease
		for _, l := range p.sessions {
			if l.ExplicitID != "" || l.Turn1Hash != hint.Turn1Hash {
				continue
			}
			if l.Turn2Hash == hint.Turn2Hash {
				return l
			}
			if l.Turn2Hash == "" {
				if pendingCandidate == nil || l.LastUsed.After(pendingCandidate.LastUsed) {
					pendingCandidate = l
				}
			}
		}
		return pendingCandidate
	}

	// Turn2Hash == "" (first turn retry or continuation with empty Turn2Hash).
	var candidate *SessionLease
	for _, l := range p.sessions {
		if l.ExplicitID != "" || l.Turn1Hash != hint.Turn1Hash || l.Turn2Hash != "" {
			continue
		}
		if hint.MsgCount <= 1 {
			retryWin := sameTurnRetryWindow
			if l.SlotIndex < 0 {
				retryWin = 4 * time.Minute
			}
			if l.LastMsgCount > 1 || now.Sub(l.LastUsed) >= retryWin {
				continue
			}
			// If l's bound slot is actively serving an in-flight request right now,
			// an incoming Turn-1 request without ExplicitID is a parallel conversation
			// starting with the same prompt (not a post-error retry of l). Let it take
			// its own independent slot and lease instead of colliding on l.
			if l.SlotIndex >= 0 && l.SlotIndex < len(p.slots) && p.slots[l.SlotIndex].InUse {
				continue
			}
		} else {
			if l.LastMsgCount > hint.MsgCount {
				continue
			}
		}
		if candidate == nil || l.LastUsed.After(candidate.LastUsed) {
			candidate = l
		}
	}
	return candidate
}

func (p *Pool) updateLeaseLocked(l *SessionLease, hint SessionHint, now time.Time, ttl time.Duration) {
	if hint.Turn2Hash != "" && l.Turn2Hash == "" {
		l.Turn2Hash = hint.Turn2Hash
	}
	if hint.MsgCount > l.LastMsgCount {
		l.LastMsgCount = hint.MsgCount
	}
	if l.Label == "" && hint.Label != "" {
		l.Label = SanitizeLeaseLabel(hint.Label)
	}
	l.LastUsed = now
	l.ExpiresAt = now.Add(ttl)
}

func (p *Pool) detachLeaseFromSlotLocked(l *SessionLease) {
	if l == nil {
		return
	}
	if l.SlotIndex >= 0 && l.SlotIndex < len(p.slots) {
		s := p.slots[l.SlotIndex]
		if s.LeaseSessionID == l.SessionID {
			s.LeaseSessionID = ""
		}
	}
	l.SlotIndex = -1
}

func (p *Pool) detachSlotLeaseLocked(slot *Slot, reason string) {
	if slot == nil || slot.LeaseSessionID == "" {
		return
	}
	sid := slot.LeaseSessionID
	slot.LeaseSessionID = ""
	if l, ok := p.sessions[sid]; ok {
		l.SlotIndex = -1
		if reason != "" {
			log.Printf("[LEASE] session=%s detached from slot #%d (%s)", sid, slot.Index, reason)
		}
	}
}

func (p *Pool) cleanupExpiredSessionsLocked(now time.Time) {
	for sid, l := range p.sessions {
		if now.Before(l.ExpiresAt) {
			continue
		}
		if l.SlotIndex >= 0 && l.SlotIndex < len(p.slots) {
			s := p.slots[l.SlotIndex]
			if s.InUse && s.LeaseSessionID == sid {
				// Do not expire a lease mid-flight.
				continue
			}
			if s.LeaseSessionID == sid {
				s.LeaseSessionID = ""
			}
		}
		delete(p.sessions, sid)
		log.Printf("[LEASE] session=%s released (expired)", sid)
	}
}

func (p *Pool) effectiveTTLLocked() time.Duration {
	if p.leaseTTL <= 0 {
		return DefaultSessionLeaseTTL
	}
	return p.leaseTTL
}

func (p *Pool) slotCooldownUntilLocked(s *Slot) time.Time {
	t := s.CooldownUntil
	if s.MicroCooldownUntil.After(t) {
		t = s.MicroCooldownUntil
	}
	if s.ErrorCooldownUntil.After(t) {
		t = s.ErrorCooldownUntil
	}
	return t
}

// ReleaseLeaseBySlot manually releases any session lease bound to slotIndex.
func (p *Pool) ReleaseLeaseBySlot(slotIndex int) bool {
	p.mu.Lock()
	defer p.mu.Unlock()

	p.cleanupExpiredSessionsLocked(time.Now())
	if slotIndex < 0 || slotIndex >= len(p.slots) {
		return false
	}
	slot := p.slots[slotIndex]
	if slot.LeaseSessionID == "" {
		return false
	}
	sid := slot.LeaseSessionID
	slot.LeaseSessionID = ""
	delete(p.sessions, sid)
	log.Printf("[LEASE] session=%s released (manual)", sid)
	return true
}

// ReleaseLeaseBySession manually releases a session lease by its SessionID.
func (p *Pool) ReleaseLeaseBySession(sessionID string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()

	p.cleanupExpiredSessionsLocked(time.Now())
	l, ok := p.sessions[sessionID]
	if !ok {
		return false
	}
	p.detachLeaseFromSlotLocked(l)
	delete(p.sessions, sessionID)
	log.Printf("[LEASE] session=%s released (manual)", sessionID)
	return true
}

// ReleaseAllIdleLeases releases all session leases whose slots are not currently InUse.
func (p *Pool) ReleaseAllIdleLeases() int {
	p.mu.Lock()
	defer p.mu.Unlock()

	p.cleanupExpiredSessionsLocked(time.Now())
	released := 0
	for sid, l := range p.sessions {
		if l.SlotIndex >= 0 && l.SlotIndex < len(p.slots) && p.slots[l.SlotIndex].InUse {
			continue
		}
		p.detachLeaseFromSlotLocked(l)
		delete(p.sessions, sid)
		log.Printf("[LEASE] session=%s released (manual)", sid)
		released++
	}
	return released
}

// SanitizeLeaseLabel collapses whitespace, strips control characters, and truncates to 32 runes.
func SanitizeLeaseLabel(raw string) string {
	var b strings.Builder
	lastSpace := true
	for _, r := range strings.TrimSpace(raw) {
		if unicode.IsControl(r) || unicode.IsSpace(r) {
			if !lastSpace {
				b.WriteByte(' ')
				lastSpace = true
			}
			continue
		}
		b.WriteRune(r)
		lastSpace = false
	}
	s := strings.TrimSpace(b.String())
	runes := []rune(s)
	if len(runes) > 32 {
		return string(runes[:32])
	}
	return s
}

func newSessionID() string {
	var buf [4]byte
	if _, err := rand.Read(buf[:]); err != nil {
		return "00000000"
	}
	return hex.EncodeToString(buf[:])
}
