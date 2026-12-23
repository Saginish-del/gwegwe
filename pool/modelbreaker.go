package pool

import (
	"strings"
	"sync"
	"time"
)

// ModelBreakerState represents the admission state of a single model across the whole router.
type ModelBreakerState string

const (
	BreakerClosed   ModelBreakerState = "closed"
	BreakerCooling  ModelBreakerState = "cooling"
	BreakerHalfOpen ModelBreakerState = "half_open"
)

const (
	defaultModelBreakerThreshold   = 3
	defaultModelBreakerCooldown    = 30 * time.Second
	defaultModelBreakerMaxCooldown = 5 * time.Minute
	maxModelBreakerEntries         = 1024
	modelBreakerIdleEvict          = 30 * time.Minute
)

type modelBreakerEntry struct {
	state       ModelBreakerState
	failures    int
	cooldowns   int
	until       time.Time
	lastFailure time.Time
	lastKeySet  map[int]bool // distinct slot indices that contributed to the current failure streak
}

// ModelBreaker tracks per-model health shared across all parallel agents.
//
// Rules:
//   - Only model-scoped or systemic failures (404, 503, or sustained series across distinct keys)
//     should be recorded here. Individual key 429s and single timeouts MUST NOT open a model breaker.
//   - After a cooldown elapses, the breaker transitions to half-open and admits a probe request.
//     A success resets the breaker to closed; a failure re-opens with escalated cooldown (capped at 5m).
type ModelBreaker struct {
	mu          sync.Mutex
	threshold   int
	baseCD      time.Duration
	maxCD       time.Duration
	entries     map[string]*modelBreakerEntry
	now         func() time.Time
}

// NewModelBreaker creates a bounded in-memory per-model circuit breaker.
func NewModelBreaker() *ModelBreaker {
	return &ModelBreaker{
		threshold: defaultModelBreakerThreshold,
		baseCD:    defaultModelBreakerCooldown,
		maxCD:     defaultModelBreakerMaxCooldown,
		entries:   make(map[string]*modelBreakerEntry),
		now:       time.Now,
	}
}

// Allow reports whether a request for model may proceed right now.
// When a cooling window has elapsed, it transitions the model to half-open to allow a probe.
func (mb *ModelBreaker) Allow(model string) bool {
	if mb == nil {
		return true
	}
	key := normalizeModelKey(model)
	if key == "" {
		return true
	}

	mb.mu.Lock()
	defer mb.mu.Unlock()

	e, ok := mb.entries[key]
	if !ok {
		return true
	}
	switch e.state {
	case BreakerClosed:
		return true
	case BreakerCooling:
		if mb.now().Before(e.until) {
			return false
		}
		e.state = BreakerHalfOpen
		e.failures = 0
		e.lastKeySet = nil
		return true
	case BreakerHalfOpen:
		// Admit a single probe while half-open; other concurrent requests skip to fallback.
		return false
	default:
		return true
	}
}

// RecordSuccess resets the model breaker to closed.
func (mb *ModelBreaker) RecordSuccess(model string) {
	if mb == nil {
		return
	}
	key := normalizeModelKey(model)
	if key == "" {
		return
	}

	mb.mu.Lock()
	defer mb.mu.Unlock()

	e, ok := mb.entries[key]
	if !ok {
		return
	}
	if e.state == BreakerClosed && e.failures == 0 && e.cooldowns == 0 {
		return
	}
	e.state = BreakerClosed
	e.failures = 0
	e.cooldowns = 0
	e.until = time.Time{}
	e.lastKeySet = nil
}

// RecordModelFailure records a model-scoped failure (e.g. 404 or 503).
// When immediate is true (e.g. 404 model not found), the breaker opens right away.
// Otherwise it requires either threshold distinct keys OR threshold*2 total failures.
func (mb *ModelBreaker) RecordModelFailure(model string, slotIndex int, immediate bool) {
	if mb == nil {
		return
	}
	key := normalizeModelKey(model)
	if key == "" {
		return
	}

	mb.mu.Lock()
	defer mb.mu.Unlock()

	now := mb.now()
	e, ok := mb.entries[key]
	if !ok {
		mb.evictLocked(now)
		e = &modelBreakerEntry{state: BreakerClosed}
		mb.entries[key] = e
	}
	e.lastFailure = now
	e.failures++
	if slotIndex >= 0 {
		if e.lastKeySet == nil {
			e.lastKeySet = make(map[int]bool)
		}
		e.lastKeySet[slotIndex] = true
	}

	shouldOpen := immediate ||
		e.state == BreakerHalfOpen ||
		len(e.lastKeySet) >= mb.threshold ||
		e.failures >= mb.threshold*2

	if !shouldOpen {
		return
	}

	e.cooldowns++
	dur := mb.cooldownFor(e.cooldowns)
	e.state = BreakerCooling
	e.until = now.Add(dur)
	e.failures = 0
	e.lastKeySet = nil
}

// State returns the current breaker state for model.
func (mb *ModelBreaker) State(model string) ModelBreakerState {
	if mb == nil {
		return BreakerClosed
	}
	key := normalizeModelKey(model)
	mb.mu.Lock()
	defer mb.mu.Unlock()
	e, ok := mb.entries[key]
	if !ok {
		return BreakerClosed
	}
	if e.state == BreakerCooling && !mb.now().Before(e.until) {
		return BreakerHalfOpen
	}
	return e.state
}

// Reset clears all tracked model breaker states.
func (mb *ModelBreaker) Reset() {
	if mb == nil {
		return
	}
	mb.mu.Lock()
	defer mb.mu.Unlock()
	mb.entries = make(map[string]*modelBreakerEntry)
}

func (mb *ModelBreaker) cooldownFor(cycle int) time.Duration {
	if cycle < 1 {
		cycle = 1
	}
	d := mb.baseCD
	for i := 1; i < cycle; i++ {
		d *= 2
		if d >= mb.maxCD {
			return mb.maxCD
		}
	}
	if d > mb.maxCD {
		return mb.maxCD
	}
	return d
}

func (mb *ModelBreaker) evictLocked(now time.Time) {
	cutoff := now.Add(-modelBreakerIdleEvict)
	for k, e := range mb.entries {
		if e.lastFailure.Before(cutoff) && e.state == BreakerClosed {
			delete(mb.entries, k)
		}
	}
	if len(mb.entries) < maxModelBreakerEntries {
		return
	}
	var oldestKey string
	var oldestTime time.Time
	for k, e := range mb.entries {
		if oldestKey == "" || e.lastFailure.Before(oldestTime) {
			oldestKey, oldestTime = k, e.lastFailure
		}
	}
	if oldestKey != "" {
		delete(mb.entries, oldestKey)
	}
}

// IsModelUnavailableStatus reports whether status is a model-scoped failure
// that should count toward the per-model circuit breaker.
// 429 is deliberately excluded (it is per-key quota, not model outage).
func IsModelUnavailableStatus(status int) bool {
	return status == 404 || status == 503
}

// ShouldTripImmediate reports whether a status/body warrants immediate opening
// of the model breaker (404 model not found).
func ShouldTripImmediate(status int, body []byte) bool {
	if status == 404 {
		return true
	}
	if status == 400 {
		lower := strings.ToLower(string(body))
		return strings.Contains(lower, "model") && (strings.Contains(lower, "not found") || strings.Contains(lower, "not supported") || strings.Contains(lower, "does not exist"))
	}
	return false
}
