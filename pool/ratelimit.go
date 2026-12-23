package pool

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// RateLimitKind distinguishes between temporary RPM/TPM throttling and daily quota exhaustion.
type RateLimitKind int

const (
	RateLimitRPM RateLimitKind = iota
	RateLimitDaily
)

func (k RateLimitKind) String() string {
	switch k {
	case RateLimitDaily:
		return "daily_quota"
	default:
		return "rpm_tpm"
	}
}

// RateLimitClassification represents the analyzed 429 result.
type RateLimitClassification struct {
	Kind         RateLimitKind
	Cooldown     time.Duration
	RetryAfter   string // Header or RetryInfo value, if detected
	Reason       string // Short explanation of the classification
	Snippet      string // Truncated body snippet for logging
	DailyResetAt time.Time
}

// Default backoff steps for consecutive 429 RPM errors on a slot when no Retry-After or RetryInfo is present:
// 15s -> 30s -> 60s -> 120s -> 300s (max 5m)
var defaultBackoffSchedule = []time.Duration{
	15 * time.Second,
	30 * time.Second,
	60 * time.Second,
	120 * time.Second,
	300 * time.Second,
}

// CalculateBackoff returns exponential backoff duration based on consecutive failure count (0-indexed).
func CalculateBackoff(consecutiveFailures int) time.Duration {
	if consecutiveFailures < 0 {
		consecutiveFailures = 0
	}
	if consecutiveFailures >= len(defaultBackoffSchedule) {
		return defaultBackoffSchedule[len(defaultBackoffSchedule)-1]
	}
	return defaultBackoffSchedule[consecutiveFailures]
}

// ParseRetryAfterHeader parses the standard HTTP Retry-After header.
// It supports either delta-seconds ("120") or an HTTP-date format.
// Returns the raw parsed duration (positive) and ok=true if valid.
func ParseRetryAfterHeader(header string, now time.Time) (time.Duration, bool) {
	header = strings.TrimSpace(header)
	if header == "" {
		return 0, false
	}

	// Try seconds as integer/float first
	if secs, err := strconv.ParseFloat(header, 64); err == nil && secs > 0 {
		return time.Duration(secs * float64(time.Second)), true
	}

	// Try HTTP-date
	if t, err := http.ParseTime(header); err == nil {
		dur := t.Sub(now)
		if dur > 0 {
			return dur, true
		}
	}

	return 0, false
}

// ParseRetryInfoDelay extracts google.rpc.RetryInfo.retryDelay from Gemini error JSON.
// Returns the raw parsed duration (positive) and ok=true if valid.
func ParseRetryInfoDelay(body []byte) (time.Duration, bool) {
	var payload struct {
		Error struct {
			Details []struct {
				Type       string `json:"@type"`
				RetryDelay string `json:"retryDelay"`
			} `json:"details"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		return 0, false
	}
	for _, d := range payload.Error.Details {
		raw := strings.TrimSpace(d.RetryDelay)
		if raw == "" {
			continue
		}
		dur, err := time.ParseDuration(raw)
		if err != nil || dur <= 0 {
			continue
		}
		return dur, true
	}
	return 0, false
}

const cooldownJitterFraction = 0.15

// ApplyCooldownJitter adds ±15% random jitter to a rate-limit cooldown duration
// so concurrent slots that hit 429 at the same instant do not wake up simultaneously.
// The result is clamped to [minRetryCooldown, maxRetryCooldown].
func ApplyCooldownJitter(dur time.Duration) time.Duration {
	if dur <= 0 {
		return dur
	}
	factor := (1.0 - cooldownJitterFraction) + rand.Float64()*(2.0*cooldownJitterFraction)
	jittered := time.Duration(float64(dur) * factor)
	return clampCooldown(jittered)
}

func clampCooldown(dur time.Duration) time.Duration {
	if dur < minRetryCooldown {
		return minRetryCooldown
	}
	if dur > maxRetryCooldown {
		return maxRetryCooldown
	}
	return dur
}

// isDailyQuotaPhrase checks an explicit message/metric string for daily quota indicators.
// Deliberately avoids bare "daily" to prevent false-positive 24h bans on unrelated error prose.
func isDailyQuotaPhrase(s string) (bool, string) {
	lower := strings.ToLower(s)
	keywords := []struct {
		phrase string
		label  string
	}{
		{"generaterequestsperday", "GenerateRequestsPerDay"},
		{"free_tier_requests_per_day", "FREE_TIER_REQUESTS_PER_DAY"},
		{"requests_per_day", "requests_per_day"},
		{"requests per day", "requests per day"},
		{"perday", "PerDay"},
		{"per day", "per day"},
		{"daily quota", "daily quota"},
		{"daily request limit", "daily request limit"},
		{"daily limit", "daily limit"},
		{"daily free tier", "daily free tier"},
	}
	for _, kw := range keywords {
		if strings.Contains(lower, kw.phrase) {
			return true, kw.label
		}
	}
	return false, ""
}

// IsDailyQuotaBody inspects response body for daily quota indicators.
// It checks structured Gemini QuotaFailure violations first, then explicit daily quota phrases
// in the error message (or raw body if non-JSON), avoiding bare "daily" false positives.
func IsDailyQuotaBody(body []byte) (bool, string) {
	trimmed := strings.TrimSpace(string(body))
	if trimmed == "" {
		return false, ""
	}

	if strings.HasPrefix(trimmed, "{") {
		var env struct {
			Error struct {
				Message string `json:"message"`
				Details []struct {
					Type       string `json:"@type"`
					Violations []struct {
						QuotaMetric string `json:"quotaMetric"`
						QuotaID     string `json:"quotaId"`
						Description string `json:"description"`
					} `json:"violations"`
				} `json:"details"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(trimmed), &env); err == nil {
			for _, d := range env.Error.Details {
				for _, v := range d.Violations {
					for _, field := range []string{v.QuotaID, v.QuotaMetric, v.Description} {
						if ok, label := isDailyQuotaPhrase(field); ok {
							return true, label
						}
					}
				}
			}
			if env.Error.Message != "" {
				return isDailyQuotaPhrase(env.Error.Message)
			}
			// Structured JSON error with no message/violations: do not match arbitrary JSON keys.
			return false, ""
		}
	}

	return isDailyQuotaPhrase(trimmed)
}

// Classify429 analyzes the HTTP 429 response:
// - header: Retry-After (can be nil/empty)
// - body: response payload
// - consecutive429: number of consecutive 429s for this slot (for exponential backoff)
// - now: reference time
func Classify429(header http.Header, body []byte, consecutive429 int, now time.Time) RateLimitClassification {
	snippet := strings.TrimSpace(string(body))
	if len(snippet) > 240 {
		snippet = snippet[:240] + "..."
	}

	var retryAfterHeaderVal string
	if header != nil {
		retryAfterHeaderVal = header.Get("Retry-After")
	}

	// 1. Check for explicit short Retry-After header
	var longRetryDur time.Duration
	var longRetryLabel string
	if dur, ok := ParseRetryAfterHeader(retryAfterHeaderVal, now); ok {
		if dur <= maxRetryCooldown {
			clamped := clampCooldown(dur)
			return RateLimitClassification{
				Kind:       RateLimitRPM,
				Cooldown:   clamped,
				RetryAfter: retryAfterHeaderVal,
				Reason:     fmt.Sprintf("Retry-After header: %s", retryAfterHeaderVal),
				Snippet:    snippet,
			}
		}
		longRetryDur = dur
		longRetryLabel = retryAfterHeaderVal
	}

	// 2. Check for short google.rpc.RetryInfo (retryDelay) in body
	if dur, ok := ParseRetryInfoDelay(body); ok {
		if dur <= maxRetryCooldown {
			clamped := clampCooldown(dur)
			return RateLimitClassification{
				Kind:       RateLimitRPM,
				Cooldown:   clamped,
				RetryAfter: dur.String(),
				Reason:     fmt.Sprintf("google.rpc.RetryInfo retryDelay: %s", dur.String()),
				Snippet:    snippet,
			}
		}
		if longRetryDur == 0 {
			longRetryDur = dur
			longRetryLabel = dur.String()
		}
	}

	// 3. If NO short retry-after was found, check if this is genuinely a daily quota exhaustion
	if isDaily, kw := IsDailyQuotaBody(body); isDaily {
		resetAt := NextDailyResetUTC(now)
		dur := resetAt.Sub(now)
		return RateLimitClassification{
			Kind:         RateLimitDaily,
			Cooldown:     dur,
			Reason:       fmt.Sprintf("Daily quota indicator matched (%s)", kw),
			Snippet:      snippet,
			DailyResetAt: resetAt,
		}
	}

	// 4. If we had a long Retry-After / retryDelay (> maxRetryCooldown) without daily markers,
	// cap it at maxRetryCooldown instead of freezing the key for 24h.
	if longRetryDur > 0 {
		clamped := clampCooldown(longRetryDur)
		return RateLimitClassification{
			Kind:       RateLimitRPM,
			Cooldown:   clamped,
			RetryAfter: longRetryLabel,
			Reason:     fmt.Sprintf("Long retry delay capped to %s (raw: %s)", clamped, longRetryLabel),
			Snippet:    snippet,
		}
	}

	// 4. Otherwise, it is a standard RPM / TPM / temporary rate limit.
	// Apply exponential backoff: 15s -> 30s -> 60s -> 120s -> 300s (max 5m).
	backoff := CalculateBackoff(consecutive429)
	return RateLimitClassification{
		Kind:     RateLimitRPM,
		Cooldown: backoff,
		Reason:   fmt.Sprintf("Temporary RPM/TPM limit (exponential backoff step %d: %s)", consecutive429+1, backoff),
		Snippet:  snippet,
	}
}
