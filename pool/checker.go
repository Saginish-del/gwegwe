package pool

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"
)

const (
	checkEndpoint    = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
	checkPayload     = `{"contents":[{"parts":[{"text":"hi"}]}]}`
	checkConcurrency = 12
	checkTimeout     = 25 * time.Second
)

// SlotCheckDetail describes the check outcome for a single key slot.
type SlotCheckDetail struct {
	Index      int    `json:"index"`
	MaskedKey  string `json:"masked_key"`
	Proxy      string `json:"proxy"`
	Result     string `json:"result"` // "alive", "dead", "rate_limited", "error"
	StatusCode int    `json:"status_code,omitempty"`
	Message    string `json:"message,omitempty"`
}

// CheckSummary holds aggregated results from CheckAll.
type CheckSummary struct {
	Total       int               `json:"total"`
	Alive       int               `json:"alive"`
	Dead        int               `json:"dead"`
	RateLimited int               `json:"rate_limited"`
	Errors      int               `json:"errors"`
	FirstError  string            `json:"first_error,omitempty"`
	Details     []SlotCheckDetail `json:"details"`
}

// CheckAll tests all keys in the pool concurrently with a minimal request.
func (p *Pool) CheckAll(ctx context.Context) CheckSummary {
	slots := p.SnapshotSlots()
	summary := CheckSummary{
		Total:   len(slots),
		Details: make([]SlotCheckDetail, len(slots)),
	}
	if len(slots) == 0 {
		return summary
	}

	sem := make(chan struct{}, checkConcurrency)
	var wg sync.WaitGroup
	var mu sync.Mutex

	for i, slot := range slots {
		wg.Add(1)
		go func(pos int, s *Slot) {
			defer wg.Done()

			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-ctx.Done():
				msg := ctx.Err().Error()
				log.Printf("[check] slot #%d (%s): aborted: %s", s.Index, maskKey(s.Key), msg)
				mu.Lock()
				summary.Errors++
				if summary.FirstError == "" {
					summary.FirstError = msg
				}
				summary.Details[pos] = SlotCheckDetail{
					Index:     s.Index,
					MaskedKey: maskKey(s.Key),
					Proxy:     MaskProxy(s.Proxy),
					Result:    "error",
					Message:   msg,
				}
				mu.Unlock()
				return
			}

			detail := p.checkSingleSlot(ctx, s)

			mu.Lock()
			summary.Details[pos] = detail
			switch detail.Result {
			case "alive":
				summary.Alive++
			case "dead":
				summary.Dead++
			case "rate_limited":
				summary.RateLimited++
			default:
				summary.Errors++
				if summary.FirstError == "" && detail.Message != "" {
					summary.FirstError = detail.Message
				}
			}
			mu.Unlock()
		}(i, slot)
	}

	wg.Wait()
	return summary
}

func (p *Pool) checkSingleSlot(parentCtx context.Context, s *Slot) SlotCheckDetail {
	ctx, cancel := context.WithTimeout(parentCtx, checkTimeout)
	defer cancel()

	detail := SlotCheckDetail{
		Index:     s.Index,
		MaskedKey: maskKey(s.Key),
		Proxy:     MaskProxy(s.Proxy),
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, checkEndpoint, bytes.NewReader([]byte(checkPayload)))
	if err != nil {
		detail.Result = "error"
		detail.Message = err.Error()
		log.Printf("[check] slot #%d (%s): build request error: %v", s.Index, detail.MaskedKey, err)
		return detail
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", s.Key)

	resp, err := s.Client.Do(req)
	if err != nil {
		p.MarkNetworkError(s, err)
		detail.Result = "error"
		detail.Message = err.Error()
		log.Printf("[check] slot #%d (%s) proxy=%q: network error: %v", s.Index, detail.MaskedKey, MaskProxy(s.Proxy), err)
		return detail
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 32*1024))
	resp.Body.Close()

	detail.StatusCode = resp.StatusCode
	bodySnippet := strings.TrimSpace(string(body))
	if len(bodySnippet) > 240 {
		bodySnippet = bodySnippet[:240] + "..."
	}

	switch {
	case resp.StatusCode >= 200 && resp.StatusCode < 300:
		p.MarkAlive(s)
		detail.Result = "alive"
	case resp.StatusCode == http.StatusTooManyRequests:
		p.Handle429Ex(s, resp.Header, body)
		p.mu.Lock()
		lastErr := s.LastError
		p.mu.Unlock()
		detail.Result = "rate_limited"
		detail.Message = lastErr
	case resp.StatusCode == http.StatusForbidden:
		msg := fmt.Sprintf("HTTP %d: %s", resp.StatusCode, bodySnippet)
		p.MarkDead(s, msg)
		detail.Result = "dead"
		detail.Message = msg
		log.Printf("[check] slot #%d (%s): dead (%s)", s.Index, detail.MaskedKey, msg)
	case resp.StatusCode == http.StatusBadRequest:
		msg := fmt.Sprintf("HTTP %d: %s", resp.StatusCode, bodySnippet)
		if isCheckerInvalidKeyBody(body) {
			p.MarkDead(s, msg)
			detail.Result = "dead"
			detail.Message = msg
			log.Printf("[check] slot #%d (%s): dead (%s)", s.Index, detail.MaskedKey, msg)
		} else {
			detail.Result = "error"
			detail.Message = msg
			log.Printf("[check] slot #%d (%s): non-key 400 (%s)", s.Index, detail.MaskedKey, msg)
		}
	case resp.StatusCode == http.StatusServiceUnavailable || resp.StatusCode == http.StatusLocked:
		msg := fmt.Sprintf("HTTP %d: %s", resp.StatusCode, bodySnippet)
		p.MarkShortCooldown(s, resp.StatusCode, bodySnippet)
		detail.Result = "error"
		detail.Message = msg
		log.Printf("[check] slot #%d (%s): transient %s", s.Index, detail.MaskedKey, msg)
	default:
		msg := fmt.Sprintf("HTTP %d: %s", resp.StatusCode, bodySnippet)
		detail.Result = "error"
		detail.Message = msg
		log.Printf("[check] slot #%d (%s): unexpected %s", s.Index, detail.MaskedKey, msg)
	}

	return detail
}

func isCheckerInvalidKeyBody(body []byte) bool {
	s := string(body)
	return strings.Contains(s, "API_KEY_INVALID") ||
		strings.Contains(s, "API key not valid") ||
		strings.Contains(s, "API key expired")
}
