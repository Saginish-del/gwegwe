package orchestrator

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

const maxJSONBodyBytes = 4 << 20 // 4 MiB

// RegisterRoutes mounts the orchestrator web UI, REST API, and SSE stream on mux.
// Uses Go 1.22 ServeMux method + path parameter patterns.
func (m *Manager) RegisterRoutes(mux *http.ServeMux, orchestratorHTML []byte) {
	mux.HandleFunc("GET /orchestrator", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(orchestratorHTML)
	})

	mux.HandleFunc("GET /api/orchestrator/models", m.handleModels)
	mux.HandleFunc("POST /api/orchestrator/runs", m.handleCreateRun)
	mux.HandleFunc("GET /api/orchestrator/runs", m.handleListRuns)
	mux.HandleFunc("GET /api/orchestrator/runs/{id}", m.handleGetRun)
	mux.HandleFunc("POST /api/orchestrator/runs/{id}/cancel", m.handleCancelRun)
	mux.HandleFunc("POST /api/orchestrator/runs/{id}/agents/{agentId}/message", m.handleAgentMessage)
	mux.HandleFunc("POST /api/orchestrator/runs/{id}/agents/{agentId}/retry", m.handleAgentRetry)
	mux.HandleFunc("POST /api/orchestrator/runs/{id}/agents/{agentId}/cancel", m.handleAgentCancel)
	mux.HandleFunc("GET /api/orchestrator/events", m.handleEvents)
}

func (m *Manager) handleModels(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, m.GetModels(r.Context()))
}

func (m *Manager) handleCreateRun(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, maxJSONBodyBytes)
	var req CreateRunRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}

	if parseBoolQuery(r, "wait") {
		req.Wait = true
	}
	if ts := parseIntQuery(r, "timeout_sec"); ts > 0 {
		req.TimeoutSec = ts
	}

	snap, err := m.CreateRun(r.Context(), req)
	if err != nil {
		writeDomainErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, snap)
}

func (m *Manager) handleListRuns(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"runs": m.ListRuns(),
	})
}

func (m *Manager) handleGetRun(w http.ResponseWriter, r *http.Request) {
	runID := r.PathValue("id")
	if parseBoolQuery(r, "wait") {
		snap, err := m.WaitRun(r.Context(), runID, parseIntQuery(r, "timeout_sec"))
		if err != nil {
			writeDomainErr(w, err)
			return
		}
		writeJSON(w, http.StatusOK, snap)
		return
	}

	snap, err := m.GetRun(runID)
	if err != nil {
		writeDomainErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, snap)
}

func (m *Manager) handleCancelRun(w http.ResponseWriter, r *http.Request) {
	snap, err := m.CancelRun(r.PathValue("id"))
	if err != nil {
		writeDomainErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, snap)
}

func (m *Manager) handleAgentMessage(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, maxJSONBodyBytes)
	var req FollowUpRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeErr(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	if parseBoolQuery(r, "wait") {
		req.Wait = true
	}
	if ts := parseIntQuery(r, "timeout_sec"); ts > 0 {
		req.TimeoutSec = ts
	}

	snap, err := m.SendMessage(r.Context(), r.PathValue("id"), r.PathValue("agentId"), req)
	if err != nil {
		writeDomainErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, snap)
}

func (m *Manager) handleAgentRetry(w http.ResponseWriter, r *http.Request) {
	var req RetryAgentRequest
	if r.Body != nil {
		r.Body = http.MaxBytesReader(w, r.Body, maxJSONBodyBytes)
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
			writeErr(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
			return
		}
	}
	if parseBoolQuery(r, "wait") {
		req.Wait = true
	}
	if ts := parseIntQuery(r, "timeout_sec"); ts > 0 {
		req.TimeoutSec = ts
	}

	snap, err := m.RetryAgent(r.Context(), r.PathValue("id"), r.PathValue("agentId"), req)
	if err != nil {
		writeDomainErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, snap)
}

func (m *Manager) handleAgentCancel(w http.ResponseWriter, r *http.Request) {
	snap, err := m.CancelAgent(r.PathValue("id"), r.PathValue("agentId"))
	if err != nil {
		writeDomainErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, snap)
}

func (m *Manager) handleEvents(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	flusher, canFlush := w.(http.Flusher)
	if canFlush {
		flusher.Flush()
	}

	ch, unsub := m.Subscribe()
	defer unsub()

	// Send initial ping so clients immediately know the SSE stream is live.
	_, _ = fmt.Fprintf(w, "event: connected\ndata: {\"ok\":true}\n\n")
	if canFlush {
		flusher.Flush()
	}

	keepAlive := time.NewTicker(20 * time.Second)
	defer keepAlive.Stop()

	for {
		select {
		case <-r.Context().Done():
			return
		case <-keepAlive.C:
			_, err := fmt.Fprintf(w, ": ping\n\n")
			if err != nil {
				return
			}
			if canFlush {
				flusher.Flush()
			}
		case ev, ok := <-ch:
			if !ok {
				return
			}
			b, err := json.Marshal(ev)
			if err != nil {
				continue
			}
			if _, err := fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ev.Type, b); err != nil {
				return
			}
			if canFlush {
				flusher.Flush()
			}
		}
	}
}

func parseBoolQuery(r *http.Request, key string) bool {
	v := strings.TrimSpace(strings.ToLower(r.URL.Query().Get(key)))
	return v == "1" || v == "true" || v == "yes"
}

func parseIntQuery(r *http.Request, key string) int {
	v := strings.TrimSpace(r.URL.Query().Get(key))
	if v == "" {
		return 0
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 0 {
		return 0
	}
	return n
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeErr(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func writeDomainErr(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, ErrInvalidInput):
		writeErr(w, http.StatusBadRequest, err.Error())
	case errors.Is(err, ErrRunNotFound), errors.Is(err, ErrAgentNotFound):
		writeErr(w, http.StatusNotFound, err.Error())
	case errors.Is(err, ErrAgentBusy):
		writeErr(w, http.StatusConflict, err.Error())
	default:
		writeErr(w, http.StatusInternalServerError, err.Error())
	}
}
