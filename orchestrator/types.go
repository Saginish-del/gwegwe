package orchestrator

import "time"

// AgentStatus represents the lifecycle state of a single orchestrated agent.
type AgentStatus string

const (
	AgentQueued     AgentStatus = "queued"
	AgentWaitingKey AgentStatus = "waiting_key"
	AgentRunning    AgentStatus = "running"
	AgentDone       AgentStatus = "done"
	AgentFailed     AgentStatus = "failed"
	AgentCanceled   AgentStatus = "canceled"
)

// RunStatus represents the overall lifecycle state of an orchestration run.
type RunStatus string

const (
	RunRunning  RunStatus = "running"
	RunDone     RunStatus = "done"
	RunFailed   RunStatus = "failed"
	RunCanceled RunStatus = "canceled"
)

// GeminiContent represents a single turn in Gemini's native contents array.
type GeminiContent struct {
	Role  string       `json:"role,omitempty"`
	Parts []GeminiPart `json:"parts"`
}

// GeminiPart represents a text part in a Gemini message.
type GeminiPart struct {
	Text string `json:"text,omitempty"`
}

// AgentSpec defines a single agent in a CreateRunRequest.
type AgentSpec struct {
	ID          string   `json:"id,omitempty"`
	Role        string   `json:"role,omitempty"`
	Model       string   `json:"model,omitempty"`
	System      string   `json:"system,omitempty"`
	Prompt      string   `json:"prompt"`
	Temperature *float64 `json:"temperature,omitempty"`
	MaxTokens   *int     `json:"max_tokens,omitempty"`
}

// CreateRunRequest supports both explicit agents[] and quick template mode
// (count + model/models + prompt/prompts).
type CreateRunRequest struct {
	Title       string      `json:"title,omitempty"`
	Agents      []AgentSpec `json:"agents,omitempty"`
	Count       int         `json:"count,omitempty"`
	Model       string      `json:"model,omitempty"`
	Models      []string    `json:"models,omitempty"`
	System      string      `json:"system,omitempty"`
	Prompt      string      `json:"prompt,omitempty"`
	Prompts     []string    `json:"prompts,omitempty"`
	Temperature *float64    `json:"temperature,omitempty"`
	MaxTokens   *int        `json:"max_tokens,omitempty"`
	Wait        bool        `json:"wait,omitempty"`
	TimeoutSec  int         `json:"timeout_sec,omitempty"`
}

// FollowUpRequest sends a follow-up user message to an existing agent.
type FollowUpRequest struct {
	Prompt     string `json:"prompt"`
	Message    string `json:"message,omitempty"`
	Wait       bool   `json:"wait,omitempty"`
	TimeoutSec int    `json:"timeout_sec,omitempty"`
}

// RetryAgentRequest retries a failed or canceled agent, optionally changing its model.
type RetryAgentRequest struct {
	Model      string `json:"model,omitempty"`
	Wait       bool   `json:"wait,omitempty"`
	TimeoutSec int    `json:"timeout_sec,omitempty"`
}

// AgentSnapshot is a JSON-safe, immutable view of an agent's state and output.
// Never contains raw API keys.
type AgentSnapshot struct {
	ID           string          `json:"id"`
	Role         string          `json:"role"`
	Model        string          `json:"model"`
	System       string          `json:"system,omitempty"`
	Prompt       string          `json:"prompt"`
	Temperature  *float64        `json:"temperature,omitempty"`
	MaxTokens    *int            `json:"max_tokens,omitempty"`
	Status       AgentStatus     `json:"status"`
	SlotIndex    int             `json:"slot_index"`
	MaskedKey    string          `json:"masked_key,omitempty"`
	Proxy        string          `json:"proxy,omitempty"`
	Attempts     int             `json:"attempts"`
	Output       string          `json:"output"`
	Error        string          `json:"error,omitempty"`
	History      []GeminiContent `json:"history,omitempty"`
	StartedAt    *time.Time      `json:"started_at,omitempty"`
	FinishedAt   *time.Time      `json:"finished_at,omitempty"`
	DurationMs   int64           `json:"duration_ms"`
}

// RunSnapshot is a JSON-safe, immutable view of an orchestration run.
type RunSnapshot struct {
	ID         string          `json:"id"`
	Title      string          `json:"title"`
	Status     RunStatus       `json:"status"`
	CreatedAt  time.Time       `json:"created_at"`
	FinishedAt *time.Time      `json:"finished_at,omitempty"`
	DurationMs int64           `json:"duration_ms"`
	Agents     []AgentSnapshot `json:"agents"`
}

// RunSummary is a compact run item for GET /api/orchestrator/runs.
type RunSummary struct {
	ID           string     `json:"id"`
	Title        string     `json:"title"`
	Status       RunStatus  `json:"status"`
	CreatedAt    time.Time  `json:"created_at"`
	FinishedAt   *time.Time `json:"finished_at,omitempty"`
	DurationMs   int64      `json:"duration_ms"`
	TotalAgents  int        `json:"total_agents"`
	DoneAgents   int        `json:"done_agents"`
	FailedAgents int        `json:"failed_agents"`
	ActiveAgents int        `json:"active_agents"`
}

// Event is pushed over SSE (/api/orchestrator/events).
type Event struct {
	Type      string      `json:"type"` // run_created, agent_status, agent_chunk, run_finished
	RunID     string      `json:"run_id"`
	AgentID   string      `json:"agent_id,omitempty"`
	Status    string      `json:"status,omitempty"`
	Chunk     string      `json:"chunk,omitempty"`
	SlotIndex *int        `json:"slot_index,omitempty"`
	MaskedKey string      `json:"masked_key,omitempty"`
	Proxy     string      `json:"proxy,omitempty"`
	Model     string      `json:"model,omitempty"`
	Attempts  int         `json:"attempts,omitempty"`
	Error     string      `json:"error,omitempty"`
	Timestamp time.Time   `json:"timestamp"`
	Run       *RunSummary `json:"run,omitempty"`
}

// ModelsResponse is returned by GET /api/orchestrator/models.
type ModelsResponse struct {
	Models       []string `json:"models"`
	FreeKeys     int      `json:"free_keys"`
	LiveKeys     int      `json:"live_keys"`
	ReservedKeys int      `json:"reserved_keys"`
	TotalKeys    int      `json:"total_keys"`
}
