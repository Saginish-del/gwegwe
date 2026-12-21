package proxy

import (
	"encoding/json"
	"net/http"
	"strings"
	"sync"
)

const (
	ModelHelium   = "gemini-helium"
	ModelHydrogen = "gemini-4-hydrogen"
	ModelFlash38  = "gemini-3.8-flash"
	ModelFlash36  = "gemini-3.6-flash"
)

// PrimaryModels defines the ordered selectable starting models for the router.
var PrimaryModels = []string{
	ModelHelium,
	ModelHydrogen,
	ModelFlash38,
	ModelFlash36,
}

// SupportedEfforts defines the valid reasoning effort levels.
var SupportedEfforts = []string{"low", "medium", "high"}

// fallbackChains maps each starting model to its deterministic, cycle-free fallback chain.
var fallbackChains = map[string][]string{
	ModelHelium:   {ModelHelium, ModelHydrogen, ModelFlash38, ModelFlash36},
	ModelHydrogen: {ModelHydrogen, ModelFlash38, ModelFlash36},
	ModelFlash38:  {ModelFlash38, ModelFlash36},
	ModelFlash36:  {ModelFlash36},
}

// ReasoningConfig represents the active default model and reasoning effort configuration.
type RoutingConfig struct {
	DefaultModel     string   `json:"default_model"`
	ReasoningEffort  string   `json:"reasoning_effort"`
	FallbackChain    []string `json:"fallback_chain"`
	AvailableModels  []string `json:"available_models"`
	AvailableEfforts []string `json:"available_efforts"`
}

type routingState struct {
	mu              sync.RWMutex
	defaultModel    string
	reasoningEffort string
}

func defaultRoutingState() routingState {
	return routingState{
		defaultModel:    ModelFlash36,
		reasoningEffort: "medium",
	}
}

// GetRoutingConfig returns a snapshot of the current routing and fallback configuration.
func (h *Handler) GetRoutingConfig() RoutingConfig {
	h.routing.mu.RLock()
	model := h.routing.defaultModel
	effort := h.routing.reasoningEffort
	h.routing.mu.RUnlock()

	if model == "" {
		model = ModelFlash36
	}
	return RoutingConfig{
		DefaultModel:     model,
		ReasoningEffort:  effort,
		FallbackChain:    FallbackChain(model),
		AvailableModels:  append([]string(nil), PrimaryModels...),
		AvailableEfforts: append([]string(nil), SupportedEfforts...),
	}
}

// SetRoutingConfig updates the active starting model and/or reasoning effort.
// Empty strings keep the existing value for that field unless explicitly cleared via valid input.
func (h *Handler) SetRoutingConfig(defaultModel, reasoningEffort string) RoutingConfig {
	h.routing.mu.Lock()
	if m := strings.TrimSpace(defaultModel); m != "" {
		m = strings.TrimPrefix(m, "models/")
		parsed, parsedEffort := ParseModelAndEffort(m)
		if IsKnownPrimaryModel(parsed) {
			h.routing.defaultModel = parsed
			if parsedEffort != "" && strings.TrimSpace(reasoningEffort) == "" {
				h.routing.reasoningEffort = parsedEffort
			}
		}
	}
	if strings.TrimSpace(reasoningEffort) != "" {
		if norm, ok := NormalizeReasoningEffort(reasoningEffort); ok {
			h.routing.reasoningEffort = norm
		}
	}
	model := h.routing.defaultModel
	effort := h.routing.reasoningEffort
	h.routing.mu.Unlock()

	if model == "" {
		model = ModelFlash36
	}
	return RoutingConfig{
		DefaultModel:     model,
		ReasoningEffort:  effort,
		FallbackChain:    FallbackChain(model),
		AvailableModels:  append([]string(nil), PrimaryModels...),
		AvailableEfforts: append([]string(nil), SupportedEfforts...),
	}
}

// IsKnownPrimaryModel reports whether model is one of the primary configured families.
func IsKnownPrimaryModel(model string) bool {
	_, ok := fallbackChains[model]
	return ok
}

// FallbackChain returns the ordered, cycle-free fallback chain starting at startModel.
// - gemini-helium -> [gemini-helium, gemini-4-hydrogen, gemini-3.8-flash, gemini-3.6-flash]
// - gemini-4-hydrogen -> [gemini-4-hydrogen, gemini-3.8-flash, gemini-3.6-flash]
// - gemini-3.8-flash -> [gemini-3.8-flash, gemini-3.6-flash]
// - gemini-3.6-flash -> [gemini-3.6-flash]
// Any other model returns a single-element slice containing itself.
func FallbackChain(startModel string) []string {
	startModel = strings.TrimPrefix(strings.TrimSpace(startModel), "models/")
	base, _ := ParseModelAndEffort(startModel)
	if chain, ok := fallbackChains[base]; ok {
		cp := make([]string, len(chain))
		copy(cp, chain)
		return cp
	}
	if base == "" {
		return []string{ModelFlash36}
	}
	return []string{base}
}

// ModelAtFallbackStep returns the model at step index in startModel's fallback chain,
// clamping to the last model so it never loops or panics.
func ModelAtFallbackStep(startModel string, step int) string {
	chain := FallbackChain(startModel)
	if step <= 0 {
		return chain[0]
	}
	if step >= len(chain) {
		return chain[len(chain)-1]
	}
	return chain[step]
}

// NormalizeReasoningEffort normalizes effort values to "low", "medium", or "high".
func NormalizeReasoningEffort(raw string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "low", "minimal":
		return "low", true
	case "medium", "med", "default", "balanced":
		return "medium", true
	case "high", "max", "deep":
		return "high", true
	default:
		return "", false
	}
}

// modelAliases maps friendly/shorthand model IDs to their canonical upstream Gemini model IDs.
var modelAliases = map[string]string{
	"gemini-hydrogen": ModelHydrogen,
}

// CanonicalizeModel normalizes shorthand model aliases (such as "gemini-hydrogen" -> "gemini-4-hydrogen")
// while stripping any leading "models/" prefix.
func CanonicalizeModel(raw string) string {
	s := strings.TrimPrefix(strings.TrimSpace(raw), "models/")
	if canon, ok := modelAliases[strings.ToLower(s)]; ok {
		return canon
	}
	return s
}

// ParseModelAndEffort splits an optional "-low"/"-medium"/"-high" or ":low"/":medium"/":high"
// suffix from a model ID and canonicalizes known aliases.
// For example, "gemini-helium-high" -> ("gemini-helium", "high"),
// "gemini-hydrogen" -> ("gemini-4-hydrogen", ""),
// "gemini-hydrogen-high" -> ("gemini-4-hydrogen", "high").
func ParseModelAndEffort(raw string) (string, string) {
	s := strings.TrimPrefix(strings.TrimSpace(raw), "models/")
	if s == "" {
		return "", ""
	}
	if canon, ok := modelAliases[strings.ToLower(s)]; ok {
		return canon, ""
	}
	for _, sep := range []string{":", "-"} {
		idx := strings.LastIndex(s, sep)
		if idx <= 0 {
			continue
		}
		candidateModel := CanonicalizeModel(s[:idx])
		candidateEffort := s[idx+1:]
		if norm, ok := NormalizeReasoningEffort(candidateEffort); ok {
			if _, known := fallbackChains[candidateModel]; known {
				return candidateModel, norm
			}
			switch candidateModel {
			case "gemini-4-helium", "gemini-3-flash-preview", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite":
				return candidateModel, norm
			}
		}
	}
	return CanonicalizeModel(s), ""
}

// ResolveEffortFromHeader reads an explicit reasoning effort from request headers.
func ResolveEffortFromHeader(h http.Header) string {
	if h == nil {
		return ""
	}
	for _, key := range []string{"X-Reasoning-Effort", "X-Thinking-Level"} {
		if norm, ok := NormalizeReasoningEffort(h.Get(key)); ok {
			return norm
		}
	}
	return ""
}

// MapReasoningForModel returns the effective reasoning effort supported by model
// and the upstream Gemini generationConfig.thinkingConfig payload.
// If the model does not support thinking config, it returns ("", nil) to avoid 400 Bad Request.
func MapReasoningForModel(model, effort string) (string, map[string]any) {
	norm, ok := NormalizeReasoningEffort(effort)
	if !ok {
		return "", nil
	}
	base, _ := ParseModelAndEffort(model)

	switch base {
	case ModelHelium, "gemini-4-helium", ModelHydrogen, ModelFlash38, ModelFlash36, "gemini-3-flash-preview":
		return norm, map[string]any{
			"thinkingLevel": strings.ToUpper(norm),
		}
	case "gemini-3.5-flash-lite", "gemini-3.1-flash-lite":
		// Lite models use token budgets; softly map high -> medium budget to prevent 400s.
		budget := 1024
		mapped := "low"
		switch norm {
		case "low":
			budget = 1024
			mapped = "low"
		case "medium", "high":
			budget = 4096
			mapped = "medium"
		}
		return mapped, map[string]any{
			"thinkingBudget": budget,
		}
	default:
		// Unknown models: do not inject unsupported thinkingConfig fields.
		return "", nil
	}
}

// ApplyReasoningToGeminiBody safely sets or removes generationConfig.thinkingConfig
// according to the target model's capabilities.
// When override is false and the body already contains thinkingConfig, it leaves it as-is.
func ApplyReasoningToGeminiBody(body []byte, model, effort string, override bool) []byte {
	if len(body) == 0 || effort == "" {
		return body
	}
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil {
		return body
	}

	genCfg, _ := payload["generationConfig"].(map[string]any)
	if !override && genCfg != nil {
		if _, hasThinking := genCfg["thinkingConfig"]; hasThinking {
			return body
		}
	}

	_, thinkingCfg := MapReasoningForModel(model, effort)
	if thinkingCfg == nil {
		if override && genCfg != nil {
			delete(genCfg, "thinkingConfig")
			if len(genCfg) == 0 {
				delete(payload, "generationConfig")
			}
			if out, err := json.Marshal(payload); err == nil {
				return out
			}
		}
		return body
	}

	if genCfg == nil {
		genCfg = make(map[string]any)
		payload["generationConfig"] = genCfg
	}
	if prevThinking, ok := genCfg["thinkingConfig"].(map[string]any); ok {
		if inc, hasInc := prevThinking["includeThoughts"]; hasInc {
			if _, exists := thinkingCfg["includeThoughts"]; !exists {
				merged := make(map[string]any, len(thinkingCfg)+1)
				for k, v := range thinkingCfg {
					merged[k] = v
				}
				merged["includeThoughts"] = inc
				thinkingCfg = merged
			}
		}
	}
	genCfg["thinkingConfig"] = thinkingCfg

	out, err := json.Marshal(payload)
	if err != nil {
		return body
	}
	return out
}
