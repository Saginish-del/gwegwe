package proxy

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"gemini-router/pool"
)

type openAIChatRequest struct {
	Model           string                `json:"model"`
	Messages        []openAIMessage       `json:"messages"`
	Stream          bool                  `json:"stream"`
	StreamOptions   *openAIStreamOptions  `json:"stream_options,omitempty"`
	Temperature     *float64              `json:"temperature,omitempty"`
	TopP            *float64              `json:"top_p,omitempty"`
	MaxTokens       *int                  `json:"max_tokens,omitempty"`
	Stop            json.RawMessage       `json:"stop,omitempty"`
	Tools           []openAITool          `json:"tools,omitempty"`
	ToolChoice      json.RawMessage       `json:"tool_choice,omitempty"`
	ResponseFormat  *openAIResponseFormat `json:"response_format,omitempty"`
	ReasoningEffort string                `json:"reasoning_effort,omitempty"`
}

type openAIStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type openAIResponseFormat struct {
	Type string `json:"type"`
}

type openAITool struct {
	Type     string             `json:"type"`
	Function openAIToolFunction `json:"function"`
}

type openAIToolFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type openAIToolCall struct {
	ID       string                 `json:"id,omitempty"`
	Type     string                 `json:"type,omitempty"`
	Function openAIToolCallFunction `json:"function"`
}

type openAIToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type openAIMessage struct {
	Role       string           `json:"role"`
	Content    json.RawMessage  `json:"content"`
	Name       string           `json:"name,omitempty"`
	ToolCalls  []openAIToolCall `json:"tool_calls,omitempty"`
	ToolCallID string           `json:"tool_call_id,omitempty"`
}

type openAIContentPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	ImageURL *struct {
		URL string `json:"url"`
	} `json:"image_url,omitempty"`
}

type geminiRequest struct {
	SystemInstruction *geminiContent    `json:"systemInstruction,omitempty"`
	Contents          []geminiContent   `json:"contents"`
	Tools             []geminiTool      `json:"tools,omitempty"`
	ToolConfig        *geminiToolConfig `json:"toolConfig,omitempty"`
	GenerationConfig  *geminiGenConfig  `json:"generationConfig,omitempty"`
}

type geminiTool struct {
	FunctionDeclarations []geminiFunctionDeclaration `json:"functionDeclarations,omitempty"`
}

type geminiFunctionDeclaration struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type geminiToolConfig struct {
	FunctionCallingConfig *geminiFunctionCallingConfig `json:"functionCallingConfig,omitempty"`
}

type geminiFunctionCallingConfig struct {
	Mode                 string   `json:"mode,omitempty"`
	AllowedFunctionNames []string `json:"allowedFunctionNames,omitempty"`
}

type geminiContent struct {
	Role  string       `json:"role,omitempty"`
	Parts []geminiPart `json:"parts"`
}

type geminiPart struct {
	Text             string                  `json:"text,omitempty"`
	Thought          bool                    `json:"thought,omitempty"`
	InlineData       *geminiInlineData       `json:"inlineData,omitempty"`
	FunctionCall     *geminiFunctionCall     `json:"functionCall,omitempty"`
	FunctionResponse *geminiFunctionResponse `json:"functionResponse,omitempty"`
}

type geminiFunctionCall struct {
	Name string         `json:"name"`
	Args map[string]any `json:"args,omitempty"`
}

type geminiFunctionResponse struct {
	Name     string         `json:"name"`
	Response map[string]any `json:"response"`
}

type geminiInlineData struct {
	MimeType string `json:"mimeType"`
	Data     string `json:"data"`
}

type geminiGenConfig struct {
	Temperature      *float64       `json:"temperature,omitempty"`
	TopP             *float64       `json:"topP,omitempty"`
	MaxOutputTokens  *int           `json:"maxOutputTokens,omitempty"`
	StopSequences    []string       `json:"stopSequences,omitempty"`
	ResponseMimeType string         `json:"responseMimeType,omitempty"`
	ThinkingConfig   map[string]any `json:"thinkingConfig,omitempty"`
}

type geminiUsageMetadata struct {
	PromptTokenCount     int `json:"promptTokenCount"`
	CandidatesTokenCount int `json:"candidatesTokenCount"`
	TotalTokenCount      int `json:"totalTokenCount"`
}

type geminiResponse struct {
	Candidates []struct {
		Content struct {
			Parts []struct {
				Text         string              `json:"text"`
				Thought      bool                `json:"thought,omitempty"`
				FunctionCall *geminiFunctionCall `json:"functionCall,omitempty"`
			} `json:"parts"`
		} `json:"content"`
		FinishReason string `json:"finishReason"`
	} `json:"candidates"`
	UsageMetadata *geminiUsageMetadata `json:"usageMetadata,omitempty"`
}

var defaultModels = []string{
	"gemini-helium",
	"gemini-4-hydrogen",
	"gemini-3.8-flash",
	"gemini-3.6-flash",
	"gemini-3-flash-preview",
	"gemini-3.5-flash-lite",
}

// ServeModels handles GET /v1/models in OpenAI-compatible format.
func (h *Handler) ServeModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	targetURL := geminiBaseURL + "/v1beta/models"
	resp, _, release, err := h.doWithRetry(r.Context(), "models", func(slot *pool.Slot) (*http.Request, error) {
		req, err := http.NewRequestWithContext(r.Context(), http.MethodGet, targetURL, nil)
		if err != nil {
			return nil, err
		}
		req.Header.Set("x-goog-api-key", slot.Key)
		return req, nil
	})
	if err != nil {
		// Return fallback model list if pool has no keys yet.
		writeFallbackModels(w)
		return
	}
	defer release()
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		writeFallbackModels(w)
		return
	}

	var geminiModels struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&geminiModels); err != nil {
		writeFallbackModels(w)
		return
	}

	type modelItem struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Created int64  `json:"created"`
		OwnedBy string `json:"owned_by"`
	}

	seen := make(map[string]bool, len(defaultModels)+len(geminiModels.Models))
	items := make([]modelItem, 0, len(defaultModels)+len(geminiModels.Models))

	for _, id := range defaultModels {
		seen[id] = true
		items = append(items, modelItem{
			ID:      id,
			Object:  "model",
			Created: 1700000000,
			OwnedBy: "google",
		})
	}
	for _, m := range geminiModels.Models {
		id := strings.TrimPrefix(m.Name, "models/")
		if !strings.Contains(id, "gemini") || seen[id] {
			continue
		}
		seen[id] = true
		items = append(items, modelItem{
			ID:      id,
			Object:  "model",
			Created: 1700000000,
			OwnedBy: "google",
		})
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   items,
	})
}

func writeFallbackModels(w http.ResponseWriter) {
	items := make([]map[string]any, 0, len(defaultModels))
	for _, id := range defaultModels {
		items = append(items, map[string]any{
			"id":       id,
			"object":   "model",
			"created":  1700000000,
			"owned_by": "google",
		})
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data":   items,
	})
}

// ServeChatCompletions handles POST /v1/chat/completions in OpenAI-compatible format.
func (h *Handler) ServeChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, maxRequestBodyBytes)
	var reqBody openAIChatRequest
	if err := json.NewDecoder(r.Body).Decode(&reqBody); err != nil {
		var maxBytesErr *http.MaxBytesError
		if errors.As(err, &maxBytesErr) {
			writeJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds 32 MiB limit")
			return
		}
		writeJSONError(w, http.StatusBadRequest, "invalid OpenAI JSON payload: "+err.Error())
		return
	}

	cfg := h.GetRoutingConfig()
	rawModel := strings.TrimPrefix(strings.TrimSpace(reqBody.Model), "models/")
	model, modelEffort := ParseModelAndEffort(rawModel)
	if model == "" {
		model = cfg.DefaultModel
	} else if model == "router-auto" {
		model = resolveAutoModel(reqBody)
	}

	effort := ""
	if norm, ok := NormalizeReasoningEffort(reqBody.ReasoningEffort); ok {
		effort = norm
	} else if hdrEff := ResolveEffortFromHeader(r.Header); hdrEff != "" {
		effort = hdrEff
	} else if modelEffort != "" {
		effort = modelEffort
	} else {
		effort = cfg.ReasoningEffort
	}

	gemReq := convertOpenAIToGemini(reqBody)
	if effort != "" {
		if _, thinkingCfg := MapReasoningForModel(model, effort); thinkingCfg != nil {
			if gemReq.GenerationConfig == nil {
				gemReq.GenerationConfig = &geminiGenConfig{}
			}
			gemReq.GenerationConfig.ThinkingConfig = thinkingCfg
		}
	}
	gemBytes, err := json.Marshal(gemReq)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "failed to marshal Gemini payload: "+err.Error())
		return
	}

	action := "generateContent"
	if reqBody.Stream {
		action = "streamGenerateContent?alt=sse"
	}
	targetURL := fmt.Sprintf("%s/v1beta/models/%s:%s", geminiBaseURL, model, action)

	hint := extractSessionHintFromOpenAI(r.Header, reqBody)

	resp, slot, release, err := h.doWithRetrySession(r.Context(), model, hint, func(slot *pool.Slot) (*http.Request, error) {
		req, err := http.NewRequestWithContext(r.Context(), http.MethodPost, targetURL, bytes.NewReader(gemBytes))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		if effort != "" {
			req.Header.Set("X-Reasoning-Effort", effort)
		}
		req.Header.Set("x-goog-api-key", slot.Key)
		return req, nil
	})
	if err != nil {
		writePoolExhaustedError(w, err)
		return
	}
	defer release()
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
		writeJSONError(w, resp.StatusCode, string(errBytes))
		return
	}

	if resp.Request != nil && resp.Request.URL != nil {
		if m := parseModelFromPath(resp.Request.URL.Path); m != "" {
			model = m
		}
	}

	includeUsage := reqBody.StreamOptions != nil && reqBody.StreamOptions.IncludeUsage
	if reqBody.Stream {
		h.streamGeminiAsOpenAIWithSlot(w, resp.Body, slot, model, includeUsage)
		return
	}

	h.writeGeminiAsOpenAI(w, resp.Body, model)
}

func resolveAutoModel(req openAIChatRequest) string {
	if len(req.Tools) > 0 || len(req.Messages) > 6 {
		return "gemini-3.6-flash"
	}
	totalChars := 0
	for _, msg := range req.Messages {
		totalChars += len(msg.Content)
	}
	if totalChars > 4000 {
		return "gemini-3.6-flash"
	}
	return "gemini-3.5-flash-lite"
}

func convertOpenAIToGemini(req openAIChatRequest) geminiRequest {
	var sysParts []geminiPart
	var contents []geminiContent
	toolCallNames := make(map[string]string)

	for _, msg := range req.Messages {
		role := strings.ToLower(strings.TrimSpace(msg.Role))

		if role == "tool" {
			funcName := msg.Name
			if funcName == "" && msg.ToolCallID != "" {
				funcName = toolCallNames[msg.ToolCallID]
			}
			if funcName == "" {
				funcName = "tool"
			}
			respObj := parseToolResponseObject(msg.Content)
			contents = append(contents, geminiContent{
				Role: "user",
				Parts: []geminiPart{{
					FunctionResponse: &geminiFunctionResponse{
						Name:     funcName,
						Response: respObj,
					},
				}},
			})
			continue
		}

		parts := parseOpenAIContent(msg.Content)

		if role == "assistant" && len(msg.ToolCalls) > 0 {
			for _, tc := range msg.ToolCalls {
				if tc.ID != "" && tc.Function.Name != "" {
					toolCallNames[tc.ID] = tc.Function.Name
				}
				var args map[string]any
				if strings.TrimSpace(tc.Function.Arguments) != "" {
					_ = json.Unmarshal([]byte(tc.Function.Arguments), &args)
				}
				if args == nil {
					args = map[string]any{}
				}
				parts = append(parts, geminiPart{
					FunctionCall: &geminiFunctionCall{
						Name: tc.Function.Name,
						Args: args,
					},
				})
			}
		}

		if len(parts) == 0 {
			continue
		}

		switch role {
		case "system", "developer":
			sysParts = append(sysParts, parts...)
		case "assistant":
			contents = append(contents, geminiContent{
				Role:  "model",
				Parts: parts,
			})
		default:
			contents = append(contents, geminiContent{
				Role:  "user",
				Parts: parts,
			})
		}
	}

	out := geminiRequest{
		Contents: contents,
	}
	if len(sysParts) > 0 {
		out.SystemInstruction = &geminiContent{Parts: sysParts}
	}

	if len(req.Tools) > 0 {
		decls := make([]geminiFunctionDeclaration, 0, len(req.Tools))
		for _, t := range req.Tools {
			if t.Type != "" && t.Type != "function" {
				continue
			}
			if t.Function.Name == "" {
				continue
			}
			decls = append(decls, geminiFunctionDeclaration{
				Name:        t.Function.Name,
				Description: t.Function.Description,
				Parameters:  t.Function.Parameters,
			})
		}
		if len(decls) > 0 {
			out.Tools = []geminiTool{{FunctionDeclarations: decls}}
		}
	}

	if tc := parseToolChoice(req.ToolChoice); tc != nil {
		out.ToolConfig = tc
	}

	var cfg geminiGenConfig
	hasCfg := false
	if req.Temperature != nil {
		cfg.Temperature = req.Temperature
		hasCfg = true
	}
	if req.TopP != nil {
		cfg.TopP = req.TopP
		hasCfg = true
	}
	if req.MaxTokens != nil {
		cfg.MaxOutputTokens = req.MaxTokens
		hasCfg = true
	}
	if len(req.Stop) > 0 && string(req.Stop) != "null" {
		var single string
		if err := json.Unmarshal(req.Stop, &single); err == nil && single != "" {
			cfg.StopSequences = []string{single}
			hasCfg = true
		} else {
			var multi []string
			if err := json.Unmarshal(req.Stop, &multi); err == nil && len(multi) > 0 {
				cfg.StopSequences = multi
				hasCfg = true
			}
		}
	}
	if req.ResponseFormat != nil && req.ResponseFormat.Type == "json_object" {
		cfg.ResponseMimeType = "application/json"
		hasCfg = true
	}
	if hasCfg {
		out.GenerationConfig = &cfg
	}

	return out
}

func parseToolChoice(raw json.RawMessage) *geminiToolConfig {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return nil
	}
	var modeStr string
	if err := json.Unmarshal(raw, &modeStr); err == nil {
		switch strings.ToLower(strings.TrimSpace(modeStr)) {
		case "none":
			return &geminiToolConfig{FunctionCallingConfig: &geminiFunctionCallingConfig{Mode: "NONE"}}
		case "auto":
			return &geminiToolConfig{FunctionCallingConfig: &geminiFunctionCallingConfig{Mode: "AUTO"}}
		case "required":
			return &geminiToolConfig{FunctionCallingConfig: &geminiFunctionCallingConfig{Mode: "ANY"}}
		}
		return nil
	}
	var obj struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(raw, &obj); err == nil && obj.Function.Name != "" {
		return &geminiToolConfig{
			FunctionCallingConfig: &geminiFunctionCallingConfig{
				Mode:                 "ANY",
				AllowedFunctionNames: []string{obj.Function.Name},
			},
		}
	}
	return nil
}

func parseToolResponseObject(raw json.RawMessage) map[string]any {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return map[string]any{"result": ""}
	}
	var str string
	if err := json.Unmarshal(raw, &str); err == nil {
		var obj map[string]any
		if json.Unmarshal([]byte(str), &obj) == nil && obj != nil {
			return obj
		}
		return map[string]any{"result": str}
	}
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err == nil && obj != nil {
		return obj
	}
	return map[string]any{"result": trimmed}
}

func parseOpenAIContent(raw json.RawMessage) []geminiPart {
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}

	var text string
	if err := json.Unmarshal(raw, &text); err == nil {
		if text == "" {
			return nil
		}
		return []geminiPart{{Text: text}}
	}

	var parts []openAIContentPart
	if err := json.Unmarshal(raw, &parts); err != nil {
		return nil
	}

	out := make([]geminiPart, 0, len(parts))
	for _, p := range parts {
		switch p.Type {
		case "text":
			if p.Text != "" {
				out = append(out, geminiPart{Text: p.Text})
			}
		case "image_url":
			if p.ImageURL != nil && strings.HasPrefix(p.ImageURL.URL, "data:") {
				if mimeType, b64, ok := parseDataURL(p.ImageURL.URL); ok {
					out = append(out, geminiPart{
						InlineData: &geminiInlineData{
							MimeType: mimeType,
							Data:     b64,
						},
					})
				}
			}
		}
	}
	return out
}

func parseDataURL(dataURL string) (mimeType, b64Data string, ok bool) {
	rest := strings.TrimPrefix(dataURL, "data:")
	commaIdx := strings.IndexByte(rest, ',')
	if commaIdx < 0 {
		return "", "", false
	}
	meta := rest[:commaIdx]
	b64Data = rest[commaIdx+1:]
	if !strings.Contains(meta, ";base64") {
		return "", "", false
	}
	mimeType = strings.TrimSuffix(meta, ";base64")
	if mimeType == "" {
		mimeType = "image/png"
	}
	return mimeType, b64Data, true
}

func (h *Handler) writeGeminiAsOpenAI(w http.ResponseWriter, body io.Reader, model string) {
	var gemResp geminiResponse
	if err := json.NewDecoder(body).Decode(&gemResp); err != nil {
		writeJSONError(w, http.StatusBadGateway, "failed to decode Gemini response: "+err.Error())
		return
	}

	var textBuilder strings.Builder
	var reasoningBuilder strings.Builder
	var toolCalls []map[string]any
	var finishReason *string

	if len(gemResp.Candidates) > 0 {
		cand := gemResp.Candidates[0]
		for i, p := range cand.Content.Parts {
			if p.FunctionCall != nil {
				argsBytes, _ := json.Marshal(p.FunctionCall.Args)
				if len(argsBytes) == 0 || string(argsBytes) == "null" {
					argsBytes = []byte("{}")
				}
				toolCalls = append(toolCalls, map[string]any{
					"id":   fmt.Sprintf("call_%d_%d", time.Now().UnixNano(), i),
					"type": "function",
					"function": map[string]any{
						"name":      p.FunctionCall.Name,
						"arguments": string(argsBytes),
					},
				})
				continue
			}
			if p.Thought {
				reasoningBuilder.WriteString(p.Text)
			} else {
				textBuilder.WriteString(p.Text)
			}
		}
		if len(toolCalls) > 0 && (cand.FinishReason == "" || cand.FinishReason == "STOP") {
			tcReason := "tool_calls"
			finishReason = &tcReason
		} else if cand.FinishReason != "" {
			mapped := mapFinishReason(cand.FinishReason)
			finishReason = &mapped
		}
	}

	usage := map[string]int{
		"prompt_tokens":     0,
		"completion_tokens": 0,
		"total_tokens":      0,
	}
	if gemResp.UsageMetadata != nil {
		usage["prompt_tokens"] = gemResp.UsageMetadata.PromptTokenCount
		usage["completion_tokens"] = gemResp.UsageMetadata.CandidatesTokenCount
		usage["total_tokens"] = gemResp.UsageMetadata.TotalTokenCount
	}

	msg := map[string]any{
		"role": "assistant",
	}
	if textBuilder.Len() == 0 && len(toolCalls) > 0 {
		msg["content"] = nil
	} else {
		msg["content"] = textBuilder.String()
	}
	if reasoningBuilder.Len() > 0 {
		msg["reasoning_content"] = reasoningBuilder.String()
	}
	if len(toolCalls) > 0 {
		msg["tool_calls"] = toolCalls
	}

	resp := map[string]any{
		"id":      fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano()),
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   model,
		"choices": []map[string]any{
			{
				"index":         0,
				"message":       msg,
				"finish_reason": finishReason,
			},
		},
		"usage": usage,
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

func (h *Handler) streamGeminiAsOpenAI(w http.ResponseWriter, body io.Reader, model string, includeUsage bool) {
	h.streamGeminiAsOpenAIWithSlot(w, body, nil, model, includeUsage)
}

func (h *Handler) streamGeminiAsOpenAIWithSlot(w http.ResponseWriter, body io.Reader, slot *pool.Slot, model string, includeUsage bool) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	flusher, canFlush := w.(http.Flusher)
	if canFlush {
		flusher.Flush()
	}

	idleTimeout := h.streamIdleTimeout()
	src := body
	timedOut := func() bool { return false }
	if closer, ok := body.(io.Closer); ok {
		var touch func()
		var stop func()
		touch, stop, timedOut = watchIdleStream(idleTimeout, closer)
		defer stop()
		src = idleTouchReader{r: body, touch: touch}
	}

	chunkID := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())
	created := time.Now().Unix()
	sentRole := false
	sentFinish := false
	hasToolCalls := false
	toolCallIdx := 0
	var lastUsage *geminiUsageMetadata

	scanner := bufio.NewScanner(src)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" || payload == "[DONE]" {
			continue
		}

		if ibErr, ok := DetectInBandSSEError([]byte(payload)); ok {
			h.applyInBandSSECooldown(slot, model, ibErr)
			errFrame := map[string]any{
				"error": map[string]any{
					"message": ibErr.Message,
					"type":    "upstream_error",
					"code":    ibErr.Code,
					"status":  ibErr.Status,
				},
			}
			if eb, eErr := json.Marshal(errFrame); eErr == nil {
				_, _ = fmt.Fprintf(w, "data: %s\n\n", eb)
			}
			if canFlush {
				flusher.Flush()
			}
			return
		}

		var gemChunk geminiResponse
		if err := json.Unmarshal([]byte(payload), &gemChunk); err != nil {
			continue
		}

		if gemChunk.UsageMetadata != nil {
			lastUsage = gemChunk.UsageMetadata
		}

		if len(gemChunk.Candidates) == 0 {
			continue
		}

		cand := gemChunk.Candidates[0]
		var deltaText strings.Builder
		var deltaReasoning strings.Builder
		var deltaToolCalls []map[string]any
		for _, p := range cand.Content.Parts {
			if p.FunctionCall != nil {
				argsBytes, _ := json.Marshal(p.FunctionCall.Args)
				if len(argsBytes) == 0 || string(argsBytes) == "null" {
					argsBytes = []byte("{}")
				}
				deltaToolCalls = append(deltaToolCalls, map[string]any{
					"index": toolCallIdx,
					"id":    fmt.Sprintf("call_%d_%d", created, toolCallIdx),
					"type":  "function",
					"function": map[string]any{
						"name":      p.FunctionCall.Name,
						"arguments": string(argsBytes),
					},
				})
				toolCallIdx++
				hasToolCalls = true
				continue
			}
			if p.Thought {
				deltaReasoning.WriteString(p.Text)
			} else {
				deltaText.WriteString(p.Text)
			}
		}

		delta := map[string]any{}
		if !sentRole {
			delta["role"] = "assistant"
			sentRole = true
		}
		if deltaReasoning.Len() > 0 {
			delta["reasoning_content"] = deltaReasoning.String()
		}
		if deltaText.Len() > 0 {
			delta["content"] = deltaText.String()
		}
		if len(deltaToolCalls) > 0 {
			delta["tool_calls"] = deltaToolCalls
		}

		var finishReason *string
		if cand.FinishReason != "" {
			mapped := mapFinishReason(cand.FinishReason)
			if hasToolCalls && mapped == "stop" {
				mapped = "tool_calls"
			}
			finishReason = &mapped
			sentFinish = true
		}

		if len(delta) == 0 && finishReason == nil {
			continue
		}

		chunkObj := map[string]any{
			"id":      chunkID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         delta,
					"finish_reason": finishReason,
				},
			},
		}

		b, err := json.Marshal(chunkObj)
		if err != nil {
			continue
		}
		_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		if canFlush {
			flusher.Flush()
		}
	}

	if timedOut() {
		h.applyStreamIdleCooldown(slot, model, idleTimeout)
		if canFlush {
			flusher.Flush()
		}
		return
	}

	if err := scanner.Err(); err != nil {
		if canFlush {
			flusher.Flush()
		}
		return
	}

	if !sentFinish {
		stop := "stop"
		if hasToolCalls {
			stop = "tool_calls"
		}
		finalChunk := map[string]any{
			"id":      chunkID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   model,
			"choices": []map[string]any{
				{
					"index":         0,
					"delta":         map[string]any{},
					"finish_reason": stop,
				},
			},
		}
		if b, err := json.Marshal(finalChunk); err == nil {
			_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		}
	}

	if includeUsage && lastUsage != nil {
		usageChunk := map[string]any{
			"id":      chunkID,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   model,
			"choices": []map[string]any{},
			"usage": map[string]int{
				"prompt_tokens":     lastUsage.PromptTokenCount,
				"completion_tokens": lastUsage.CandidatesTokenCount,
				"total_tokens":      lastUsage.TotalTokenCount,
			},
		}
		if b, err := json.Marshal(usageChunk); err == nil {
			_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		}
	}

	_, _ = io.WriteString(w, "data: [DONE]\n\n")
	if canFlush {
		flusher.Flush()
	}
}

func mapFinishReason(geminiReason string) string {
	switch geminiReason {
	case "STOP":
		return "stop"
	case "MAX_TOKENS":
		return "length"
	case "SAFETY", "RECITATION":
		return "content_filter"
	default:
		return "stop"
	}
}

func parseModelFromPath(path string) string {
	idx := strings.Index(path, "/models/")
	if idx < 0 {
		return ""
	}
	rest := path[idx+len("/models/"):]
	if colonIdx := strings.IndexByte(rest, ':'); colonIdx >= 0 {
		return rest[:colonIdx]
	}
	return rest
}
