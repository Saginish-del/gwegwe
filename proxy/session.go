package proxy

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"strings"

	"gemini-router/pool"
)

// extractExplicitSessionID reads an explicit session identifier from common request headers.
func extractExplicitSessionID(h http.Header) string {
	for _, key := range []string{"X-Session-Id", "X-Conversation-Id", "X-Agent-Id"} {
		if v := strings.TrimSpace(h.Get(key)); v != "" {
			return v
		}
	}
	return ""
}

// isGeminiPinAllowed returns true only for POST generation calls (not countTokens or GET).
func isGeminiPinAllowed(method, path string) bool {
	if method != http.MethodPost {
		return false
	}
	if strings.Contains(path, ":countTokens") {
		return false
	}
	return strings.Contains(path, ":generateContent") || strings.Contains(path, ":streamGenerateContent")
}

// extractSessionHintFromGemini extracts a SessionHint from a native /v1beta/* request.
// Malformed or incomplete JSON never fails the request; it simply returns a hint without hashes.
func extractSessionHintFromGemini(method, path string, headers http.Header, body []byte) pool.SessionHint {
	hint := pool.SessionHint{
		ExplicitID: extractExplicitSessionID(headers),
		PinAllowed: isGeminiPinAllowed(method, path),
	}
	if len(body) == 0 {
		return hint
	}

	var parsed struct {
		SystemInstruction *geminiContent  `json:"systemInstruction"`
		SystemInstSnake   *geminiContent  `json:"system_instruction"`
		Contents          []geminiContent `json:"contents"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return hint
	}

	hint.MsgCount = len(parsed.Contents)

	sysText := ""
	if parsed.SystemInstruction != nil {
		sysText = joinGeminiPartsText(parsed.SystemInstruction.Parts)
	} else if parsed.SystemInstSnake != nil {
		sysText = joinGeminiPartsText(parsed.SystemInstSnake.Parts)
	}

	firstUserText := ""
	firstModelText := ""
	foundUser := false

	for _, c := range parsed.Contents {
		role := strings.ToLower(strings.TrimSpace(c.Role))
		text := joinGeminiPartsText(c.Parts)
		if !foundUser && (role == "" || role == "user") {
			firstUserText = text
			foundUser = true
			continue
		}
		if foundUser && firstModelText == "" && role == "model" {
			if fp := geminiModelTurnFingerprint(c.Parts); fp != "" {
				firstModelText = fp
				break
			}
		}
	}

	if foundUser && (sysText != "" || firstUserText != "") {
		hint.Turn1Hash = sha256Hex(sysText + "\x00" + firstUserText)
		hint.Label = pool.SanitizeLeaseLabel(firstUserText)
	}
	if firstModelText != "" {
		hint.Turn2Hash = sha256Hex(firstModelText)
	}

	return hint
}

// extractSessionHintFromOpenAI extracts a SessionHint from an OpenAI-compatible chat request.
func extractSessionHintFromOpenAI(headers http.Header, req openAIChatRequest) pool.SessionHint {
	hint := pool.SessionHint{
		ExplicitID: extractExplicitSessionID(headers),
		PinAllowed: true,
		MsgCount:   len(req.Messages),
	}

	var sysBuilder strings.Builder
	firstUserText := ""
	firstModelText := ""
	foundUser := false

	for _, msg := range req.Messages {
		role := strings.ToLower(strings.TrimSpace(msg.Role))
		text := joinGeminiPartsText(parseOpenAIContent(msg.Content))
		switch role {
		case "system", "developer":
			if text != "" {
				if sysBuilder.Len() > 0 {
					sysBuilder.WriteByte('\n')
				}
				sysBuilder.WriteString(text)
			}
		case "assistant":
			if foundUser && firstModelText == "" {
				if fp := openAIAssistantTurnFingerprint(msg); fp != "" {
					firstModelText = fp
				}
			}
		default:
			if !foundUser {
				firstUserText = text
				foundUser = true
			}
		}
	}

	sysText := sysBuilder.String()
	if foundUser && (sysText != "" || firstUserText != "") {
		hint.Turn1Hash = sha256Hex(sysText + "\x00" + firstUserText)
		hint.Label = pool.SanitizeLeaseLabel(firstUserText)
	}
	if firstModelText != "" {
		hint.Turn2Hash = sha256Hex(firstModelText)
	}

	return hint
}

func joinGeminiPartsText(parts []geminiPart) string {
	if len(parts) == 0 {
		return ""
	}
	var sb strings.Builder
	for _, p := range parts {
		if p.Text != "" {
			sb.WriteString(p.Text)
		}
	}
	return sb.String()
}

func geminiModelTurnFingerprint(parts []geminiPart) string {
	if len(parts) == 0 {
		return ""
	}
	var sb strings.Builder
	for _, p := range parts {
		if p.Thought {
			continue
		}
		if p.Text != "" {
			sb.WriteString(p.Text)
		}
		if p.FunctionCall != nil && p.FunctionCall.Name != "" {
			sb.WriteString("\x00fc:")
			sb.WriteString(p.FunctionCall.Name)
			sb.WriteByte('(')
			if len(p.FunctionCall.Args) > 0 {
				if b, err := json.Marshal(p.FunctionCall.Args); err == nil {
					sb.Write(b)
				}
			} else {
				sb.WriteString("{}")
			}
			sb.WriteByte(')')
		}
	}
	return sb.String()
}

func openAIAssistantTurnFingerprint(msg openAIMessage) string {
	var sb strings.Builder
	if text := joinGeminiPartsText(parseOpenAIContent(msg.Content)); text != "" {
		sb.WriteString(text)
	}
	for _, tc := range msg.ToolCalls {
		if tc.Function.Name == "" && tc.Function.Arguments == "" {
			continue
		}
		sb.WriteString("\x00fc:")
		sb.WriteString(tc.Function.Name)
		sb.WriteByte('(')
		sb.WriteString(strings.TrimSpace(tc.Function.Arguments))
		sb.WriteByte(')')
	}
	return sb.String()
}

func sha256Hex(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}
