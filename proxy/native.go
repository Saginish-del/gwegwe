package proxy

import (
	"bytes"
	"errors"
	"io"
	"net/http"
	"strings"

	"gemini-router/pool"
)

const maxRequestBodyBytes = 32 << 20 // 32 MiB

// ServeNative handles /v1beta/* requests for Zed and official Google Gemini SDKs.
func (h *Handler) ServeNative(w http.ResponseWriter, r *http.Request) {
	var bodyBytes []byte
	if r.Body != nil {
		var err error
		r.Body = http.MaxBytesReader(w, r.Body, maxRequestBodyBytes)
		bodyBytes, err = io.ReadAll(r.Body)
		r.Body.Close()
		if err != nil {
			var maxBytesErr *http.MaxBytesError
			if errors.As(err, &maxBytesErr) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "request body exceeds 32 MiB limit")
				return
			}
			writeJSONError(w, http.StatusBadRequest, "failed to read request body: "+err.Error())
			return
		}
	}

	q := r.URL.Query()
	q.Del("key")
	targetURL := geminiBaseURL + r.URL.Path
	if encoded := q.Encode(); encoded != "" {
		targetURL += "?" + encoded
	}

	// Extract model name from path for logging
	modelName := parseModelFromPath(r.URL.Path)
	if modelName == "" {
		modelName = "gemini-flash"
	}

	hint := extractSessionHintFromGemini(r.Method, r.URL.Path, r.Header, bodyBytes)

	resp, _, release, err := h.doWithRetrySession(r.Context(), modelName, hint, func(slot *pool.Slot) (*http.Request, error) {
		var bodyReader io.Reader
		if len(bodyBytes) > 0 {
			bodyReader = bytes.NewReader(bodyBytes)
		}
		req, err := http.NewRequestWithContext(r.Context(), r.Method, targetURL, bodyReader)
		if err != nil {
			return nil, err
		}
		copyRequestHeaders(req.Header, r.Header)
		req.Header.Set("x-goog-api-key", slot.Key)
		return req, nil
	})
	if err != nil {
		writePoolExhaustedError(w, err)
		return
	}
	defer release()
	defer resp.Body.Close()

	copyResponseHeaders(w.Header(), resp.Header)
	w.WriteHeader(resp.StatusCode)

	streamBody(w, resp.Body)
}

func streamBody(w http.ResponseWriter, src io.Reader) {
	flusher, canFlush := w.(http.Flusher)
	if canFlush {
		flusher.Flush()
	}

	buf := make([]byte, 32*1024)
	for {
		n, err := src.Read(buf)
		if n > 0 {
			if _, wErr := w.Write(buf[:n]); wErr != nil {
				return
			}
			if canFlush {
				flusher.Flush()
			}
		}
		if err != nil {
			return
		}
	}
}

func copyRequestHeaders(dst, src http.Header) {
	for k, vals := range src {
		lk := strings.ToLower(k)
		if isHopByHop(lk) || lk == "host" || lk == "x-goog-api-key" || lk == "authorization" || lk == "content-length" {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func copyResponseHeaders(dst, src http.Header) {
	for k, vals := range src {
		lk := strings.ToLower(k)
		if isHopByHop(lk) || lk == "content-length" {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func isHopByHop(lowerKey string) bool {
	switch lowerKey {
	case "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
		"te", "trailers", "transfer-encoding", "upgrade":
		return true
	default:
		return false
	}
}
