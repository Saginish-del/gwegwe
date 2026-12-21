package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"io"
	"log"
	"mime"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"runtime"
	"strings"
	"syscall"
	"time"

	"gemini-router/orchestrator"
	"gemini-router/pool"
	"gemini-router/proxy"
	"gemini-router/zed"
)

//go:embed web/index.html
var indexHTML []byte

//go:embed web/orchestrator.html
var orchestratorHTML []byte

var (
	listenAddr = getListenAddr()
	baseURL    = "http://" + listenAddr
)

func getListenAddr() string {
	port := os.Getenv("PORT")
	if port == "" {
		port = "4000"
	}
	return "127.0.0.1:" + port
}

func main() {
	p, err := pool.NewPool("keys.txt", "proxies.txt")
	if err != nil {
		log.Fatalf("failed to initialize pool: %v", err)
	}

	proxyHandler := proxy.NewHandler(p)
	orchManager := orchestrator.NewManager(p)

	mux := http.NewServeMux()

	// Orchestrator UI & API
	orchManager.RegisterRoutes(mux, orchestratorHTML)

	// Web UI
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(indexHTML)
	})

	// Dashboard API
	mux.HandleFunc("/api/stats", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		writeAPIJSON(w, http.StatusOK, p.Stats())
	})

	mux.HandleFunc("/api/sessions/release", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var req struct {
			SlotIndex *int   `json:"slot_index"`
			SessionID string `json:"session_id"`
		}
		if r.Body != nil {
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
				writeAPIError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
				return
			}
		}

		released := 0
		switch {
		case req.SlotIndex != nil:
			if p.ReleaseLeaseBySlot(*req.SlotIndex) {
				released = 1
			}
		case req.SessionID != "":
			if p.ReleaseLeaseBySession(req.SessionID) {
				released = 1
			}
		default:
			released = p.ReleaseAllIdleLeases()
		}

		writeAPIJSON(w, http.StatusOK, map[string]any{
			"released": released,
			"stats":    p.Stats(),
		})
	})

	mux.HandleFunc("/api/pool", func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodGet:
			keysRaw, proxiesRaw, err := p.GetRawFiles()
			if err != nil {
				writeAPIError(w, http.StatusInternalServerError, err.Error())
				return
			}
			writeAPIJSON(w, http.StatusOK, map[string]string{
				"keys":    keysRaw,
				"proxies": proxiesRaw,
			})
		case http.MethodPost:
			var req struct {
				Keys    string `json:"keys"`
				Proxies string `json:"proxies"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				writeAPIError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
				return
			}
			if err := p.SaveAndReload(req.Keys, req.Proxies); err != nil {
				writeAPIError(w, http.StatusBadRequest, err.Error())
				return
			}
			writeAPIJSON(w, http.StatusOK, p.Stats())
		default:
			writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed")
		}
	})

	mux.HandleFunc("/api/check", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		summary := p.CheckAll(r.Context())
		writeAPIJSON(w, http.StatusOK, summary)
	})

	mux.HandleFunc("/api/reset-bans", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		cleared := p.ResetBans()
		writeAPIJSON(w, http.StatusOK, map[string]any{
			"ok":      true,
			"cleared": cleared,
			"reset":   cleared,
			"stats":   p.Stats(),
		})
	})

	mux.HandleFunc("/api/routing", func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodGet:
			writeAPIJSON(w, http.StatusOK, proxyHandler.GetRoutingConfig())
		case http.MethodPost:
			var req struct {
				DefaultModel    string `json:"default_model"`
				ReasoningEffort string `json:"reasoning_effort"`
			}
			if r.Body != nil {
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
					writeAPIError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
					return
				}
			}
			cfg := proxyHandler.SetRoutingConfig(req.DefaultModel, req.ReasoningEffort)
			writeAPIJSON(w, http.StatusOK, cfg)
		default:
			writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed")
		}
	})

	mux.HandleFunc("/api/zed", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		res, err := zed.Configure(baseURL)
		if err != nil {
			writeAPIError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeAPIJSON(w, http.StatusOK, res)
	})

	// Native Google Gemini API proxy (/v1beta/*)
	mux.HandleFunc("/v1beta/", proxyHandler.ServeNative)

	// OpenAI-compatible adapter (/v1/models, /v1/chat/completions)
	mux.HandleFunc("/v1/models", proxyHandler.ServeModels)
	mux.HandleFunc("/v1/chat/completions", proxyHandler.ServeChatCompletions)

	ln, err := net.Listen("tcp", listenAddr)
	if err != nil {
		log.Fatalf("failed to listen on %s: %v", listenAddr, err)
	}

	_, port, err := net.SplitHostPort(listenAddr)
	if err != nil || port == "" {
		port = "4000"
	}

	srv := &http.Server{
		Handler:           apiSecurityMiddleware(mux, port),
		ReadHeaderTimeout: 15 * time.Second,
		IdleTimeout:       120 * time.Second,
		WriteTimeout:      0, // Disabled: infinite wait allowed for long retries/streams
	}

	log.Printf("gemini-router listening on %s", baseURL)

	if runtime.GOOS == "windows" {
		go openWindowsUI(baseURL)
	}

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)

	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatalf("server error: %v", err)
		}
	}()

	<-stop
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
}

func openWindowsUI(targetURL string) {
	edgeArgs := []string{"--app=" + targetURL, "--window-size=480,680"}
	edgeCandidates := []string{
		"msedge",
		`C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`,
		`C:\Program Files\Microsoft\Edge\Application\msedge.exe`,
	}

	for _, bin := range edgeCandidates {
		if path, err := exec.LookPath(bin); err == nil {
			cmd := exec.Command(path, edgeArgs...)
			if err := cmd.Start(); err == nil {
				return
			}
		}
	}

	// Fallback to the default Windows browser.
	_ = exec.Command("rundll32", "url.dll,FileProtocolHandler", targetURL).Start()
}

const maxAPIBodyBytes = 4 << 20 // 4 MiB

func apiSecurityMiddleware(next http.Handler, port string) http.Handler {
	allowedHosts := map[string]bool{
		"127.0.0.1:" + port: true,
		"localhost:" + port: true,
	}
	allowedOrigins := map[string]bool{
		"http://127.0.0.1:" + port: true,
		"http://localhost:" + port: true,
	}

	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/") {
			host := strings.ToLower(strings.TrimSpace(r.Host))
			if !allowedHosts[host] {
				writeAPIError(w, http.StatusForbidden, "forbidden host")
				return
			}

			if origin := strings.TrimSpace(r.Header.Get("Origin")); origin != "" {
				if !allowedOrigins[strings.ToLower(origin)] {
					writeAPIError(w, http.StatusForbidden, "forbidden origin")
					return
				}
			}

			if r.Method == http.MethodPost && r.ContentLength > 0 {
				mediaType, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
				if err != nil || mediaType != "application/json" {
					writeAPIError(w, http.StatusUnsupportedMediaType, "Content-Type must be application/json")
					return
				}
			}

			if r.Body != nil {
				r.Body = http.MaxBytesReader(w, r.Body, maxAPIBodyBytes)
			}
		}

		next.ServeHTTP(w, r)
	})
}

func writeAPIJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeAPIError(w http.ResponseWriter, status int, msg string) {
	writeAPIJSON(w, status, map[string]string{"error": msg})
}
