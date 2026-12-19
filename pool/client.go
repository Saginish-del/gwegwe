package pool

import (
	"context"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"golang.org/x/net/proxy"
)

const DefaultResponseHeaderTimeout = 2 * time.Minute

func loadResponseHeaderTimeout() time.Duration {
	raw := strings.TrimSpace(os.Getenv("RESPONSE_HEADER_TIMEOUT"))
	if raw == "" {
		return DefaultResponseHeaderTimeout
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d <= 0 {
		log.Printf("[CLIENT] invalid RESPONSE_HEADER_TIMEOUT=%q, falling back to %s", raw, DefaultResponseHeaderTimeout)
		return DefaultResponseHeaderTimeout
	}
	return d
}

// NewHTTPClient creates an *http.Client configured for the given proxy URL.
// If proxyAddr is empty, a direct connection client is returned (forcing IPv4 and Proxy: nil).
// Supported schemes: http://, https://, socks5://, socks5h://.
func NewHTTPClient(proxyAddr string) (*http.Client, error) {
	return newHTTPClient(proxyAddr, loadResponseHeaderTimeout())
}

// NewOrchestratorHTTPClient creates an *http.Client with an extended ResponseHeaderTimeout
// suitable for long-running thinking models in the parallel orchestrator.
// Kept separate from NewHTTPClient so standard proxy timeouts and client_test.go remain unchanged.
func NewOrchestratorHTTPClient(proxyAddr string) (*http.Client, error) {
	return newHTTPClient(proxyAddr, 5*time.Minute)
}

func newHTTPClient(proxyAddr string, responseHeaderTimeout time.Duration) (*http.Client, error) {
	proxyAddr = strings.TrimSpace(proxyAddr)

	transport := &http.Transport{
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          100,
		MaxIdleConnsPerHost:   20,
		IdleConnTimeout:       15 * time.Second,
		TLSHandshakeTimeout:   4 * time.Second,
		ResponseHeaderTimeout: responseHeaderTimeout,
		ExpectContinueTimeout: 1 * time.Second,
	}

	if proxyAddr == "" {
		directDialer := &net.Dialer{
			Timeout:   4 * time.Second,
			KeepAlive: 30 * time.Second,
		}
		transport.DialContext = func(ctx context.Context, _, addr string) (net.Conn, error) {
			return directDialer.DialContext(ctx, "tcp4", addr)
		}
		transport.Proxy = nil
		return &http.Client{Transport: transport}, nil
	}

	u, err := url.Parse(proxyAddr)
	if err != nil {
		return nil, fmt.Errorf("invalid proxy URL %q: %w", proxyAddr, err)
	}

	baseDialer := &net.Dialer{
		Timeout:   4 * time.Second,
		KeepAlive: 30 * time.Second,
	}

	scheme := strings.ToLower(u.Scheme)
	switch scheme {
	case "http", "https":
		transport.DialContext = baseDialer.DialContext
		transport.Proxy = http.ProxyURL(u)
	case "socks5", "socks5h":
		if u.Host == "" {
			return nil, fmt.Errorf("invalid socks5 proxy URL %q: missing host", proxyAddr)
		}
		var auth *proxy.Auth
		if u.User != nil {
			password, _ := u.User.Password()
			auth = &proxy.Auth{
				User:     u.User.Username(),
				Password: password,
			}
		}
		socksDialer, err := proxy.SOCKS5("tcp", u.Host, auth, baseDialer)
		if err != nil {
			return nil, fmt.Errorf("create socks5 dialer for %q: %w", proxyAddr, err)
		}
		if ctxDialer, ok := socksDialer.(proxy.ContextDialer); ok {
			transport.DialContext = ctxDialer.DialContext
		} else {
			transport.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
				return socksDialer.Dial(network, addr)
			}
		}
		transport.Proxy = nil
	default:
		return nil, fmt.Errorf("unsupported proxy scheme %q in %q", u.Scheme, proxyAddr)
	}

	return &http.Client{Transport: transport}, nil
}
