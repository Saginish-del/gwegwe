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

	"golang.org/x/net/http2"
	"golang.org/x/net/proxy"
)

// DefaultResponseHeaderTimeout bounds how long we wait for upstream response headers.
// For non-streaming generateContent on thinking models (gemini-helium, gemini-4-hydrogen)
// Google only sends headers after thinking finishes (~55-90s+), so 3 minutes avoids cutting
// off live thinking responses while HTTP/2 PING health checks detect dead sockets in ~25s.
const DefaultResponseHeaderTimeout = 3 * time.Minute

const (
	// HTTP/2 health check: if no frame is received for h2ReadIdleTimeout, a PING is sent;
	// if it is not answered within h2PingTimeout the connection is closed and in-flight
	// requests fail fast instead of hanging until ResponseHeaderTimeout.
	h2ReadIdleTimeout = 15 * time.Second
	h2PingTimeout     = 10 * time.Second
)

// HasCustomResponseHeaderTimeout reports whether RESPONSE_HEADER_TIMEOUT is explicitly set.
func HasCustomResponseHeaderTimeout() bool {
	raw := strings.TrimSpace(os.Getenv("RESPONSE_HEADER_TIMEOUT"))
	if raw == "" {
		return false
	}
	d, err := time.ParseDuration(raw)
	return err == nil && d > 0
}

// ResponseHeaderTimeout returns the configured response header timeout.
func ResponseHeaderTimeout() time.Duration {
	return loadResponseHeaderTimeout()
}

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
		// The host has no IPv6 route: force IPv4 so dials never stall on AAAA records.
		transport.DialContext = func(ctx context.Context, _, addr string) (net.Conn, error) {
			return directDialer.DialContext(ctx, "tcp4", addr)
		}
		transport.Proxy = nil
		if err := enableHTTP2HealthCheck(transport); err != nil {
			return nil, err
		}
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
	tcp4DialContext := func(ctx context.Context, _, addr string) (net.Conn, error) {
		return baseDialer.DialContext(ctx, "tcp4", addr)
	}

	scheme := strings.ToLower(u.Scheme)
	switch scheme {
	case "http", "https":
		transport.DialContext = tcp4DialContext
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
		socksDialer, err := proxy.SOCKS5("tcp4", u.Host, auth, &tcp4ProxyDialer{d: baseDialer})
		if err != nil {
			return nil, fmt.Errorf("create socks5 dialer for %q: %w", proxyAddr, err)
		}
		if ctxDialer, ok := socksDialer.(proxy.ContextDialer); ok {
			transport.DialContext = func(ctx context.Context, _, addr string) (net.Conn, error) {
				return ctxDialer.DialContext(ctx, "tcp4", addr)
			}
		} else {
			transport.DialContext = func(ctx context.Context, _, addr string) (net.Conn, error) {
				return dialWithContextFallback(ctx, socksDialer, "tcp4", addr)
			}
		}
		transport.Proxy = nil
	default:
		return nil, fmt.Errorf("unsupported proxy scheme %q in %q", u.Scheme, proxyAddr)
	}

	if err := enableHTTP2HealthCheck(transport); err != nil {
		return nil, err
	}
	return &http.Client{Transport: transport}, nil
}

// enableHTTP2HealthCheck wires an explicit HTTP/2 transport (still negotiated via ALPN)
// with PING-based dead connection detection. Without it Go never pings an HTTP/2
// connection, so a silently dropped TCP flow (NAT/VPN/proxy hiccup) blocks every
// request multiplexed on it until ResponseHeaderTimeout fires.
func enableHTTP2HealthCheck(t *http.Transport) error {
	h2, err := http2.ConfigureTransports(t)
	if err != nil {
		return fmt.Errorf("configure http2 transport: %w", err)
	}
	h2.ReadIdleTimeout = h2ReadIdleTimeout
	h2.PingTimeout = h2PingTimeout
	return nil
}

type tcp4ProxyDialer struct {
	d *net.Dialer
}

func (p *tcp4ProxyDialer) Dial(_, addr string) (net.Conn, error) {
	return p.d.Dial("tcp4", addr)
}

func (p *tcp4ProxyDialer) DialContext(ctx context.Context, _, addr string) (net.Conn, error) {
	return p.d.DialContext(ctx, "tcp4", addr)
}

func dialWithContextFallback(ctx context.Context, d proxy.Dialer, network, addr string) (net.Conn, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	type dialRes struct {
		conn net.Conn
		err  error
	}
	ch := make(chan dialRes, 1)
	go func() {
		c, err := d.Dial(network, addr)
		ch <- dialRes{conn: c, err: err}
	}()
	select {
	case <-ctx.Done():
		go func() {
			if r := <-ch; r.conn != nil {
				_ = r.conn.Close()
			}
		}()
		return nil, ctx.Err()
	case r := <-ch:
		return r.conn, r.err
	}
}
