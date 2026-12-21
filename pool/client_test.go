package pool

import (
	"net/http"
	"testing"
	"time"
)

func TestNewHTTPClientConfig(t *testing.T) {
	client, err := NewHTTPClient("")
	if err != nil {
		t.Fatalf("unexpected error creating client: %v", err)
	}

	transport, ok := client.Transport.(*http.Transport)
	if !ok {
		t.Fatalf("expected *http.Transport, got %T", client.Transport)
	}

	if !transport.ForceAttemptHTTP2 {
		t.Errorf("expected ForceAttemptHTTP2 to be true, got false")
	}

	// HTTP/2 must stay enabled (explicitly configured for PING health checks).
	if transport.TLSNextProto == nil || transport.TLSNextProto["h2"] == nil {
		t.Errorf("expected h2 to be registered in TLSNextProto, got %v", transport.TLSNextProto)
	}

	if transport.TLSHandshakeTimeout != 4*time.Second {
		t.Errorf("expected TLSHandshakeTimeout to be 4s, got %v", transport.TLSHandshakeTimeout)
	}

	if transport.ResponseHeaderTimeout != DefaultResponseHeaderTimeout {
		t.Errorf("expected ResponseHeaderTimeout to be %v, got %v", DefaultResponseHeaderTimeout, transport.ResponseHeaderTimeout)
	}
	if DefaultResponseHeaderTimeout < 2*time.Minute {
		t.Errorf("ResponseHeaderTimeout %v is too short for non-streaming thinking models", DefaultResponseHeaderTimeout)
	}
}
