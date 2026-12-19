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

	if transport.TLSNextProto != nil {
		t.Errorf("expected TLSNextProto to be nil, got %v", transport.TLSNextProto)
	}

	if transport.TLSHandshakeTimeout != 4*time.Second {
		t.Errorf("expected TLSHandshakeTimeout to be 4s, got %v", transport.TLSHandshakeTimeout)
	}

	if transport.ResponseHeaderTimeout != 2*time.Minute {
		t.Errorf("expected ResponseHeaderTimeout to be 2m, got %v", transport.ResponseHeaderTimeout)
	}
}
