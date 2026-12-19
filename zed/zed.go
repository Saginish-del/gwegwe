package zed

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

const RouterURL = "http://127.0.0.1:4000"

// ConfigureResult describes the outcome of updating Zed's settings.json.
type ConfigureResult struct {
	ConfigPath string `json:"config_path"`
	BackupPath string `json:"backup_path,omitempty"`
	APIURL     string `json:"api_url"`
}

// ConfigPath resolves the Zed settings.json path for the current OS.
func ConfigPath() (string, error) {
	if runtime.GOOS == "windows" {
		appData := os.Getenv("APPDATA")
		if appData == "" {
			var err error
			appData, err = os.UserConfigDir()
			if err != nil {
				return "", fmt.Errorf("resolve Windows APPDATA directory: %w", err)
			}
		}
		return filepath.Join(appData, "Zed", "settings.json"), nil
	}

	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("resolve home directory: %w", err)
	}
	return filepath.Join(home, ".config", "zed", "settings.json"), nil
}

// Configure creates a backup of Zed's settings.json and sets language_models.google.api_url
// to http://127.0.0.1:4000 while preserving all existing user settings.
func Configure(apiURL string) (ConfigureResult, error) {
	if apiURL == "" {
		apiURL = RouterURL
	}

	cfgPath, err := ConfigPath()
	if err != nil {
		return ConfigureResult{}, err
	}

	if err := os.MkdirAll(filepath.Dir(cfgPath), 0755); err != nil {
		return ConfigureResult{}, fmt.Errorf("create Zed config directory: %w", err)
	}

	res := ConfigureResult{
		ConfigPath: cfgPath,
		APIURL:     apiURL,
	}

	cfg := make(map[string]any)
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return ConfigureResult{}, fmt.Errorf("read %s: %w", cfgPath, err)
		}
	} else {
		bakPath := cfgPath + ".bak"
		if err := os.WriteFile(bakPath, raw, 0644); err != nil {
			return ConfigureResult{}, fmt.Errorf("create backup %s: %w", bakPath, err)
		}
		res.BackupPath = bakPath

		cleaned := stripJSONC(raw)
		if len(bytes.TrimSpace(cleaned)) > 0 {
			if err := json.Unmarshal(cleaned, &cfg); err != nil {
				return ConfigureResult{}, fmt.Errorf("parse %s: %w", cfgPath, err)
			}
		}
	}

	langModels := ensureMap(cfg, "language_models")
	googleCfg := ensureMap(langModels, "google")
	googleCfg["api_url"] = apiURL
	googleCfg["available_models"] = []map[string]any{
		{"name": "gemini-helium", "max_tokens": 1000000},
		{"name": "gemini-4-hydrogen", "max_tokens": 1000000},
		{"name": "gemini-3.8-flash", "max_tokens": 1000000},
		{"name": "gemini-3.6-flash", "max_tokens": 1000000},
		{"name": "gemini-3-flash-preview", "max_tokens": 1000000},
		{"name": "gemini-3.5-flash-lite", "max_tokens": 1000000},
	}

	out, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return ConfigureResult{}, fmt.Errorf("marshal updated settings: %w", err)
	}
	out = append(out, '\n')

	if err := os.WriteFile(cfgPath, out, 0644); err != nil {
		return ConfigureResult{}, fmt.Errorf("write %s: %w", cfgPath, err)
	}

	return res, nil
}

func ensureMap(parent map[string]any, key string) map[string]any {
	if existing, ok := parent[key]; ok {
		if m, ok := existing.(map[string]any); ok {
			return m
		}
	}
	m := make(map[string]any)
	parent[key] = m
	return m
}

// stripJSONC removes // line comments, /* */ block comments, and trailing commas
// outside of JSON string literals so Zed's JSONC files parse cleanly with encoding/json.
func stripJSONC(src []byte) []byte {
	var buf bytes.Buffer
	buf.Grow(len(src))

	inString := false
	escaped := false
	n := len(src)

	for i := 0; i < n; i++ {
		ch := src[i]

		if inString {
			buf.WriteByte(ch)
			if escaped {
				escaped = false
				continue
			}
			if ch == '\\' {
				escaped = true
				continue
			}
			if ch == '"' {
				inString = false
			}
			continue
		}

		if ch == '"' {
			inString = true
			buf.WriteByte(ch)
			continue
		}

		// Line comment //
		if ch == '/' && i+1 < n && src[i+1] == '/' {
			i += 2
			for i < n && src[i] != '\n' {
				i++
			}
			if i < n && src[i] == '\n' {
				buf.WriteByte('\n')
			}
			continue
		}

		// Block comment /* ... */
		if ch == '/' && i+1 < n && src[i+1] == '*' {
			i += 2
			for i+1 < n && !(src[i] == '*' && src[i+1] == '/') {
				i++
			}
			i++ // skip '/'
			continue
		}

		buf.WriteByte(ch)
	}

	// Remove trailing commas before '}' or ']' outside strings.
	noComments := buf.Bytes()
	var final bytes.Buffer
	final.Grow(len(noComments))
	inString = false
	escaped = false

	for i := 0; i < len(noComments); i++ {
		ch := noComments[i]
		if inString {
			final.WriteByte(ch)
			if escaped {
				escaped = false
				continue
			}
			if ch == '\\' {
				escaped = true
				continue
			}
			if ch == '"' {
				inString = false
			}
			continue
		}
		if ch == '"' {
			inString = true
			final.WriteByte(ch)
			continue
		}
		if ch == ',' {
			// Look ahead past whitespace for '}' or ']'.
			j := i + 1
			for j < len(noComments) && strings.ContainsRune(" \t\r\n", rune(noComments[j])) {
				j++
			}
			if j < len(noComments) && (noComments[j] == '}' || noComments[j] == ']') {
				continue
			}
		}
		final.WriteByte(ch)
	}

	return final.Bytes()
}
