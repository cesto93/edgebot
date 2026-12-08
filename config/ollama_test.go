package config

import (
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestOllamaTagsEndpoint(t *testing.T) {
	tests := []struct {
		name string
		host string
		want string
	}{
		{"default", "", "http://localhost:11434/api/tags"},
		{"bare host gets scheme", "custom-host:5000", "http://custom-host:5000/api/tags"},
		{"keep scheme", "https://ollama.example.com", "https://ollama.example.com/api/tags"},
		{"strip trailing slash", "http://custom-host:5000/", "http://custom-host:5000/api/tags"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_HOST", tt.host)
			if got := ollamaTagsEndpoint(); got != tt.want {
				t.Errorf("ollamaTagsEndpoint() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestGetAvailableModels(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/tags" {
			t.Errorf("requested path = %q, want /api/tags", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"models":[{"name":"granite4:3b-h"},{"name":"qwen3:8b"}]}`)
	}))
	defer server.Close()

	t.Setenv("OLLAMA_HOST", server.URL)

	models, err := GetAvailableModels()
	if err != nil {
		t.Fatalf("GetAvailableModels() error = %v", err)
	}
	if len(models) != 2 {
		t.Fatalf("GetAvailableModels() = %d models, want 2", len(models))
	}
	want := map[string]bool{"granite4:3b-h": true, "qwen3:8b": true}
	for _, m := range models {
		if m.Provider != "ollama" {
			t.Errorf("model %q provider = %q, want ollama", m.Name, m.Provider)
		}
		if !want[m.Name] {
			t.Errorf("unexpected model %q", m.Name)
		}
		delete(want, m.Name)
	}
	if len(want) != 0 {
		t.Errorf("missing models: %v", want)
	}
}

func TestGetAvailableModelsError(t *testing.T) {
	t.Run("server error", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, "boom", http.StatusInternalServerError)
		}))
		defer server.Close()

		t.Setenv("OLLAMA_HOST", server.URL)

		if models, err := GetAvailableModels(); err == nil {
			t.Errorf("GetAvailableModels() = %v, want error", models)
		}
	})

	t.Run("bad json", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.WriteString(w, `not json`)
		}))
		defer server.Close()

		t.Setenv("OLLAMA_HOST", server.URL)

		if models, err := GetAvailableModels(); err == nil {
			t.Errorf("GetAvailableModels() = %v, want error", models)
		}
	})

	t.Run("connection refused", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
		url := server.URL
		server.Close()

		t.Setenv("OLLAMA_HOST", url)

		if models, err := GetAvailableModels(); err == nil {
			t.Errorf("GetAvailableModels() = %v, want error", models)
		}
	})
}
