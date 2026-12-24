package llm

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"
)

// Temporary verification (deleted after run): ctxSize resolution + clamp.
func TestVerifyCtxSizeResolution(t *testing.T) {
	if got := (&LlamacppCaller{}).ctxSize(); got != 16384 {
		t.Errorf("default ctxSize = %d, want 16384", got)
	}
	if got := (&LlamacppCaller{CtxSize: 8192}).ctxSize(); got != 8192 {
		t.Errorf("override ctxSize = %d, want 8192", got)
	}
	if got := (&LlamacppCaller{CtxSize: 8192, effectiveCtxSize: 4096}).ctxSize(); got != 4096 {
		t.Errorf("effective ctxSize = %d, want 4096", got)
	}
	for _, tc := range []struct{ req, train, want int }{
		{16384, 524288, 16384},
		{999999, 524288, 524288},
		{16384, 0, 16384},
		{8192, 4096, 4096},
	} {
		if got := clampContextSize(tc.req, tc.train); got != tc.want {
			t.Errorf("clampContextSize(%d,%d) = %d, want %d", tc.req, tc.train, got, tc.want)
		}
	}
}

// Temporary verification (deleted after run): a >4096-token prompt fits in an
// 8192-token context with the real local model (the original failure mode).
func TestVerifyPromptOver4096Fits8192(t *testing.T) {
	model := "Nanbeige4.3-3B-Q4_K_M"
	home, _ := os.UserHomeDir()
	if _, err := os.Stat(home + "/.edgebot/models/llamacpp/" + model + ".gguf"); err != nil {
		t.Skip("model not present")
	}
	caller := NewLlamacppCaller(model, NoopExecutor{})
	caller.CtxSize = 8192
	caller.MaxTokens = 5
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
	defer cancel()
	long := strings.Repeat("The quick brown fox jumps over the lazy dog. ", 700)
	_, err := caller.Call(ctx, "", []Message{{Role: "user", Content: long}}, nil)
	if err != nil {
		t.Fatalf("Call with ~7000-token prompt at ctx 8192 failed: %v", err)
	}
	if caller.effectiveCtxSize != 8192 {
		t.Errorf("effectiveCtxSize = %d, want 8192", caller.effectiveCtxSize)
	}
	t.Logf("effectiveCtxSize=%d prompt accepted", caller.effectiveCtxSize)
}
