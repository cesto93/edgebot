package cmd

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"edgebot/llm"
)

func TestTranscribeTaskPrompt(t *testing.T) {
	origPrompt := transcribePrompt
	defer func() { transcribePrompt = origPrompt }()

	tests := []struct {
		name   string
		prompt string
		want   string
	}{
		{"default", "", transcribeDefaultPrompt},
		{"whitespace falls back to default", "  ", transcribeDefaultPrompt},
		{"custom prompt is trimmed", "  Transcribe verbatim. ", "Transcribe verbatim."},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			transcribePrompt = tc.prompt
			if got := transcribeTaskPrompt(); got != tc.want {
				t.Errorf("transcribeTaskPrompt() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestIsAudioFile(t *testing.T) {
	tests := []struct {
		name string
		want bool
	}{
		{"speech.wav", true},
		{"meeting.MP3", true},
		{"speech.flac", true},
		{"speech.ogg", false},
		{"speech.m4a", false},
		{"notes.txt", false},
		{"noext", false},
		{"archive.wav.backup", false},
	}
	for _, tc := range tests {
		if got := isAudioFile(tc.name); got != tc.want {
			t.Errorf("isAudioFile(%q) = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestEncodeAudio(t *testing.T) {
	path := filepath.Join(t.TempDir(), "speech.WAV")
	payload := []byte("RIFF fake wav bytes")
	if err := os.WriteFile(path, payload, 0o644); err != nil {
		t.Fatal(err)
	}

	audio, err := encodeAudio(path)
	if err != nil {
		t.Fatalf("encodeAudio() error = %v", err)
	}
	if audio.Format != "wav" {
		t.Errorf("encodeAudio() Format = %q, want %q", audio.Format, "wav")
	}
	if audio.Data == "" || strings.Contains(audio.Data, "RIFF") {
		t.Errorf("encodeAudio() Data = %q, want base64 payload", audio.Data)
	}

	if _, err := encodeAudio(filepath.Join(t.TempDir(), "absent.wav")); err == nil {
		t.Error("encodeAudio(missing) succeeded, want error")
	}
}

func TestTranscribeAudio(t *testing.T) {
	path := filepath.Join(t.TempDir(), "speech.wav")
	if err := os.WriteFile(path, []byte("fake wav bytes"), 0o644); err != nil {
		t.Fatal(err)
	}

	fake := &fakeCaller{}
	text, err := transcribeAudio(context.Background(), fake, "Transcribe the audio.", path)
	if err != nil {
		t.Fatalf("transcribeAudio() error = %v", err)
	}
	if text != "recognized" {
		t.Errorf("transcribeAudio() = %q, want %q", text, "recognized")
	}
	if len(fake.messages) != 1 {
		t.Fatalf("fake caller got %d messages, want 1", len(fake.messages))
	}
	parts, ok := fake.messages[0].Content.([]llm.ContentPart)
	if !ok || len(parts) != 2 {
		t.Fatalf("fake caller content = %T %v, want 2 content parts", fake.messages[0].Content, fake.messages[0].Content)
	}
	if parts[0].Type != "text" || parts[0].Text != "Transcribe the audio." {
		t.Errorf("part[0] = %+v, want the prompt text part", parts[0])
	}
	if parts[1].Type != "input_audio" || parts[1].InputAudio == nil || parts[1].InputAudio.Format != "wav" {
		t.Errorf("part[1] = %+v, want an input_audio wav part", parts[1])
	}
}
