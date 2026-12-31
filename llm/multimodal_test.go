package llm

import (
	"encoding/json"
	"testing"
)

func TestMessageSerialization(t *testing.T) {
	tests := []struct {
		name     string
		message  Message
		expected string
	}{
		{
			name: "Simple text message",
			message: Message{
				Role:    "user",
				Content: "Hello",
			},
			expected: `{"role":"user","content":"Hello"}`,
		},
		{
			name: "Multimodal message",
			message: Message{
				Role: "user",
				Content: []ContentPart{
					{Type: "text", Text: "What is this?"},
					{
						Type: "image_url",
						ImageURL: &ContentImage{
							URL: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==",
						},
					},
				},
			},
			expected: `{"role":"user","content":[{"type":"text","text":"What is this?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="}}]}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data, err := json.Marshal(tt.message)
			if err != nil {
				t.Fatalf("Failed to marshal: %v", err)
			}
			if string(data) != tt.expected {
				t.Errorf("Expected %s, got %s", tt.expected, string(data))
			}
		})
	}
}

func TestHasContentPart(t *testing.T) {
	tests := []struct {
		name     string
		partType string
		messages []Message
		want     bool
	}{
		{
			name:     "text only",
			partType: "image_url",
			messages: []Message{{Role: "user", Content: "hello"}},
			want:     false,
		},
		{
			name:     "image part with URL",
			partType: "image_url",
			messages: []Message{
				{Role: "user", Content: []ContentPart{
					{Type: "text", Text: "what is this?"},
					{Type: "image_url", ImageURL: &ContentImage{URL: "data:image/png;base64,aGk="}},
				}},
			},
			want: true,
		},
		{
			name:     "image part without URL",
			partType: "image_url",
			messages: []Message{
				{Role: "user", Content: []ContentPart{{Type: "image_url"}}},
			},
			want: false,
		},
		{
			name:     "audio part with data",
			partType: "input_audio",
			messages: []Message{
				{Role: "user", Content: []ContentPart{{Type: "input_audio", InputAudio: &InputAudio{Data: "aGk=", Format: "wav"}}}},
			},
			want: true,
		},
		{
			name:     "audio part without data",
			partType: "input_audio",
			messages: []Message{
				{Role: "user", Content: []ContentPart{{Type: "input_audio"}}},
			},
			want: false,
		},
		{
			name:     "audio part is not an image",
			partType: "image_url",
			messages: []Message{
				{Role: "user", Content: []ContentPart{{Type: "input_audio", InputAudio: &InputAudio{Data: "aGk=", Format: "wav"}}}},
			},
			want: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := hasContentPart(tt.messages, tt.partType); got != tt.want {
				t.Errorf("hasContentPart(%q) = %v, want %v", tt.partType, got, tt.want)
			}
		})
	}
}

func TestFormatMediaContent(t *testing.T) {
	const marker = "<__media__>"

	tests := []struct {
		name      string
		content   any
		wantText  string
		wantMedia int
	}{
		{
			name:     "plain string",
			content:  "hello",
			wantText: "hello",
		},
		{
			name: "text and image",
			content: []ContentPart{
				{Type: "text", Text: "describe: "},
				{Type: "image_url", ImageURL: &ContentImage{URL: "data:image/png;base64,aGVsbG8="}},
			},
			wantText:  "describe: " + marker,
			wantMedia: 1,
		},
		{
			name: "multiple images emit one marker each",
			content: []ContentPart{
				{Type: "image_url", ImageURL: &ContentImage{URL: "data:image/png;base64,aGVsbG8="}},
				{Type: "text", Text: " and "},
				{Type: "image_url", ImageURL: &ContentImage{URL: "data:image/png;base64,d29ybGQ="}},
			},
			wantText:  marker + " and " + marker,
			wantMedia: 2,
		},
		{
			name: "text and audio",
			content: []ContentPart{
				{Type: "text", Text: "transcribe: "},
				{Type: "input_audio", InputAudio: &InputAudio{Data: "aGVsbG8=", Format: "wav"}},
			},
			wantText:  "transcribe: " + marker,
			wantMedia: 1,
		},
		{
			name: "invalid data URL is skipped",
			content: []ContentPart{
				{Type: "image_url", ImageURL: &ContentImage{URL: "not-a-data-url"}},
				{Type: "text", Text: "ok"},
			},
			wantText: "ok",
		},
		{
			name: "invalid audio data is skipped",
			content: []ContentPart{
				{Type: "input_audio", InputAudio: &InputAudio{Data: "!!!not-base64!!!", Format: "wav"}},
				{Type: "text", Text: "ok"},
			},
			wantText: "ok",
		},
		{
			name:     "nil content",
			content:  nil,
			wantText: "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text, media := formatMediaContent(tt.content, marker)
			if text != tt.wantText {
				t.Errorf("formatMediaContent() text = %q, want %q", text, tt.wantText)
			}
			if len(media) != tt.wantMedia {
				t.Fatalf("formatMediaContent() media = %d items, want %d", len(media), tt.wantMedia)
			}
			if tt.wantMedia > 0 && string(media[0]) != "hello" {
				t.Errorf("formatMediaContent() media[0] = %q, want decoded payload", media[0])
			}
		})
	}
}
