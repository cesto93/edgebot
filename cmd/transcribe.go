package cmd

import (
	"context"
	"encoding/base64"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"time"

	"edgebot/config"
	"edgebot/llm"

	"github.com/spf13/cobra"
)

// transcribeDefaultPrompt is the instruction sent alongside the audio. ASR
// chat templates (e.g. Cohere Transcribe) render the user text as context for
// the audio chunk; override with --prompt for models expecting a task token.
const transcribeDefaultPrompt = "Transcribe the audio."

// transcribeDefaultTokens caps transcript length for the llamacpp caller
// (its context window clamps lower bounds on long prompts anyway).
const transcribeDefaultTokens = 2048

var (
	transcribeModel  string
	transcribeMMProj string
	transcribePrompt string
	transcribeOutput string
)

var transcribeCmd = &cobra.Command{
	Use:   "transcribe <audio-file>...",
	Short: "Transcribe audio files to text with the configured ASR model",
	Long: `Transcribe audio files to text using the ASR model configured with
'llm.asr_model' (set it with 'edgebot config --asr-model <model>').

Supported formats are .wav, .mp3 and .flac (the formats the llamacpp audio
decoder accepts); other formats can be converted first, e.g.
'ffmpeg -i in.m4a out.wav'. With a local llamacpp ASR model the audio encoder
projector linked in mmproj.json is used; --mmproj overrides it.`,
	Example: `  edgebot transcribe speech.wav
  edgebot transcribe meeting.mp3 -o meeting.txt
  edgebot transcribe a.wav b.wav
  edgebot transcribe --model cohere-transcribe-2.0-nano-Q4_K_M speech.wav`,
	Args: cobra.MinimumNArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runTranscribe(args)
	},
}

func init() {
	rootCmd.AddCommand(transcribeCmd)
	transcribeCmd.Flags().StringVarP(&transcribeModel, "model", "m", "", "ASR model (default: llm.asr_model)")
	transcribeCmd.Flags().StringVar(&transcribeMMProj, "mmproj", "", "audio projector (mmproj) override (llamacpp only)")
	transcribeCmd.Flags().StringVarP(&transcribePrompt, "prompt", "p", "", "custom prompt sent with the audio (default: \""+transcribeDefaultPrompt+"\")")
	transcribeCmd.Flags().StringVarP(&transcribeOutput, "output", "o", "", "write the transcript to a file (default: stdout)")
}

func runTranscribe(args []string) error {
	cfg, err := config.LoadConfig()
	if err != nil {
		return fmt.Errorf("failed to load config: %w", err)
	}
	initLogger(cfg)

	modelName := strings.TrimSpace(transcribeModel)
	if modelName == "" {
		modelName = cfg.LLM.ASRModel
	}
	if modelName == "" {
		return fmt.Errorf("no ASR model configured: pull one with 'edgebot models pull <repo> <model.gguf> [mmproj.gguf]' or run 'edgebot config --asr-model <model>'")
	}

	info := config.LookupModelInfo(modelName)
	if info == nil {
		return fmt.Errorf("ASR model %q not found (run 'edgebot models' to list available models)", modelName)
	}
	if info.ModelType() != config.ModelTypeASR {
		fmt.Fprintf(os.Stderr, "Warning: %q is not classified as an ASR model; continuing anyway.\n", modelName)
	}

	prompt := transcribeTaskPrompt()

	// A fresh caller per file: the llamacpp caller keeps encoder/decoder KV
	// state between calls, and a second file's encode pass fails against the
	// first file's cross-attention state.
	newCaller := func() llm.Caller {
		caller := llm.NewProviderCallerWithThink(info.Provider, modelName, llm.NoopExecutor{}, "")
		if lc, ok := caller.(*llm.LlamacppCaller); ok {
			lc.MaxTokens = transcribeDefaultTokens
			lc.MMProj = strings.TrimSpace(transcribeMMProj)
		} else if lc, ok := caller.(*llm.LitertLMCaller); ok {
			lc.Backend = cfg.LitertLM.Backend
		} else if strings.TrimSpace(transcribeMMProj) != "" {
			fmt.Fprintf(os.Stderr, "Warning: --mmproj only applies to the llamacpp provider, ignoring it.\n")
		}
		return caller
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	slog.Debug("transcribe", "provider", info.Provider, "model", modelName, "prompt", prompt)

	var sections []string
	for _, arg := range args {
		st, err := os.Stat(arg)
		if err != nil {
			return fmt.Errorf("cannot read %s: %w", arg, err)
		}
		if st.IsDir() {
			return fmt.Errorf("%s is a directory (pass audio files)", arg)
		}
		if !isAudioFile(arg) {
			return fmt.Errorf("unsupported input %q (supported: .wav, .mp3, .flac)", arg)
		}

		text, err := transcribeAudio(ctx, newCaller(), prompt, arg)
		if err != nil {
			return err
		}
		sections = append(sections, text)
	}

	result := strings.TrimSpace(strings.Join(sections, "\n\n"))
	if result == "" {
		return fmt.Errorf("empty transcript")
	}

	if transcribeOutput != "" {
		if err := os.WriteFile(transcribeOutput, []byte(result+"\n"), 0o644); err != nil {
			return fmt.Errorf("failed to write output: %w", err)
		}
		return nil
	}
	fmt.Println(result)
	return nil
}

// transcribeTaskPrompt returns the --prompt override, or the default
// instruction sent with the audio.
func transcribeTaskPrompt() string {
	if p := strings.TrimSpace(transcribePrompt); p != "" {
		return p
	}
	return transcribeDefaultPrompt
}

// isAudioFile reports whether path has a supported audio extension. The
// llamacpp audio decoder accepts wav/mp3/flac; other containers (ogg, m4a)
// fail native decoding.
func isAudioFile(path string) bool {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".wav", ".mp3", ".flac":
		return true
	}
	return false
}

// encodeAudio reads an audio file and returns it as an input_audio part
// payload (raw base64 plus container format).
func encodeAudio(path string) (*llm.InputAudio, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	format := strings.TrimPrefix(strings.ToLower(filepath.Ext(path)), ".")
	return &llm.InputAudio{
		Data:   base64.StdEncoding.EncodeToString(data),
		Format: format,
	}, nil
}

// transcribeAudio runs the ASR model on a single audio file and returns the
// transcript.
func transcribeAudio(ctx context.Context, caller llm.Caller, prompt, path string) (string, error) {
	audio, err := encodeAudio(path)
	if err != nil {
		return "", fmt.Errorf("failed to read audio %s: %w", path, err)
	}
	messages := []llm.Message{{
		Role: "user",
		Content: []llm.ContentPart{
			{Type: "text", Text: prompt},
			{Type: "input_audio", InputAudio: audio},
		},
	}}
	result, err := caller.Call(ctx, "", messages, nil)
	if err != nil {
		return "", fmt.Errorf("transcribe failed for %s: %w", path, err)
	}
	return assistantText(result, "ASR")
}
