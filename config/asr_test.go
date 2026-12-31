package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// mockASRDirs isolates home/config/routing from the real machine and seeds the
// llamacpp models dir with a Cohere-style ASR GGUF (arch cohere_asr_v2, ASR
// tags; the encoder lives in its linked mmproj), a plain LLM, and other
// typed models that must not be reclassified as ASR.
func mockASRDirs(t *testing.T) string {
	t.Helper()
	home := t.TempDir()
	cfgDir := t.TempDir()

	origHome := userHomeDirFunc
	userHomeDirFunc = func() (string, error) { return home, nil }
	t.Cleanup(func() { userHomeDirFunc = origHome })

	origUserConfigDirFunc := userConfigDirFunc
	userConfigDirFunc = func() (string, error) { return cfgDir, nil }
	t.Cleanup(func() { userConfigDirFunc = origUserConfigDirFunc })

	origConfigPaths := configPaths
	t.Cleanup(func() { configPaths = origConfigPaths })
	configPaths = []string{t.TempDir()}

	origLoadEnv := loadEnvFunc
	loadEnvFunc = func() error { return nil }
	t.Cleanup(func() { loadEnvFunc = origLoadEnv })

	origOpenRouter := getOpenRouterModelsFunc
	getOpenRouterModelsFunc = func() []ModelInfo { return nil }
	t.Cleanup(func() { getOpenRouterModelsFunc = origOpenRouter })

	origAvailable := getAvailableModelsFunc
	getAvailableModelsFunc = func() ([]ModelInfo, error) { return nil, nil }
	t.Cleanup(func() { getAvailableModelsFunc = origAvailable })

	t.Setenv("LLM_PROVIDER", "")
	t.Setenv("LLM_MODEL", "")
	t.Setenv("LLM_DECISION_MODEL", "")
	t.Setenv("LLM_OCR_MODEL", "")
	t.Setenv("LLM_OCR_MMPROJ", "")
	t.Setenv("LLM_ASR_MODEL", "")
	t.Setenv("LITERTLM_BACKEND", "")

	modelsDir := filepath.Join(home, ".edgebot", "models", "llamacpp")
	if err := os.MkdirAll(modelsDir, 0755); err != nil {
		t.Fatal(err)
	}
	// Shape verified on ggml-org/cohere-transcribe-2.0-nano-GGUF.
	writeTestGGUF(t, filepath.Join(modelsDir, "cohere-transcribe-2.0-nano-Q4_K_M.gguf"), []ggufKV{
		{"general.architecture", ggufTypeString, ggufStr("cohere_asr_v2")},
		{"general.name", ggufTypeString, ggufStr("cohere-transcribe-2.0-nano")},
		{"general.tags", ggufTypeArray, ggufStrArray("audio", "hf-asr-leaderboard", "speech-recognition", "transcription", "word-timestamps", "automatic-speech-recognition")},
	})
	writeTestGGUF(t, filepath.Join(modelsDir, "mmproj-cohere-transcribe-2.0-nano-Q8_0.gguf"), []ggufKV{
		{"general.architecture", ggufTypeString, ggufStr("clip")},
		{"general.name", ggufTypeString, ggufStr("cohere-transcribe-2.0-nano")},
	})
	writeTestGGUF(t, filepath.Join(modelsDir, "plain-3b.gguf"), []ggufKV{
		{"general.architecture", ggufTypeString, ggufStr("llama")},
		{"general.name", ggufTypeString, ggufStr("Plain 3B")},
	})
	writeTestGGUF(t, filepath.Join(modelsDir, "MiniCPM-OCR-1_0-Q4_K_M.gguf"), []ggufKV{
		{"general.architecture", ggufTypeString, ggufStr("qwen35")},
		{"general.name", ggufTypeString, ggufStr("MiniCPM OCR 1.0")},
	})
	return modelsDir
}

func TestIsASRModelFile(t *testing.T) {
	dir := t.TempDir()

	archMarker := filepath.Join(dir, "arch.gguf")
	writeTestGGUF(t, archMarker, []ggufKV{
		{"general.architecture", ggufTypeString, ggufStr("cohere_asr_v2")},
		{"general.name", ggufTypeString, ggufStr("Some Model")},
	})
	whisperArch := filepath.Join(dir, "whisper-arch.gguf")
	writeTestGGUF(t, whisperArch, []ggufKV{
		{"general.architecture", ggufTypeString, ggufStr("whisper")},
	})
	tagsMarker := filepath.Join(dir, "tags.gguf")
	writeTestGGUF(t, tagsMarker, []ggufKV{
		{"general.architecture", ggufTypeString, ggufStr("llama")},
		{"general.name", ggufTypeString, ggufStr("Some Model")},
		{"general.tags", ggufTypeArray, ggufStrArray("audio", "automatic-speech-recognition")},
	})
	nameMarker := filepath.Join(dir, "name.gguf")
	writeTestGGUF(t, nameMarker, []ggufKV{
		{"general.architecture", ggufTypeString, ggufStr("llama")},
		{"general.name", ggufTypeString, ggufStr("cohere-transcribe-2.0-nano")},
	})
	audioOnly := filepath.Join(dir, "audio-only.gguf")
	writeTestGGUF(t, audioOnly, []ggufKV{
		{"general.architecture", ggufTypeString, ggufStr("gemma4")},
		{"general.name", ggufTypeString, ggufStr("Gemma 4 Audio")},
		{"general.tags", ggufTypeArray, ggufStrArray("audio", "multimodal")},
	})
	substring := filepath.Join(dir, "substring.gguf")
	writeTestGGUF(t, substring, []ggufKV{
		{"general.architecture", ggufTypeString, ggufStr("llama")},
		{"general.name", ggufTypeString, ggufStr("Whispering Pines 3B")},
	})
	plain := filepath.Join(dir, "plain.gguf")
	writeTestGGUF(t, plain, []ggufKV{
		{"general.architecture", ggufTypeString, ggufStr("llama")},
		{"general.name", ggufTypeString, ggufStr("Plain 3B")},
	})

	tests := []struct {
		name string
		path string
		want bool
	}{
		{"architecture marker", archMarker, true},
		{"whisper architecture", whisperArch, true},
		{"tags marker", tagsMarker, true},
		{"name marker", nameMarker, true},
		{"bare audio tag is not ASR", audioOnly, false},
		{"whisper substring is not a word", substring, false},
		{"plain llm", plain, false},
		{"missing file", filepath.Join(dir, "absent.gguf"), false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsASRModelFile(tc.path); got != tc.want {
				t.Errorf("IsASRModelFile() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestGetLlamacppModelsASRType(t *testing.T) {
	t.Run("unlinked projector grants no audio input", func(t *testing.T) {
		mockASRDirs(t)

		byName := map[string]ModelInfo{}
		for _, m := range GetLlamacppModels() {
			byName[m.Name] = m
		}
		asr, ok := byName["cohere-transcribe-2.0-nano-Q4_K_M"]
		if !ok {
			t.Fatalf("ASR model missing from GetLlamacppModels(): %+v", byName)
		}
		if got := asr.ModelType(); got != ModelTypeASR {
			t.Errorf("ASR ModelType() = %q, want %q", got, ModelTypeASR)
		}
		if contains(asr.InputTypes, "audio") || contains(asr.InputTypes, "image") {
			t.Errorf("ASR InputTypes = %v, want none until a projector is linked", asr.InputTypes)
		}
		if _, ok := byName["mmproj-cohere-transcribe-2.0-nano-Q8_0"]; ok {
			t.Error("audio projector listed as a model")
		}
	})

	t.Run("linked projector grants audio, not image", func(t *testing.T) {
		mockASRDirs(t)
		if err := SaveMMProjLink("cohere-transcribe-2.0-nano-Q4_K_M", "mmproj-cohere-transcribe-2.0-nano-Q8_0"); err != nil {
			t.Fatalf("SaveMMProjLink() = %v", err)
		}

		byName := map[string]ModelInfo{}
		for _, m := range GetLlamacppModels() {
			byName[m.Name] = m
		}
		asr := byName["cohere-transcribe-2.0-nano-Q4_K_M"]
		if !contains(asr.InputTypes, "audio") {
			t.Errorf("ASR InputTypes = %v, want audio (projector is linked)", asr.InputTypes)
		}
		if contains(asr.InputTypes, "image") {
			t.Errorf("ASR InputTypes = %v, must not claim image for an audio projector", asr.InputTypes)
		}
		if got := byName["MiniCPM-OCR-1_0-Q4_K_M"].ModelType(); got != ModelTypeOCR {
			t.Errorf("OCR ModelType() = %q, want %q", got, ModelTypeOCR)
		}
		if got := byName["plain-3b"].ModelType(); got != ModelTypeLLM {
			t.Errorf("plain ModelType() = %q, want %q", got, ModelTypeLLM)
		}
	})
}

func TestIsASRModel(t *testing.T) {
	mockASRDirs(t)
	if !IsASRModel("cohere-transcribe-2.0-nano-Q4_K_M") {
		t.Error("IsASRModel(cohere-transcribe-2.0-nano-Q4_K_M) = false, want true")
	}
	if IsASRModel("plain-3b") {
		t.Error("IsASRModel(plain-3b) = true, want false")
	}
	if IsASRModel("MiniCPM-OCR-1_0-Q4_K_M") {
		t.Error("IsASRModel(MiniCPM-OCR-1_0-Q4_K_M) = true, want false")
	}
	if IsASRModel("absent") {
		t.Error("IsASRModel(absent) = true, want false")
	}
}

func TestSaveASRModel(t *testing.T) {
	mockASRDirs(t)

	if err := SaveASRModel("cohere-transcribe-2.0-nano-Q4_K_M"); err != nil {
		t.Fatalf("SaveASRModel() = %v", err)
	}
	cfg, err := LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.LLM.ASRModel != "cohere-transcribe-2.0-nano-Q4_K_M" {
		t.Errorf("ASRModel = %q, want cohere-transcribe-2.0-nano-Q4_K_M", cfg.LLM.ASRModel)
	}
	if cfg.LLM.Model == cfg.LLM.ASRModel {
		t.Error("chat model was clobbered with the ASR model")
	}

	if err := SaveASRModel("plain-3b"); err == nil {
		t.Error("SaveASRModel(plain-3b) succeeded, want error")
	}
}

func TestSetDefaultModelASR(t *testing.T) {
	mockASRDirs(t)

	kind, err := SetDefaultModel("cohere-transcribe-2.0-nano-Q4_K_M", "llamacpp")
	if err != nil {
		t.Fatalf("SetDefaultModel() = %v", err)
	}
	if kind != ModelTypeASR {
		t.Errorf("kind = %q, want %q", kind, ModelTypeASR)
	}
	cfg, err := LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.LLM.ASRModel != "cohere-transcribe-2.0-nano-Q4_K_M" {
		t.Errorf("ASRModel = %q, want cohere-transcribe-2.0-nano-Q4_K_M", cfg.LLM.ASRModel)
	}
	if cfg.LLM.Model == cfg.LLM.ASRModel {
		t.Error("chat model was clobbered with the ASR model")
	}
}

func TestASRModelEnvOverride(t *testing.T) {
	mockASRDirs(t)
	t.Setenv("LLM_ASR_MODEL", "cohere-transcribe-2.0-nano-Q4_K_M")
	cfg, err := LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.LLM.ASRModel != "cohere-transcribe-2.0-nano-Q4_K_M" {
		t.Errorf("ASRModel = %q, want cohere-transcribe-2.0-nano-Q4_K_M", cfg.LLM.ASRModel)
	}
}

func TestIsASRName(t *testing.T) {
	tests := []struct {
		name string
		want bool
	}{
		{"cohere-transcribe-2.0-nano-Q4_K_M", true},
		{"whisper-large-v3", true},
		{"openai/whisper-1", true},
		{"granite-speech-asr", true},
		{"Whispering Pines 3B", false},
		{"Gemma 4 Audio", false},
		{"plain-3b", false},
	}
	for _, tc := range tests {
		if got := IsASRName(tc.name); got != tc.want {
			t.Errorf("IsASRName(%q) = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestSaveConfigWritesASRModel(t *testing.T) {
	tmpDir := t.TempDir()
	configPath := filepath.Join(tmpDir, "edgebot")
	if err := os.MkdirAll(configPath, 0755); err != nil {
		t.Fatal(err)
	}
	origGetConfigPath := getConfigPathFunc
	getConfigPathFunc = func() (string, error) { return configPath, nil }
	defer func() { getConfigPathFunc = origGetConfigPath }()

	cfg := &Config{ConfigFile: filepath.Join(configPath, "config.yaml")}
	cfg.LLM.ASRModel = "cohere-transcribe-2.0-nano-Q4_K_M"
	if err := SaveConfig(cfg); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(cfg.ConfigFile)
	if err != nil {
		t.Fatal(err)
	}
	if want := "asr_model: cohere-transcribe-2.0-nano-Q4_K_M"; !strings.Contains(string(data), want) {
		t.Errorf("config missing %q:\n%s", want, data)
	}
}

func TestModelTypeASR(t *testing.T) {
	if got := (ModelInfo{Type: ModelTypeASR}).ModelType(); got != ModelTypeASR {
		t.Errorf("ASR ModelInfo ModelType() = %q, want %q", got, ModelTypeASR)
	}
}
