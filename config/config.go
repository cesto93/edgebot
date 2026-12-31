package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"gopkg.in/yaml.v3"

	"edgebot/internal/atomicfile"

	"github.com/spf13/viper"
	"github.com/subosito/gotenv"
)

type CommandInfo struct {
	Name        string
	Description string
	Prompt      string
	Schema      string
}

// LLMConfig holds the provider/model selection and the task-specific models.
type LLMConfig struct {
	Provider string `mapstructure:"provider" yaml:"provider"`
	Model    string `mapstructure:"model" yaml:"model"`
	// DecisionModel is the default decision model for `edgebot decide`
	// (a System One GGUF in the llamacpp models dir). Empty = unset.
	DecisionModel string `mapstructure:"decision_model" yaml:"decision_model,omitempty"`
	// OCRModel is the default OCR model used by `edgebot ocr`. Empty =
	// unset; pull an OCR GGUF or set it via `edgebot config --ocr-model`.
	OCRModel string `mapstructure:"ocr_model" yaml:"ocr_model,omitempty"`
	// OCRMMProj is the optional vision projector (mmproj) for OCRModel.
	// Empty = the projector linked to the model in mmproj.json (written
	// by `edgebot models pull` / `models link`).
	OCRMMProj string `mapstructure:"ocr_mmproj" yaml:"ocr_mmproj,omitempty"`
	// ASRModel is the default ASR model (a local speech-to-text GGUF).
	// Empty = unset; pull an ASR GGUF or set it via `edgebot config --asr-model`.
	ASRModel    string   `mapstructure:"asr_model" yaml:"asr_model,omitempty"`
	InputTypes  []string `mapstructure:"input_types" yaml:"input_types,omitempty"`
	ThinkEffort string   `mapstructure:"think_effort" yaml:"think_effort,omitempty"`
	// ContextSize is the llamacpp inference context window in tokens
	// (llamacpp only; other providers ignore it). Larger values need more
	// RAM for the KV cache; values above the model's trained context
	// length are clamped at load. Zero means DefaultContextSize.
	ContextSize int `mapstructure:"context_size" yaml:"context_size,omitempty"`
}

// ShellConfig holds the interactive/execution safety settings.
type ShellConfig struct {
	Confirm         bool     `mapstructure:"confirm" yaml:"confirm"`
	AllowedCommands []string `mapstructure:"allowed_commands" yaml:"allowed_commands,omitempty"`
	// CommandTimeout bounds a single RunCommand tool call (zero uses the
	// default). Stored as a duration string in YAML ("2m").
	CommandTimeout time.Duration `mapstructure:"command_timeout" yaml:"-"`
	// ReadDenylist blocks ReadFile on matching paths (opt-in).
	ReadDenylist []string `mapstructure:"read_denylist" yaml:"read_denylist,omitempty"`
}

// MarshalYAML stores the command timeout as a human-readable duration ("2m");
// marshaling time.Duration directly would emit nanoseconds.
func (s ShellConfig) MarshalYAML() (any, error) {
	out := struct {
		Confirm         bool     `yaml:"confirm"`
		AllowedCommands []string `yaml:"allowed_commands,omitempty"`
		CommandTimeout  string   `yaml:"command_timeout,omitempty"`
		ReadDenylist    []string `yaml:"read_denylist,omitempty"`
	}{
		Confirm:         s.Confirm,
		AllowedCommands: s.AllowedCommands,
		ReadDenylist:    s.ReadDenylist,
	}
	if s.CommandTimeout > 0 {
		out.CommandTimeout = s.CommandTimeout.String()
	}
	return out, nil
}

// LitertLMConfig holds the in-process LiteRT-LM settings.
type LitertLMConfig struct {
	Backend string `mapstructure:"backend" yaml:"backend"`
}

type Config struct {
	ConfigFile string            `yaml:"-"`
	LogLevel   string            `mapstructure:"log_level" yaml:"log_level"`
	Agent      string            `mapstructure:"agent" yaml:"agent,omitempty"`
	AgentFiles bool              `mapstructure:"agent_files" yaml:"agent_files"`
	Skills     bool              `mapstructure:"skills" yaml:"skills"`
	LLM        LLMConfig         `mapstructure:"llm" yaml:"llm"`
	Shell      ShellConfig       `mapstructure:"shell" yaml:"shell"`
	LitertLM   LitertLMConfig    `mapstructure:"litertlm" yaml:"litertlm"`
	Tools      map[string]bool   `mapstructure:"tools" yaml:"tools,omitempty"`
	Commands   map[string]string `mapstructure:"commands" yaml:"commands,omitempty"`
}

var configPaths = []string{"."}

var userConfigDirFunc = os.UserConfigDir

var userHomeDirFunc = os.UserHomeDir

var loadEnvFunc = loadEnv

// defaultTools is the default set of enabled tools, used when a config has no
// tools map.
// defaultCommandTimeout is the default bound for a single RunCommand call.
const defaultCommandTimeout = 2 * time.Minute

// DefaultContextSize is the default llamacpp context window (in tokens) when
// llm.context_size is unset or invalid.
const DefaultContextSize = 16384

var defaultTools = map[string]bool{
	"RunCommand": true,
	"WriteFile":  true,
	"ReadFile":   true,
	"KVSet":      true,
	"KVGet":      true,
	"KVList":     true,
}

// defaultConfig returns the built-in configuration. It is the single source of
// truth for defaults: the viper defaults, the no-config-file fallback and the
// initial config.yaml are all derived from it.
func defaultConfig() *Config {
	return &Config{
		LogLevel:   "info",
		Agent:      "build",
		AgentFiles: true,
		Skills:     true,
		LLM: LLMConfig{
			Provider:    "ollama",
			Model:       "granite4:3b-h",
			InputTypes:  []string{"text"},
			ContextSize: DefaultContextSize,
		},
		Shell: ShellConfig{
			Confirm:         true,
			AllowedCommands: []string{"ls", "pwd", "git"},
			CommandTimeout:  defaultCommandTimeout,
		},
		LitertLM: LitertLMConfig{Backend: "cpu"},
		Tools:    cloneTools(),
	}
}

// cloneTools copies defaultTools so callers cannot mutate the package default.
func cloneTools() map[string]bool {
	out := make(map[string]bool, len(defaultTools))
	for k, v := range defaultTools {
		out[k] = v
	}
	return out
}

// registerDefaults installs defaultConfig() as the viper fallback for fields a
// config file may omit.
func registerDefaults(v *viper.Viper) {
	d := defaultConfig()
	v.SetDefault("log_level", d.LogLevel)
	v.SetDefault("agent", d.Agent)
	v.SetDefault("agent_files", d.AgentFiles)
	v.SetDefault("skills", d.Skills)
	v.SetDefault("llm.provider", d.LLM.Provider)
	v.SetDefault("llm.model", d.LLM.Model)
	v.SetDefault("llm.context_size", d.LLM.ContextSize)
	v.SetDefault("shell.confirm", d.Shell.Confirm)
	v.SetDefault("shell.allowed_commands", d.Shell.AllowedCommands)
	v.SetDefault("shell.command_timeout", d.Shell.CommandTimeout)
	v.SetDefault("litertlm.backend", d.LitertLM.Backend)
	v.SetDefault("tools", cloneTools())
}

func loadEnv() error {
	// Load from user config directory first (global defaults)
	userConfigDir, err := userConfigDirFunc()
	if err == nil {
		globalEnvPath := filepath.Join(userConfigDir, "edgebot", ".env")
		if _, err := os.Stat(globalEnvPath); err == nil {
			if err := gotenv.Load(globalEnvPath); err != nil {
				return fmt.Errorf("error loading global .env file at %s: %w", globalEnvPath, err)
			}
		}
	}

	// Load from current directory (local overrides)
	envPath := ".env"
	if _, err := os.Stat(envPath); err == nil {
		if err := gotenv.Load(envPath); err != nil {
			return fmt.Errorf("error loading .env file: %w", err)
		}
	}

	return nil
}

func InitLogger(level string) {
	var slogLevel slog.Level
	switch level {
	case "debug":
		slogLevel = slog.LevelDebug
	case "info":
		slogLevel = slog.LevelInfo
	case "warn":
		slogLevel = slog.LevelWarn
	case "error":
		slogLevel = slog.LevelError
	default:
		slogLevel = slog.LevelInfo
	}
	handler := slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slogLevel})
	slog.SetDefault(slog.New(handler))
}

func LoadConfig() (*Config, error) {
	if err := loadEnvFunc(); err != nil {
		return nil, fmt.Errorf("error loading .env file: %w", err)
	}

	v := viper.New()
	v.SetConfigName("config")
	v.SetConfigType("yaml")
	registerDefaults(v)

	for _, path := range configPaths {
		v.AddConfigPath(path)
	}

	userConfigDir, err := userConfigDirFunc()
	var configPath string
	if err == nil {
		configPath = filepath.Join(userConfigDir, "edgebot")
		v.AddConfigPath(configPath)
	}

	if err := v.ReadInConfig(); err != nil {
		var notFound viper.ConfigFileNotFoundError
		if errors.As(err, &notFound) {
			defaultCfg := defaultConfig()
			if content, mErr := yaml.Marshal(defaultCfg); mErr != nil {
				slog.Warn("failed to marshal default config", "err", mErr)
			} else if configPath != "" {
				if mkErr := os.MkdirAll(configPath, 0o755); mkErr == nil {
					defaultConfigFile := filepath.Join(configPath, "config.yaml")
					if _, statErr := os.Stat(defaultConfigFile); os.IsNotExist(statErr) {
						if writeErr := atomicfile.Write(defaultConfigFile, content, 0o644); writeErr != nil {
							slog.Warn("failed to write default config", "err", writeErr)
						} else {
							defaultCfg.ConfigFile = defaultConfigFile
						}
					}
				} else {
					slog.Warn("failed to create config dir", "err", mkErr)
				}
			}

			applyEnvOverrides(defaultCfg)
			normalizeContextSize(defaultCfg)

			return defaultCfg, nil
		}
		return nil, fmt.Errorf("error reading config file: %w", err)
	}

	var config Config
	if err := v.Unmarshal(&config); err != nil {
		return nil, fmt.Errorf("error unmarshaling config: %w", err)
	}
	config.ConfigFile = v.ConfigFileUsed()

	applyEnvOverrides(&config)
	normalizeContextSize(&config)

	if config.Tools == nil {
		config.Tools = cloneTools()
	}

	if len(config.LLM.InputTypes) == 0 {
		if info := lookupModelInfo(config.LLM.Model); info != nil && len(info.InputTypes) > 0 {
			config.LLM.InputTypes = info.InputTypes
		}
	}

	config.LLM.ThinkEffort = normalizeThinkEffort(config.LLM.ThinkEffort)

	return &config, nil
}

// normalizeThinkEffort lowercases/trims llm.think_effort; unknown values are
// reset to "" (provider default) with a warning so old configs keep loading.
// applyEnvOverrides lets explicit environment variables override the loaded
// configuration (built-in defaults or config file), so containers can select
// the provider/model without editing config.yaml:
//
//	LLM_PROVIDER     overrides llm.provider
//	LLM_MODEL        overrides llm.model (when LLM_PROVIDER is unset, the
//	                 provider is auto-detected via LookupModelInfo, like
//	                 `edgebot config --model` does)
//	LLM_DECISION_MODEL overrides llm.decision_model (the `edgebot decide` default)
//	LLM_OCR_MODEL    overrides llm.ocr_model (the `edgebot ocr` default)
//	LLM_OCR_MMPROJ   overrides llm.ocr_mmproj (vision projector for the OCR model)
//	LLM_ASR_MODEL    overrides llm.asr_model (the ASR default)
//	LLM_CONTEXT_SIZE overrides llm.context_size (llamacpp context window)
//	LITERTLM_BACKEND overrides litertlm.backend
func applyEnvOverrides(cfg *Config) {
	if v := strings.TrimSpace(os.Getenv("LITERTLM_BACKEND")); v != "" {
		cfg.LitertLM.Backend = v
	}
	if v := strings.TrimSpace(os.Getenv("LLM_DECISION_MODEL")); v != "" {
		cfg.LLM.DecisionModel = v
	}
	if v := strings.TrimSpace(os.Getenv("LLM_OCR_MODEL")); v != "" {
		cfg.LLM.OCRModel = v
	}
	if v := strings.TrimSpace(os.Getenv("LLM_OCR_MMPROJ")); v != "" {
		cfg.LLM.OCRMMProj = v
	}
	if v := strings.TrimSpace(os.Getenv("LLM_ASR_MODEL")); v != "" {
		cfg.LLM.ASRModel = v
	}
	if v := strings.TrimSpace(os.Getenv("LLM_MODEL")); v != "" {
		cfg.LLM.Model = v
		if strings.TrimSpace(os.Getenv("LLM_PROVIDER")) == "" {
			if info := LookupModelInfo(v); info != nil {
				cfg.LLM.Provider = info.Provider
				cfg.LLM.InputTypes = info.InputTypes
			}
		}
	}
	if v := strings.TrimSpace(os.Getenv("LLM_PROVIDER")); v != "" {
		cfg.LLM.Provider = strings.ToLower(v)
	}
	if v := strings.TrimSpace(os.Getenv("LLM_CONTEXT_SIZE")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			cfg.LLM.ContextSize = n
		} else {
			slog.Warn("invalid LLM_CONTEXT_SIZE, ignoring it", "value", v)
		}
	}
}

// normalizeContextSize resets a non-positive llm.context_size to the default
// so an explicit 0/negative in config.yaml cannot disable the context cap.
func normalizeContextSize(cfg *Config) {
	if cfg.LLM.ContextSize <= 0 {
		slog.Warn("invalid llm.context_size, using default",
			"value", cfg.LLM.ContextSize, "default", DefaultContextSize)
		cfg.LLM.ContextSize = DefaultContextSize
	}
}

func normalizeThinkEffort(s string) string {
	v := strings.ToLower(strings.TrimSpace(s))
	if v == "" {
		return ""
	}
	switch v {
	case "none", "minimal", "low", "medium", "high", "xhigh", "max":
		return v
	default:
		slog.Warn("invalid llm.think_effort, using provider default",
			"value", s)
		return ""
	}
}

var getConfigPathFunc = getConfigPath

// ConfigDir returns the edgebot user-config directory (os.UserConfigDir()
// joined with "edgebot"), creating it if necessary. Shared with the stats and
// tools packages for their DB paths.
func ConfigDir() (string, error) {
	return getConfigPath()
}

func getConfigPath() (string, error) {
	userConfigDir, err := os.UserConfigDir()
	if err != nil {
		return "", err
	}
	configPath := filepath.Join(userConfigDir, "edgebot")
	if err := os.MkdirAll(configPath, 0755); err != nil {
		return "", err
	}
	return configPath, nil
}

// EdgebotDir returns ~/.edgebot, creating it if necessary.
func EdgebotDir() (string, error) {
	home, err := userHomeDirFunc()
	if err != nil {
		return "", err
	}
	dir := filepath.Join(home, ".edgebot")
	if err := os.MkdirAll(dir, 0755); err != nil {
		return "", err
	}
	return dir, nil
}

// LibDir returns ~/.edgebot/lib, the directory holding the in-process
// inference shared libraries (llama.cpp / LiteRT-LM).
func LibDir() (string, error) {
	dir, err := EdgebotDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, "lib"), nil
}

// ModelsDir returns ~/.edgebot/models/<provider> for the given provider.
func ModelsDir(provider string) (string, error) {
	dir, err := EdgebotDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, "models", provider), nil
}

func modelInList(modelName string, models []ModelInfo) bool {
	for _, m := range models {
		if m.Name == modelName {
			return true
		}
	}
	return false
}

func IsLitertLMModel(modelName string) bool {
	return modelInList(modelName, GetLitertLMModels())
}

func SaveConfig(cfg *Config) error {
	configFile := cfg.ConfigFile
	if configFile == "" {
		configPath, err := getConfigPathFunc()
		if err != nil {
			return fmt.Errorf("failed to get config path: %w", err)
		}
		configFile = filepath.Join(configPath, "config.yaml")
	}

	data, err := yaml.Marshal(cfg)
	if err != nil {
		return fmt.Errorf("failed to marshal config: %w", err)
	}

	if err := atomicfile.Write(configFile, data, 0o644); err != nil {
		return fmt.Errorf("failed to save config: %w", err)
	}

	return nil
}

func lookupModelInfo(modelName string) *ModelInfo {
	allModels := append([]ModelInfo{}, GeminiModels...)
	allModels = append(allModels, getOpenRouterModelsFunc()...)
	for _, m := range allModels {
		if m.Name == modelName {
			return &m
		}
	}
	return nil
}

func LookupModelInfo(modelName string) *ModelInfo {
	for _, m := range GetAllAvailableModels() {
		if m.Name == modelName {
			return &m
		}
	}
	return nil
}

func SaveModelWithProvider(modelName, provider string) error {
	cfg, err := LoadConfig()
	if err != nil {
		return fmt.Errorf("failed to load config: %w", err)
	}

	cfg.LLM.Model = modelName
	if provider != "" {
		cfg.LLM.Provider = provider
	} else if modelInList(modelName, GeminiModels) {
		cfg.LLM.Provider = "gemini"
	} else if IsLitertLMModel(modelName) {
		cfg.LLM.Provider = "litertlm"
	} else if modelInList(modelName, getOpenRouterModelsFunc()) {
		cfg.LLM.Provider = "openrouter"
	} else if IsLlamacppModel(modelName) {
		cfg.LLM.Provider = "llamacpp"
	} else {
		cfg.LLM.Provider = "ollama"
	}

	if info := LookupModelInfo(modelName); info != nil && len(info.InputTypes) > 0 {
		cfg.LLM.InputTypes = info.InputTypes
	} else {
		cfg.LLM.InputTypes = []string{"text"}
	}

	return SaveConfig(cfg)
}

// IsDecisionModel reports whether modelName is a locally available System
// One decision model (a llamacpp GGUF carrying decision metadata).
func IsDecisionModel(modelName string) bool {
	info := LookupModelInfo(modelName)
	return info != nil && info.Provider == "llamacpp" && info.ModelType() == ModelTypeDecision
}

// SaveDecisionModel records modelName as the default decision model used by
// `edgebot decide`. The name must be a locally available decision GGUF.
func SaveDecisionModel(modelName string) error {
	if !IsDecisionModel(modelName) {
		return fmt.Errorf("%q is not a local decision model (pull a System One GGUF with 'edgebot models pull <repo> <model.gguf>')", modelName)
	}
	cfg, err := LoadConfig()
	if err != nil {
		return fmt.Errorf("failed to load config: %w", err)
	}
	cfg.LLM.DecisionModel = modelName
	return SaveConfig(cfg)
}

// IsOCRModel reports whether modelName is a task-specific OCR model. Local
// GGUFs are classified from their metadata; remote models (and models without
// metadata) fall back to an "OCR" word in the name.
func IsOCRModel(modelName string) bool {
	if IsDecisionModel(modelName) {
		return false
	}
	info := LookupModelInfo(modelName)
	return info != nil && info.ModelType() == ModelTypeOCR
}

// IsOCRName reports whether a model name or id contains "OCR" as a word.
// OCR models are multimodal just like general vision LLMs, so the name/type is
// the signal used to tell them apart for non-local providers.
func IsOCRName(modelName string) bool {
	return ocrNameRe.MatchString(modelName)
}

// SaveOCRModel records modelName as the default OCR model used by
// `edgebot ocr`. The name must be a locally available (or listed) OCR model.
func SaveOCRModel(modelName string) error {
	if !IsOCRModel(modelName) {
		return fmt.Errorf("%q is not an OCR model (pull one with 'edgebot models pull <repo> <model.gguf> [mmproj.gguf]')", modelName)
	}
	cfg, err := LoadConfig()
	if err != nil {
		return fmt.Errorf("failed to load config: %w", err)
	}
	cfg.LLM.OCRModel = modelName
	return SaveConfig(cfg)
}

// IsASRModel reports whether modelName is a task-specific ASR model. Local
// GGUFs are classified from their metadata; remote models fall back to an
// ASR task word in the name.
func IsASRModel(modelName string) bool {
	if IsDecisionModel(modelName) || IsOCRModel(modelName) {
		return false
	}
	info := LookupModelInfo(modelName)
	return info != nil && info.ModelType() == ModelTypeASR
}

// IsASRName reports whether a model name or id contains an ASR task word
// (asr/whisper/transcribe/transcription) as a token.
func IsASRName(modelName string) bool {
	return asrNameRe.MatchString(modelName)
}

// SaveASRModel records modelName as the default ASR model. The name must be
// a locally available (or listed) ASR model.
func SaveASRModel(modelName string) error {
	if !IsASRModel(modelName) {
		return fmt.Errorf("%q is not an ASR model (pull one with 'edgebot models pull <repo> <model.gguf> [mmproj.gguf]')", modelName)
	}
	cfg, err := LoadConfig()
	if err != nil {
		return fmt.Errorf("failed to load config: %w", err)
	}
	cfg.LLM.ASRModel = modelName
	return SaveConfig(cfg)
}

// SetDefaultModel records modelName as a default, routing by model type:
// decision models become the `edgebot decide` default, OCR models the
// `edgebot ocr` default, ASR models the ASR default, everything else the
// chat LLM default. It returns ModelTypeDecision, ModelTypeOCR,
// ModelTypeASR or ModelTypeLLM so callers can message which default was set.
func SetDefaultModel(modelName, provider string) (string, error) {
	if IsDecisionModel(modelName) {
		if err := SaveDecisionModel(modelName); err != nil {
			return "", err
		}
		return ModelTypeDecision, nil
	}
	if IsOCRModel(modelName) {
		if err := SaveOCRModel(modelName); err != nil {
			return "", err
		}
		return ModelTypeOCR, nil
	}
	if IsASRModel(modelName) {
		if err := SaveASRModel(modelName); err != nil {
			return "", err
		}
		return ModelTypeASR, nil
	}
	if err := SaveModelWithProvider(modelName, provider); err != nil {
		return "", err
	}
	return ModelTypeLLM, nil
}

type ModelInfo struct {
	Name       string
	Provider   string
	Size       string
	ModifiedAt string
	InputTypes []string
	// Type is ModelTypeDecision for System One decision models, ModelTypeOCR
	// for task-specific OCR models, ModelTypeASR for task-specific ASR
	// models, and empty (meaning ModelTypeLLM) for everything else. Only
	// llamacpp GGUFs are metadata-probed; use ModelType() for display. Type
	// is the model's purpose, while InputTypes describes its modality: an
	// OCR model still has text+image input types.
	Type string
}

// Model types shown by the models command.
const (
	ModelTypeLLM      = "llm"
	ModelTypeDecision = "decision"
	ModelTypeOCR      = "ocr"
	ModelTypeASR      = "asr"
)

// ModelType returns the display type of the model: "decision" for System One
// decision models, "ocr" for task-specific OCR models, "asr" for
// task-specific ASR models, "llm" for everything else.
func (m ModelInfo) ModelType() string {
	if m.Type == ModelTypeDecision {
		return ModelTypeDecision
	}
	if m.Type == ModelTypeOCR {
		return ModelTypeOCR
	}
	if m.Type == ModelTypeASR {
		return ModelTypeASR
	}
	return ModelTypeLLM
}

var GeminiModels = []ModelInfo{
	{Name: "gemini-3.7-flash", Provider: "gemini", InputTypes: []string{"text", "image", "audio"}},
	{Name: "gemini-3.5-flash-lite", Provider: "gemini", InputTypes: []string{"text", "image", "audio"}},
	{Name: "gemma-4-31b-it", Provider: "gemini", InputTypes: []string{"text", "image"}},
	{Name: "gemma-4-26b-a4b-it", Provider: "gemini", InputTypes: []string{"text", "image"}},
}

// GetLitertLMModels lists the native LiteRT-LM models available on disk by
// scanning ~/.edgebot/models/litertlm/ for .litertlm files.
func GetLitertLMModels() []ModelInfo {
	dir, err := ModelsDir("litertlm")
	if err != nil {
		return nil
	}
	return scanModels(dir, "litertlm", ".litertlm", false)
}

// GetLlamacppModels lists the GGUF models on disk (excluding projector
// files). A model gets an input type for its linked projector only when the
// coupling registry links one: image for vision models, audio for ASR models
// (their projector carries the audio encoder); the association is never
// inferred from filenames.
func GetLlamacppModels() []ModelInfo {
	dir, err := ModelsDir("llamacpp")
	if err != nil {
		return nil
	}
	links, err := loadMMProjLinks(dir)
	if err != nil {
		slog.Warn("failed to read vision projector links", "err", err)
		links = map[string]string{}
	}
	var models []ModelInfo
	for _, m := range scanModels(dir, "llamacpp", ".gguf", true) {
		if isMMProjName(m.Name) {
			continue
		}
		if proj := linkedMMProjName(links, m.Name); proj != "" {
			if _, err := os.Stat(filepath.Join(dir, proj+".gguf")); err == nil {
				if m.ModelType() == ModelTypeASR {
					m.InputTypes = []string{"audio"}
				} else {
					m.InputTypes = []string{"text", "image"}
				}
			}
		}
		models = append(models, m)
	}
	return models
}

// isMMProjName reports whether a GGUF base name belongs to a vision projector.
func isMMProjName(name string) bool {
	return strings.Contains(strings.ToLower(name), "mmproj")
}

// FindLlamacppMMProjForModel returns the vision projector linked to modelName in
// the coupling registry, or "" when the model has no linked projector. The
// registry is written when a model and its projector are pulled together (or
// via `edgebot models link`); projectors are never guessed from filenames.
func FindLlamacppMMProjForModel(modelName string) (string, error) {
	dir, err := ModelsDir("llamacpp")
	if err != nil {
		return "", err
	}
	links, err := loadMMProjLinks(dir)
	if err != nil {
		return "", err
	}
	proj := linkedMMProjName(links, modelName)
	if proj == "" {
		return "", nil
	}
	path := filepath.Join(dir, proj+".gguf")
	if _, err := os.Stat(path); err != nil {
		if os.IsNotExist(err) {
			return "", nil
		}
		return "", fmt.Errorf("stat vision projector: %w", err)
	}
	return path, nil
}

// scanModels lists the files with the given extension in dir as ModelInfos.
// When probeGGUF is set, GGUF files are scanned for task-model metadata
// (decision, ASR, OCR) and marked accordingly; name-based fallbacks apply
// either way.
func scanModels(dir, provider, ext string, probeGGUF bool) []ModelInfo {
	entries, err := os.ReadDir(dir)
	if err != nil {
		if !os.IsNotExist(err) {
			slog.Warn("failed to scan models", "dir", dir, "err", err)
		}
		return nil
	}
	var models []ModelInfo
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasSuffix(strings.ToLower(name), strings.ToLower(ext)) {
			continue
		}
		// Trim suffix case-insensitively.
		modelName := name[:len(name)-len(ext)]
		info, err := entry.Info()
		size := ""
		if err == nil {
			size = FormatFileSize(info.Size())
		}
		m := ModelInfo{
			Name:     modelName,
			Provider: provider,
			Size:     size,
		}
		path := filepath.Join(dir, name)
		switch {
		case probeGGUF && IsDecisionModelFile(path):
			m.Type = ModelTypeDecision
		case probeGGUF && IsASRModelFile(path):
			m.Type = ModelTypeASR
		case probeGGUF && IsOCRModelFile(path):
			m.Type = ModelTypeOCR
		case IsASRName(modelName):
			m.Type = ModelTypeASR
		case IsOCRName(modelName):
			m.Type = ModelTypeOCR
		}
		models = append(models, m)
	}
	return models
}

func IsLlamacppModel(modelName string) bool {
	return modelInList(modelName, GetLlamacppModels())
}

// DeleteLocalModel removes a locally downloaded model file (llamacpp GGUF or
// litertlm .litertlm) and returns the paths of the removed files. Deleting a
// llamacpp model also deletes the vision projector (mmproj) files paired with
// it (same vision key, e.g. mmproj-<model>-f16.gguf). Remote models
// (ollama/gemini/openrouter) cannot be deleted.
func DeleteLocalModel(modelName string) ([]string, error) {
	if IsLitertLMModel(modelName) {
		dir, err := ModelsDir("litertlm")
		if err != nil {
			return nil, err
		}
		path, err := removeModelFile(filepath.Join(dir, modelName+".litertlm"))
		if err != nil {
			return nil, err
		}
		return []string{path}, nil
	}
	if IsLlamacppModel(modelName) {
		dir, err := ModelsDir("llamacpp")
		if err != nil {
			return nil, err
		}
		// Drop any coupling first so the registry never points at a deleted
		// model or projector.
		proj, err := deleteMMProjLink(dir, modelName)
		if err != nil {
			slog.Warn("failed to remove vision projector link", "model", modelName, "err", err)
		}
		path, err := removeModelFile(filepath.Join(dir, modelName+".gguf"))
		if err != nil {
			return nil, err
		}
		removed := []string{path}
		if proj != "" {
			projPath := filepath.Join(dir, proj+".gguf")
			if _, err := removeModelFile(projPath); err != nil {
				if !os.IsNotExist(err) {
					slog.Warn("failed to delete vision projector", "path", projPath, "error", err)
				}
			} else {
				removed = append(removed, projPath)
			}
		}
		return removed, nil
	}
	return nil, fmt.Errorf("model %q is not a locally downloaded model", modelName)
}

func removeModelFile(path string) (string, error) {
	if err := os.Remove(path); err != nil {
		if os.IsNotExist(err) {
			return "", fmt.Errorf("model file not found at %s", path)
		}
		return "", fmt.Errorf("failed to delete model file: %w", err)
	}
	return path, nil
}

// openRouterModelsURL is the OpenRouter API endpoint listing all models.
var openRouterModelsURL = "https://openrouter.ai/api/v1/models"

// openRouterModelsCache caches the fetched list of free OpenRouter models for
// a short TTL to avoid hitting the API on every models listing.
var (
	openRouterModelsCache    []ModelInfo
	openRouterModelsCached   time.Time
	openRouterModelsCacheTTL = 10 * time.Minute
	openRouterModelsMu       sync.Mutex
)

// getOpenRouterModelsFunc is swappable for tests.
var getOpenRouterModelsFunc = GetOpenRouterModels

// GetOpenRouterModels returns the list of free OpenRouter models, fetched
// from the OpenRouter API and cached briefly.
func GetOpenRouterModels() []ModelInfo {
	openRouterModelsMu.Lock()
	if openRouterModelsCache != nil && time.Since(openRouterModelsCached) < openRouterModelsCacheTTL {
		cached := openRouterModelsCache
		openRouterModelsMu.Unlock()
		return cached
	}
	openRouterModelsMu.Unlock()

	fetched := fetchOpenRouterFreeModels()

	openRouterModelsMu.Lock()
	openRouterModelsCache = fetched
	openRouterModelsCached = time.Now()
	cached := openRouterModelsCache
	openRouterModelsMu.Unlock()
	return cached
}

type openRouterModelsResponse struct {
	Data []struct {
		ID      string `json:"id"`
		Pricing struct {
			Prompt     string `json:"prompt"`
			Completion string `json:"completion"`
		} `json:"pricing"`
		Architecture struct {
			InputModalities  []string `json:"input_modalities"`
			OutputModalities []string `json:"output_modalities"`
		} `json:"architecture"`
	} `json:"data"`
}

// fetchOpenRouterFreeModels GETs openRouterModelsURL and keeps only the models
// whose prompt and completion pricing is zero and whose output modalities do
// not include audio (excludes music/sound generation models like Lyria).
func fetchOpenRouterFreeModels() []ModelInfo {
	client := &http.Client{Timeout: 15 * time.Second}
	resp, err := client.Get(openRouterModelsURL)
	if err != nil {
		slog.Debug("failed to fetch OpenRouter models", "error", err)
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		slog.Debug("openrouter models request failed", "status", resp.StatusCode)
		return nil
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		slog.Debug("failed to read OpenRouter models response", "error", err)
		return nil
	}
	var payload openRouterModelsResponse
	if err := json.Unmarshal(body, &payload); err != nil {
		slog.Debug("failed to parse OpenRouter models response", "error", err)
		return nil
	}
	var models []ModelInfo
	for _, m := range payload.Data {
		if !isZeroPrice(m.Pricing.Prompt) || !isZeroPrice(m.Pricing.Completion) {
			continue
		}
		if slices.Contains(m.Architecture.OutputModalities, "audio") {
			continue
		}
		inputTypes := m.Architecture.InputModalities
		if len(inputTypes) == 0 {
			inputTypes = []string{"text"}
		}
		models = append(models, ModelInfo{Name: m.ID, Provider: "openrouter", InputTypes: inputTypes})
	}
	return models
}

func isZeroPrice(s string) bool {
	f, err := strconv.ParseFloat(s, 64)
	return err == nil && f == 0
}

var getAvailableModelsFunc = GetAvailableModels

func GetAllAvailableModels() []ModelInfo {
	var models []ModelInfo
	if ollamaModels, err := getAvailableModelsFunc(); err == nil {
		models = append(models, ollamaModels...)
	}
	models = append(models, GeminiModels...)
	models = append(models, getOpenRouterModelsFunc()...)
	models = append(models, GetLitertLMModels()...)
	models = append(models, GetLlamacppModels()...)
	markTaskModelTypes(models)
	return models
}

// GetLocalModels returns the models available locally: the Ollama models
// installed on the local Ollama server plus the on-disk LiteRT-LM and
// llamacpp models. The Gemini and OpenRouter cloud catalogues are excluded,
// so listing local models needs no remote fetch.
func GetLocalModels() []ModelInfo {
	var models []ModelInfo
	if ollamaModels, err := getAvailableModelsFunc(); err == nil {
		models = append(models, ollamaModels...)
	}
	models = append(models, GetLitertLMModels()...)
	models = append(models, GetLlamacppModels()...)
	markTaskModelTypes(models)
	return models
}

// markTaskModelTypes flags models with an ASR/OCR task word in the name,
// skipping any whose type was already determined from GGUF metadata.
func markTaskModelTypes(models []ModelInfo) {
	for i := range models {
		if models[i].Type != "" {
			continue
		}
		if IsASRName(models[i].Name) {
			models[i].Type = ModelTypeASR
		} else if IsOCRName(models[i].Name) {
			models[i].Type = ModelTypeOCR
		}
	}
}

func GetAvailableModels() ([]ModelInfo, error) {
	client := &http.Client{Timeout: 10 * time.Second}
	resp, err := client.Get(ollamaTagsEndpoint())
	if err != nil {
		return nil, fmt.Errorf("failed to list models: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("failed to list models: unexpected status %s", resp.Status)
	}

	var payload ollamaTagsResponse
	if err := json.NewDecoder(io.LimitReader(resp.Body, 10<<20)).Decode(&payload); err != nil {
		return nil, fmt.Errorf("failed to list models: %w", err)
	}

	var modelList []ModelInfo
	for _, model := range payload.Models {
		modelList = append(modelList, ModelInfo{
			Name:     model.Name,
			Provider: "ollama",
		})
	}

	return modelList, nil
}

type ollamaTagsResponse struct {
	Models []struct {
		Name string `json:"name"`
	} `json:"models"`
}

// ollamaTagsEndpoint builds the Ollama /api/tags URL from OLLAMA_HOST, applying
// the same default host and scheme handling as the official Ollama client.
func ollamaTagsEndpoint() string {
	host := strings.TrimSpace(os.Getenv("OLLAMA_HOST"))
	if host == "" {
		host = "http://localhost:11434"
	} else if !strings.Contains(host, "://") {
		host = "http://" + host
	}
	return strings.TrimSuffix(host, "/") + "/api/tags"
}

func SelectModel() error {
	cfg, err := LoadConfig()
	if err != nil {
		return fmt.Errorf("failed to load config: %w", err)
	}

	models := GetAllAvailableModels()

	if len(models) == 0 {
		fmt.Printf("No models found. Please install models using 'ollama pull <model>'\n")
		return nil
	}

	fmt.Printf("Available Models:\n\n")

	for i, model := range models {
		mark := ""
		if model.Name == cfg.LLM.Model {
			mark += "*"
		}
		if model.Provider == "llamacpp" && cfg.LLM.DecisionModel != "" && model.Name == cfg.LLM.DecisionModel {
			mark += "D"
		}
		fmt.Printf("[%d] %-3s%s (%s)\n", i+1, mark, model.Name, model.Provider)
	}

	fmt.Printf("\nEnter number to select model (or press Enter to cancel): ")

	var input string
	_, _ = fmt.Scanln(&input)
	input = strings.TrimSpace(input)

	if input == "" {
		fmt.Printf("Selection cancelled.\n")
		return nil
	}

	choice, err := strconv.Atoi(input)
	if err != nil || choice < 1 || choice > len(models) {
		fmt.Printf("Invalid selection.\n")
		return nil
	}

	selectedModel := models[choice-1].Name
	selectedProvider := models[choice-1].Provider
	kind, err := SetDefaultModel(selectedModel, selectedProvider)
	if err != nil {
		return err
	}
	if kind == ModelTypeDecision {
		fmt.Printf("Decision model set to %s (used by `edgebot decide`)\n", selectedModel)
		return nil
	}
	fmt.Printf("Model set to %s (provider: %s)\n", selectedModel, selectedProvider)
	return nil
}

// GetCommandName returns the first word of a shell command string.
func GetCommandName(cmd string) string {
	parts := strings.Fields(cmd)
	if len(parts) > 0 {
		return parts[0]
	}
	return cmd
}

func GetEnvPaths() []string {
	var paths []string

	userConfigDir, err := userConfigDirFunc()
	if err == nil {
		globalEnvPath := filepath.Join(userConfigDir, "edgebot", ".env")
		paths = append(paths, globalEnvPath)
	}

	paths = append(paths, ".env")

	return paths
}

func LoadCommands(cfg *Config) []CommandInfo {
	var fileCmds []CommandInfo
	dirs := loadCommandDirs()
	for _, dir := range dirs {
		cmds, err := LoadCommandsFromDir(dir)
		if err != nil {
			slog.Debug("failed to load commands", "dir", dir, "err", err)
			continue
		}
		fileCmds = append(fileCmds, cmds...)
	}

	configCmds := make(map[string]CommandInfo)
	for name, prompt := range cfg.Commands {
		configCmds[name] = CommandInfo{
			Name:        name,
			Description: prompt,
			Prompt:      prompt,
		}
	}

	for _, cmd := range fileCmds {
		configCmds[cmd.Name] = cmd
	}

	var result []CommandInfo
	for _, cmd := range configCmds {
		result = append(result, cmd)
	}
	sort.Slice(result, func(i, j int) bool {
		return result[i].Name < result[j].Name
	})
	return result
}

func LoadCommandsFromDir(dir string) ([]CommandInfo, error) {
	if err := os.MkdirAll(dir, 0755); err != nil {
		return nil, fmt.Errorf("failed to create commands directory: %w", err)
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("failed to read commands directory: %w", err)
	}

	var commands []CommandInfo
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".md") {
			continue
		}
		cmd, err := parseCommandFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			slog.Warn("skip command file", "path", filepath.Join(dir, entry.Name()), "err", err)
			continue
		}
		cmd.Name = strings.TrimSuffix(entry.Name(), ".md")
		commands = append(commands, cmd)
	}

	return commands, nil
}

func loadCommandDirs() []string {
	var dirs []string

	homeDir, err := os.UserHomeDir()
	if err == nil {
		dirs = append(dirs, filepath.Join(homeDir, ".edgebot", "commands"))
	}

	cwd, err := os.Getwd()
	if err == nil {
		dirs = append(dirs, filepath.Join(cwd, ".edgebot", "commands"))
	}

	return dirs
}

func parseCommandFile(path string) (CommandInfo, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return CommandInfo{}, err
	}

	content := string(data)
	var cmd CommandInfo

	if strings.HasPrefix(content, "---") {
		parts := strings.SplitN(content, "---", 3)
		if len(parts) >= 3 {
			frontmatter := strings.TrimSpace(parts[1])
			var meta struct {
				Description string `yaml:"description"`
				Schema      string `yaml:"schema"`
			}
			if err := yaml.Unmarshal([]byte(frontmatter), &meta); err != nil {
				slog.Warn("invalid command frontmatter", "path", path, "err", err)
			} else {
				cmd.Description = meta.Description
				if meta.Schema != "" {
					cmd.Schema = filepath.Join(filepath.Dir(path), meta.Schema)
				}
			}
			cmd.Prompt = strings.TrimSpace(parts[2])
			return cmd, nil
		}
	}

	cmd.Prompt = strings.TrimSpace(content)
	return cmd, nil
}

func EnsureCommandsDir() error {
	cwd, err := os.Getwd()
	if err != nil {
		return err
	}
	localDir := filepath.Join(cwd, ".edgebot", "commands")
	return os.MkdirAll(localDir, 0755)
}

// FormatFileSize renders a byte count as a human-readable size (e.g. "1.5 MB").
func FormatFileSize(b int64) string {
	const unit = 1024
	if b < 0 {
		b = 0
	}
	if b < unit {
		return fmt.Sprintf("%d B", b)
	}
	div, exp := int64(unit), 0
	for n := b / unit; n >= unit; n /= unit {
		div *= unit
		exp++
		if exp >= len("KMGTPE")-1 {
			break
		}
	}
	if exp >= len("KMGTPE") {
		exp = len("KMGTPE") - 1
	}
	return fmt.Sprintf("%.1f %cB", float64(b)/float64(div), "KMGTPE"[exp])
}
