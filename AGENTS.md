# AGENTS.md

## Project

Interactive AI shell TUI (Bubbletea) with 5 LLM providers: Ollama, Gemini, OpenRouter, LitertLM, Llamacpp. OpenAI-compatible HTTP providers (Ollama, Gemini, OpenRouter) share `OpenAICaller` (`llm/openai.go`) via `NewProviderCaller` factory (`llm/providers.go`). Two in-process providers run no HTTP server: `llamacpp` uses `LlamacppCaller` (`llm/llamacpp.go`) with the `yzma` Go binding, and `litertlm` uses `LitertLMCaller` (`llm/litertlm.go`) with the `litertlm-go` binding.

Entry point: `main.go` → `cmd.Execute()`. Default command launches Bubbletea TUI in `cmd/shell.go` (MVU pattern), split by concern into `cmd/shell_render.go` (wrapping/rendering + transcript cache), `cmd/shell_commands.go` (input, autocomplete, menus, help), `cmd/shell_llm.go` (tool executor, request lifecycle, service/structured calls) and `cmd/shell_history.go` (history file).

## Commands

```
make build              # go build -o edgebot .
make install            # go install .
make proto              # regenerate service/proto/*.pb.go (needs protoc + plugins)
edgebot runtime install llamacpp|litertlm   # stage a native in-process runtime in ~/.edgebot/lib
edgebot runtime show                        # list installed native runtimes + versions
make coverage           # test + HTML report
make docker-build       # build edgebot:latest image (docker build -t edgebot:latest .)
make docker-up          # start edgebot via docker compose (docker compose up -d)
make docker-down        # stop edgebot compose stack (docker compose down)
go fmt ./... && go vet ./... && go build -o edgebot . && go test ./...
```

Docker: `Dockerfile` (multi-stage `golang:1.27-bookworm` → `debian:bookworm-slim`, `CGO_ENABLED=0`, `ENTRYPOINT ["docker-entrypoint.sh"]` + `libvulkan1` for the optional GPU backend; the CPU runtime bundles its dependencies and the downloader is Go-native, so no `curl`/`unzip`) and `docker-compose.yml` (bot-only: single `edgebot-bot` service, `image: ghcr.io/cesto93/edgebot:latest` + `build: .`, `command: ["bot"]`, `restart: unless-stopped`; provider/model via env overrides `LLM_PROVIDER=litertlm`/`LLM_MODEL=gemma-4-E2B-it` plus `LITERTLM_MODEL_REPO=litert-community/gemma-4-E2B-it-litert-lm`, `LITERTLM_MODEL_FILE=gemma-4-E2B-it.litertlm`, `LITERTLM_BACKEND=cpu` (no Ollama wiring) — l'entrypoint `docker-entrypoint.sh` installa la runtime via `edgebot runtime install litertlm --dir "$LIB_DIR"` (stesso `libfetch` del binding litertlm-go; platform dedotta dal binario, scrittura atomica, riuso se presente), fa `edgebot models pull` del `.litertlm` se assente (un fallimento non blocca il force della config) e forza `config --provider litertlm --model gemma-4-E2B-it --backend cpu`; mounts `./:/workspace` plus named volumes `edgebot-config`/`edgebot-data` for `~/.config/edgebot` and `~/.edgebot`, `env_file: .env`).

## Packages

| Directory | Contents |
|-----------|----------|
| `cmd/` | Cobra commands: default (TUI shell), `config`, `commit`, `decide` (System One decision models via llamacpp), `ocr` (image/PDF text extraction via the configured OCR model), `models` (with `pull`/`link` subcommands), `runtime` (with `install llamacpp|litertlm` and `show` subcommands for native runtime provisioning via the yzma CLI and litertlm-go `libfetch`), `commands`, `agents`, `stats`, `context`, `service`, `bot` (Telegram) |
| `config/` | Viper YAML config, model lists (OpenRouter free models fetched live, 10 min cache; Ollama models fetched over plain HTTP from `OLLAMA_HOST` `/api/tags` — the `github.com/ollama/ollama` module was dropped because govulncheck flagged its server CVEs), `.env` loading via `gotenv`, model↔projector coupling registry (`mmproj.go` → `~/.edgebot/models/llamacpp/mmproj.json`), the command allowlist (`allowed.go`). Free OpenRouter models filtered by zero pricing and `architecture.output_modalities` (audio-only excluded); `InputTypes` from `input_modalities` |
| `llm/` | `Agent`, `Caller`, `RawCaller` (adds `CallStructured`), `ToolExecutor`, 6 tool definitions, `NewProviderCaller`/`NewProviderCallerRaw` factory (shared `newProviderCaller` helper), `ProviderConfig`, system prompts (`BuildPrompt`, `PlanPrompt`, `BotPrompt`, `ChatPrompt`), `LlamacppCaller`, `LitertLMCaller`, decision-model helpers (`llm/decide.go`: `ResolveDecisionModelPath`, `OpenDecisionModel` via yzma `exp/decide.Open`, `BuildChoiceQuestion`/`BuildScoreQuestion`/`BuildNoulQuestion`, `ParseDecisionState`, `FormatDecisionResponse`). Tool dispatch via `ToolExecutorPolicy` (`llm/executor.go`, ctx-aware `ExecuteTool`, pluggable confirm/execute hooks, `CommandTimeout`, `ReadDenylist`) shared by shell/CLI/service/bot; `NewConfirmPolicy` helper; `NoopExecutor` runs nothing. Shared `decodeDataURL` in `llm/decode.go` (validates `data:` prefix/`;base64`, supports padded+unpadded). Agents: `build` (all tools), `plan` (ReadFile only), `bot` (ReadFile+KV only with Telegram prompt), `chat` (no tools) via `GetAgentDefs`/`GetAgentDef` (returns cloned tool maps); `NewAgentFor` intersects agent allowed tools with user toggles; `NewAgentForSession` adds backend + think effort + AGENTS.md + skills (chat skips AGENTS.md/skills). `OpenAICaller` records the configured `Provider` (URL sniffing is only a fallback), has a 60s default timeout (`LLM_TIMEOUT` overrides; `ProviderConfig.Timeout`), retries 429/5xx/transport failures twice with jittered backoff (honoring `Retry-After`, capped at 30s, stopped by cancellation; error bodies bounded to 1 KiB), 10-hop tool limit, `TrimSuffix` baseURL, `LimitReader` 10MiB, empty `ToolCallID` fallback, `response_format` omitted after hop 0, explicit `Body.Close` (no defer-in-loop), persists `usage` via `stats.RecordUsage`. Gemini thought signatures (`llm/types.go` `ExtraContent`, `llm/openai.go` `ensureGeminiThoughtSignatures`): `tool_calls[].extra_content.google.thought_signature` (+ message/part level) is replayed verbatim each hop; missing first-call signatures on Gemini are backfilled with `skip_thought_signature_validator` so old transcripts don't 400. Unified think effort (`llm/think.go`: none/minimal/low/medium/high/xhigh/max, `""` = provider default) is sent as `reasoning.effort` on OpenRouter and `reasoning_effort` on other OpenAI-compatible providers (Ollama/Gemini; Gemini rejects unknown `reasoning` with 400), maps to `NoThink` on llamacpp when `none`, and is ignored (debug-logged) on litertlm. `WithThink` factory variants (`NewProviderCallerWithThink`, `NewProviderCallerRawWithThink`, `NewOpenAICallerWithThink`) carry it; plain `NewProviderCaller` defaults to unset. `NewConfirmPolicy` delegates command matching to `config.IsAllowedCommand`; `GetAgentDefs` clones maps |
| `tools/` | `RunCommand`/`RunCommandContext` (bash -c, process-group kill, 2m default timeout, 100 KiB output cap), `ReadFile` (256 KiB cap) + `IsReadDenied` (`shell.read_denylist`), `WriteFile` (atomic via `internal/atomicfile`, preserves mode), KV store (bbolt with 1s timeout), `GetDistro`, `GetShell` |
| `stats/` | Persistent token usage store (bbolt at `~/.config/edgebot/usage.db`): `RecordUsage`, `GetStats`, `Reset` |
| `internal/atomicfile/` | Shared crash-safe write helper (temp file + chmod + fsync + rename) used by `config.SaveConfig`, the initial config file and `tools.WriteFile` |
| `service/` | gRPC service over a unix socket at `~/.edgebot/service.sock` (`MaxMsgSize` in `socket.go`). `server.go` (`Server`, swappable `callLLM`) builds the agent via `llm.NewAgentForSession` and runs tools via `ServiceExecutor`; `client.go` (`Client`, `IsActive`, `Chat`, `Stop`, `ErrUnavailable`); `convert.go` maps `llm.Message` ↔ proto including Gemini `thought_signature` (tool/message/part level). `ChatRequest.think_effort` carries the session think effort (invalid values rejected as response errors). Wire types in `service/proto/` (committed; `make proto` to regenerate) |

## Config layering

1. `~/.config/edgebot/.env` (global)
2. `./.env` (local overrides)
3. `config.yaml` from `./` or `~/.config/edgebot/`

`.env.example` documents the recognized env vars. Defaults come from one `defaultConfig()` (viper defaults, the no-file fallback and the generated `config.yaml` all derive from it): provider=ollama, model=granite4:3b-h, log_level=info, confirm=true, allowed_commands=ls,pwd,git, command_timeout=2m, read_denylist=[] (opt-in), agent=build, agent_files=true, skills=true, llm.think_effort="" (provider default), llm.ocr_model="" (unset). `LLM_TIMEOUT` overrides the HTTP request timeout (default 60s). litertlm backend defaults to `cpu`. Explicit env overrides win over config.yaml: `LLM_PROVIDER` → `llm.provider`, `LLM_MODEL` → `llm.model` (auto-detects provider via `LookupModelInfo` when `LLM_PROVIDER` is unset, mirroring `edgebot config --model`), `LLM_DECISION_MODEL` → `llm.decision_model` (the `edgebot decide` default, empty = unset), `LLM_OCR_MODEL` → `llm.ocr_model` (the `edgebot ocr` default), `LLM_OCR_MMPROJ` → `llm.ocr_mmproj` (optional projector), `LLM_TIMEOUT` → HTTP caller timeout, `LITERTLM_BACKEND` → `litertlm.backend` (see `applyEnvOverrides`). `docker-compose.yml` sets `LLM_PROVIDER=litertlm`/`LLM_MODEL=gemma-4-E2B-it` for the bot stack. All 6 tools enabled by default. Set via `edgebot config --think-effort low` (empty resets).

Config uses named `LLMConfig`/`ShellConfig`/`LitertLMConfig` types; `ShellConfig.MarshalYAML` writes `command_timeout` as a duration string ("2m"). Config and file writes are atomic via `internal/atomicfile`.

`agent_files` toggles AGENTS.md support: `llm.GetAgentFiles(true)` loads `~/.config/edgebot/AGENTS.md` and `./AGENTS.md` as extra system-prompt instructions. Toggle via `edgebot config --agent-files=false`.

`skills` toggles skills support: `llm.GetSkills(true)` scans `~/.agents/skills/*/SKILL.md` and `./skills/*/SKILL.md` (standard agent-skills layout with YAML frontmatter `name`/`description`). Only a compact index (`llm.GetSkillsPrompt`) is injected into the system prompt; the model reads full SKILL.md contents on demand via `ReadFile`. Toggle via `edgebot config --skills=false`.

Logging uses `log/slog`; call `config.InitLogger(cfg.LogLevel)` after `LoadConfig()`.

## Testing

```bash
go test ./...
go test -v -run TestName ./package
go test -cover ./...
go test -tags=integration -v -run TestName ./cmd
go test -run XXX -fuzz FuzzName -fuzztime=10s ./config
```

Conventions: table-driven tests, `t.Run()` subtests, function variable mocking (`userConfigDirFunc`, `loadEnvFunc`, `dbPathFunc`). `config/main_test.go` `TestMain` stubs `getOpenRouterModelsFunc`/`getAvailableModelsFunc` and points `userHomeDirFunc` at a temp dir, so package tests never hit the network or scan the developer's GGUFs — new tests can still swap those funcs and inherit the stubs back.

CI (`make`-free, `.github/workflows/ci.yml`) enforces `gofmt`, `go vet`, `go mod tidy`, `golangci-lint` (`.golangci.yml`, `govet/errcheck/ineffassign/staticcheck/unused`, QF/ST style checks off), `shellcheck` (docker entrypoint), `govulncheck`, `go test -race -shuffle=on`, an allowlist fuzz smoke test, a 45% coverage floor and `jscpd` (0 clones). Dependabot (`.github/dependabot.yml`) updates Go modules, Actions and Docker weekly. Keep lint clean locally: `go run github.com/golangci/golangci-lint/v2/cmd/golangci-lint@latest run` (the distro/1.5x binaries predate Go 1.27 and cannot typecheck this module).

Copy-paste detection: `jscpd` reads the root `.jscpd.json` (min 50 tokens, ignores `service/proto/**` generated code and `*_test.go`). Run `jscpd .` before/after refactors; keep production duplication near zero.

Integration tests (`//go:build integration`, `go test -tags=integration ./cmd`) run the real inference stack only against the three local llamacpp models (`cmd/integration_llamacpp_test.go` constants: `integrationLLMModel` = LFM3-1.7B-QAD-Q4_0, `integrationOCRModel` = MiniCPM-OCR-1_0-Q4_K_M, `integrationDecisionModel` = d1-2B-Q4_K_M): `requireLlamacppModel` fails with an actionable message when a GGUF is missing from `~/.edgebot/models/llamacpp/`. `TestRunCommitWithRealLLM` and `TestRunStructuredCommandWithRealLLM` exercise the llm model (commit + GBNF structured extraction); `TestRunOCRWithRealModel` renders a synthetic digits PNG (`writeOCRTestImage`) and runs the OCR model with its MiniCPM mmproj (`requireOCRMMProj`: `llm.ocr_mmproj` > mmproj-model-f16-4x.gguf, skipping the d1 projector); `TestRunDecideWithRealModel` runs the decision GGUF in a `go run .` **subprocess** and `t.Fatalf`s on any failure — the lfm3-d1 decision type is unsupported on the previous yzma version (known bug), so the test fails (not skips) until a yzma upgrade fixes it.

## TUI conventions (cmd/shell.go)

- `/` commands: help, get-config, config, models, agent, reset, add-cmd, exit, quit
- `@filepath` for image attachments (base64 encoded)
- Tool execution requires confirmation unless command is in `allowed_commands`
- `/agent` opens a selection menu; `m.cfg.Agent` is persisted to config. `ElaborateMessage` builds the agent via `llm.NewAgentForSession(...)`
- Transcript renders in a `bubbles/viewport` (scroll: PgUp/PgDn, Shift+Up/Down, Home/End, mouse wheel; `followOutput` tails new turns, hint shown when detached). User/AI turns render as rounded bordered blocks (`renderUserBlock`/`renderAIBlock`); input + confirm/loading stay pinned in the footer
- Lipgloss styles: `promptStyle`, `systemStyle`, `userStyle`, `errorStyle`, `cmdStyle`, `helpStyle`, `dimStyle`

## Debug flag (cmd/cmd.go)

Persistent `--debug` flag on the root command. `cmd.initLogger(cfg)` temporarily forces debug level in memory. All subcommands must call `initLogger(cfg)` after `config.LoadConfig()`.

## Config command (cmd/config.go)

- Usable as `edgebot config` (shows current config via `PrintConfig`) or `edgebot config --flag value`
- Flags: `--provider`, `--model`, `--decision-model`, `--ocr-model`, `--ocr-mmproj`, `--agent`, `--agent-files`, `--skills`, `--log-level`, `--confirm`, `--allowed-commands`, `--command-timeout`, `--read-denylist`, `--backend`, `--think-effort`, `--enable-tool`, `--disable-tool`, `--add-cmd`, `--rm-cmd`
- `--model` without `--provider` auto-detects provider via `config.LookupModelInfo`; a decision model name is routed to the decision default and an OCR model name to the OCR default (with a note) instead of the chat model; `--decision-model` validates via `config.SaveDecisionModel`; `--ocr-model` validates via `config.IsOCRModel` (empty clears it); `--ocr-mmproj` records the OCR projector; `--add-cmd` uses `name=prompt` format

## Commands command (cmd/commands.go)

- Usable as `edgebot commands` (lists custom commands) or `edgebot commands --run <name> [args...]`; `-o` / `--output` writes structured output to a file
- `--run` looks up via `config.LoadCommands` (merges `.edgebot/commands/*.md` files and config `commands` map)
- Command args that are existing files are read into the prompt (`cmd/input.go`): images become multimodal `[]ContentPart`, `.txt`/`.md`/`.pdf` appended as text
- **Structured commands**: a command file whose frontmatter has a `schema: <path>` field (resolved relative to the command file dir) runs via `CallStructured` with a `response_format: json_schema` envelope, bypassing the service. This replaces the removed `extract` command.
- Regular commands use `llm.NewAgentForSession` with `llm.ToolExecutorPolicy{}` (no confirmation); prints final assistant text to stdout
- Final-response extraction is shared via `cmd/llm_result.go` `lastAssistantText(resultMessages)` (also used by `commit`): errors on no/empty response, returns the trimmed final assistant string — don't re-inline the `len==0`/`Content.(string)` tail

## Commit command (cmd/commit.go)

- Usable as `edgebot commit` or via `go run . commit`
- `-A` / `--all` stages all changes; `-d` / `--dry-run` prints without committing (and unstages if used with `-A`); `--decision-model <name>` overrides the pre-filter model; `--no-filter` skips pre-filtering
- When a decision model is available (`--decision-model`, `llm.decision_model`, or legacy llamacpp chat model pointing at a decision GGUF), each staged file (`git diff --cached --name-only -z`) is asked a noul question ("should this file be given to the LLM for generating the commit message?", state = filename + diff truncated to `commitMaxFileDiffChars`) via `commitOpenDecider` (swappable `llm.OpenDecisionModel`); excluded files are dropped and the diff is rebuilt from included per-file diffs (`git diff --cached -- <file>`), with include/exclude lists printed. Skipped when `--no-filter`, no model configured, no files listed, or any per-file diff unreadable/empty; falls back to the full diff when nothing is excluded or everything is excluded (usage recorded via `stats.RecordUsage` under `llamacpp`)
- Sends `git log --oneline -5` + `git diff --cached` as context; uses `llm.NewProviderCaller` with `llm.NoopExecutor` (no tools)
- Diff truncated to `commitMaxDiffChars` runes (marked) so prompts fit small local contexts; `<think>` sections stripped via `stripThinkBlock` (also drops dangling unclosed tags); Gemma thinking channel blocks (`<|channel>...<channel|>`, dangling starts, bare `thought` labels, `<|think|>`/`<|turn>`/`<bos>`/`<eos>` sentinels) stripped too since Gemma-on-Gemini-API leaks thoughts into the message; llamacpp capped to `commitMaxTokens` with `NoThink` set
- Strips markdown code fences, writes to a temp file, runs `git commit -F <file>`

## Decide command (cmd/decide.go)

- Usable as `edgebot decide --request req.json` (TypeSafe `/v1/systemone` JSON file, `-` for stdin) or single-question mode: `--state`/`--state-file` plus exactly one of `--choice`/`--score`/`--noul` (`"instructions|..."` pipe-separated; choice options are `name` or `name=description`)
- Self-describing System One GGUFs only (`decide.Open`: openjev/lev/laya/kev, no config sidecar); resolved via `llm.ResolveDecisionModelPath` in `~/.edgebot/models/llamacpp/` (`.gguf` fallback like `LlamacppCaller`); `--model` defaults to the configured decision model (`llm.decision_model`, set via `edgebot config --decision-model`), with a legacy fallback to the chat model when it points at a decision GGUF
- `--both-orders` averages choice questions over both option orders; `-o` / `--output` writes the indented JSON response to a file; input tokens recorded via `stats.RecordUsage` under provider `llamacpp`; never routes through the service (local-only, like structured commands)

## Runtime command (cmd/runtime.go)

- Usable as `edgebot runtime install llamacpp`, `edgebot runtime install litertlm`, or `edgebot runtime show`; the single entry point for staging the native in-process runtimes in `~/.edgebot/lib` (no Makefile targets)
- `install llamacpp`: stages the llama.cpp shared libraries by delegating to the yzma CLI (`yzma install --lib <dir>`), so the libs always match the binding (CUDA/ROCm/CPU auto-detection and digest verification stay in yzma). The CLI is looked up on `PATH`; when missing it is built into a temporary `GOBIN` with `go install github.com/hybridgroup/yzma@<version from debug.ReadBuildInfo>` (needs Go + network) and the temp dir is removed afterwards. Edgebot deliberately does **not** import yzma `pkg/download`: that package pulls go-getter's cloud SDKs into the module graph and triples the binary size. Default dir `~/.edgebot/lib` (where `LlamacppCaller` loads from); flags `--version` (empty = yzma's pinned `DefaultVersion`, `YZMA_VERSION` env), `--processor` (empty = yzma auto-detect), `--verify` (`available`/`require`/`off`), `--dir`, `--force` (skips the "already installed" check and passes `--upgrade`). yzma writes `yzma-install.json` in the lib dir, which `runtime show` reads (locally decoded, no yzma import) for version/processor
- `install litertlm`: downloads the official LiteRT-LM C-API runtime with the litertlm-go `pkg/libfetch` helper (same downloader the binding uses), so the staged library always matches the binding's supported ABI
- `install litertlm` defaults to upstream `v0.19.1` / C API 1.0.0 (`libfetch.DefaultVersion`, overridable with `--version` or `LITERTLM_VERSION`) and stages the unified `liblitert-lm.so` (`.dylib`/`.dll` on macOS/Windows) in `$LITERTLM_LIB` or `~/.edgebot/lib`
- `install litertlm` flags: `--version`, `--platform` (`linux_x86_64`/`linux_arm64`; default host), `--backend` (fallback-prebuilt hint, default `cpu`), `--dir`, `--force`; existing unified libraries are reused (`libfetch` is idempotent), `--force` removes the unified + legacy files first. After a successful install, pre-1.0.0 main/aux libraries (`liblitertlm_c_cpu.so`, `libGemmaModelConstraintProvider.so`, `libLiteRt*.so`, …) are deleted because C API 1.0.0 bundles them, and `litertlm-install.json` records version/platform/backend for `runtime show`
- `runtime show [--dir]` prints RUNTIME/STATUS/VERSION/BACKEND/SIZE/LIBRARY for both runtimes plus an install hint for missing ones; each runtime is probed at the dir the provider actually loads from (`LITERTLM_LIB` for litertlm, `config.LibDir()` otherwise). Detection: `download.LibraryName(runtime.GOOS)` (`libllama.so`) and `litertlmUnifiedLibName(platform)` (`~/.edgebot/lib/liblitert-lm.so`)

## Extract command (cmd/extract.go)

> Removed. Structured extraction is now a structured command (frontmatter `schema:` field). See `cmd/commands.go` and `cmd/shell.go`. File reading helpers live in `cmd/input.go` (`readInputFile`, `readPDF`, `isImage`, `encodeImage`, `buildCommandContent`, `buildCommandTextAndImages`).

## Models command (cmd/models.go, cmd/models_pull.go)

- Usable as `edgebot models`, `edgebot models pull <repo> [model] [mmproj]`, or `edgebot models link <model> <mmproj>`. With only a repo, the tree API (`/api/models/<repo>/tree/main`) is queried and the root-level `.gguf`/`.litertlm` files are listed for interactive selection (number or exact filename; a single candidate is chosen automatically). If the repo contains an `mmproj` GGUF it is assumed to be wanted and pulled too (single projector auto-selected, several offered as a menu); LiteRT-LM models skip this
- Model↔projector coupling is explicit and persisted in `~/.edgebot/models/llamacpp/mmproj.json` (`config/mmproj.go`: `SaveMMProjLink`, `FindLlamacppMMProjForModel`, `MMProjLinksFile`): written by `pull` when a model and its projector are downloaded together and by `models link`; removed by `--delete`. Runtime never infers a projector from filenames
- Lists models in a table (Model, Provider, Type, Size, Input Types); current model prefixed with `* `. Type is `decision` for llamacpp GGUFs carrying System One decision metadata (`<arch>.decision.type`), `ocr` for OCR models (GGUF metadata `general.name`/`general.basename` contains "OCR", or a remote model name contains it; see `config.IsOCRModelFile`/`IsOCRName`), `llm` otherwise. OCR models keep `text, image` input types: Type is purpose, InputTypes is modality
- `-s` / `--set <model>` sets the current model; `-d` / `--delete <model>` deletes a local GGUF/`.litertlm` file (also removes the projector linked in `mmproj.json` and drops the link). `--set` routes through `config.SetDefaultModel`: decision models become the `decide` default, OCR models the `ocr` default, everything else the chat default. Chat default marked `*`, decision default `D`, OCR default `O` (legend printed under the table)
- For llamacpp, Size from GGUF file info. Input types: gemini hardcoded; openrouter from API `input_modalities`; llamacpp `text, image` only when `mmproj.json` links the model to an existing projector; ollama/litertlm `-`
- `pull` downloads from HuggingFace; `.litertlm` → `~/.edgebot/models/litertlm/`, else `.gguf` → `~/.edgebot/models/llamacpp/`. A pulled GGUF with decision metadata is recorded via `config.SaveDecisionModel`; an OCR GGUF via `config.SaveOCRModel` (and the second file is also recorded as `llm.ocr_mmproj`); anything else becomes the chat default. A second downloaded file is linked as the model's projector (`config.SaveMMProjLink`)
- Validates `repo` (`owner/name`) and `filename` (no path traversal); `http.Client` with 10 min timeout; progress bar; auto-updates config after all downloads (`config.SaveModelWithProvider`, or the decision/OCR routes above); cleans up partial files on failure (explicit `Close` before `Remove`)

## OCR command (cmd/ocr.go)

- Usable as `edgebot ocr <image|pdf>...`; uses `llm.ocr_model` (set via `edgebot config --ocr-model`, `LLM_OCR_MODEL`, `models --set`, or automatically by pulling an OCR GGUF). Errors with a setup hint when unset
- Flags: `-m`/`--model`, `--mmproj`, `--mode text|table|formula` (default `text`), `-p`/`--prompt` (overrides mode), `--dpi` (default 200), `--pages N|FIRST-LAST`, `-o`/`--output`
- Prompts come from the MiniCPM-OCR card: `Text Recognition:`, `Table Recognition:`, `Formula Recognition:`. No system prompt, no tools, no service/agent route (like `decide`/structured commands)
- Images go through `encodeImage`; PDFs are rasterized with `pdftoppm -png -r <dpi>` (poppler-utils) into a temp dir, OCR'd page by page in numeric order, joined with blank lines
- llamacpp callers run with `CtxSize=8192` (dense pages) and `MaxTokens=4096`; `--mmproj` > `llm.ocr_mmproj` > the projector linked to the model in `mmproj.json`
- Usage is recorded via `stats.RecordUsage` by the callers; output is trimmed and `-o` writes `<text>\n`

## Skills command (cmd/skills.go)

- Usable as `edgebot skills`, `edgebot skills --pull <git-url>`, or `edgebot skills delete <name>...` (aliases `rm`/`remove`)
- Lists `llm.GetSkills(cfg.Skills)` in a table (NAME, DESCRIPTION, PATH)
- `delete` resolves names against `llm.GetSkills(true)` (works even when `skills` is disabled), matching the SKILL.md frontmatter name or the directory name in either `~/.agents/skills` or `./skills` (both copies deleted when duplicated); names are validated (non-empty, no `/\`, `.`/`..`) and every target's `SKILL.md` is checked under a `skills` root before any removal, so an unknown name deletes nothing
- Warns when `skills` is disabled in config
- `--pull <git-url>` shallow-clones the repo (`git clone --depth 1`, via the shared `execCommand` mock) and installs every directory containing a `SKILL.md` into `~/.agents/skills/`; existing skills with the same dir name are replaced (reported as Updated), then the list prints. Handles both `skills/<name>/SKILL.md` repos (e.g. run-llama/llamaparse-agent-skills) and root-level skill dirs

## Agents command (cmd/agents.go)

- Usable as `edgebot agents`
- Lists `llm.GetAgentDefs()` in a table (AGENT, DESCRIPTION, TOOLS); current agent prefixed with `* `; sorted; `text/tabwriter`
- `-s` / `--set <agent>` validates against `llm.GetAgentDefs()` and persists via `config.SaveConfig`

## Stats command (cmd/stats.go)

- Usable as `edgebot stats`
- Aggregated token usage table (CALLS, INPUT, OUTPUT, CACHED, REASONING, TOTAL, COST + TOTAL row) from `stats.GetStats()`
- `--reset` clears all usage

## Context command (cmd/context.go)

- Usable as `edgebot context`
- Shows AGENTS.md files read into context (path, word count, token estimate) plus the active agent's system prompt size
- `--prompt` prints the system prompt; `--agents` prints the AGENTS.md texts; `--skills` prints the skills index sent to the agent (with per-skill descriptions)
- Uses `llm.GetAgentFileInfo(cfg.AgentFiles)`; warns when `agent_files` is disabled. Also lists skills via `llm.GetSkills(cfg.Skills)` and their index token cost; warns when `skills` is disabled

## Service command (cmd/service.go)

- Usable as `edgebot service` (foreground), `service --stop`, or `service --status`
- grpc-go server on unix socket `~/.edgebot/service.sock`; stale socket removed when no live service answers `Ping`. `startService(cfg)` passes `shell.read_denylist` to `Server.ReadDenylist`
- Sessions route through the service when `service.IsActive()` (shell, custom commands, commit); `cmd/service_helpers.go` provides `chatRequestFromConfig` and `chatWithServiceFallback(ctx, ...)` (falls back to local only on `service.ErrUnavailable`; caller cancellation propagates)
- `service.Client.Chat` classifies failures: only `codes.Unavailable` becomes `ErrUnavailable` (detail kept, wrapped), a cancelled/expired context surfaces `ctx.Err()`, and application errors stay visible. The shell hides the transcript error bubble for `context.Canceled`

## Bot command (cmd/bot.go)

- Usable as `edgebot bot` (Telegram long-polling bot)
- Token from `--token` or `TELEGRAM_BOT_TOKEN` env (loaded via `.env`); `--allow-from` / `TELEGRAM_ALLOWED_CHAT_IDS` restricts to chat IDs or @usernames (empty = allow everyone); validates via `getMe`
- Long polls `getUpdates` (30s), per-chat `[]llm.Message` history with `/reset` and `/help` handling; sends `typing` chat action and splits replies >4096 chars. A striped per-chat mutex (`botChatLockStripes`, locked before the global semaphore) serializes one chat's messages; message text is only logged at debug level
- Pure `net/http` Telegram client (no external deps): `telegramClient` (`getMe`, `getUpdates`, `sendMessage`, `sendChatAction`)
- Forwards to dedicated `bot` agent (`llm.NewAgentForSession("bot",...).CallLLM` with `BotPrompt` and tools `ReadFile, KVGet, KVList, KVSet` only) via `botExecutor` (mirrors `ServiceExecutor` confirm policy); falls back to service when `service.IsActive()` via `service.Chat` + `ErrUnavailable` check (forces `req.Agent="bot"`)

## CI workflows (.github/workflows)

- `ci.yml`: on push/PR to `master` — `gofmt` check, `go vet`, `go mod tidy` drift check, `golangci-lint` (`golangci-lint-action` + `.golangci.yml`), `shellcheck`, `govulncheck`, build, `go test -race -shuffle=on -coverprofile`, allowlist fuzz smoke (`FuzzIsAllowedCommand`), coverage floor (45%), `jscpd` duplication gate
- `docker.yml`: on push to `main`/`master` or `v*.*.*` tags, builds multi-arch (`linux/amd64`, `linux/arm64`) image via Buildx/QEMU and pushes to `ghcr.io/<owner>/edgebot` (`latest` on default branch, short SHA, tag ref)

## Key gotchas

- `config.LoadConfig()` may return partial defaults on error — check both return values
- `.env` files loaded at startup via `gotenv.Load()` — place API keys there, not in config.yaml
- KV store at `~/.config/edgebot/kv_store.db`; usage stats at `~/.config/edgebot/usage.db`
 - System prompts are Go constants in `llm/prompt.go`, copied to `~/.edgebot/BUILDPROMPT.md`/`PLANPROMPT.md`/`BOTPROMPT.md`/`CHATPROMPT.md` on first run — always read from there, never local file
- Tool execution is bounded: `shell.command_timeout` (default 2m, process group killed) and 100 KiB output cap; `ReadFile` returns at most 256 KiB with a truncation marker
- 100 char soft line limit, Go 1.27.0+ (CI pins `1.27.x`; `go.mod` is authoritative — newer linters built with older Go cannot typecheck this module)
- Command allowlist: `config.IsAllowedCommand` (`config/allowed.go`) is the single implementation used by the shell, bot, service and `llm.NewConfirmPolicy`. It receives the **full** command (never `GetCommandName(cmd)`), splits on unquoted `;`/`&`/`|`/newline and requires every segment's first word to be allowed, and rejects commands containing `` ` ``/`$`/`\`/`<`/`>`/parens/`\r` or unbalanced quotes. So `ls; rm -rf /` needs confirmation even when `ls` is allowed. Do not re-implement first-word matching elsewhere.
 - Llamacpp: `model` config is the GGUF filename without extension (`.gguf` appended as fallback). Run `edgebot runtime install llamacpp` for libs (delegates to the yzma CLI, which stages them in `~/.edgebot/lib`); place GGUFs in `~/.edgebot/models/llamacpp/`. Structured output uses a GBNF grammar (`jsonSchemaToGBNF`, `llm/gbnf.go`) with `llama.SamplerInitGrammar` (grammar sampler freed via `SamplerFree`; it must be added to the sampler chain BEFORE greedy — reversed order lets greedy pick invalid tokens like a reasoning model's `<think>` prefix, which aborts the process via an uncaught C++ exception). `applyChatTemplate` (`llm/llamacpp.go`) falls back to the builtin `chatml` template with a `slog.Warn` when the model's own template fails to render (e.g. Spark-X2.5 uses Jinja features newer than the bundled llama.cpp); both text (`buildPrompt`) and vision (`buildVisionPrompt`) paths share it, and share the message-assembly loop via `buildChatMessages` (content formatter callback; the vision callback collects decoded image payloads in marker order). Image input uses yzma's `pkg/mtmd` (`setupVision`, `buildVisionPrompt`/`generateVision`) when a vision projector is linked to the model (`--mmproj`/`llm.ocr_mmproj` > `config.FindLlamacppMMProjForModel()`, which reads `~/.edgebot/models/llamacpp/mmproj.json` — the coupling written by `models pull`/`models link`; no filename inference, so an unlinked/text-only model just logs at debug level and runs without image support); init failures degrade to text-only; token counts use `llama.Tokenize` for both paths. mmproj files are excluded from `config.GetLlamacppModels()`. Audio input is not supported. `CtxSize` overrides the 4096-token context, `MaxTokens` overrides the generation cap (generation is further capped to the remaining context; vision uses `nPast`, including image tokens), `NoThink` pre-fills an empty ` thinking` block for short-form tasks. `generateVision` no longer double-frees bitmap on failure. Prefill is chunked into `n_batch` pieces with explicit positions (`decodePrompt` via `BatchInit`/`Batch.Add`); prompts longer than `n_ctx` fail cleanly instead of tripping `GGML_ASSERT`. Default sampler chain is penalties (`1.1`/`64`) + greedy.
 - LitertLM: `litertlm-go` binding v0.8.1, which requires upstream LiteRT-LM v0.19.1+ (C API 1.0.0). `edgebot runtime install litertlm` stages the runtime with the binding's `pkg/libfetch` downloader: version `v0.19.1` (`LITERTLM_VERSION`), platform from `runtime.GOOS/GOARCH` (`LITERTLM_PLAT` override), destination `$LITERTLM_LIB` or `~/.edgebot/lib`. C API 1.0.0 ships one unified `liblitert-lm.so` (`.dylib`/`.dll`) that bundles the former aux/GPU plugins; the loader opens the short name `litert-lm` first and falls back to legacy names. Legacy `liblitertlm_c_*.so`/`libGemmaModelConstraintProvider.so` files are removed after a successful install. `.litertlm` models live in `~/.edgebot/models/litertlm/`. `client()` pre-flights the unified lib (missing/empty → actionable error naming `edgebot runtime install litertlm`). Backend from config `litertlm.backend` (default `cpu`), overridable via `$LITERTLM_BACKEND`. The unified CPU runtime no longer links `libvulkan.so.1`; the Docker image still ships `libvulkan1` for the optional GPU backend. A single client is cached per (lib dir, model path, backend) with `\x00` delimiter, created on `context.Background()`, lock not held during fetch. Tools are manual-dispatch `RawTool`s (max 5 hops, errors on limit); multimodal uses `SendMulti`; `CallStructured` prompt-engines the schema.
- `/models` menu scans `config.GetLlamacppModels()` / `config.GetLitertLMModels()`; `config.IsLlamacppModel()` / `IsLitertLMModel()` used by `SaveModelWithProvider` for provider auto-detection.
- GGUF metadata scanning (`config/gguf.go`) must go through `newGGUFReader` (buffered) and `skip` (buffered `Discard`). Seeking once per array element used to cost two syscalls per tokenizer token, making `edgebot models` take ~2s for a handful of GGUFs; the buffered reader brings it to ~25ms.
 - Service: `service.IsActive()` pings the socket; `ServiceExecutor` denies non-allowed `RunCommand`s and all `WriteFile` when `confirm` is true; structured commands never route through the service. Wire types regenerate via `make proto` (not needed to build).
 - Shared `~/.edgebot` dirs resolved via `config.EdgebotDir()`, `config.LibDir()`, `config.ModelsDir(provider)`; the user-config dir (`os.UserConfigDir()/edgebot`, auto-created) via `config.ConfigDir()` (used by `stats`/`tools` for their DB paths — never copy the dir-join there). Helpers: `config.GetCommandName(cmd)`, `config.FormatFileSize(b)` (capped at `P`, handles `b<0`).
 - `config.GetOpenRouterModels()` is mutex-protected (10 min TTL, lock not held during fetch); `config.LoadCommands` merges home then cwd (cwd wins); `cmd/commands` lists merged commands. `SaveModelWithProvider` uses `LookupModelInfo`.
 - Raw think-tag literals (angle-bracketed `think` open/close tags) and similar pseudo-HTML tokens get stripped or mangled when written to files through the agent tooling — build them at runtime from rune values instead (see `cmd/shell_think_test.go` `thinkOpen`/`thinkClose`), and beware that comment/read displays may not match on-disk bytes for such text.
 - `cmd/bot.go`: `splitTelegramMessage` is rune-aware (4096 char limit, rune-level cut); `parseAllowList` returns nil for empty allowlist; Telegram poll uses bounded concurrency (10); `sendMessageChunk` validates `json.Marshal`/`ReadAll` errors; `sendChatAction` defers close + checks status; per-chat history capped at 50; `KV` bbolt has 1s timeout. `botExecutor`/`ServiceExecutor` share `llm.NewConfirmPolicy`.
 - `cmd/shell_*.go`: the TUI is split by concern (`shell.go` model/update, `shell_render.go` rendering, `shell_commands.go` input/menus, `shell_llm.go` agent calls, `shell_history.go` history). `ElaborateMessage` (in `shell_llm.go`) uses `sync.Mutex` for `messages`, explicit `Body.Close` pattern, `sync.Once` for `cancelChan`, `select` non-blocking confirmation send, history `Up=+1/Down=-1` with `saveHistory` trailing newline + error handling. Think-leak stripping in the chat UI: `appendLLMResult` runs assistant content through `stripThinkBlock` before display (think blocks, Gemma channel tokens, leftover sentinels never reach the transcript; the API history keeps the original), and `runStructuredMessage` strips think leakage before `prettyJSONOrRaw`. `runStructuredMessage` uses shared `structuredResponseFormat`/`prettyJSONOrRaw` via `cmd/structured_helpers.go`. `View` word-wraps the transcript to terminal width (`wrapShellText`/`wrapShellTextWithPrefix`, `viewWidth`, 80 fallback) since Bubbletea alt-screen clips over-wide lines instead of soft-wrapping. `View` goes through `transcriptBody`, which memoizes the rendered transcript in `ShellModel.transcript` keyed on message count, width, menu signature/selection and suggestions (any count change, including a reset, invalidates it) — Bubbletea calls `View` on every message, so re-wrapping the whole conversation per keystroke was pure waste. User/AI turns are bordered blocks (`renderTurnBlock`, lipgloss `Width` excludes the border so blocks use `outer-2`); the viewport height is recomputed in `View` from the footer height via `lipgloss.Height`. `scrollHint` shows a persistent `scroll %` indicator whenever content overflows (plain Up/Down navigate input history, so scrolling would otherwise be undiscoverable).
 - `cmd/models_pull.go`: `validateRepo` uses strict regex, `O_EXCL` create to avoid TOCTOU, error body included on non-200; `splitRepoFiles` excludes nested paths and separates `mmproj` projectors; testable via the `fetchRepoFiles` var.
  - `cmd/commit.go`: `Backend` included in service request, staged changes reset via named-return defer on dry-run/error, fence stripping via regex, `git commit` var renamed `gitCommit`. Decision pre-filter (`filterDiffWithDecisionModel`/`askIncludeFile`/`stagedFileList`/`stagedFileDiff`, swappable `commitOpenDecider`): noul include/exclude per staged file, `--decision-model`/`--no-filter` flags, falls back to full diff on any failure/empty result.
