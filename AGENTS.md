# AGENTS.md

Interactive AI shell TUI (Bubbletea/Cobra, Go 1.27 — `go.mod` is authoritative; 100-char soft line limit). Entry: `main.go` → `cmd.Execute()`; default command = TUI in `cmd/shell.go`, split into `shell_render.go` (rendering/transcript cache), `shell_commands.go` (input/menus), `shell_llm.go` (agent calls/tool executor), `shell_history.go`. User docs: `README.md`; env vars: `.env.example`. Never read `.env` (private; use `.env.example`).

## Providers & architecture

- 5 providers: Ollama/Gemini/OpenRouter share `OpenAICaller` (`llm/openai.go`) via `NewProviderCaller{,Raw,WithThink}` factory (`llm/providers.go`). `llamacpp` (`llm/llamacpp.go`, yzma) and `litertlm` (`llm/litertlm.go`, litertlm-go) are in-process — no HTTP server, need native libs + models staged (below).
- Agents (`llm/agents.go`): `build` (all tools), `plan` (ReadFile), `bot` (ReadFile+KV, Telegram prompt), `chat` (none). Build sessions via `llm.NewAgentForSession` (intersects agent tools with user toggles; adds AGENTS.md/skills unless `chat`). Don't hand-roll agents/prompts.
- Tool dispatch is unified in `llm.ToolExecutorPolicy` (`llm/executor.go`, ctx-aware, `CommandTimeout`, `ReadDenylist`) shared by shell/CLI (`cmd/service_helpers.go: chatWithServiceFallback`)/service/bot; `NoopExecutor` runs nothing. Reuse it, don't fork dispatch.
- System prompts are constants in `llm/prompt.go`, copied to `~/.edgebot/{BUILD,PLAN,BOT,CHAT}PROMPT.md` on first run and read from there — never edit/read a local prompt file as source of truth.
- `llm.GetAgentFiles` loads `~/.config/edgebot/AGENTS.md` + `./AGENTS.md`; `llm.GetSkills` scans `~/.agents/skills/*/SKILL.md` + `./skills/*/SKILL.md` (only a compact index enters the prompt; model reads full files via ReadFile). Toggled by `agent_files`/`skills` config.

## Commands

```bash
make check      # gofmt -l + go vet + go test -race ./...
make lint       # golangci-lint via `go run ...@latest` (distro/1.5x binaries predate Go 1.27, cannot typecheck)
make dup        # jscpd .  — CI gate: 0 clones, min 50 tokens (.jscpd.json ignores service/proto/**, *_test.go)
make build      # go build -o edgebot .
make proto      # regenerate service/proto/*.pb.go (needs protoc; generated files committed, NOT needed to build)
go test -run TestName ./pkg        # single test;  go test ./...  full suite
go test -run XXX -fuzz FuzzIsAllowedCommand -fuzztime=10s ./config
make integration                    # -tags=integration ./cmd — needs 3 local GGUFs, FAILS (not skips) if missing
edgebot runtime install llamacpp|litertlm   # stage native libs in ~/.edgebot/lib; `runtime show` lists them
```

Verify before finishing: `gofmt`, `go vet`, build, tests, `make lint`, `make dup`. CI (`.github/workflows/ci.yml`, push/PR to `master`) also enforces `go mod tidy` drift, `shellcheck docker-entrypoint.sh`, `govulncheck`, `-race -shuffle=on`, 45% coverage floor.

## Config

- Single source of defaults: `defaultConfig()` in `config/config.go` (viper defaults, no-file fallback, generated `config.yaml` all derive from it) — change defaults there only. Defaults: provider `ollama`, model `granite4:3b-h`, `confirm=true`, allowed `ls,pwd,git`, `command_timeout=2m`, `agent=build`, `agent_files`/`skills=true`, litertlm backend `cpu`, `think_effort=""`, `context_size=16384` (llamacpp only; clamped to the model's trained context length at init).
- Layering: `~/.config/edgebot/.env` → `./.env` (local wins, via gotenv) → `config.yaml` in `./` or `~/.config/edgebot/`. Explicit env overrides file (`applyEnvOverrides`): `LLM_PROVIDER`, `LLM_MODEL` (provider auto-detected via `LookupModelInfo` when provider unset), `LLM_DECISION_MODEL`, `LLM_OCR_MODEL`, `LLM_OCR_MMPROJ`, `LLM_ASR_MODEL`, `LLM_CONTEXT_SIZE`, `LITERTLM_BACKEND`; `LLM_TIMEOUT` = HTTP caller timeout (default 60s). Full list in `.env.example`.
- `LoadConfig()` error ≠ partial defaults in all paths — check the error. Named `LLMConfig`/`ShellConfig`/`LitertLMConfig`; `ShellConfig.MarshalYAML` writes `command_timeout` as duration string.
- All config/file writes go through `internal/atomicfile` (temp+fsync+rename, preserves mode) — reuse it, never write in place.
- Shared dirs: `config.EdgebotDir()/LibDir()/ModelsDir(provider)` for `~/.edgebot`; `config.ConfigDir()` for `os.UserConfigDir()/edgebot` (KV/usage DBs) — don't re-join paths by hand.
- Every subcommand must call `initLogger(cfg)` (`cmd/cmd.go`) after `LoadConfig()` so root `--debug` works. Logging is `log/slog` to stderr.
- Model defaults are routed by type: `config.SetDefaultModel` sends decision GGUFs → `llm.decision_model`, OCR models → `llm.ocr_model`, ASR models → `llm.asr_model`, else chat model. `edgebot config --model` auto-detects provider the same way. Reuse these helpers.

## Safety-critical invariants (don't re-implement)

- Command allowlist has ONE implementation: `config.IsAllowedCommand` (`config/allowed.go`) — receives the FULL command, splits on unquoted `;`/`&`/`|`/newline requiring every segment allowed, rejects `` ` ``/`$`/`\`/`<`/`>`/parens/`\r`/unbalanced quotes. `llm.NewConfirmPolicy` delegates to it. Never do first-word matching elsewhere (shell/bot/service all share it).
- Tool bounds: `RunCommand` = `bash -c`, process-group kill at `shell.command_timeout` (default 2m), 100 KiB output cap; `ReadFile` 256 KiB cap + opt-in `shell.read_denylist` globs (`tools.IsReadDenied`).
- Service (`service/`, gRPC over `~/.edgebot/service.sock`): when `service.IsActive()`, shell/custom-commands/commit route through it and fall back locally ONLY on `service.ErrUnavailable` (caller cancellation propagates; only `codes.Unavailable` maps to it). Structured commands, `decide`, and `ocr` NEVER route through the service. With `confirm=true` the service denies non-allowed commands and all `WriteFile` (can't prompt). `ChatRequest.think_effort` carries session effort; invalid values are response errors. `ChatRequest.context_size` carries `llm.context_size` (llamacpp only).
- Think effort (`llm/think.go`: none/minimal/low/medium/high/xhigh/max, `""`=provider default) maps differently per provider: `reasoning.effort` on OpenRouter, `reasoning_effort` on other OpenAI-compatible (Gemini 400s on unknown `reasoning`), `NoThink` on llamacpp when `none`, ignored (debug-logged) on litertlm.
- Gemini thought signatures (`llm/types.go ExtraContent`, `llm/openai.go ensureGeminiThoughtSignatures`): `tool_calls[].extra_content.google.thought_signature` must be replayed verbatim each hop; missing first-call signatures are backfilled with `skip_thought_signature_validator`. Don't strip/clone-drop it; `service/convert.go` preserves it across the wire.
- Raw think-tag literals (angle-bracketed think open/close) get stripped/mangled when written via agent tooling — build them from runes at runtime in tests (see `cmd/shell_think_test.go` `thinkOpen`/`thinkClose`); display text may not match on-disk bytes.

## Provider quirks

### llamacpp / yzma
- `edgebot runtime install llamacpp` installs in-process via `download.GetWithContext` from `github.com/hybridgroup/yzma/pkg/download` (linked, not a CLI): `--processor`/`--verify`/`--version` map onto `HasCUDA`/`HasROCm` auto-detect, `ParseVerifyPolicy`, and the pin-aware `Install`. The supported release is `download.DefaultTag()` straight from the linked binding — never mirror it in a constant. This pulls `hashicorp/go-getter` cloud SDK transitives into the binary (26 → 66 MB; `aws-sdk-go-v2`/`klauspost/compress`/`go-jose` pinned past their govulncheck findings). A plain install auto-updates an older staged runtime to that pinned release: `llamaVersionBehind` compares the install record against the pinned tag, `supportedBuild` resolving the release's nightly-tag so a newer staged nightly is never downgraded. An explicit `--version` installs that tag; `--force` reinstalls regardless.
- Structured output: GBNF grammar (`llm/gbnf.go`) via `llama.SamplerInitGrammar` — grammar sampler MUST be added to the chain BEFORE greedy, else greedy can emit invalid tokens (e.g. `<think>`) and abort via uncaught C++ exception. Free it with `SamplerFree`.
- `applyChatTemplate` falls back to yzma's Go Jinja engine (`renderJinjaTemplate`, for templates libllama rejects like cohere's namespace/set) and only then to builtin `chatml` + `slog.Warn`; text and vision/media paths share `buildChatMessages`. Prefill is chunked (`decodePrompt`, explicit positions); prompts > `n_ctx` must fail cleanly, not trip `GGML_ASSERT`.
- Vision/audio projector coupling is EXPLICIT in `~/.edgebot/models/llamacpp/mmproj.json` (`config/mmproj.go`, written by `models pull`/`models link`): runtime NEVER infers a projector from filenames; unlinked model = text-only (debug log). Resolution: `--mmproj` > `llm.ocr_mmproj` > `mmproj.json` link. mmproj files excluded from `GetLlamacppModels()`. Audio input goes through the same mtmd media path as images (native helper decodes wav/mp3/flac and resamples); encoder-decoder audio models (cohere_asr_v2) use the encode-first flow in `generateEncDecMedia` (one media chunk per mtmd batch, `ProcessTypeEncode` before any text decode, else GGML_ASSERT abort; cross-attention sees one media chunk, so long audio tokenized into several chunks gets one generated response per chunk, concatenated, with KV/sampler reset between chunks — mirroring llama-mtmd-cli) and need an embeddings-enabled context plus a recent llama.cpp runtime (staged b12774 doesn't know the arch; a plain `runtime install llamacpp` now auto-updates to the supported release, or pin one with `--version X --force`).
- Model config = GGUF filename without extension (`.gguf` appended as fallback; same for decision-model resolution in `llm/decide.go`).

### litertlm / litertlm-go
- Runtime staged by `runtime install litertlm` using the binding's `pkg/libfetch` — version is `libfetch.DefaultVersion` (override `--version`/`LITERTLM_VERSION`); do NOT hardcode a version in docs/code (it drifts from `go.mod`'s binding). A plain install auto-updates an older staged runtime to `litertlmRuntimeVersion` (also when the requested platform/backend differs from the install record); `--force` reinstalls regardless. Unified `liblitert-lm.so` (C API 1.0.0) bundles former aux libs; legacy `liblitertlm_c_*.so` etc. are deleted post-install. `.litertlm` models in `~/.edgebot/models/litertlm/`.
- One client cached per (lib dir, model path, backend), lock NOT held during fetch; `client()` pre-flights the unified lib and errors naming `edgebot runtime install litertlm`. Tools are manual-dispatch `RawTool`s (max 5 hops); structured output is schema-prompting, not native.

### OpenAI-compatible (Ollama/Gemini/OpenRouter)
- `OpenAICaller`: 60s default timeout (`LLM_TIMEOUT`/`ProviderConfig.Timeout`), retries 429/5xx/transport twice with jittered backoff (honors `Retry-After`, cap 30s, ctx-cancel stops), 10-hop tool limit, 10 MiB `LimitReader`, `response_format` omitted after hop 0, explicit `Body.Close` (no defer-in-loop), usage persisted via `stats.RecordUsage`. Provider recorded from config, not URL sniffing.
- Ollama models fetched over plain HTTP from `OLLAMA_HOST/api/tags` — the `github.com/ollama/ollama` module was dropped (govulncheck server CVEs); don't re-add it. OpenRouter free models fetched live, 10-min mutex cache (lock not held during fetch), filtered by zero pricing + `input_modalities` (audio-only excluded). Gemini has NO hardcoded model catalogue: its models never appear in `edgebot models`/`GetAllAvailableModels`/`LookupModelInfo` and the provider is never auto-detected from a model name — set it explicitly (`--provider gemini --model <name>` / `LLM_PROVIDER`+`LLM_MODEL`); `SaveModelWithProvider`/`LoadConfig` then fall back to text-only input types. Don't re-add a static Gemini list (it went stale and broke `TestModelInListGemini`/`TestLookupModelInfo`).

## Models / GGUF

- `config/gguf.go` scanning MUST use `newGGUFReader` + buffered `skip` (per-element seeks made `edgebot models` take ~2s vs ~25ms). Type detection: `decision` (System One `.decision.type` metadata), `asr` (`general.architecture` is an ASR arch like `cohere_asr_v2`/`whisper`, or `general.tags` has an ASR tag like `automatic-speech-recognition` — bare `audio` tag excluded; name fallback `asr`/`whisper`/`transcribe` token; linked projector grants `audio` input, not `image`), `ocr` (name/metadata contains "OCR" — still `text,image` input types; type ≠ modality), else `llm`.
- `pull` (HuggingFace): `.litertlm`→litertlm dir, else GGUF→llamacpp dir; a pulled decision/OCR GGUF records the corresponding default; a second file is linked as projector in `mmproj.json`. Validate repo (`owner/name`, strict regex) + filename (no traversal); `O_EXCL` create; clean up partials with explicit `Close` before `Remove`.

## TUI (`cmd/shell*.go`)

- Transcript is a `bubbles/viewport`; `View` word-wraps to terminal width (`wrapShellText`, 80 fallback) because Bubbletea alt-screen clips rather than soft-wraps. `transcriptBody` memoizes rendering keyed on count/width/menu/selection — any count change (incl. reset) invalidates; don't re-wrap per keystroke.
- Charm is v2 (`charm.land/{bubbletea,bubbles,lipgloss}/v2`, not the deprecated `github.com/charmbracelet/*` v1 modules): `View() tea.View` via `shellView` (AltScreen + `MouseModeCellMotion` are declarative there, no program options), keys are `tea.KeyPressMsg` matched on `msg.String()` (`"esc"`, `"pgup"`, `"shift+up"`, `"ctrl+c"`…), viewport uses `New(WithWidth/WithHeight)` + `SetWidth/SetHeight`/`Width()`/`Height()`.
- `appendLLMResult` strips think leakage (`stripThinkBlock`: think blocks, Gemma `<|channel>` tokens, sentinels) for DISPLAY only — API history keeps original content. `/` commands: help, get-config, config, models, agent, reset, add-cmd, exit, quit. `@filepath` attaches images (base64).
- Shared final-text extraction: `cmd/llm_result.go lastAssistantText` (also used by `commit`) — don't re-inline the no/empty-response tail. Structured responses share `structuredResponseFormat`/`prettyJSONOrRaw` (`cmd/structured_helpers.go`).

## Commands worth knowing (flags in `--help`/README)

- `commit`: optional decision-model pre-filter — per staged file (`git diff --cached --name-only -z`), noul question via `commitOpenDecider` (swappable `llm.OpenDecisionModel`); any unreadable diff / all-excluded / none-configured → fall back to full diff. `--no-filter`/`--decision-model` flags; diff truncated to `commitMaxDiffChars`; think/Gemma leakage stripped.
- `decide`: local-only System One GGUFs via `llm.OpenDecisionModel` (yzma `exp/decide`), usage recorded under `llamacpp`. `ocr`: local-only, MiniCPM prompts, PDFs rasterized via `pdftoppm` (poppler-utils) page-by-page; llamacpp `CtxSize=8192`/`MaxTokens=4096`. `transcribe`: local ASR GGUFs (wav/mp3/flac only — native mtmd decode), fresh caller per file (llamacpp KV/encoder state can't be reused across files), `--prompt` default "Transcribe the audio."; templates libllama can't render (cohere namespace/set) fall back to yzma's Go Jinja engine in `renderJinjaTemplate` before chatml.
- Structured commands: frontmatter `schema: <path>` (relative to command file) → `CallStructured` with `json_schema`, bypassing service. This replaced the removed `extract` command — don't resurrect it. File args are read in `cmd/input.go` (images→multimodal, txt/md/pdf→text).
- `bot`: Telegram long-poll, per-chat history (cap 50, striped mutex serializes a chat), `bot` agent only, message text logged at debug level only. `splitTelegramMessage` is rune-aware (4096).

## Testing quirks

- Conventions: table-driven, `t.Run()`, function-var mocking (`userConfigDirFunc`, `dbPathFunc`, `execCommand`, `fetchRepoFiles`, `commitOpenDecider`, …). `config/main_test.go TestMain` stubs network fetchers + temp home for the whole package — new config tests inherit that; swapping funcs must restore the stubbed values.
- Integration (`cmd/integration_llamacpp_test.go`, `-tags=integration`): real stack against 3 local models (LFM3-1.7B LLM, MiniCPM-OCR, d1-2B decision in `~/.edgebot/models/llamacpp/`); `requireLlamacppModel` FATALS with install hint when missing. `TestRunDecideWithRealModel` runs `go run .` in a subprocess and currently fails (known yzma lfm3-d1 bug) until yzma is upgraded — don't "fix" it by skipping.
- Stats DB `~/.config/edgebot/usage.db`, KV `~/.config/edgebot/kv_store.db` (bbolt, 1s timeout).

## Docker

- `Dockerfile`: multi-stage `golang:1.27-bookworm` → `debian:bookworm-slim`, `CGO_ENABLED=0`, entrypoint installs litertlm runtime + pulls model + forces litertlm/cpu/gemma-4-E2B-it config (a pull failure must not block config forcing). `docker-compose.yml`: bot-only stack, provider/model via env, named volumes for config/data, `env_file: .env`. `libvulkan1` shipped only for the optional GPU backend.
