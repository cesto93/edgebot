# Edgebot

An interactive shell powered by AI (**Ollama, Gemini, OpenRouter, LitertLM, Llamacpp**) that helps you with commands, explanations, and automation directly from your terminal.

## Features

- **Interactive AI Chat**: Ask questions about shell commands, scripting, or general knowledge.
- **Rich TUI**: Built with Bubbletea, featuring a modern interface with command history, autocomplete, and real-time feedback.
- **System Awareness**: Automatically detects your Linux distribution and shell to provide tailored advice.
- **Autonomous Tool Use**: The AI can execute shell commands (`RunCommand`), read files (`ReadFile`), and write files (`WriteFile`) autonomously (with your confirmation).
- **Multi-Provider Support**: Ollama, Google Gemini, OpenRouter, LitertLM, and in-process Llamacpp (via yzma).
- **OCR**: Extract text, tables, and formulas from images and PDFs with a dedicated local OCR model (`edgebot ocr`).
- **Configurable**: Easily switch models and providers via a YAML configuration file.

## Prerequisites

- **Go**: Version 1.27.0 or later.
- **Providers**:
  - **Ollama**: Must be running locally (default, port 11434).
  - **Gemini**: Requires `GEMINI_API_KEY` environment variable.
  - **OpenRouter**: Requires `OPEN_ROUTE_KEY` environment variable.
  - **LitertLM**: In-process LiteRT-LM via litertlm-go. Requires a `.litertlm` model and the LiteRT-LM shared libraries (see LitertLM Provider).
  - **Llamacpp**: In-process llama.cpp via yzma. Requires GGUF model and yzma libs in `~/.edgebot/models/llamacpp/` (see Installation).
- **LLM Model**: By default, it expects the `granite4:3b-h` model, but this can be changed in the config.

## Installation

You can build and install the binary using the provided Makefile:

```bash
# Clone the repository
git clone https://github.com/yourusername/edgebot.git
cd edgebot

# Build the binary
make build

# Or install it to your $GOPATH/bin (the binary only; native libs are separate)
make install

# Stage the native runtimes used by the in-process providers
edgebot runtime install llamacpp   # or: edgebot runtime install litertlm
edgebot runtime show               # list what is installed
```

## Usage

Start the interactive shell by running:

```bash
edgebot
```

### Interactive Commands

Within the `edgebot >` prompt, you can use the following commands (with or without the `/` prefix):

- **Type anything**: Send a request to the AI (e.g., "how do I find large files?").
- **`help`**: Show the help menu.
- **`get-config`**: See current model and configuration file location.
- **`models`**: Open a menu to select the model.
- **`reset`**: Clear the chat history.
- **`exit` or `quit`**: Close the shell.

### TUI Shortcuts

- **Arrows (↑/↓)**: Navigate through command history.
- **Tab**: Trigger autocomplete for commands.
- **Ctrl+C**: Stop the current operation or exit.
- **Esc**: Cancel the current request or clear the input.

### CLI Commands

Besides the interactive shell, edgebot exposes one command per workflow:

```bash
edgebot commands [--run <name> [args...] [-o out.json]]
edgebot commit [-A] [-d] [--decision-model <name>] [--no-filter]
edgebot decide --request req.json | --state ... --choice|--score|--noul ...
edgebot ocr <image|pdf>... [-m model] [--mmproj path] [--mode text|table|formula]
edgebot transcribe <audio-file>... [-m model] [--mmproj path] [-p prompt] [-o out.txt]
edgebot models [--set <model>]
edgebot models pull <repo> [model] [mmproj]
edgebot models link <model> <mmproj>
edgebot models delete <model>
edgebot agents [--set <agent>]
edgebot skills
edgebot skills pull <git-url>
edgebot skills delete <name>...
edgebot stats [--reset]
edgebot context [--prompt] [--agents] [--skills]
edgebot config [flags]
edgebot service [--stop|--status]
edgebot bot [--token <token>] [--allow-from <ids>]
```

### Extract Structured Data

Structured extraction is now a **structured command**: a custom command whose frontmatter has a `schema:` field pointing to a JSON schema. It sends a document or image to the LLM and gets back only the data you asked for, shaped by that schema. The schema file is a standard [JSON Schema](https://json-schema.org/) document.

Create a command file, e.g. `.edgebot/commands/invoice.md`:

```markdown
---
description: Extract invoice data
schema: invoice_schema.json
---
Extract the invoice from the provided file.
```

The `schema:` path is resolved relative to the command file's directory. Then run it, passing input files as arguments:

```bash
edgebot commands --run invoice invoice.pdf
edgebot commands --run invoice notes.txt --output result.json
edgebot commands --run invoice receipt.png
```

For example, to pull the key fields out of an invoice, save this schema as `invoice_schema.json` next to the command:

```json
{
  "type": "object",
  "properties": {
    "invoice_number": { "type": "string" },
    "vendor":          { "type": "string" },
    "date":            { "type": "string", "format": "date" },
    "total_amount":    { "type": "number" }
  },
  "required": ["invoice_number", "vendor", "total_amount"]
}
```

Then run:

```bash
edgebot commands --run invoice invoice.pdf
```

Which returns something like:

```json
{
  "invoice_number": "INV-2024-001",
  "vendor": "Acme Corp",
  "date": "2024-03-15",
  "total_amount": 1234.56
}
```

Supported inputs: `.txt`, `.md`, `.pdf` (extracted via `pdftotext`), and images `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp` (requires a vision-capable model). File arguments may be used by any command, structured or not. Use `-o result.json` to write the output to a file instead of stdout.

### OCR Documents And Images

Pull an OCR model and its vision projector, then let edgebot configure it automatically:

```bash
edgebot models pull openbmb/MiniCPM-OCR-1.0-gguf \
  MiniCPM-OCR-1_0-Q4_K_M.gguf mmproj-model-f16-4x.gguf
```

Extract text with the default `Text Recognition:` prompt:

```bash
edgebot ocr page.png
edgebot ocr document.pdf
edgebot ocr --mode table invoice.pdf -o invoice.md
edgebot ocr --mode formula formulas.pdf
edgebot ocr --pages 1-3 scanned.pdf
```

PDFs are rasterized page by page with `pdftoppm` (poppler-utils) and OCR'd
sequentially. The default model comes from `llm.ocr_model`; override it with
`--model` or set it with `edgebot config --ocr-model <model>`.

Transcribe audio (.wav/.mp3/.flac) to text with a local ASR model (e.g.
Cohere Transcribe from `ggml-org/cohere-transcribe-2.0-nano-GGUF`):

```bash
edgebot models pull ggml-org/cohere-transcribe-2.0-nano-GGUF \
  cohere-transcribe-2.0-nano-Q4_K_M.gguf mmproj-cohere-transcribe-2.0-nano-Q8_0.gguf
edgebot transcribe speech.wav
edgebot transcribe meeting.mp3 -o meeting.txt
```

The default model comes from `llm.asr_model`; override it with `--model` or
set it with `edgebot config --asr-model <model>`. The audio encoder projector
linked in `mmproj.json` is used (`--mmproj` overrides). Note the staged
llamacpp runtime must know the model's architecture — for Cohere Transcribe
use a recent release: `edgebot runtime install llamacpp --version b13368 --force`.

## Configuration

The application looks for a `.env` file in:
1. The current directory.
2. `~/.config/edgebot/.env`

Required environment variables depending on your provider:
- **Ollama**: No API key needed (local)
- **Gemini**: `GEMINI_API_KEY`
- **OpenRouter**: `OPEN_ROUTE_KEY`

The application also looks for a `config.yaml` file in:
1. The current directory.
2. `~/.config/edgebot/config.yaml`

Default configuration:

```yaml
llm:
  provider: "ollama"
  model: "granite4:3b-h"
  decision_model: ""       # optional, used by `edgebot decide`
  ocr_model: ""            # optional, used by `edgebot ocr`
  ocr_mmproj: ""           # optional OCR vision projector
  asr_model: ""            # optional, used by `edgebot transcribe`
  think_effort: ""         # provider default; none/minimal/low/medium/high/xhigh/max
shell:
  confirm: true
  allowed_commands:
    - "ls"
    - "pwd"
    - "git"
  command_timeout: "2m"    # bound for a single RunCommand call
  read_denylist: []        # opt-in paths/globs ReadFile must not read
```

The provider/model can also be selected without editing `config.yaml` via
explicit environment variables (they override the file, e.g. from
`docker-compose.yml`):

```bash
LLM_PROVIDER=litertlm
LLM_MODEL=gemma-4-E2B-it
LITERTLM_BACKEND=cpu
```

When only `LLM_MODEL` is set, the provider is auto-detected like
`edgebot config --model` does. `LLM_DECISION_MODEL`, `LLM_OCR_MODEL`,
`LLM_OCR_MMPROJ`, `LLM_ASR_MODEL` and `LLM_TIMEOUT` (per-request HTTP timeout, default `60s`)
are also recognized.

### Configuration Options

- **`llm.provider`**: The AI provider to use (`ollama`, `gemini`, `openrouter`, `litertlm` or `llamacpp`).
- **`llm.model`**: The specific model name. For `litertlm`, this is a `.litertlm` filename without extension. For `llamacpp`, this is a GGUF filename (e.g., `granite4-3b-h.Q4_K_M.gguf`).
- **`llm.ocr_model`**: The default OCR model used by `edgebot ocr`. OCR models are still multimodal (`TYPE=ocr`, input types `text,image`), detected from GGUF metadata or the model name.
- **`llm.ocr_mmproj`**: Optional vision projector (mmproj) for the OCR model. When unset, the projector linked to the model in `mmproj.json` (written by `models pull`/`models link`) is used; projectors are never guessed from filenames.
- **`llm.asr_model`**: The default ASR model used by `edgebot transcribe`, e.g. a Cohere Transcribe GGUF. ASR models are task models, not chat LLMs (`TYPE=asr`, input type `audio` when their audio-encoder projector is linked in `mmproj.json`), detected from GGUF metadata (`general.architecture`/`general.tags`) or the model name.
- **`llm.think_effort`**: Unified reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`); empty keeps the provider default.
- **`litertlm.backend`**: The LiteRT-LM inference backend (`cpu` or `gpu`, default `cpu`).
- **`shell.confirm`**: If `true`, the application will always ask for confirmation before executing an AI-suggested command.
- **`shell.allowed_commands`**: The commands the AI may execute without confirmation (default `ls`, `pwd`, `git`). Compound commands are checked segment by segment, so `ls; rm -rf /` still prompts.
- **`shell.command_timeout`**: Maximum runtime of a single `RunCommand` call (default `2m`); the whole process group is killed on timeout.
- **`shell.read_denylist`**: Opt-in list of paths/globs `ReadFile` must refuse (e.g. `.env`, `*.pem`, `~/.ssh/*`). Off by default.
- **`tools`**, **`agent`**, **`agent_files`**, **`skills`**: Per-tool toggles and the agent/context switches documented in `AGENTS.md`.

## LitertLM Provider

The `litertlm` provider runs LiteRT-LM inference **in-process** using the [litertlm-go](https://github.com/vladimirvivien/litertlm-go) Go binding. It loads the LiteRT-LM shared libraries and a `.litertlm` model directly into the edgebot process — no server binary needed.

### Setup

1. Download and stage the LiteRT-LM runtime (C API 1.0.0, upstream v0.19.1):
   ```bash
   edgebot runtime install litertlm
   ```
   This uses the same `libfetch` downloader as the [litertlm-go](https://github.com/vladimirvivien/litertlm-go) binding: it fetches the official `litert_lm_c_api-1.0.0.zip` release from `google-ai-edge/LiteRT-LM`, extracts the platform-specific unified `liblitert-lm.so` (or `.dylib`/`.dll`) into `~/.edgebot/lib/`, and reuses it on later runs. Pass `--force` to re-download or `--dir` to stage elsewhere (`$LITERTLM_LIB` is honoured). The C API 1.0.0 library bundles the former aux/GPU plugins, so no separate aux downloads are needed.

2. Place a `.litertlm` model file in `~/.edgebot/models/litertlm/`. You can download one with `edgebot models pull`:
   ```bash
   edgebot models pull <repo> <filename.litertlm>
   ```
   Files ending in `.litertlm` are saved to `~/.edgebot/models/litertlm/` and auto-registered as LiteRT-LM models; any other file is treated as a GGUF model for the `llamacpp` provider.

3. Configure `~/.config/edgebot/config.yaml`:
   ```yaml
   llm:
     provider: "litertlm"
     model: "gemma-4-E2B-it"
   litertlm:
     backend: "cpu"
   ```

   The `.litertlm` extension is appended automatically if omitted. The backend (`cpu`/`gpu`, default `cpu`) can also be set via `LITERTLM_BACKEND`.

### Limitations

- **Structured output** (structured commands) uses schema prompting, not the binding's native structured-output path.
- **No API key or base URL** needed — purely local.

## Llamacpp Provider

The `llamacpp` provider runs llama.cpp inference **in-process** using the [yzma](https://github.com/hybridgroup/yzma) Go binding. Unlike other providers that send HTTP requests to a server, it loads the model directly into the edgebot process — no external service needed.

### Setup

1. Stage the llama.cpp shared libraries:
   ```bash
   edgebot runtime install llamacpp
   ```
   This delegates to the [yzma](https://github.com/hybridgroup/yzma) CLI, which downloads the llama.cpp release pinned by the binding into `~/.edgebot/lib` and picks the CUDA build when `nvidia-smi` is available, then ROCm, then CPU (`--processor` overrides). If `yzma` is not on `PATH`, edgebot builds the matching CLI version into a temporary directory first. `edgebot runtime show` reports the installed runtime and `--force` re-downloads it.

2. Place a GGUF model file in `~/.edgebot/models/llamacpp/`. For example:
   ```bash
   wget -O ~/.edgebot/models/llamacpp/granite4-3b-h.Q4_K_M.gguf <url>
   ```

3. Configure `~/.config/edgebot/config.yaml`:
   ```yaml
   llm:
     provider: "llamacpp"
     model: "granite4-3b-h.Q4_K_M.gguf"
   ```

   The `.gguf` extension is appended automatically if omitted.

### Image input

Attach images with `@filepath` as usual. For image input to work the model must be a vision model and a matching vision projector (`mmproj`) GGUF must be available:

1. Place the `mmproj` file in `~/.edgebot/models/llamacpp/` and link it to the model: `edgebot models link <model> <mmproj>` (or pull both together with `edgebot models pull`, which records the link automatically). The link is stored in `~/.edgebot/models/llamacpp/mmproj.json`; filenames are never inspected, and `mmproj` files are excluded from the model list.

2. Requires llama.cpp libraries ≥ b10273 (v1.23.0) — run `edgebot runtime install llamacpp --force` again if you installed an older version.

Vision models with matching GGUFs include moondream2 and Qwen2.5-VL. Without a projector, image requests return a clear error while text-only inference keeps working.

### Limitations

- **Structured output** (structured commands) is supported via a GBNF grammar derived from the JSON schema.
- **Image input** is supported for vision models with an `mmproj` (see above).
- **Audio input** is not supported.
- **No API key or base URL** needed — purely local.

## Service Modality

`edgebot service` runs a lightweight gRPC server that exposes the full
edgebot logic (prompts, AGENTS.md files, skills, tools, and LLM calls) over a unix
socket at `~/.edgebot/service.sock`. When the service is running, other
edgebot sessions detect it and route their requests through it instead of
calling the LLM locally.

```bash
edgebot service           # start the service (foreground)
edgebot service --stop    # stop a running service
edgebot service --status  # show whether a service is running
```

Sessions route through the service automatically when it is active — no extra
configuration needed. The interactive shell, `edgebot commands --run`, and
`edgebot commit` all use it when available and fall back to local execution
if the service becomes unreachable. The session's own model/provider/agent
settings are honored (e.g. switching models with `/models` still works), while
the service supplies the prompts, AGENTS.md context, skills index, tool execution, and the
LLM calls from its working directory.

Tool confirmation is honored inside the service: with the default
`shell.confirm: true`, commands outside `allowed_commands` and all file
writes are denied (the service cannot prompt interactively). Set
`edgebot config --confirm=false` to let the service auto-execute everything.

## How it works

Edgebot uses a unified OpenAI-compatible API to communicate with your LLM models. It uses a system prompt to inform the LLM about your environment (e.g., "running on Ubuntu 22.04 using /bin/bash"). 

When the LLM decides it needs to perform an action, it can use the following tools:
- **`RunCommand`**: Executes a shell command and returns the output.
- **`ReadFile`**: Reads the content of a specified file.
- **`WriteFile`**: Writes content to a specified file.
- **`KVSet`/`KVGet`/`KVList`**: Persistent key-value store (bbolt).

Commands are executed via `bash -c` under `shell.command_timeout`, with output capped at 100 KiB and `ReadFile` capped at 256 KiB so a single call cannot exhaust the model context. For safety, execution of commands not in `allowed_commands` always requires explicit user confirmation (`y/N`).

## License

MIT
