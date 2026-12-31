package llm

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"edgebot/config"
	"edgebot/stats"

	"github.com/hybridgroup/yzma/pkg/llama"
	yzmessage "github.com/hybridgroup/yzma/pkg/message"
	"github.com/hybridgroup/yzma/pkg/mtmd"
	yztemplate "github.com/hybridgroup/yzma/pkg/template"
	"github.com/hybridgroup/yzma/pkg/utils"
)

type LlamacppCaller struct {
	Model    string
	Executor ToolExecutor
	// MaxTokens caps generated tokens; <=0 means llamacppDefaultMaxTokens.
	MaxTokens int
	// CtxSize overrides the inference context size; <=0 means
	// llamacppDefaultCtxSize. OCR needs a larger window for dense pages.
	// Values above the model's trained context length are clamped at init.
	CtxSize int
	// MMProj is an explicit vision projector filename/path. Empty means
	// resolve it from the model name (then a unique projector).
	MMProj string
	// NoThink pre-fills an empty <think> block so reasoning models answer
	// directly instead of thinking out loud (for short-form tasks).
	NoThink bool
	// ThinkEffort is the unified reasoning-effort level ("": provider
	// default). Only "none" changes llamacpp behavior (equivalent to
	// NoThink); graded levels keep thinking enabled since llama.cpp exposes
	// an on/off thinking switch, not graded effort.
	ThinkEffort ThinkEffort

	once    sync.Once
	initErr error
	// effectiveCtxSize is the context size resolved at init (CtxSize or the
	// default, clamped to the model's trained context length). Zero until
	// initialize runs.
	effectiveCtxSize int
	lctx             llama.Context
	llm              llama.Model
	vocab            llama.Vocab
	smplr            llama.Sampler
	template         string
	libDir           string
	modelDir         string
	mtmdCtx          mtmd.Context
	hasVision        bool
	hasAudio         bool
}

const llamacppDefaultCtxSize = config.DefaultContextSize
const llamacppDefaultMaxTokens = 2048

// Repetition penalty for the default sampler chain: pure greedy decoding
// degenerates into repetition loops ("point point point...").
const llamacppPenaltyLastN = 64
const llamacppRepeatPenalty = 1.1

func NewLlamacppCaller(model string, executor ToolExecutor) *LlamacppCaller {
	return &LlamacppCaller{
		Model:    model,
		Executor: executor,
	}
}

// maxTokens returns the generation cap for this caller.
func (l *LlamacppCaller) maxTokens() int32 {
	if l.MaxTokens > 0 {
		return int32(l.MaxTokens)
	}
	return llamacppDefaultMaxTokens
}

func (l *LlamacppCaller) Call(ctx context.Context, systemPrompt string, messages []Message, tools []any) ([]Message, error) {
	if err := l.ensureInit(); err != nil {
		return nil, fmt.Errorf("llamacpp: %w", err)
	}
	return l.chat(ctx, systemPrompt, messages, l.smplr)
}

// CallStructured generates output constrained by a GBNF grammar derived from
// the JSON schema in the OpenAI-style response_format. The grammar sampler
// must come first in the chain: it masks out non-conforming logits so the
// greedy sampler that follows can only pick valid tokens. Adding it after
// would let greedy pick an invalid token (e.g. a <think> prefix from a
// reasoning model), which llama.cpp reports by throwing a C++ exception that
// aborts the process (SIGABRT).
func (l *LlamacppCaller) CallStructured(ctx context.Context, systemPrompt string, messages []Message, tools []any, responseFormat any) ([]Message, error) {
	if err := l.ensureInit(); err != nil {
		return nil, fmt.Errorf("llamacpp: %w", err)
	}
	grammar, err := grammarFromResponseFormat(responseFormat)
	if err != nil {
		return nil, fmt.Errorf("llamacpp: %w", err)
	}
	slog.Debug("llamacpp: structured output grammar", "grammar", grammar)

	chain := llama.SamplerChainInit(llama.SamplerChainDefaultParams())
	grammarSampler := llama.SamplerInitGrammar(l.vocab, grammar, "root")
	if grammarSampler == 0 {
		return nil, fmt.Errorf("llamacpp: grammar sampler failed to initialize (unsupported or invalid grammar)")
	}
	llama.SamplerChainAdd(chain, grammarSampler)
	llama.SamplerChainAdd(chain, llama.SamplerInitGreedy())
	defer llama.SamplerFree(chain)

	return l.chat(ctx, systemPrompt, messages, chain)
}

// chat routes text-only prompts through buildPrompt + generate and multimodal
// prompts (image/audio attachments) through the mtmd media path.
func (l *LlamacppCaller) chat(ctx context.Context, systemPrompt string, messages []Message, smplr llama.Sampler) ([]Message, error) {
	if hasContentPart(messages, "image_url") || hasContentPart(messages, "input_audio") {
		if l.mtmdCtx == 0 {
			return nil, fmt.Errorf("llamacpp: media input requires a projector. Place a *mmproj*.gguf matching your model in %s", l.modelDir)
		}
		if hasContentPart(messages, "image_url") && !l.hasVision {
			return nil, fmt.Errorf("llamacpp: image input requires a vision projector. Place a *mmproj*.gguf matching your model in %s", l.modelDir)
		}
		if hasContentPart(messages, "input_audio") && !l.hasAudio {
			return nil, fmt.Errorf("llamacpp: audio input requires an audio projector (mmproj) linked to this model in %s", l.modelDir)
		}
		inp, err := l.buildMediaPrompt(systemPrompt, messages)
		if err != nil {
			return nil, err
		}
		return l.generateMedia(ctx, inp, smplr)
	}
	prompt, err := l.buildPrompt(systemPrompt, messages)
	if err != nil {
		return nil, err
	}
	return l.generate(ctx, prompt, smplr)
}

func (l *LlamacppCaller) ensureInit() error {
	l.once.Do(func() {
		l.initErr = l.initialize()
	})
	return l.initErr
}

// buildChatMessages assembles the chat-template messages from an optional
// system prompt plus the conversation. Tool messages get a "Tool result"
// prefix, and format converts a message's content into template text (the
// vision path also uses it to collect decoded image payloads in marker order).
func buildChatMessages(systemPrompt string, messages []Message, format func(any) (string, [][]byte)) []llama.ChatMessage {
	chatMsgs := make([]llama.ChatMessage, 0, 1+len(messages))
	if systemPrompt != "" {
		chatMsgs = append(chatMsgs, llama.NewChatMessage("system", systemPrompt))
	}
	for _, msg := range messages {
		content, _ := format(msg.Content)
		if msg.Role == "tool" {
			content = "Tool result (" + msg.ToolCallID + "): " + content
		}
		chatMsgs = append(chatMsgs, llama.NewChatMessage(msg.Role, content))
	}
	return chatMsgs
}

func (l *LlamacppCaller) buildPrompt(systemPrompt string, messages []Message) (string, error) {
	chatMsgs := buildChatMessages(systemPrompt, messages, func(content any) (string, [][]byte) {
		return formatContent(content), nil
	})
	prompt := l.applyChatTemplate(chatMsgs, true)
	if prompt == "" {
		return "", fmt.Errorf("chat template returned empty prompt")
	}
	return prompt, nil
}

// mediaInput holds the chat-template rendered prompt plus the decoded media
// payloads (images and audio) in the order their markers appear in the prompt.
type mediaInput struct {
	prompt string
	media  [][]byte
}

// buildMediaPrompt renders a multimodal conversation for the chat template,
// inserting the mtmd media marker at each media part's position and collecting
// the decoded media bytes.
func (l *LlamacppCaller) buildMediaPrompt(systemPrompt string, messages []Message) (*mediaInput, error) {
	marker := mtmd.DefaultMarker()
	var media [][]byte
	chatMsgs := buildChatMessages(systemPrompt, messages, func(content any) (string, [][]byte) {
		text, items := formatMediaContent(content, marker)
		media = append(media, items...)
		return text, items
	})

	prompt := l.applyChatTemplate(chatMsgs, true)
	if prompt == "" {
		return nil, fmt.Errorf("chat template returned empty prompt")
	}
	return &mediaInput{prompt: prompt, media: media}, nil
}

// formatMediaContent renders a message's content as template text, emitting
// the media marker once per image/audio part and returning the decoded media
// bytes. Audio bytes are handed to mtmd as-is: the native helper decodes
// wav/mp3/flac and resamples to the model's audio sample rate.
func formatMediaContent(content any, marker string) (string, [][]byte) {
	switch v := content.(type) {
	case string:
		return v, nil
	case []ContentPart:
		var sb strings.Builder
		var media [][]byte
		for _, p := range v {
			switch p.Type {
			case "text":
				sb.WriteString(p.Text)
			case "image_url":
				if p.ImageURL == nil {
					continue
				}
				data, err := decodeDataURL(p.ImageURL.URL)
				if err != nil {
					slog.Warn("llamacpp: skipping invalid image data URL", "err", err)
					continue
				}
				sb.WriteString(marker)
				media = append(media, data)
			case "input_audio":
				if p.InputAudio == nil {
					continue
				}
				data, err := decodeAudioData(p.InputAudio.Data)
				if err != nil {
					slog.Warn("llamacpp: skipping invalid audio data", "err", err)
					continue
				}
				sb.WriteString(marker)
				media = append(media, data)
			}
		}
		return sb.String(), media
	case nil:
		return "", nil
	default:
		return fmt.Sprintf("%v", v), nil
	}
}

// hasContentPart reports whether any message carries a content part of the
// given type with its payload set.
func hasContentPart(messages []Message, partType string) bool {
	for _, msg := range messages {
		if parts, ok := msg.Content.([]ContentPart); ok {
			for _, p := range parts {
				if p.Type != partType {
					continue
				}
				if partType == "image_url" && p.ImageURL == nil {
					continue
				}
				if partType == "input_audio" && p.InputAudio == nil {
					continue
				}
				return true
			}
		}
	}
	return false
}

// ctxSize returns the inference context size for this caller: the size
// resolved (and clamped to the model's trained length) at init when available,
// else the configured override, else the default.
func (l *LlamacppCaller) ctxSize() int {
	if l.effectiveCtxSize > 0 {
		return l.effectiveCtxSize
	}
	if l.CtxSize > 0 {
		return l.CtxSize
	}
	return llamacppDefaultCtxSize
}

// clampContextSize caps a requested context size at the model's trained
// context length (train <= 0 means unknown: no clamp).
func clampContextSize(requested, train int) int {
	if train > 0 && requested > train {
		return train
	}
	return requested
}

func (l *LlamacppCaller) generate(ctx context.Context, prompt string, smplr llama.Sampler) ([]Message, error) {
	tokens := llama.Tokenize(l.vocab, l.maybeNoThink(prompt), true, true)
	if len(tokens) == 0 {
		return nil, fmt.Errorf("tokenization failed")
	}
	if len(tokens) > l.ctxSize() {
		return nil, fmt.Errorf("llamacpp: prompt too long (%d tokens > context size %d), shorten the input",
			len(tokens), l.ctxSize())
	}

	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	default:
	}
	if err := l.decodePrompt(ctx, tokens); err != nil {
		return nil, err
	}
	return l.sample(ctx, smplr, len(tokens))
}

// decodePrompt feeds the tokenized prompt to the context in chunks of at most
// n_batch tokens with explicit positions. Decoding the whole prompt as one
// batch aborts the process when it exceeds n_batch
// (GGML_ASSERT(n_tokens_all <= cparams.n_batch)). Only the final token needs
// logits, since sampling starts from it.
func (l *LlamacppCaller) decodePrompt(ctx context.Context, tokens []llama.Token) error {
	batch := llama.BatchInit(int32(l.ctxSize()), 0, 1)
	defer func() { _ = llama.BatchFree(batch) }()

	for offset := 0; offset < len(tokens); {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}
		if err := batch.Clear(); err != nil {
			return fmt.Errorf("llamacpp decode: %w", err)
		}
		n := min(l.ctxSize(), len(tokens)-offset)
		for i := range n {
			last := offset+i == len(tokens)-1
			if err := batch.Add(tokens[offset+i], llama.Pos(offset+i), []llama.SeqId{0}, last); err != nil {
				return fmt.Errorf("llamacpp decode: %w", err)
			}
		}
		offset += n
		if _, err := llama.Decode(l.lctx, batch); err != nil {
			return fmt.Errorf("llamacpp decode: %w", err)
		}
	}
	return nil
}

// generateMedia evaluates a multimodal prompt (text + images/audio) through
// the mtmd context, then samples the completion starting from the resulting
// context position.
func (l *LlamacppCaller) generateMedia(ctx context.Context, inp *mediaInput, smplr llama.Sampler) ([]Message, error) {
	if len(inp.media) == 0 {
		return l.generate(ctx, inp.prompt, smplr)
	}
	if l.mtmdCtx == 0 {
		return nil, fmt.Errorf("llamacpp: multimodal context not initialized")
	}
	inp.prompt = l.maybeNoThink(inp.prompt)

	chunks := mtmd.InputChunksInit()
	defer mtmd.InputChunksFree(chunks)

	bitmaps := make([]mtmd.Bitmap, 0, len(inp.media))
	for _, data := range inp.media {
		if len(data) == 0 {
			continue
		}
		b := mtmd.BitmapInitFromBuf(l.mtmdCtx, &data[0], uint64(len(data)), false, mtmd.InitOptDefault())
		if b.Bitmap == 0 {
			return nil, fmt.Errorf("llamacpp: failed to decode media input (unsupported image/audio format)")
		}
		bitmaps = append(bitmaps, b.Bitmap)
	}
	defer func() {
		for _, b := range bitmaps {
			mtmd.BitmapFree(b)
		}
	}()
	if len(bitmaps) == 0 {
		return l.generate(ctx, inp.prompt, smplr)
	}

	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	default:
	}

	input := mtmd.NewInputText(inp.prompt, true, true)
	if res := mtmd.Tokenize(l.mtmdCtx, chunks, input, bitmaps); res != 0 {
		return nil, fmt.Errorf("llamacpp: mtmd tokenize failed: %d", res)
	}

	// Encoder-decoder models (cohere_asr_v2 audio) cross-attend to encoder
	// output registered by an explicit encode pass, which HelperEvalChunks
	// does not do up front: decoding a text chunk first aborts in the graph
	// builder ("llama_encode must be called first"). Mirror llama-mtmd-cli:
	// batch-encode all media first, then decode chunk by chunk.
	if llama.ModelHasEncoder(l.llm) && llama.ModelHasDecoder(l.llm) {
		return l.generateEncDecMedia(ctx, chunks, smplr)
	}

	var nPast llama.Pos
	if res := mtmd.HelperEvalChunks(l.mtmdCtx, l.lctx, chunks, 0, 0, int32(l.ctxSize()), true, &nPast); res != 0 {
		return nil, fmt.Errorf("llamacpp: mtmd eval chunks failed: %d", res)
	}

	// nPast is the position after all prompt chunks, including image tokens.
	return l.sample(ctx, smplr, int(nPast))
}

// generateEncDecMedia evaluates tokenized chunks for an encoder-decoder
// model. Each media chunk is batch-encoded and registered with the encoder
// (ProcessTypeEncode) before any text chunk is decoded: the decoder graph
// cross-attends to that encoder output and aborts when it is missing.
// Media consumes no decoder positions; sampling starts from the last text
// chunk's logits. One response is generated per media chunk (see below).
func (l *LlamacppCaller) generateEncDecMedia(ctx context.Context, chunks mtmd.InputChunks, smplr llama.Sampler) ([]Message, error) {
	nChunks := mtmd.InputChunksSize(chunks)

	// Collect media chunks and remember each one's decoder position offset
	// (the positions of preceding text chunks), matching the positions
	// llama-mtmd-cli assigns when it processes chunks in order.
	lastText := -1
	mediaPos := make(map[uint64]llama.Pos)
	var media []uint64
	var textPos llama.Pos
	for i := uint64(0); i < nChunks; i++ {
		chunk := mtmd.InputChunksGet(chunks, i)
		if mtmd.InputChunkGetType(chunk) == mtmd.InputChunkTypeText {
			lastText = int(i)
			textPos += mtmd.InputChunkGetNPos(chunk)
			continue
		}
		mediaPos[i] = textPos
		media = append(media, i)
	}
	if lastText < 0 {
		return nil, fmt.Errorf("llamacpp: prompt has no text tokens to generate from")
	}

	// The encoder-decoder cross attention sees one media chunk at a time
	// (llama-mtmd-cli: "each one gets its own response"), so generate one
	// response per media chunk and concatenate them. Long audio tokenizes
	// into several media chunks, and putting them all in one mtmd batch
	// fails anyway: projectors without batch support (e.g. Cohere audio)
	// reject a second chunk with BatchAddTooLarge, and a second encode
	// would overwrite the first chunk's encoder output. Between chunks
	// the KV memory and sampler are reset, as in llama-mtmd-cli.
	nEmbdInp := llama.ModelNEmbdInp(l.llm)
	var segments []string
	for seg, mediaIdx := range media {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		if seg > 0 {
			mem, err := llama.GetMemory(l.lctx)
			if err != nil {
				return nil, fmt.Errorf("llamacpp: mtmd get memory: %w", err)
			}
			if err := llama.MemoryClear(mem, true); err != nil {
				return nil, fmt.Errorf("llamacpp: mtmd clear memory: %w", err)
			}
			llama.SamplerReset(smplr)
		}

		// Encode and register this media chunk with the encoder. One chunk
		// per batch always succeeds (an empty batch accepts its first
		// chunk unconditionally); embeddings are only valid while the
		// batch lives, so register the chunk before freeing it.
		mbatch, err := mtmd.BatchInit(l.mtmdCtx)
		if err != nil {
			return nil, fmt.Errorf("llamacpp: mtmd batch init: %w", err)
		}
		chunk := mtmd.InputChunksGet(chunks, mediaIdx)
		if res := mtmd.BatchAddChunk(mbatch, chunk); res != mtmd.BatchAddSuccess {
			mtmd.BatchFree(mbatch)
			return nil, fmt.Errorf("llamacpp: mtmd batch add chunk %d failed: %d", mediaIdx, res)
		}
		if err := mtmd.BatchEncode(mbatch); err != nil {
			mtmd.BatchFree(mbatch)
			return nil, fmt.Errorf("llamacpp: mtmd batch encode: %w", err)
		}
		err = l.encodeMediaChunk(mbatch, chunk, mediaPos[mediaIdx], nEmbdInp)
		mtmd.BatchFree(mbatch)
		if err != nil {
			return nil, fmt.Errorf("llamacpp: mtmd encode media chunk %d: %w", mediaIdx, err)
		}

		// Decode the text chunks in order, then generate this chunk's
		// response from the last text chunk's logits.
		var nPast llama.Pos
		for i := uint64(0); i < nChunks; i++ {
			if mtmd.InputChunkGetType(mtmd.InputChunksGet(chunks, i)) != mtmd.InputChunkTypeText {
				continue
			}
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			default:
			}
			chunk := mtmd.InputChunksGet(chunks, i)
			newPast := nPast
			res := mtmd.HelperEvalChunkSingle(l.mtmdCtx, l.lctx, chunk, nPast, 0, int32(l.ctxSize()), int(i) == lastText, &newPast)
			if res != 0 {
				return nil, fmt.Errorf("llamacpp: mtmd eval text chunk %d failed: %d", i, res)
			}
			nPast = newPast
		}
		msgs, err := l.sample(ctx, smplr, int(nPast))
		if err != nil {
			return nil, err
		}
		if len(msgs) > 0 {
			if text, ok := msgs[0].Content.(string); ok && strings.TrimSpace(text) != "" {
				segments = append(segments, strings.TrimSpace(text))
			}
		}
	}
	return []Message{{Role: "assistant", Content: strings.Join(segments, " ")}}, nil
}

// encodeMediaChunk registers one batch-encoded media chunk with the encoder
// via an encode process call, at decoder position offset pos.
func (l *LlamacppCaller) encodeMediaChunk(mbatch mtmd.Batch, chunk mtmd.InputChunk, pos llama.Pos, nEmbdInp int32) error {
	nTokens := int32(mtmd.InputChunkGetNTokens(chunk))
	embd, err := mtmd.BatchGetOutputEmbd(mbatch, chunk, nEmbdInp*nTokens)
	if err != nil {
		return fmt.Errorf("batch output: %w", err)
	}
	be, err := llama.BatchExtInit(l.lctx)
	if err != nil {
		return fmt.Errorf("batch ext init: %w", err)
	}
	// BatchExtAddEmbd adds a single embedding row per call (the multi-row
	// tensor variant llama_batch_ext_add_embd_tensor used by the mtmd helper
	// has no yzma wrapper), so add the chunk's rows one by one.
	for r := int32(0); r < nTokens; r++ {
		row := embd[int(r)*int(nEmbdInp) : int(r+1)*int(nEmbdInp)]
		idx, err := llama.BatchExtAddEmbd(be, 0, row, int(nEmbdInp))
		if err != nil {
			_ = llama.BatchExtFree(be)
			return fmt.Errorf("batch ext add embd row %d (tokens=%d embd=%d floats=%d): %w", r, nTokens, nEmbdInp, len(embd), err)
		}
		if err := llama.BatchExtSetPos(be, idx, pos+llama.Pos(r)); err != nil {
			_ = llama.BatchExtFree(be)
			return fmt.Errorf("batch ext set pos %d: %w", r, err)
		}
	}
	res, err := llama.Process(l.lctx, llama.ProcessTypeEncode, be)
	_ = llama.BatchExtFree(be)
	if err != nil {
		return fmt.Errorf("encode process: %w", err)
	}
	if res != 0 {
		return fmt.Errorf("encode process failed: %d", res)
	}
	return nil
}

// sample runs the token generation loop from the current context state (the
// logits of the last decoded token).
func (l *LlamacppCaller) sample(ctx context.Context, smplr llama.Sampler, promptTokens int) ([]Message, error) {
	var response strings.Builder
	completionTokens := 0
	limit := l.maxTokens()
	if remaining := l.ctxSize() - promptTokens; remaining < int(limit) {
		if remaining <= 0 {
			return nil, fmt.Errorf("llamacpp: prompt uses the whole context (%d/%d tokens)", promptTokens, l.ctxSize())
		}
		limit = int32(remaining)
		slog.Warn("llamacpp: generation limited by context window",
			"prompt_tokens", promptTokens, "ctx_size", l.ctxSize(), "max_new", limit)
	}
	for pos := int32(0); pos < limit; pos++ {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}

		token := llama.SamplerSample(smplr, l.lctx, -1)
		if llama.VocabIsEOG(l.vocab, token) {
			break
		}
		completionTokens++

		buf := make([]byte, 256)
		n := llama.TokenToPiece(l.vocab, token, buf, 0, false)
		if n > 0 {
			response.Write(buf[:n])
		}

		if _, err := llama.Decode(l.lctx, llama.BatchGetOne([]llama.Token{token})); err != nil {
			return nil, fmt.Errorf("llamacpp decode: %w", err)
		}
	}

	text := strings.TrimSpace(response.String())
	stats.RecordUsage("llamacpp", l.Model, stats.Usage{
		PromptTokens:     promptTokens,
		CompletionTokens: completionTokens,
		TotalTokens:      promptTokens + completionTokens,
	})
	return []Message{{Role: "assistant", Content: text}}, nil
}

func formatContent(content any) string {
	switch v := content.(type) {
	case string:
		return v
	case []ContentPart:
		var sb strings.Builder
		for _, p := range v {
			if p.Type == "text" {
				sb.WriteString(p.Text)
			}
		}
		return sb.String()
	case nil:
		return ""
	default:
		return fmt.Sprintf("%v", v)
	}
}

// emptyThinkBlock is a pre-filled empty reasoning block. Appending it to the
// rendered prompt disables thinking for reasoning models, mirroring what
// enable_thinking=false does in llama.cpp's chat template renderer: the model
// continues after the closed block instead of opening a <think> section.
const emptyThinkBlock = "<think>\n\n</think>\n\n"

// maybeNoThink appends emptyThinkBlock to prompt when thinking is disabled
// (NoThink set or ThinkEffort "none") and the model's chat template is a
// reasoning template (contains a <think> marker). Plain-text templates are
// returned unchanged, as are prompts that already end with the block
// (idempotent).
func (l *LlamacppCaller) maybeNoThink(prompt string) string {
	if !l.NoThink && l.ThinkEffort != ThinkEffortNone {
		return prompt
	}
	if !strings.Contains(l.template, "<think>") {
		return prompt
	}
	if strings.HasSuffix(prompt, emptyThinkBlock) {
		return prompt
	}
	return prompt + emptyThinkBlock
}

// llamacppFallbackTemplate is the builtin template used when the model's
// own chat template fails to render (e.g. it uses Jinja features newer than
// the bundled llama.cpp, as seen with Spark-X2.5). Output formatting may
// differ from the native template, hence the warning on fallback.
const llamacppFallbackTemplate = "chatml"

func (l *LlamacppCaller) applyChatTemplate(chatMsgs []llama.ChatMessage, addAssistant bool) string {
	if prompt := renderChatTemplate(l.template, chatMsgs, addAssistant); prompt != "" {
		return prompt
	}
	if l.template == llamacppFallbackTemplate {
		return ""
	}
	// libllama's template engine rejects some Jinja templates outright
	// (e.g. Cohere Transcribe's namespace/set template); render those with
	// yzma's pure-Go Jinja engine before degrading to the builtin template.
	if prompt := renderJinjaTemplate(l.template, chatMsgs, addAssistant); prompt != "" {
		return prompt
	}
	slog.Warn("llamacpp: model chat template failed to render, "+
		"falling back to builtin template",
		"model", l.Model, "fallback", llamacppFallbackTemplate)
	return renderChatTemplate(llamacppFallbackTemplate, chatMsgs, addAssistant)
}

// renderJinjaTemplate renders a Jinja chat template with yzma's Go Jinja
// engine. Returns "" on any failure so callers keep their existing fallback.
func renderJinjaTemplate(tmpl string, chatMsgs []llama.ChatMessage, addAssistant bool) string {
	msgs := make([]yzmessage.Message, len(chatMsgs))
	for i, m := range chatMsgs {
		msgs[i] = yzmessage.Chat{
			Role:    utils.BytePtrToString(m.Role),
			Content: utils.BytePtrToString(m.Content),
		}
	}
	prompt, err := yztemplate.Apply(tmpl, msgs, addAssistant)
	if err != nil {
		slog.Debug("llamacpp: jinja template render failed", "err", err)
		return ""
	}
	return prompt
}

func renderChatTemplate(template string, chatMsgs []llama.ChatMessage, addAssistant bool) string {
	buf := make([]byte, 131072)
	n := llama.ChatApplyTemplate(template, chatMsgs, addAssistant, buf)
	if n <= 0 {
		return ""
	}
	if n >= int32(len(buf)) {
		buf = make([]byte, n+1)
		n = llama.ChatApplyTemplate(template, chatMsgs, addAssistant, buf)
		if n <= 0 {
			return ""
		}
	}
	return string(buf[:n])
}

func (l *LlamacppCaller) initialize() error {
	libDir, err := config.LibDir()
	if err != nil {
		return fmt.Errorf("cannot determine lib dir: %w", err)
	}
	modelDir, err := config.ModelsDir("llamacpp")
	if err != nil {
		return fmt.Errorf("cannot determine models dir: %w", err)
	}
	l.libDir = libDir
	l.modelDir = modelDir

	slog.Debug("llamacpp: loading library", "dir", l.libDir)
	if err := llama.Load(l.libDir); err != nil {
		return fmt.Errorf("failed to load llama library from %s: %w", l.libDir, err)
	}

	llama.LogSet(llama.LogSilent())
	if err := llama.Init(); err != nil {
		return fmt.Errorf("failed to initialize llama backend: %w", err)
	}

	modelPath := filepath.Join(l.modelDir, l.Model)
	if _, err := os.Stat(modelPath); os.IsNotExist(err) {
		modelPath = filepath.Join(l.modelDir, l.Model+".gguf")
		if _, err := os.Stat(modelPath); os.IsNotExist(err) {
			return fmt.Errorf("model file not found: tried %s and %s",
				filepath.Join(l.modelDir, l.Model), modelPath)
		}
	}

	slog.Debug("llamacpp: loading model", "path", modelPath)
	llm, err := llama.ModelLoadFromFile(modelPath, llama.ModelDefaultParams())
	if err != nil {
		return fmt.Errorf("failed to load model from %s: %w", modelPath, err)
	}
	if llm == 0 {
		return fmt.Errorf("failed to load model from %s: returned null", modelPath)
	}
	l.llm = llm

	l.vocab = llama.ModelGetVocab(llm)

	requested := l.ctxSize()
	l.effectiveCtxSize = clampContextSize(requested, int(llama.ModelNCtxTrain(llm)))
	if l.effectiveCtxSize != requested {
		slog.Warn("llamacpp: context size exceeds the model's context length, clamping",
			"requested", requested, "model_context_length", l.effectiveCtxSize)
	}

	// The mtmd context must be up before the llama context: encoder-decoder
	// audio models (cohere_asr_v2) cross-attend to llama_encode output, which
	// requires an embeddings-enabled context.
	l.setupVision(llm)

	ctxParams := llama.ContextDefaultParams()
	ctxParams.NCtx = uint32(l.ctxSize())
	ctxParams.NBatch = uint32(l.ctxSize())
	if l.mtmdCtx != 0 {
		ctxParams.Embeddings = 1
	}

	slog.Debug("llamacpp: creating context")
	lctx, err := llama.InitFromModel(llm, ctxParams)
	if err != nil {
		_ = llama.ModelFree(llm)
		return fmt.Errorf("failed to create context: %w", err)
	}
	l.lctx = lctx

	chain := llama.SamplerChainInit(llama.SamplerChainDefaultParams())
	llama.SamplerChainAdd(chain, llama.SamplerInitPenalties(
		llama.VocabNTokens(l.vocab), llamacppPenaltyLastN, llamacppRepeatPenalty, 0, 0))
	llama.SamplerChainAdd(chain, llama.SamplerInitGreedy())
	l.smplr = chain

	l.template = llama.ModelChatTemplate(llm, "")
	if l.template == "" {
		l.template = "chatml"
	}

	slog.Debug("llamacpp: initialized successfully",
		"model", filepath.Base(modelPath),
		"template", l.template,
		"vision", l.hasVision,
		"audio", l.hasAudio,
		"ctx_size", l.ctxSize())

	return nil
}

// resolveMMProj returns the vision projector to load: the explicit MMProj
// when set, otherwise the projector recorded in the coupling registry (written
// by `edgebot models pull` / `edgebot models link`). Unrelated projectors are
// never guessed from filenames.
func (l *LlamacppCaller) resolveMMProj() (string, error) {
	if l.MMProj == "" {
		return config.FindLlamacppMMProjForModel(l.Model)
	}
	path := l.MMProj
	if !filepath.IsAbs(path) {
		path = filepath.Join(l.modelDir, path)
	}
	if _, err := os.Stat(path); err == nil {
		return path, nil
	}
	if filepath.Ext(path) == "" {
		if _, err := os.Stat(path + ".gguf"); err == nil {
			return path + ".gguf", nil
		}
	}
	return "", fmt.Errorf("vision projector not found: %s", l.MMProj)
}

// setupVision initializes the mtmd (multimodal) context when a vision
// projector (mmproj) is available. Failures degrade gracefully: text-only
// inference keeps working and image requests surface a clear error.
func (l *LlamacppCaller) setupVision(llm llama.Model) {
	mmproj, err := l.resolveMMProj()
	if err != nil {
		slog.Warn("llamacpp: vision projector resolution failed, image input disabled",
			"model", l.Model, "err", err)
		return
	}
	if mmproj == "" {
		slog.Debug("llamacpp: no vision projector linked to this model, image input disabled",
			"model", l.Model)
		return
	}
	if err := mtmd.Load(l.libDir); err != nil {
		slog.Debug("llamacpp: llama library has no mtmd support, image input disabled", "err", err)
		return
	}
	mtmd.LogSet(llama.LogSilent())

	mctx, err := mtmd.InitFromFile(mmproj, llm, mtmd.ContextParamsDefault())
	if err != nil || mctx == 0 {
		slog.Warn("llamacpp: failed to initialize multimodal context, image input disabled", "mmproj", mmproj, "err", err)
		return
	}
	l.mtmdCtx = mctx
	l.hasVision = mtmd.SupportVision(mctx)
	l.hasAudio = mtmd.SupportAudio(mctx)
	slog.Debug("llamacpp: multimodal context initialized", "mmproj", mmproj, "vision", l.hasVision, "audio", l.hasAudio)
}
