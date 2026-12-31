package config

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"regexp"
	"strings"
)

// ggufDecisionKeySuffix matches the self-describing marker of System One
// decision models: their GGUF metadata holds a "<arch>.decision.type" key
// (openjev, lev, laya, kev, ...) plus a "systemone" chat template.
const ggufDecisionKeySuffix = ".decision.type"

// ocrNameRe matches "OCR" as a word in a model name (e.g. "MiniCPM OCR 1.0",
// "MiniCPM-OCR", "mistral-ocr"). Used to tell task-specific OCR models apart
// from general multimodal LLMs, which look identical by input modality.
var ocrNameRe = regexp.MustCompile(`(?i)(^|[^a-z])ocr([^a-z]|$)`)

// ocrTemplateMarkers are task prompts embedded in some OCR chat templates.
// MiniCPM-OCR does not embed them (its marker lives in general.name), so this
// is only a secondary signal.
var ocrTemplateMarkers = []string{
	"Text Recognition:",
	"Table Recognition:",
	"Formula Recognition:",
}

// asrArchRe matches ASR architectures (e.g. "cohere_asr_v2", "whisper").
// The architecture is the strongest ASR signal: a task-specific speech model
// is not a chat LLM even though it ships a tokenizer and a chat template.
var asrArchRe = regexp.MustCompile(`(?i)(^|[^a-z])(asr|whisper)([^a-z]|$)`)

// asrNameRe matches ASR task words in a model name or filename (e.g.
// "cohere-transcribe-2.0-nano", "whisper-large-v3", "granite-speech-asr").
// Token-delimited so "whispering" does not match "whisper".
var asrNameRe = regexp.MustCompile(`(?i)(^|[^a-z0-9])(asr|whisper|transcribe|transcription)([^a-z0-9]|$)`)

// asrTags are general.tags values that mark a task-specific ASR model.
// Bare "audio" is deliberately excluded: audio-capable chat LLMs carry it too.
var asrTags = map[string]bool{
	"automatic-speech-recognition": true,
	"speech-recognition":           true,
	"transcription":                true,
	"hf-asr-leaderboard":           true,
	"asr":                          true,
}

// IsASRModelFile reports whether the GGUF file at path is a task-specific ASR
// (speech-to-text) model. Like OCR models these are not chat LLMs, so the
// self-describing metadata is probed: the architecture is an ASR arch
// (verified on ggml-org/cohere-transcribe-2.0-nano-GGUF:
// general.architecture="cohere_asr_v2", general.tags contains
// "automatic-speech-recognition"), or the tags/name mark it as ASR. Any
// read/parse failure returns false so an unknown file is listed as a plain LLM.
func IsASRModelFile(path string) bool {
	values, arrays, err := ggufReadValues(path,
		[]string{"general.architecture", "general.name", "general.basename"},
		[]string{"general.tags"})
	if err != nil {
		slog.Debug("asr metadata scan failed, treating as LLM", "path", path, "err", err)
		return false
	}
	if asrArchRe.MatchString(values["general.architecture"]) {
		return true
	}
	for _, tag := range arrays["general.tags"] {
		if asrTags[strings.ToLower(tag)] {
			return true
		}
	}
	for _, key := range []string{"general.name", "general.basename"} {
		if asrNameRe.MatchString(values[key]) {
			return true
		}
	}
	return false
}

// IsOCRModelFile reports whether the GGUF file at path is a task-specific OCR
// model. OCR models are multimodal too, so input modality cannot distinguish
// them from a general-purpose vision LLM; instead the self-describing metadata
// is probed: the model name/basename contains "OCR" (verified on
// openbmb/MiniCPM-OCR-1.0-gguf: general.name="MiniCPM OCR 1.0",
// general.basename="MiniCPM-OCR"), or its chat template carries OCR task
// prompts. Any read/parse failure returns false so an unknown file is listed
// as a plain LLM.
func IsOCRModelFile(path string) bool {
	values, err := ggufStringValues(path,
		"general.name", "general.basename", "tokenizer.chat_template")
	if err != nil {
		slog.Debug("ocr metadata scan failed, treating as LLM", "path", path, "err", err)
		return false
	}
	for _, key := range []string{"general.name", "general.basename"} {
		if ocrNameRe.MatchString(values[key]) {
			return true
		}
	}
	tmpl := values["tokenizer.chat_template"]
	for _, marker := range ocrTemplateMarkers {
		if strings.Contains(tmpl, marker) {
			return true
		}
	}
	return false
}

// ggufMaxKV / ggufMaxBytes bound the metadata scan so a corrupt file cannot
// stall the models list. Real GGUFs hold hundreds of keys in a few MiB.
const ggufMaxKV = 100000
const ggufMaxBytes = 64 << 20

// ggufMaxStringArray bounds how many elements of a wanted string-array key
// (e.g. general.tags) are read; the rest is skipped.
const ggufMaxStringArray = 256

// ggufReadBufferSize is the read buffer used by the metadata scanner. Most
// skipped metadata is a tokenizer array of small length-prefixed strings, so a
// buffered reader serves them without a syscall per entry.
const ggufReadBufferSize = 64 << 10

// GGUF metadata value types (https://github.com/ggerganov/ggml/blob/master/docs/gguf.md).
const (
	ggufTypeString = 8
	ggufTypeArray  = 9
)

// IsDecisionModelFile reports whether the GGUF file at path carries System
// One decision metadata, i.e. it is a decision model rather than a text LLM.
// Only the metadata keys at the start of the file are read; weights are
// never touched. Any read or parse failure returns false so an unknown
// file is listed as a plain LLM.
func IsDecisionModelFile(path string) bool {
	found, err := ggufHasKeySuffix(path, ggufDecisionKeySuffix)
	if err != nil {
		slog.Debug("decision metadata scan failed, treating as LLM", "path", path, "err", err)
		return false
	}
	return found
}

// ggufStringValues reads the string values of the given metadata keys from a
// GGUF file, in a single metadata pass. Missing keys or non-string values are
// returned as empty strings. This keeps the OCR probe cheap: tokenizer arrays
// and tensor data are skipped, never loaded.
func ggufStringValues(path string, keys ...string) (map[string]string, error) {
	values, _, err := ggufReadValues(path, keys, nil)
	return values, err
}

// ggufReadValues reads the wanted string keys and string-array keys (e.g.
// general.tags) from a GGUF file in a single metadata pass. Non-wanted values
// are skipped, never loaded; wanted arrays are capped at ggufMaxStringArray.
func ggufReadValues(path string, stringKeys, arrayKeys []string) (map[string]string, map[string][]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()

	wantedStr := make(map[string]bool, len(stringKeys))
	for _, k := range stringKeys {
		wantedStr[k] = true
	}
	wantedArr := make(map[string]bool, len(arrayKeys))
	for _, k := range arrayKeys {
		wantedArr[k] = true
	}
	out := make(map[string]string, len(stringKeys))
	arrays := make(map[string][]string, len(arrayKeys))

	r := newGGUFReader(f)
	if magic := r.uint32(); magic != 0x46554747 { // "GGUF" little-endian
		return nil, nil, fmt.Errorf("not a GGUF file")
	}
	_ = r.uint32() // version
	_ = r.uint64() // tensor count
	nKV := r.uint64()
	if r.err != nil {
		return nil, nil, r.err
	}
	if nKV > ggufMaxKV {
		return nil, nil, fmt.Errorf("implausible metadata count %d", nKV)
	}

	for range nKV {
		key := r.str()
		if r.err != nil {
			return nil, nil, r.err
		}
		typ := r.uint32()
		if r.err != nil {
			return nil, nil, r.err
		}
		if wantedStr[key] && typ == ggufTypeString {
			out[key] = r.str()
		} else if wantedArr[key] && typ == ggufTypeArray {
			elem := r.uint32()
			count := r.uint64()
			if elem == ggufTypeString && r.err == nil {
				n := count
				if n > ggufMaxStringArray {
					n = ggufMaxStringArray
				}
				vals := make([]string, 0, n)
				for range n {
					vals = append(vals, r.str())
					if r.err != nil {
						break
					}
				}
				arrays[key] = vals
				if count > n && r.err == nil {
					r.skipArrayElems(elem, count-n)
				}
			} else if r.err == nil {
				r.skipArrayElems(elem, count)
			}
		} else {
			r.skipValueOfType(typ)
		}
		if r.err != nil {
			return nil, nil, r.err
		}
	}
	return out, arrays, nil
}

func ggufHasKeySuffix(path, suffix string) (bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()

	r := newGGUFReader(f)
	if magic := r.uint32(); magic != 0x46554747 { // "GGUF" little-endian
		return false, fmt.Errorf("not a GGUF file")
	}
	_ = r.uint32() // version
	_ = r.uint64() // tensor count
	nKV := r.uint64()
	if r.err != nil {
		return false, r.err
	}
	if nKV > ggufMaxKV {
		return false, fmt.Errorf("implausible metadata count %d", nKV)
	}

	for range nKV {
		key := r.str()
		if r.err != nil {
			return false, r.err
		}
		if strings.HasSuffix(key, suffix) {
			return true, nil
		}
		r.skipValue()
		if r.err != nil {
			return false, r.err
		}
	}
	return false, nil
}

// ggufReader reads GGUF primitives from the start of a file, discarding values
// through a buffered reader so large arrays (e.g. tokenizer lists) cost no
// memory. The buffer matters: tokenizer metadata holds hundreds of thousands
// of length-prefixed strings, and seeking once per entry made listing the
// models dir take ~2s (one Seek per token); buffered discards make it
// microseconds.
type ggufReader struct {
	r   *bufio.Reader
	err error
	// used counts every byte consumed or skipped, bounding corrupt files.
	used uint64
}

func newGGUFReader(f *os.File) *ggufReader {
	return &ggufReader{r: bufio.NewReaderSize(f, ggufReadBufferSize)}
}

func (g *ggufReader) fail(err error) {
	if g.err == nil {
		g.err = err
	}
}

func (g *ggufReader) uint32() uint32 {
	if g.err != nil {
		return 0
	}
	var v uint32
	if err := binary.Read(g.r, binary.LittleEndian, &v); err != nil {
		g.fail(err)
		return 0
	}
	g.used += 4
	return v
}

func (g *ggufReader) uint64() uint64 {
	if g.err != nil {
		return 0
	}
	var v uint64
	if err := binary.Read(g.r, binary.LittleEndian, &v); err != nil {
		g.fail(err)
		return 0
	}
	g.used += 8
	return v
}

func (g *ggufReader) bytes(n uint64) []byte {
	if g.err != nil {
		return nil
	}
	if n > ggufMaxBytes-g.used {
		g.fail(fmt.Errorf("metadata entry too large (%d bytes)", n))
		return nil
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(g.r, buf); err != nil {
		g.fail(err)
		return nil
	}
	g.used += n
	return buf
}

// skip discards n bytes without allocating. Discard refills the buffer in
// ggufReadBufferSize chunks, which keeps metadata scans away from the syscall
// path; large skips stay bounded by ggufMaxBytes.
func (g *ggufReader) skip(n uint64) {
	if g.err != nil || n == 0 {
		return
	}
	if n > ggufMaxBytes-g.used {
		g.fail(fmt.Errorf("metadata entry too large (%d bytes)", n))
		return
	}
	if n > uint64(math.MaxInt) {
		g.fail(fmt.Errorf("metadata entry too large (%d bytes)", n))
		return
	}
	if _, err := g.r.Discard(int(n)); err != nil {
		g.fail(err)
		return
	}
	g.used += n
}

func (g *ggufReader) str() string {
	return string(g.bytes(g.uint64()))
}

// skipValue discards one metadata value of the type that follows the key.
func (g *ggufReader) skipValue() {
	g.skipValueOfType(g.uint32())
}

// skipValueOfType discards one metadata value of the given GGUF type.
func (g *ggufReader) skipValueOfType(typ uint32) {
	switch typ {
	case 0, 1, 7: // uint8, int8, bool
		g.skip(1)
	case 2, 3: // uint16, int16
		g.skip(2)
	case 4, 5, 6: // uint32, int32, float32
		g.skip(4)
	case 10, 11, 12: // uint64, int64, float64
		g.skip(8)
	case ggufTypeString:
		g.skip(g.uint64())
	case ggufTypeArray:
		elem := g.uint32()
		count := g.uint64()
		g.skipArrayElems(elem, count)
	default:
		g.fail(fmt.Errorf("unknown metadata type %d", typ))
	}
}

func (g *ggufReader) skipArrayElems(elem uint32, count uint64) {
	if g.err != nil {
		return
	}
	switch elem {
	case 0, 1, 7:
		g.skip(count)
	case 2, 3:
		g.skip(count * 2)
	case 4, 5, 6:
		g.skip(count * 4)
	case 10, 11, 12:
		g.skip(count * 8)
	case ggufTypeString:
		for range count {
			g.skip(g.uint64())
			if g.err != nil {
				return
			}
		}
	case ggufTypeArray:
		g.fail(fmt.Errorf("nested arrays are not valid GGUF metadata"))
	default:
		g.fail(fmt.Errorf("unknown array element type %d", elem))
	}
}
