package cmd

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"

	"edgebot/config"
	"edgebot/internal/atomicfile"

	"github.com/hybridgroup/yzma/pkg/download"
	"github.com/spf13/cobra"
	"github.com/vladimirvivien/litertlm-go/pkg/libfetch"
)

// Runtime names used by `edgebot runtime` and by the in-process providers.
const (
	runtimeLlamacpp    = "llamacpp"
	runtimeLitertLM    = "litertlm"
	yzmaInstallRecord  = "yzma-install.json"
	litertlmRecordName = "litertlm-install.json"
)

// litertlmRuntimeVersion is the default LiteRT-LM release to stage. It
// tracks the version supported by the pinned litertlm-go binding (C API
// 1.0.0, unified liblitert-lm shared library).
const litertlmRuntimeVersion = libfetch.DefaultVersion

// llamaNightlyTag resolves a tagged release to the nightly build that
// carries its binaries. Kept as a variable so tests can stub the lookup.
var llamaNightlyTag = download.LlamaNightlyTag

type llamacppInstallOptions struct {
	Version   string
	Processor string
	Dir       string
	Force     bool
	Verify    string
}

type litertlmInstallOptions struct {
	Version  string
	Platform string
	Backend  string
	Dir      string
	Force    bool
}

var (
	llamacppInstallOpts llamacppInstallOptions
	litertlmInstallOpts litertlmInstallOptions
	runtimeShowDir      string
)

var runtimeCmd = &cobra.Command{
	Use:   "runtime",
	Short: "Manage the native runtimes used by the in-process providers",
}

var runtimeInstallCmd = &cobra.Command{
	Use:   "install",
	Short: "Download and stage a native runtime",
	Long: `Download and stage a native runtime in the edgebot library directory
(default ~/.edgebot/lib).

Supported runtimes:
  llamacpp   llama.cpp shared libraries used by the llamacpp provider
  litertlm   LiteRT-LM shared library used by the litertlm provider`,
}

var runtimeShowCmd = &cobra.Command{
	Use:   "show",
	Short: "Show the installed native runtimes",
	Args:  cobra.NoArgs,
	RunE: func(cmd *cobra.Command, _ []string) error {
		return runRuntimeShow(cmd.OutOrStdout(), runtimeShowDir)
	},
}

var runtimeInstallLlamacppCmd = &cobra.Command{
	Use:   "llamacpp",
	Short: "Download and stage the llama.cpp shared libraries",
	Long: `Download the llama.cpp release supported by the pinned yzma binding
and extract its shared libraries into the edgebot library directory.

The download goes through yzma's own download library, so the staged
release always matches the binding this edgebot binary was built against,
matched to the host OS/arch (CUDA is picked when nvidia-smi is available,
then ROCm, then CPU). The destination is ~/.edgebot/lib, where the llamacpp
provider loads the libraries from. Existing installations are reused, except
that an older runtime is automatically updated to the latest supported version
(the release pinned by the yzma binding); pass --force to re-download anyway.`,
	Args: cobra.NoArgs,
	RunE: func(cmd *cobra.Command, _ []string) error {
		_, err := runLlamacppInstall(cmd.Context(), cmd.OutOrStdout(), llamacppInstallOpts)
		return err
	},
}

var runtimeInstallLitertLMCmd = &cobra.Command{
	Use:   "litertlm",
	Short: "Download and stage the LiteRT-LM shared library",
	Long: `Download the official LiteRT-LM C-API release and stage its unified
shared library (liblitert-lm.so on Linux) in ~/.edgebot/lib.

The download uses the same libfetch helper as the litertlm-go binding, so the
staged runtime always matches the version the binding was built against. The
destination is $LITERTLM_LIB when set, otherwise ~/.edgebot/lib. Existing
unified libraries are reused, except that an older runtime is automatically
updated to the latest supported version; pass --force to re-download anyway.`,
	Args: cobra.NoArgs,
	RunE: func(cmd *cobra.Command, _ []string) error {
		_, err := runLitertLMInstall(cmd.Context(), cmd.OutOrStdout(), litertlmInstallOpts)
		return err
	},
}

func init() {
	f := runtimeInstallLlamacppCmd.Flags()
	f.StringVar(&llamacppInstallOpts.Version, "version", "", "llama.cpp release tag (default: the release pinned by the yzma binding)")
	f.StringVar(&llamacppInstallOpts.Processor, "processor", "", "processor to install: cpu, cuda, vulkan, rocm, metal, openvino (default: auto-detect)")
	f.StringVar(&llamacppInstallOpts.Dir, "dir", "", "destination directory (default ~/.edgebot/lib)")
	f.BoolVar(&llamacppInstallOpts.Force, "force", false, "re-download even when the libraries are already present")
	f.StringVar(&llamacppInstallOpts.Verify, "verify", "available", "digest verification: available, require or off")

	f = runtimeInstallLitertLMCmd.Flags()
	f.StringVar(&litertlmInstallOpts.Version, "version", "", "LiteRT-LM release version (default $LITERTLM_VERSION or "+litertlmRuntimeVersion+")")
	f.StringVar(&litertlmInstallOpts.Platform, "platform", "", "target platform, e.g. linux_x86_64/linux_arm64 (default: host arch)")
	f.StringVar(&litertlmInstallOpts.Backend, "backend", "", "backend hint for fallback prebuilts: cpu or gpu (default cpu)")
	f.StringVar(&litertlmInstallOpts.Dir, "dir", "", "destination directory (default $LITERTLM_LIB or ~/.edgebot/lib)")
	f.BoolVar(&litertlmInstallOpts.Force, "force", false, "re-download even when the library is already present")

	runtimeShowCmd.Flags().StringVar(&runtimeShowDir, "dir", "", "library directory to inspect (default $LITERTLM_LIB or ~/.edgebot/lib)")

	runtimeInstallCmd.AddCommand(runtimeInstallLlamacppCmd, runtimeInstallLitertLMCmd)
	runtimeCmd.AddCommand(runtimeInstallCmd, runtimeShowCmd)
	rootCmd.AddCommand(runtimeCmd)
}

// runLlamacppInstall stages the llama.cpp runtime and returns the directory
// containing it. The download goes through yzma's own download library, so
// the staged release is always the one the linked binding pins.
func runLlamacppInstall(ctx context.Context, out io.Writer, opts llamacppInstallOptions) (string, error) {
	dir, err := resolveRuntimeDir(runtimeLlamacpp, opts.Dir)
	if err != nil {
		return "", fmt.Errorf("resolve llama.cpp lib dir: %w", err)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", fmt.Errorf("create llama.cpp lib dir: %w", err)
	}

	libPath := filepath.Join(dir, llamacppLibraryName(runtime.GOOS))
	libExists := false
	if st, err := os.Stat(libPath); err == nil && st.Size() > 0 {
		libExists = true
	}

	// The supported release comes straight from the linked binding, so it
	// can never drift from the code that loads the libraries.
	supported := download.DefaultTag()
	explicit := opts.Version != ""
	target := opts.Version
	if !explicit {
		target = supported
	}
	targetTag := pinTag(target)

	installedTag := ""
	installedKnown := false
	if record, err := readYzmaInstallRecord(dir); err == nil {
		installedTag = record.Tag
		installedKnown = true
	}

	update := false
	needsInstall := !libExists || opts.Force
	if !needsInstall && installedKnown {
		switch {
		case explicit:
			if targetTag != installedTag {
				needsInstall, update = true, true
			}
		case supported != "" && llamaVersionBehind(installedTag, targetTag, supportedBuild(installedTag, targetTag)):
			needsInstall, update = true, true
		}
	}
	if !needsInstall {
		fmt.Fprintf(out, "llama.cpp already installed at %s\n", dir)
		return dir, nil
	}
	if update && installedTag != "" {
		fmt.Fprintf(out, "Updating llama.cpp %s -> %s\n", installedTag, targetTag)
	}

	// Pick the build for the host the same way the yzma CLI does: CUDA when
	// nvidia-smi is available, then ROCm, then CPU.
	processor := opts.Processor
	var cudaVersion string
	if processor == "" || processor == download.CUDA.String() {
		if cuda, detected := download.HasCUDA(); cuda {
			cudaVersion = detected
			if processor == "" {
				processor = download.CUDA.String()
			}
		} else if processor == "" {
			processor = download.CPU.String()
			if rocm, version := download.HasROCm(); rocm {
				processor = download.ROCm.String()
				fmt.Fprintf(out, "ROCm detected (version %s), using ROCm build\n", version)
			}
		}
	}

	verify, err := download.ParseVerifyPolicy(opts.Verify)
	if err != nil {
		return "", fmt.Errorf("verify policy: %w", err)
	}

	if err := download.GetWithContext(ctx, runtime.GOARCH, runtime.GOOS, processor, opts.Version, dir,
		download.ProgressTracker, download.WithVerify(verify), download.WithCUDAVersion(cudaVersion)); err != nil {
		return "", fmt.Errorf("install llama.cpp: %w", err)
	}

	if st, err := os.Stat(libPath); err != nil || st.Size() == 0 {
		return "", fmt.Errorf("llama.cpp install completed but %s is missing or empty", libPath)
	}
	fmt.Fprintf(out, "llama.cpp runtime ready: %s\n", libPath)
	return dir, nil
}

// runLitertLMInstall stages the LiteRT-LM runtime and returns the directory
// containing it. Legacy pre-1.0.0 libraries are removed after a successful
// install so the binding cannot pick up a stale, ABI-incompatible runtime.
func runLitertLMInstall(ctx context.Context, out io.Writer, opts litertlmInstallOptions) (string, error) {
	explicit := opts.Version != "" || os.Getenv("LITERTLM_VERSION") != ""
	version := firstNonEmpty(opts.Version, os.Getenv("LITERTLM_VERSION"), litertlmRuntimeVersion)

	platform := firstNonEmpty(opts.Platform, os.Getenv("LITERTLM_PLAT"))
	if platform == "" {
		p, err := libfetch.Platform()
		if err != nil {
			return "", fmt.Errorf("detect LiteRT-LM platform: %w", err)
		}
		platform = p
	}

	backend := firstNonEmpty(opts.Backend, os.Getenv("LITERTLM_BACKEND"), "cpu")

	dir, err := resolveRuntimeDir(runtimeLitertLM, opts.Dir)
	if err != nil {
		return "", fmt.Errorf("resolve LiteRT-LM lib dir: %w", err)
	}

	from := ""
	update := false
	if record, err := readLitertlmInstallRecord(dir); err == nil {
		outdated := false
		switch {
		case record.Platform != platform || record.Backend != backend:
			outdated = true
		case explicit:
			outdated = version != record.Version
		default:
			outdated = litertlmVersionBehind(record.Version, version)
		}
		if outdated {
			from, update = record.Version, true
		}
	}
	if opts.Force || update {
		for _, name := range litertlmLibNames(platform) {
			if err := os.Remove(filepath.Join(dir, name)); err == nil {
				fmt.Fprintf(out, "Removed %s\n", filepath.Join(dir, name))
			}
		}
	}

	if update && from != "" {
		fmt.Fprintf(out, "Updating LiteRT-LM %s -> %s (%s) into %s\n", from, version, platform, dir)
	} else {
		fmt.Fprintf(out, "Installing LiteRT-LM %s (%s) into %s\n", version, platform, dir)
	}
	installed, err := libfetch.Fetch(ctx,
		libfetch.WithVersion(version),
		libfetch.WithPlatform(platform),
		libfetch.WithBackend(backend),
		libfetch.WithDir(dir),
		libfetch.WithLogf(func(format string, args ...any) {
			fmt.Fprintf(out, format+"\n", args...)
		}),
	)
	if err != nil {
		return "", fmt.Errorf("install LiteRT-LM %s: %w", version, err)
	}

	// C API 1.0.0 bundles the former auxiliary plugins inside the unified
	// library; drop any leftovers from a pre-1.0.0 install.
	for _, name := range litertlmLegacyLibNames(platform) {
		if err := os.Remove(filepath.Join(installed, name)); err == nil {
			fmt.Fprintf(out, "Removed legacy library %s\n", filepath.Join(installed, name))
		}
	}

	record := litertlmInstallRecord{
		Version:   version,
		Platform:  platform,
		Backend:   backend,
		Installed: time.Now().UTC(),
	}
	if err := writeLitertlmInstallRecord(installed, record); err != nil {
		return "", err
	}

	mainLib := filepath.Join(installed, litertlmUnifiedLibName(platform))
	if st, err := os.Stat(mainLib); err != nil || st.Size() == 0 {
		return "", fmt.Errorf("LiteRT-LM install completed but %s is missing or empty", mainLib)
	}
	fmt.Fprintf(out, "LiteRT-LM runtime ready: %s\n", mainLib)
	return installed, nil
}

// runtimeStatus is one row of `edgebot runtime show`.
type runtimeStatus struct {
	Name      string
	Installed bool
	Version   string
	Backend   string
	Path      string
	Size      int64
}

// runRuntimeShow prints the state of the native runtimes. Each runtime uses
// the same directory the providers load from, so the report never claims a
// library is installed where runtime loading would not find it.
func runRuntimeShow(out io.Writer, dir string) error {
	llamacppDir, err := resolveRuntimeDir(runtimeLlamacpp, dir)
	if err != nil {
		return fmt.Errorf("resolve llama.cpp lib dir: %w", err)
	}
	litertlmDir, err := resolveRuntimeDir(runtimeLitertLM, dir)
	if err != nil {
		return fmt.Errorf("resolve LiteRT-LM lib dir: %w", err)
	}
	states := []runtimeStatus{
		llamacppRuntimeStatus(llamacppDir),
		litertlmRuntimeStatus(litertlmDir),
	}

	w := tabwriter.NewWriter(out, 0, 0, 3, ' ', 0)
	fmt.Fprintln(w, "RUNTIME\tSTATUS\tVERSION\tBACKEND\tSIZE\tLIBRARY")
	fmt.Fprintln(w, "-------\t------\t-------\t-------\t----\t-------")
	var missing []string
	for _, st := range states {
		status := "missing"
		version, backend, size := "-", "-", "-"
		if st.Installed {
			status = "installed"
			version = firstNonEmpty(st.Version, "-")
			backend = firstNonEmpty(st.Backend, "-")
			size = config.FormatFileSize(st.Size)
		} else {
			missing = append(missing, st.Name)
		}
		fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t%s\n", st.Name, status, version, backend, size, st.Path)
	}
	if err := w.Flush(); err != nil {
		return fmt.Errorf("failed to write runtime table: %w", err)
	}

	for _, name := range missing {
		fmt.Fprintf(out, "\nInstall %s with: edgebot runtime install %s\n", name, name)
	}
	return nil
}

func llamacppRuntimeStatus(dir string) runtimeStatus {
	st := runtimeStatus{Name: runtimeLlamacpp}
	if !st.stat(filepath.Join(dir, llamacppLibraryName(runtime.GOOS))) {
		return st
	}
	if record, err := readYzmaInstallRecord(dir); err == nil {
		st.Version = record.Tag
		st.Backend = record.Processor
	}
	return st
}

func litertlmRuntimeStatus(dir string) runtimeStatus {
	st := runtimeStatus{Name: runtimeLitertLM}
	platform, _ := libfetch.Platform()
	if !st.stat(filepath.Join(dir, litertlmUnifiedLibName(platform))) {
		return st
	}
	if record, err := readLitertlmInstallRecord(dir); err == nil {
		st.Version = record.Version
		st.Backend = record.Backend
	}
	return st
}

// stat records path and, when a non-empty library exists there, marks the
// runtime installed and reports its size.
func (st *runtimeStatus) stat(path string) bool {
	st.Path = path
	info, err := os.Stat(path)
	if err != nil || info.Size() == 0 {
		return false
	}
	st.Installed = true
	st.Size = info.Size()
	return true
}

// resolveRuntimeDir returns the library directory for a runtime: the explicit
// override first, then the provider-specific env var (LITERTLM_LIB, honoured
// by the litertlm loader), then the shared ~/.edgebot/lib.
func resolveRuntimeDir(name, override string) (string, error) {
	if override != "" {
		return override, nil
	}
	if name == runtimeLitertLM {
		if dir := os.Getenv("LITERTLM_LIB"); dir != "" {
			return dir, nil
		}
	}
	return config.LibDir()
}

// llamacppLibraryName is the shared library the yzma loader opens on goos.
func llamacppLibraryName(goos string) string {
	switch goos {
	case "windows":
		return "llama.dll"
	case "darwin":
		return "libllama.dylib"
	default:
		return "libllama.so"
	}
}

// yzmaRecord is the subset of yzma-install.json that `runtime show` needs.
type yzmaRecord struct {
	Tag       string `json:"tag"`
	Processor string `json:"processor"`
}

func readYzmaInstallRecord(dir string) (*yzmaRecord, error) {
	body, err := os.ReadFile(filepath.Join(dir, yzmaInstallRecord))
	if err != nil {
		return nil, err
	}
	var record yzmaRecord
	if err := json.Unmarshal(body, &record); err != nil {
		return nil, fmt.Errorf("decode yzma install record: %w", err)
	}
	return &record, nil
}

// litertlmInstallRecord remembers what `edgebot runtime install litertlm`
// staged, since libfetch itself does not leave a version record.
type litertlmInstallRecord struct {
	Version   string    `json:"version"`
	Platform  string    `json:"platform"`
	Backend   string    `json:"backend"`
	Installed time.Time `json:"installed"`
}

func writeLitertlmInstallRecord(dir string, record litertlmInstallRecord) error {
	body, err := json.MarshalIndent(record, "", "  ")
	if err != nil {
		return fmt.Errorf("encode LiteRT-LM install record: %w", err)
	}
	body = append(body, '\n')
	if err := atomicfile.Write(filepath.Join(dir, litertlmRecordName), body, 0o644); err != nil {
		return fmt.Errorf("write LiteRT-LM install record: %w", err)
	}
	return nil
}

func readLitertlmInstallRecord(dir string) (*litertlmInstallRecord, error) {
	body, err := os.ReadFile(filepath.Join(dir, litertlmRecordName))
	if err != nil {
		return nil, err
	}
	var record litertlmInstallRecord
	if err := json.Unmarshal(body, &record); err != nil {
		return nil, fmt.Errorf("decode LiteRT-LM install record: %w", err)
	}
	return &record, nil
}

// litertlmUnifiedLibName is the unified C API 1.0.0 library filename that the
// litertlm-go loader opens (short name "litert-lm").
func litertlmUnifiedLibName(platform string) string {
	switch {
	case strings.HasPrefix(platform, "windows_"):
		return "litert-lm.dll"
	case strings.HasPrefix(platform, "macos_"):
		return "liblitert-lm.dylib"
	default:
		return "liblitert-lm.so"
	}
}

// litertlmLibNames are the files whose removal forces a fresh download.
func litertlmLibNames(platform string) []string {
	return append([]string{litertlmUnifiedLibName(platform)}, litertlmLegacyLibNames(platform)...)
}

// litertlmLegacyLibNames are the pre-C-API-1.0.0 main and plugin libraries.
// They are no longer needed: the unified runtime bundles their functionality.
func litertlmLegacyLibNames(platform string) []string {
	ext := ".so"
	mainPrefix := "lib"
	auxPrefix := "lib"
	switch {
	case strings.HasPrefix(platform, "windows_"):
		ext = ".dll"
		mainPrefix = ""
	case strings.HasPrefix(platform, "macos_"):
		ext = ".dylib"
	}
	return []string{
		mainPrefix + "litertlm_c_cpu" + ext,
		mainPrefix + "litertlm_c" + ext,
		auxPrefix + "GemmaModelConstraintProvider" + ext,
		auxPrefix + "LiteRt" + ext,
		auxPrefix + "LiteRtWebGpuAccelerator" + ext,
		auxPrefix + "LiteRtTopKWebGpuSampler" + ext,
		auxPrefix + "LiteRtMetalAccelerator" + ext,
		auxPrefix + "LiteRtTopKMetalSampler" + ext,
	}
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

// pinTag strips a "@sha256:..." digest pin from a version string.
func pinTag(version string) string {
	if tag, _, ok := strings.Cut(version, "@"); ok {
		return tag
	}
	return version
}

// parseDottedVersion parses a dotted version like "v0.21.0" into its numeric
// parts. ok is false when any part is not a non-negative integer.
func parseDottedVersion(version string) (parts []int, ok bool) {
	for _, part := range strings.Split(strings.TrimPrefix(version, "v"), ".") {
		if part == "" {
			return nil, false
		}
		for _, r := range part {
			if r < '0' || r > '9' {
				return nil, false
			}
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return nil, false
		}
		parts = append(parts, n)
	}
	if len(parts) == 0 {
		return nil, false
	}
	return parts, true
}

// compareDottedVersions compares two parsed versions, padding a shorter one
// with zeroes. It returns -1 when a < b, 0 when equal, and 1 when a > b.
func compareDottedVersions(a, b []int) int {
	n := max(len(a), len(b))
	for i := 0; i < n; i++ {
		var av, bv int
		if i < len(a) {
			av = a[i]
		}
		if i < len(b) {
			bv = b[i]
		}
		if av != bv {
			if av < bv {
				return -1
			}
			return 1
		}
	}
	return 0
}

// litertlmVersionBehind reports whether the staged LiteRT-LM version is
// behind the latest supported one (the release pinned by litertlm-go). A
// staged version that cannot be parsed counts as behind, so a plain install
// stages the supported release instead of keeping a broken install.
func litertlmVersionBehind(installed, supported string) bool {
	if installed == "" {
		return true
	}
	ip, okInstalled := parseDottedVersion(installed)
	sp, okSupported := parseDottedVersion(supported)
	if !okInstalled || !okSupported {
		return true
	}
	return compareDottedVersions(ip, sp) < 0
}

// llamaNightlyBuild parses a llama.cpp nightly tag like "b13368" and returns
// its build number. ok is false for tagged releases ("v1.2.0") and beyond.
func llamaNightlyBuild(tag string) (build int, ok bool) {
	rest, found := strings.CutPrefix(tag, "b")
	if !found {
		return 0, false
	}
	if rest == "" {
		return 0, false
	}
	for _, r := range rest {
		if r < '0' || r > '9' {
			return 0, false
		}
	}
	n, err := strconv.Atoi(rest)
	if err != nil || n <= 0 {
		return 0, false
	}
	return n, true
}

// supportedBuild returns the nightly build carrying the supported release's
// binaries, so a staged nightly can be ordered against it. It needs one
// lookup, so it only runs when the staged tag is a nightly and the supported
// tag is a tagged release; it returns 0 when it cannot be told (the caller
// then treats the supported release as newer).
func supportedBuild(installed, supported string) int {
	if _, ok := llamaNightlyBuild(installed); !ok {
		return 0
	}
	if _, ok := llamaNightlyBuild(supported); ok {
		return 0
	}
	upstream, err := llamaNightlyTag(supported)
	if err != nil {
		return 0
	}
	build, ok := llamaNightlyBuild(upstream)
	if !ok {
		return 0
	}
	return build
}

// llamaVersionBehind reports whether the staged llama.cpp tag is behind the
// latest supported one. Tags from the two llama.cpp schemes (nightly "b13368"
// vs release "v1.2.0") are ordered by their build numbers (supportedBuild),
// so a staged nightly that is newer than the supported release is never
// downgraded; anything else that cannot be ordered counts as behind, and a
// plain install stages the supported release. Pin another release with
// --version --force.
func llamaVersionBehind(installed, supported string, supportedBuild int) bool {
	installed, supported = pinTag(installed), pinTag(supported)
	if installed == "" || installed == supported {
		return installed == ""
	}
	ib, ibOK := llamaNightlyBuild(installed)
	sb, sbOK := llamaNightlyBuild(supported)
	switch {
	case ibOK && sbOK:
		return ib < sb
	case ibOK && !sbOK:
		if supportedBuild > 0 {
			return ib < supportedBuild
		}
		return true
	case sbOK && !ibOK:
		// The supported release is a nightly, so it wins over an
		// installed tagged release whose binaries predate it.
		return true
	}
	ip, ipOK := parseDottedVersion(installed)
	sp, spOK := parseDottedVersion(supported)
	if !ipOK || !spOK {
		return true
	}
	return compareDottedVersions(ip, sp) < 0
}
