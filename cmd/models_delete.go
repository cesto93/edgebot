package cmd

import (
	"fmt"
	"strings"

	"edgebot/config"

	"github.com/spf13/cobra"
)

var modelsDeleteCmd = &cobra.Command{
	Use:   "delete <model>",
	Short: "Delete a locally downloaded model (llamacpp or litertlm)",
	Long: `Delete a locally downloaded model (llamacpp GGUF or litertlm
.litertlm) by name. Deleting a llamacpp model also deletes any vision
projector (mmproj) paired with it. Remote models
(ollama/gemini/openrouter) cannot be deleted.`,
	Args: cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		return runModelsDelete(args[0])
	},
}

func init() {
	modelsCmd.AddCommand(modelsDeleteCmd)
}

func runModelsDelete(model string) error {
	if strings.TrimSpace(model) == "" {
		return fmt.Errorf("delete requires a non-empty model name")
	}

	cfg, err := loadConfig()
	if err != nil {
		return err
	}

	paths, err := config.DeleteLocalModel(model)
	if err != nil {
		return err
	}
	for _, p := range paths {
		fmt.Printf("Deleted %s\n", p)
	}
	if cfg.LLM.Model == model {
		fmt.Printf("Note: %q is still the configured model; run 'edgebot config --model <model>' to pick another.\n", model)
	}
	return nil
}
