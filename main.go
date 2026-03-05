package main

import (
	"context"
	"flag"
	"log/slog"
	"os"

	"google-vision-sandbox/pkg/facecrop"
)

func main() {
	ctx := context.Background()

	targetW := flag.Int("w", 256, "output width")
	targetH := flag.Int("h", 384, "output height")
	showScores := flag.Bool("show-scores", true, "log all detected faces and their available scores")
	panThr := flag.Float64("pan-thr", 20, "max |pan angle| in degrees to consider front-facing")
	tiltThr := flag.Float64("tilt-thr", 20, "max |tilt angle| in degrees to consider front-facing")
	rollThr := flag.Float64("roll-thr", 25, "max |roll angle| in degrees to consider front-facing")
	confThr := flag.Float64("conf-thr", 0.4, "minimum detection confidence to consider front-facing (0 skips filter when API returns 0)")
	flag.Parse()

	if flag.NArg() < 2 {
		slog.Error("invalid arguments", "usage", os.Args[0]+" [-w width] [-h height] input.jpg output_dir")
		os.Exit(1)
	}

	cfg := facecrop.DefaultConfig()
	cfg.TargetW = *targetW
	cfg.TargetH = *targetH
	cfg.PanThrDeg = *panThr
	cfg.TiltThrDeg = *tiltThr
	cfg.RollThrDeg = *rollThr
	cfg.ConfThr = *confThr
	cfg.ShowScores = *showScores
	if err := cfg.Validate(); err != nil {
		slog.Error("invalid config", "error", err)
		os.Exit(1)
	}

	inPath := flag.Arg(0)
	outDir := flag.Arg(1)
	outputs, err := facecrop.CropFacesToDir(ctx, inPath, outDir, cfg, facecrop.VisionDetector{})
	if err != nil {
		slog.Error("face crop failed", "error", err)
		os.Exit(1)
	}
	if len(outputs) > 0 {
		slog.Info("best output", "path", outputs[0].FilePath)
	}
}
