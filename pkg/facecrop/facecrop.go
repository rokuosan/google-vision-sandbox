package facecrop

import (
	"context"
	"fmt"
	"image"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	vision "cloud.google.com/go/vision/apiv1"
	"github.com/disintegration/imaging"
	visionpb "google.golang.org/genproto/googleapis/cloud/vision/v1"
)

type Config struct {
	// TargetW is the output image width in pixels.
	TargetW int
	// TargetH is the output image height in pixels.
	TargetH int
	// MarginRatio expands each detected face box by this ratio before cropping.
	MarginRatio float64
	// PanThrDeg is the maximum absolute pan angle to treat a face as front-facing.
	PanThrDeg float64
	// TiltThrDeg is the maximum absolute tilt angle to treat a face as front-facing.
	TiltThrDeg float64
	// RollThrDeg is the maximum absolute roll angle to treat a face as front-facing.
	RollThrDeg float64
	// ConfThr is the minimum detection confidence to treat a face as front-facing.
	ConfThr float64
	// ShowScores enables per-face score logging.
	ShowScores bool
}

// Output describes one saved face candidate image.
type Output struct {
	// Rank is 1-based rank after sorting candidates.
	Rank int
	// Best is true for the top-ranked candidate.
	Best bool
	// FaceIdx is the original index returned by the detector.
	FaceIdx int
	// Front indicates whether the candidate passed front-facing thresholds.
	Front bool
	// Area is the detected face rectangle area before margin/aspect expansion.
	Area int
	// FilePath is the absolute or relative path to the saved cropped image.
	FilePath string
}

// Detector detects faces from an input image path.
type Detector interface {
	DetectFaces(ctx context.Context, inPath string) ([]*visionpb.FaceAnnotation, error)
}

// VisionDetector detects faces via Google Cloud Vision API.
type VisionDetector struct{}

type faceCandidate struct {
	Face    *visionpb.FaceAnnotation
	FaceIdx int
	X1      int
	Y1      int
	X2      int
	Y2      int
	Area    int
	Front   bool
}

// DefaultConfig returns recommended defaults for face cropping.
func DefaultConfig() Config {
	return Config{
		TargetW:     256,
		TargetH:     384,
		MarginRatio: 0.30,
		PanThrDeg:   20,
		TiltThrDeg:  20,
		RollThrDeg:  25,
		ConfThr:     0.4,
		ShowScores:  true,
	}
}

// Validate checks whether the configuration is usable.
func (c Config) Validate() error {
	if c.TargetW <= 0 || c.TargetH <= 0 {
		return fmt.Errorf("target width and height must be positive")
	}
	if c.MarginRatio < 0 {
		return fmt.Errorf("margin ratio must be non-negative")
	}
	if c.PanThrDeg < 0 || c.TiltThrDeg < 0 || c.RollThrDeg < 0 {
		return fmt.Errorf("angle thresholds must be non-negative")
	}
	if c.ConfThr < 0 || c.ConfThr > 1 {
		return fmt.Errorf("confidence threshold must be in [0,1]")
	}
	return nil
}

// DetectFaces detects faces using Google Cloud Vision for the given image file.
func (VisionDetector) DetectFaces(ctx context.Context, inPath string) ([]*visionpb.FaceAnnotation, error) {
	client, err := vision.NewImageAnnotatorClient(ctx)
	if err != nil {
		return nil, fmt.Errorf("vision client: %w", err)
	}
	defer client.Close()

	f, err := os.Open(inPath)
	if err != nil {
		return nil, fmt.Errorf("read input: %w", err)
	}
	defer f.Close()

	vimg, err := vision.NewImageFromReader(f)
	if err != nil {
		return nil, fmt.Errorf("vision image: %w", err)
	}

	faces, err := client.DetectFaces(ctx, vimg, nil, 50)
	if err != nil {
		return nil, fmt.Errorf("detect faces: %w", err)
	}
	return faces, nil
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func absf(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

func frontFacingDecision(f *visionpb.FaceAnnotation, cfg Config) (bool, string) {
	var reasons []string

	if f.DetectionConfidence != 0 && float64(f.DetectionConfidence) < cfg.ConfThr {
		reasons = append(reasons, fmt.Sprintf("detection_conf(%.4f)<%.4f", f.DetectionConfidence, cfg.ConfThr))
	}
	if absf(float64(f.PanAngle)) > cfg.PanThrDeg {
		reasons = append(reasons, fmt.Sprintf("|pan|(%.2f)>%.2f", absf(float64(f.PanAngle)), cfg.PanThrDeg))
	}
	if absf(float64(f.TiltAngle)) > cfg.TiltThrDeg {
		reasons = append(reasons, fmt.Sprintf("|tilt|(%.2f)>%.2f", absf(float64(f.TiltAngle)), cfg.TiltThrDeg))
	}
	if absf(float64(f.RollAngle)) > cfg.RollThrDeg {
		reasons = append(reasons, fmt.Sprintf("|roll|(%.2f)>%.2f", absf(float64(f.RollAngle)), cfg.RollThrDeg))
	}
	if len(reasons) > 0 {
		return false, strings.Join(reasons, ", ")
	}
	return true, "ok"
}

func polyToXYXY(poly *visionpb.BoundingPoly, imgW, imgH int) (x1, y1, x2, y2 int, ok bool) {
	if poly == nil || len(poly.Vertices) == 0 {
		return 0, 0, 0, 0, false
	}
	minX, minY := math.MaxInt32, math.MaxInt32
	maxX, maxY := math.MinInt32, math.MinInt32
	for _, v := range poly.Vertices {
		x := int(v.X)
		y := int(v.Y)
		if x < minX {
			minX = x
		}
		if y < minY {
			minY = y
		}
		if x > maxX {
			maxX = x
		}
		if y > maxY {
			maxY = y
		}
	}
	x1 = clampInt(minX, 0, imgW)
	y1 = clampInt(minY, 0, imgH)
	x2 = clampInt(maxX, 0, imgW)
	y2 = clampInt(maxY, 0, imgH)
	if x2 <= x1 || y2 <= y1 {
		return 0, 0, 0, 0, false
	}
	return x1, y1, x2, y2, true
}

func faceBoxXYXY(face *visionpb.FaceAnnotation, imgW, imgH int) (x1, y1, x2, y2 int, ok bool) {
	if face.FdBoundingPoly != nil && len(face.FdBoundingPoly.Vertices) > 0 {
		return polyToXYXY(face.FdBoundingPoly, imgW, imgH)
	}
	return polyToXYXY(face.BoundingPoly, imgW, imgH)
}

func addMargin(x1, y1, x2, y2, imgW, imgH int, marginRatio float64) (nx1, ny1, nx2, ny2 int) {
	w := float64(x2 - x1)
	h := float64(y2 - y1)
	mx := w * marginRatio
	my := h * marginRatio

	nx1 = clampInt(int(math.Floor(float64(x1)-mx)), 0, imgW)
	ny1 = clampInt(int(math.Floor(float64(y1)-my)), 0, imgH)
	nx2 = clampInt(int(math.Ceil(float64(x2)+mx)), 0, imgW)
	ny2 = clampInt(int(math.Ceil(float64(y2)+my)), 0, imgH)
	return
}

func expandToAspect(x1, y1, x2, y2, imgW, imgH, targetW, targetH int) (nx1, ny1, nx2, ny2 int) {
	w := float64(x2 - x1)
	h := float64(y2 - y1)
	if h <= 0 || w <= 0 {
		return x1, y1, x2, y2
	}

	cx := float64(x1+x2) / 2.0
	cy := float64(y1+y2) / 2.0
	targetAspect := float64(targetW) / float64(targetH)
	curAspect := w / h

	var newW, newH float64
	if curAspect < targetAspect {
		newH = h
		newW = h * targetAspect
	} else {
		newW = w
		newH = w / targetAspect
	}

	nx1 = int(math.Floor(cx - newW/2))
	nx2 = int(math.Ceil(cx + newW/2))
	ny1 = int(math.Floor(cy - newH/2))
	ny2 = int(math.Ceil(cy + newH/2))

	nx1 = clampInt(nx1, 0, imgW)
	ny1 = clampInt(ny1, 0, imgH)
	nx2 = clampInt(nx2, 0, imgW)
	ny2 = clampInt(ny2, 0, imgH)

	if nx2 <= nx1+1 {
		nx2 = clampInt(nx1+2, 0, imgW)
	}
	if ny2 <= ny1+1 {
		ny2 = clampInt(ny1+2, 0, imgH)
	}
	return
}

func area(x1, y1, x2, y2 int) int {
	w := x2 - x1
	h := y2 - y1
	if w < 0 || h < 0 {
		return 0
	}
	return w * h
}

func likelihoodName(l visionpb.Likelihood) string {
	switch l {
	case visionpb.Likelihood_UNKNOWN:
		return "UNKNOWN"
	case visionpb.Likelihood_VERY_UNLIKELY:
		return "VERY_UNLIKELY"
	case visionpb.Likelihood_UNLIKELY:
		return "UNLIKELY"
	case visionpb.Likelihood_POSSIBLE:
		return "POSSIBLE"
	case visionpb.Likelihood_LIKELY:
		return "LIKELY"
	case visionpb.Likelihood_VERY_LIKELY:
		return "VERY_LIKELY"
	default:
		return fmt.Sprintf("LIKELIHOOD_%d", int(l))
	}
}

func candidateFileName(rank int, isBest bool, c faceCandidate) string {
	prefix := fmt.Sprintf("rank%02d", rank+1)
	if isBest {
		prefix += "_best"
	}
	return fmt.Sprintf(
		"%s_face%02d_front-%t_area-%d_conf-%.4f_pan-%.2f_tilt-%.2f_roll-%.2f.jpg",
		prefix,
		c.FaceIdx,
		c.Front,
		c.Area,
		c.Face.DetectionConfidence,
		c.Face.PanAngle,
		c.Face.TiltAngle,
		c.Face.RollAngle,
	)
}

func rankCandidates(candidates []faceCandidate) {
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].Front != candidates[j].Front {
			return candidates[i].Front && !candidates[j].Front
		}
		if candidates[i].Area != candidates[j].Area {
			return candidates[i].Area > candidates[j].Area
		}
		return candidates[i].FaceIdx < candidates[j].FaceIdx
	})
}

func hasFrontCandidate(candidates []faceCandidate) bool {
	for _, c := range candidates {
		if c.Front {
			return true
		}
	}
	return false
}

// CropFacesToDir detects faces from inPath, ranks candidates, and writes all
// cropped outputs to outDir. The first Output is always the best-ranked one.
func CropFacesToDir(ctx context.Context, inPath, outDir string, cfg Config, detector Detector) ([]Output, error) {
	if detector == nil {
		return nil, fmt.Errorf("face detector is nil")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	srcImg, err := imaging.Open(inPath)
	if err != nil {
		return nil, fmt.Errorf("open input: %w", err)
	}
	imgW := srcImg.Bounds().Dx()
	imgH := srcImg.Bounds().Dy()

	faces, err := detector.DetectFaces(ctx, inPath)
	if err != nil {
		return nil, err
	}
	if len(faces) == 0 {
		return nil, fmt.Errorf("no faces found")
	}

	candidates := make([]faceCandidate, 0, len(faces))
	for i, face := range faces {
		x1, y1, x2, y2, ok := faceBoxXYXY(face, imgW, imgH)
		if !ok {
			if cfg.ShowScores {
				slog.Info("face skipped: invalid bounding box", "face_idx", i)
			}
			continue
		}
		a := area(x1, y1, x2, y2)
		front, frontReason := frontFacingDecision(face, cfg)

		if cfg.ShowScores {
			slog.Info(
				"face score",
				"face_idx", i,
				"area", a,
				"box_x1", x1,
				"box_y1", y1,
				"box_x2", x2,
				"box_y2", y2,
				"front", front,
				"detection_confidence", face.DetectionConfidence,
				"landmarking_confidence", face.LandmarkingConfidence,
				"pan_angle", face.PanAngle,
				"tilt_angle", face.TiltAngle,
				"roll_angle", face.RollAngle,
				"joy_likelihood", likelihoodName(face.JoyLikelihood),
				"sorrow_likelihood", likelihoodName(face.SorrowLikelihood),
				"anger_likelihood", likelihoodName(face.AngerLikelihood),
				"surprise_likelihood", likelihoodName(face.SurpriseLikelihood),
				"under_exposed_likelihood", likelihoodName(face.UnderExposedLikelihood),
				"blurred_likelihood", likelihoodName(face.BlurredLikelihood),
				"headwear_likelihood", likelihoodName(face.HeadwearLikelihood),
			)
			if !front {
				slog.Info("face is not front-facing", "face_idx", i, "reason", frontReason)
			}
		}

		candidates = append(candidates, faceCandidate{
			Face:    face,
			FaceIdx: i,
			X1:      x1,
			Y1:      y1,
			X2:      x2,
			Y2:      y2,
			Area:    a,
			Front:   front,
		})
	}

	if len(candidates) == 0 {
		return nil, fmt.Errorf("no valid face bounding box found")
	}

	rankCandidates(candidates)

	if !hasFrontCandidate(candidates) {
		slog.Info("no front-facing face found; using largest detected face as fallback")
	}
	slog.Info("selected best face", "face_idx", candidates[0].FaceIdx, "rank", 1, "front", candidates[0].Front, "area", candidates[0].Area)

	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return nil, fmt.Errorf("create output dir: %w", err)
	}

	outputs := make([]Output, 0, len(candidates))
	for rank, c := range candidates {
		x1, y1, x2, y2 := c.X1, c.Y1, c.X2, c.Y2
		x1, y1, x2, y2 = addMargin(x1, y1, x2, y2, imgW, imgH, cfg.MarginRatio)
		x1, y1, x2, y2 = expandToAspect(x1, y1, x2, y2, imgW, imgH, cfg.TargetW, cfg.TargetH)

		rect := image.Rect(x1, y1, x2, y2)
		cropped := imaging.Crop(srcImg, rect)
		resized := imaging.Resize(cropped, cfg.TargetW, cfg.TargetH, imaging.Lanczos)

		fileName := candidateFileName(rank, rank == 0, c)
		outPath := filepath.Join(outDir, fileName)
		if err := imaging.Save(resized, outPath); err != nil {
			return nil, fmt.Errorf("save output %s: %w", outPath, err)
		}
		slog.Info("saved output", "path", outPath, "rank", rank+1, "best", rank == 0)
		outputs = append(outputs, Output{
			Rank:     rank + 1,
			Best:     rank == 0,
			FaceIdx:  c.FaceIdx,
			Front:    c.Front,
			Area:     c.Area,
			FilePath: outPath,
		})
	}
	return outputs, nil
}
