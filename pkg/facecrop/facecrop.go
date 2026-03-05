package facecrop

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"log/slog"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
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
	// DetectMaxDim enables sliding-window detection when image width or height
	// exceeds this value. If zero, the default threshold is used.
	DetectMaxDim int
	// WindowSize is the sliding-window edge length in pixels. If zero, default is used.
	WindowSize int
	// WindowStep is the sliding-window stride in pixels. If zero, default is used.
	WindowStep int
	// WindowDedupIoU is the IoU threshold used to merge duplicated detections
	// coming from overlapping windows. If zero, default is used.
	WindowDedupIoU float64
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

const (
	defaultDetectMaxDim = 4500
	defaultWindowSize   = 2048
	defaultWindowStep   = 1536
	defaultWindowDedup  = 0.5
)

// DefaultConfig returns recommended defaults for face cropping.
func DefaultConfig() Config {
	return Config{
		TargetW:        256,
		TargetH:        384,
		MarginRatio:    0.30,
		PanThrDeg:      20,
		TiltThrDeg:     20,
		RollThrDeg:     25,
		ConfThr:        0.4,
		ShowScores:     true,
		DetectMaxDim:   defaultDetectMaxDim,
		WindowSize:     defaultWindowSize,
		WindowStep:     defaultWindowStep,
		WindowDedupIoU: defaultWindowDedup,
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
	if c.DetectMaxDim < 0 {
		return fmt.Errorf("detect max dim must be non-negative")
	}
	if c.WindowSize < 0 || c.WindowStep < 0 {
		return fmt.Errorf("window size and step must be non-negative")
	}
	if c.WindowDedupIoU < 0 || c.WindowDedupIoU > 1 {
		return fmt.Errorf("window dedup IoU must be in [0,1]")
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

// clampInt clamps v to the inclusive range [lo, hi].
func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// absf returns the absolute value of v.
func absf(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

// frontFacingDecision evaluates whether a face is front-facing and returns the reason.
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

// polyToXYXY converts a bounding polygon to a clamped rectangle.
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

// faceBoxXYXY returns a face rectangle preferring FdBoundingPoly over BoundingPoly.
func faceBoxXYXY(face *visionpb.FaceAnnotation, imgW, imgH int) (x1, y1, x2, y2 int, ok bool) {
	if face.FdBoundingPoly != nil && len(face.FdBoundingPoly.Vertices) > 0 {
		return polyToXYXY(face.FdBoundingPoly, imgW, imgH)
	}
	return polyToXYXY(face.BoundingPoly, imgW, imgH)
}

// addMargin expands a rectangle by marginRatio while staying inside image bounds.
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

// expandToAspect expands a rectangle to match the target aspect ratio.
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

// area returns rectangle area, or 0 when width/height is negative.
func area(x1, y1, x2, y2 int) int {
	w := x2 - x1
	h := y2 - y1
	if w < 0 || h < 0 {
		return 0
	}
	return w * h
}

// likelihoodName returns a stable string representation of Vision likelihood enums.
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

// candidateFileName builds a descriptive output filename for one ranked candidate.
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

// isPDFPath reports whether path has a .pdf extension (case-insensitive).
func isPDFPath(path string) bool {
	return strings.EqualFold(filepath.Ext(path), ".pdf")
}

// resolveInputImage loads image input, rasterizing and stitching PDF pages when needed.
func resolveInputImage(ctx context.Context, inPath string) (src image.Image, cleanup func(), err error) {
	if !isPDFPath(inPath) {
		img, err := imaging.Open(inPath)
		if err != nil {
			return nil, nil, fmt.Errorf("open input: %w", err)
		}
		return img, func() {}, nil
	}

	tmpDir, err := os.MkdirTemp("", "facecrop-pdf-*")
	if err != nil {
		return nil, nil, fmt.Errorf("create temp dir for pdf: %w", err)
	}

	// Rasterize all pages, then stitch them into a single long canvas so the
	// downstream crop/rank pipeline can stay identical to image input.
	pages, err := rasterizePDFPagesToJPEG(ctx, inPath, filepath.Join(tmpDir, "page"))
	if err != nil {
		_ = os.RemoveAll(tmpDir)
		return nil, nil, err
	}
	imgs := make([]image.Image, 0, len(pages))
	for _, p := range pages {
		img, err := imaging.Open(p)
		if err != nil {
			_ = os.RemoveAll(tmpDir)
			return nil, nil, fmt.Errorf("open rasterized page %s: %w", p, err)
		}
		imgs = append(imgs, img)
	}

	stitched := stitchImagesVertically(imgs)
	slog.Info("pdf pages stitched", "pages", len(imgs), "width", stitched.Bounds().Dx(), "height", stitched.Bounds().Dy())
	return stitched, func() { _ = os.RemoveAll(tmpDir) }, nil
}

// rasterizePDFPagesToJPEG rasterizes all PDF pages into JPEG files via pdftoppm.
func rasterizePDFPagesToJPEG(ctx context.Context, inPDF, outPrefix string) ([]string, error) {
	// pdftoppm emits files like "<outPrefix>-1.jpg", "<outPrefix>-2.jpg", ...
	cmd := exec.CommandContext(ctx, "pdftoppm", "-jpeg", inPDF, outPrefix)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("pdftoppm failed: %v (%s)", err, strings.TrimSpace(string(out)))
	}

	matches, err := filepath.Glob(outPrefix + "-*.jpg")
	if err != nil {
		return nil, fmt.Errorf("glob rasterized pages: %w", err)
	}
	if len(matches) == 0 {
		return nil, fmt.Errorf("pdftoppm produced no page images")
	}

	sort.Slice(matches, func(i, j int) bool {
		// Keep pages in numeric order (1,2,3...) instead of lexical order.
		return pageNumberFromPath(matches[i]) < pageNumberFromPath(matches[j])
	})
	return matches, nil
}

// pageNumberFromPath extracts a trailing page number from a rasterized page filename.
func pageNumberFromPath(path string) int {
	base := filepath.Base(path)
	base = strings.TrimSuffix(base, filepath.Ext(base))
	idx := strings.LastIndex(base, "-")
	if idx < 0 || idx+1 >= len(base) {
		return math.MaxInt32
	}
	n, err := strconv.Atoi(base[idx+1:])
	if err != nil {
		return math.MaxInt32
	}
	return n
}

// stitchImagesVertically stacks all images top-to-bottom on a white canvas.
func stitchImagesVertically(imgs []image.Image) image.Image {
	maxW := 0
	totalH := 0
	for _, img := range imgs {
		if w := img.Bounds().Dx(); w > maxW {
			maxW = w
		}
		totalH += img.Bounds().Dy()
	}
	dst := image.NewNRGBA(image.Rect(0, 0, maxW, totalH))
	draw.Draw(dst, dst.Bounds(), &image.Uniform{C: color.White}, image.Point{}, draw.Src)

	y := 0
	for _, src := range imgs {
		b := src.Bounds()
		// Align each page at x=0 and stack top-to-bottom.
		r := image.Rect(0, y, b.Dx(), y+b.Dy())
		draw.Draw(dst, r, src, b.Min, draw.Src)
		y += b.Dy()
	}
	return dst
}

// normalizedDetectConfig applies defaults for detection-related config values.
func normalizedDetectConfig(cfg Config) (maxDim, windowSize, step int, dedupIoU float64) {
	maxDim = cfg.DetectMaxDim
	if maxDim <= 0 {
		maxDim = defaultDetectMaxDim
	}
	windowSize = cfg.WindowSize
	if windowSize <= 0 {
		windowSize = defaultWindowSize
	}
	step = cfg.WindowStep
	if step <= 0 {
		step = defaultWindowStep
	}
	dedupIoU = cfg.WindowDedupIoU
	if dedupIoU <= 0 {
		dedupIoU = defaultWindowDedup
	}
	return
}

// detectFacesForImage detects faces directly or via sliding windows for large images.
func detectFacesForImage(ctx context.Context, detector Detector, srcImg image.Image, cfg Config) ([]*visionpb.FaceAnnotation, error) {
	imgW := srcImg.Bounds().Dx()
	imgH := srcImg.Bounds().Dy()
	maxDim, windowSize, step, dedupIoU := normalizedDetectConfig(cfg)

	if imgW <= maxDim && imgH <= maxDim {
		// Fast path for regular-sized images.
		return detectFacesFromImage(ctx, detector, srcImg)
	}

	// For very large stitched images, scan overlapping windows so each detector
	// request remains tractable and more likely to find faces at page-scale.
	slog.Info("using sliding-window face detection", "img_width", imgW, "img_height", imgH, "window_size", windowSize, "step", step)
	windows := slidingWindows(imgW, imgH, windowSize, step)
	all := make([]*visionpb.FaceAnnotation, 0)
	for i, rect := range windows {
		crop := imaging.Crop(srcImg, rect)
		faces, err := detectFacesFromImage(ctx, detector, crop)
		if err != nil {
			return nil, fmt.Errorf("detect faces in window %d: %w", i, err)
		}
		for _, f := range faces {
			// Translate window-local coordinates back into full-image coordinates.
			all = append(all, shiftFaceAnnotation(f, rect.Min.X, rect.Min.Y))
		}
	}
	// Overlapping windows can produce duplicate detections for the same face.
	return dedupeFaces(all, imgW, imgH, dedupIoU), nil
}

// detectFacesFromImage writes an image to a temp file and runs detector on it.
func detectFacesFromImage(ctx context.Context, detector Detector, img image.Image) ([]*visionpb.FaceAnnotation, error) {
	f, err := os.CreateTemp("", "facecrop-input-*.jpg")
	if err != nil {
		return nil, fmt.Errorf("create temp image file: %w", err)
	}
	path := f.Name()
	_ = f.Close()
	defer os.Remove(path)

	if err := imaging.Save(img, path); err != nil {
		return nil, fmt.Errorf("save temp image: %w", err)
	}
	return detector.DetectFaces(ctx, path)
}

// slidingWindows enumerates overlapping scan windows that fully cover an image.
func slidingWindows(imgW, imgH, windowSize, step int) []image.Rectangle {
	if windowSize <= 0 {
		windowSize = defaultWindowSize
	}
	if step <= 0 {
		step = defaultWindowStep
	}
	winW := minInt(windowSize, imgW)
	winH := minInt(windowSize, imgH)
	xs := slidingPositions(imgW, winW, step)
	ys := slidingPositions(imgH, winH, step)

	windows := make([]image.Rectangle, 0, len(xs)*len(ys))
	for _, y := range ys {
		for _, x := range xs {
			windows = append(windows, image.Rect(x, y, x+winW, y+winH))
		}
	}
	return windows
}

// slidingPositions returns start positions along one axis and guarantees edge coverage.
func slidingPositions(length, window, step int) []int {
	if window >= length {
		return []int{0}
	}
	pos := make([]int, 0)
	for x := 0; x+window < length; x += step {
		pos = append(pos, x)
	}
	last := length - window
	if len(pos) == 0 || pos[len(pos)-1] != last {
		pos = append(pos, last)
	}
	return pos
}

// shiftFaceAnnotation offsets face polygon coordinates by dx,dy.
func shiftFaceAnnotation(face *visionpb.FaceAnnotation, dx, dy int) *visionpb.FaceAnnotation {
	if face == nil {
		return nil
	}
	return &visionpb.FaceAnnotation{
		BoundingPoly:           shiftBoundingPoly(face.BoundingPoly, dx, dy),
		FdBoundingPoly:         shiftBoundingPoly(face.FdBoundingPoly, dx, dy),
		DetectionConfidence:    face.DetectionConfidence,
		LandmarkingConfidence:  face.LandmarkingConfidence,
		PanAngle:               face.PanAngle,
		TiltAngle:              face.TiltAngle,
		RollAngle:              face.RollAngle,
		JoyLikelihood:          face.JoyLikelihood,
		SorrowLikelihood:       face.SorrowLikelihood,
		AngerLikelihood:        face.AngerLikelihood,
		SurpriseLikelihood:     face.SurpriseLikelihood,
		UnderExposedLikelihood: face.UnderExposedLikelihood,
		BlurredLikelihood:      face.BlurredLikelihood,
		HeadwearLikelihood:     face.HeadwearLikelihood,
	}
}

// shiftBoundingPoly offsets polygon vertices by dx,dy.
func shiftBoundingPoly(poly *visionpb.BoundingPoly, dx, dy int) *visionpb.BoundingPoly {
	if poly == nil {
		return nil
	}
	out := &visionpb.BoundingPoly{Vertices: make([]*visionpb.Vertex, len(poly.Vertices))}
	for i, v := range poly.Vertices {
		if v == nil {
			continue
		}
		out.Vertices[i] = &visionpb.Vertex{X: v.X + int32(dx), Y: v.Y + int32(dy)}
	}
	return out
}

// dedupeFaces merges duplicate detections using IoU and confidence/area tie-breaks.
func dedupeFaces(faces []*visionpb.FaceAnnotation, imgW, imgH int, iouThr float64) []*visionpb.FaceAnnotation {
	type keptFace struct {
		face *visionpb.FaceAnnotation
		x1   int
		y1   int
		x2   int
		y2   int
	}

	kept := make([]keptFace, 0, len(faces))
	for _, f := range faces {
		x1, y1, x2, y2, ok := faceBoxXYXY(f, imgW, imgH)
		if !ok {
			continue
		}
		replaced := false
		for i := range kept {
			if rectIoU(x1, y1, x2, y2, kept[i].x1, kept[i].y1, kept[i].x2, kept[i].y2) >= iouThr {
				// Prefer higher confidence; tie-break by larger area.
				if shouldReplaceFace(f, x1, y1, x2, y2, kept[i].face, kept[i].x1, kept[i].y1, kept[i].x2, kept[i].y2) {
					kept[i] = keptFace{face: f, x1: x1, y1: y1, x2: x2, y2: y2}
				}
				replaced = true
				break
			}
		}
		if !replaced {
			kept = append(kept, keptFace{face: f, x1: x1, y1: y1, x2: x2, y2: y2})
		}
	}

	out := make([]*visionpb.FaceAnnotation, 0, len(kept))
	for _, k := range kept {
		out = append(out, k.face)
	}
	return out
}

// shouldReplaceFace decides whether candidate should replace an existing kept detection.
func shouldReplaceFace(candidate *visionpb.FaceAnnotation, cx1, cy1, cx2, cy2 int, current *visionpb.FaceAnnotation, kx1, ky1, kx2, ky2 int) bool {
	if candidate.DetectionConfidence != current.DetectionConfidence {
		return candidate.DetectionConfidence > current.DetectionConfidence
	}
	return area(cx1, cy1, cx2, cy2) > area(kx1, ky1, kx2, ky2)
}

// rectIoU computes intersection-over-union for two rectangles.
func rectIoU(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2 int) float64 {
	ix1 := maxInt(ax1, bx1)
	iy1 := maxInt(ay1, by1)
	ix2 := minInt(ax2, bx2)
	iy2 := minInt(ay2, by2)
	inter := area(ix1, iy1, ix2, iy2)
	if inter == 0 {
		return 0
	}
	ua := area(ax1, ay1, ax2, ay2)
	ub := area(bx1, by1, bx2, by2)
	union := ua + ub - inter
	if union <= 0 {
		return 0
	}
	return float64(inter) / float64(union)
}

// minInt returns the smaller of a and b.
func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// maxInt returns the larger of a and b.
func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// rankCandidates sorts candidates by front-facing status, then area, then index.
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

// hasFrontCandidate reports whether at least one candidate is front-facing.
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

	srcImg, cleanup, err := resolveInputImage(ctx, inPath)
	if err != nil {
		return nil, err
	}
	defer cleanup()

	imgW := srcImg.Bounds().Dx()
	imgH := srcImg.Bounds().Dy()

	faces, err := detectFacesForImage(ctx, detector, srcImg, cfg)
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
