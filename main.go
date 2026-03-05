package main

import (
	"context"
	"flag"
	"fmt"
	"image"
	"log"
	"math"
	"os"

	vision "cloud.google.com/go/vision/apiv1"
	"github.com/disintegration/imaging"
	visionpb "google.golang.org/genproto/googleapis/cloud/vision/v1"
)

type Config struct {
	TargetW     int
	TargetH     int
	MarginRatio float64 // e.g. 0.25
	PanThrDeg   float64 // e.g. 15
	TiltThrDeg  float64 // e.g. 15
	RollThrDeg  float64 // e.g. 20
	ConfThr     float64 // e.g. 0.6
}

// clampInt returns v clamped to the inclusive range [lo, hi].
// If v is smaller than lo, lo is returned.
// If v is larger than hi, hi is returned.
// Used to ensure crop coordinates remain inside image bounds.
func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// absf returns the absolute value of a float64.
// Used for comparing face orientation angles regardless of sign.
func absf(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

// isFrontFacing determines whether a detected face is roughly facing forward.
//
// The decision is based on orientation angles returned by Vision API:
//   - PanAngle  : horizontal rotation (yaw)
//   - TiltAngle : vertical rotation (pitch)
//   - RollAngle : head tilt (roll)
//
// A face is considered front-facing if all angles are within configured
// thresholds and the detection confidence exceeds the minimum threshold.
func isFrontFacing(f *visionpb.FaceAnnotation, cfg Config) bool {
	if f.DetectionConfidence != 0 && float64(f.DetectionConfidence) < cfg.ConfThr {
		return false
	}
	if absf(float64(f.PanAngle)) > cfg.PanThrDeg {
		return false
	}
	if absf(float64(f.TiltAngle)) > cfg.TiltThrDeg {
		return false
	}
	if absf(float64(f.RollAngle)) > cfg.RollThrDeg {
		return false
	}
	return true
}

// polyToXYXY converts a Vision API BoundingPoly into a rectangle defined
// by (x1, y1) top-left and (x2, y2) bottom-right coordinates.
//
// The coordinates are clamped so they stay inside the image boundaries.
// Returns ok=false if the polygon is invalid.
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

// faceBoxXYXY extracts a rectangular bounding box for a face.
//
// The function prefers fdBoundingPoly (tighter face region) if available,
// otherwise falls back to the general boundingPoly.
func faceBoxXYXY(face *visionpb.FaceAnnotation, imgW, imgH int) (x1, y1, x2, y2 int, ok bool) {
	// fdBoundingPoly を優先。なければ boundingPoly。
	if face.FdBoundingPoly != nil && len(face.FdBoundingPoly.Vertices) > 0 {
		return polyToXYXY(face.FdBoundingPoly, imgW, imgH)
	}
	return polyToXYXY(face.BoundingPoly, imgW, imgH)
}

// addMargin expands a bounding box by a percentage of its width and height.
//
// marginRatio specifies how much margin to add around the face.
// The resulting rectangle is clamped so it stays within image boundaries.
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

// expandToAspect enlarges a bounding box so that it matches a target aspect ratio.
//
// The box is expanded around its center until its width/height ratio matches
// the target ratio defined by (targetW / targetH).
// This avoids distortion when resizing to the final output size.
func expandToAspect(x1, y1, x2, y2, imgW, imgH, targetW, targetH int) (nx1, ny1, nx2, ny2 int) {
	// 中心を保ったまま、指定アスペクト比になるまで枠を拡張（歪み回避）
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
		// 幅が足りない→幅を増やす
		newH = h
		newW = h * targetAspect
	} else {
		// 高さが足りない→高さを増やす
		newW = w
		newH = w / targetAspect
	}

	nx1 = int(math.Floor(cx - newW/2))
	nx2 = int(math.Ceil(cx + newW/2))
	ny1 = int(math.Floor(cy - newH/2))
	ny2 = int(math.Ceil(cy + newH/2))

	// 画像境界にクランプ
	nx1 = clampInt(nx1, 0, imgW)
	ny1 = clampInt(ny1, 0, imgH)
	nx2 = clampInt(nx2, 0, imgW)
	ny2 = clampInt(ny2, 0, imgH)

	// クランプで潰れた場合の最低保証（念のため）
	if nx2 <= nx1+1 {
		nx2 = clampInt(nx1+2, 0, imgW)
	}
	if ny2 <= ny1+1 {
		ny2 = clampInt(ny1+2, 0, imgH)
	}
	return
}

// area returns the area of a rectangle defined by two corners.
// Used to select the largest detected face.
func area(x1, y1, x2, y2 int) int {
	w := x2 - x1
	h := y2 - y1
	if w < 0 || h < 0 {
		return 0
	}
	return w * h
}

// cropFrontFaceToSize detects faces in an image, selects a front-facing face,
// crops the region with margin, and resizes it to the target output size.
//
// Processing steps:
//  1. Load the input image
//  2. Detect faces using Google Cloud Vision API
//  3. Prefer front-facing faces and select the largest
//  4. Fallback to the largest detected face if needed
//  5. Expand the face bounding box with margin
//  6. Adjust the crop area to match the desired aspect ratio
//  7. Crop and resize the image
//  8. Save the resulting image
func cropFrontFaceToSize(ctx context.Context, inPath, outPath string, cfg Config) error {
	// 入力画像を読み込み（imaging は EXIF orientation を自動反映しない場合があるので注意。
	// 必要なら別途 EXIF を反映するか、入力を正しい向きにしておく）
	srcImg, err := imaging.Open(inPath)
	if err != nil {
		return fmt.Errorf("open input: %w", err)
	}
	imgW := srcImg.Bounds().Dx()
	imgH := srcImg.Bounds().Dy()

	// Vision API
	client, err := vision.NewImageAnnotatorClient(ctx)
	if err != nil {
		return fmt.Errorf("vision client: %w", err)
	}
	defer client.Close()

	f, err := os.Open(inPath)
	if err != nil {
		return fmt.Errorf("read input: %w", err)
	}
	defer f.Close()

	vimg, err := vision.NewImageFromReader(f)
	if err != nil {
		return fmt.Errorf("vision image: %w", err)
	}

	faces, err := client.DetectFaces(ctx, vimg, nil, 50)
	if err != nil {
		return fmt.Errorf("detect faces: %w", err)
	}
	if len(faces) == 0 {
		return fmt.Errorf("no faces found")
	}

	// 前向きフィルタ＋最大面積の顔を優先して選択
	bestAreaFront := -1
	bestAreaAny := -1
	var bestFrontBox [4]int
	var bestAnyBox [4]int
	foundFront := false

	for _, face := range faces {
		x1, y1, x2, y2, ok := faceBoxXYXY(face, imgW, imgH)
		if !ok {
			continue
		}
		a := area(x1, y1, x2, y2)
		if a > bestAreaAny {
			bestAreaAny = a
			bestAnyBox = [4]int{x1, y1, x2, y2}
		}
		if isFrontFacing(face, cfg) && a > bestAreaFront {
			foundFront = true
			bestAreaFront = a
			bestFrontBox = [4]int{x1, y1, x2, y2}
		}
	}

	if bestAreaAny < 0 {
		return fmt.Errorf("no valid face bounding box found")
	}

	bestBox := bestAnyBox
	if foundFront {
		bestBox = bestFrontBox
	} else {
		log.Printf("no front-facing face found; using largest detected face as fallback")
	}

	// マージン → 指定アスペクトへ拡張 → クロップ → リサイズ
	x1, y1, x2, y2 := bestBox[0], bestBox[1], bestBox[2], bestBox[3]
	x1, y1, x2, y2 = addMargin(x1, y1, x2, y2, imgW, imgH, cfg.MarginRatio)
	x1, y1, x2, y2 = expandToAspect(x1, y1, x2, y2, imgW, imgH, cfg.TargetW, cfg.TargetH)

	rect := image.Rect(x1, y1, x2, y2)
	cropped := imaging.Crop(srcImg, rect)
	resized := imaging.Resize(cropped, cfg.TargetW, cfg.TargetH, imaging.Lanczos)

	if err := imaging.Save(resized, outPath); err != nil {
		return fmt.Errorf("save output: %w", err)
	}
	return nil
}

func main() {
	ctx := context.Background()

	targetW := flag.Int("w", 256, "output width")
	targetH := flag.Int("h", 384, "output height")
	flag.Parse()

	if *targetW <= 0 || *targetH <= 0 {
		log.Fatal("w and h must be positive")
	}

	cfg := Config{
		TargetW:     *targetW,
		TargetH:     *targetH,
		MarginRatio: 0.30,
		PanThrDeg:   15,
		TiltThrDeg:  15,
		RollThrDeg:  20,
		ConfThr:     0.6,
	}

	if flag.NArg() < 2 {
		log.Fatalf("usage: %s [-w width] [-h height] input.jpg output.jpg", os.Args[0])
	}

	inPath := flag.Arg(0)
	outPath := flag.Arg(1)

	if err := cropFrontFaceToSize(ctx, inPath, outPath, cfg); err != nil {
		log.Fatal(err)
	}
}
