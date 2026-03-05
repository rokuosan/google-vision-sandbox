package facecrop

import (
	"context"
	"errors"
	"image"
	"image/color"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/disintegration/imaging"
	visionpb "google.golang.org/genproto/googleapis/cloud/vision/v1"
)

func TestFrontFacingDecision(t *testing.T) {
	cfg := Config{
		PanThrDeg:  20,
		TiltThrDeg: 20,
		RollThrDeg: 25,
		ConfThr:    0.4,
	}

	ok, reason := frontFacingDecision(&visionpb.FaceAnnotation{
		DetectionConfidence: 0.9,
		PanAngle:            10,
		TiltAngle:           -5,
		RollAngle:           24,
	}, cfg)
	if !ok || reason != "ok" {
		t.Fatalf("expected front=true and reason=ok, got front=%t reason=%q", ok, reason)
	}

	ok, reason = frontFacingDecision(&visionpb.FaceAnnotation{
		DetectionConfidence: 0.2,
		PanAngle:            21,
		TiltAngle:           0,
		RollAngle:           26,
	}, cfg)
	if ok {
		t.Fatal("expected front=false")
	}
	for _, want := range []string{"detection_conf", "|pan|", "|roll|"} {
		if !strings.Contains(reason, want) {
			t.Fatalf("expected reason to contain %q, got %q", want, reason)
		}
	}
}

func TestDefaultConfigAndValidate(t *testing.T) {
	cfg := DefaultConfig()
	if err := cfg.Validate(); err != nil {
		t.Fatalf("default config should be valid: %v", err)
	}

	invalid := cfg
	invalid.TargetW = 0
	if err := invalid.Validate(); err == nil {
		t.Fatal("expected error for invalid target size")
	}

	invalid = cfg
	invalid.MarginRatio = -0.1
	if err := invalid.Validate(); err == nil {
		t.Fatal("expected error for invalid margin ratio")
	}

	invalid = cfg
	invalid.ConfThr = 1.2
	if err := invalid.Validate(); err == nil {
		t.Fatal("expected error for invalid confidence threshold")
	}
}

func TestPolyToXYXY_ClampAndInvalid(t *testing.T) {
	poly := &visionpb.BoundingPoly{
		Vertices: []*visionpb.Vertex{
			{X: -10, Y: -20},
			{X: 120, Y: 10},
			{X: 110, Y: 90},
		},
	}
	x1, y1, x2, y2, ok := polyToXYXY(poly, 100, 80)
	if !ok {
		t.Fatal("expected valid polygon")
	}
	if x1 != 0 || y1 != 0 || x2 != 100 || y2 != 80 {
		t.Fatalf("unexpected clamped rect: got [%d,%d,%d,%d]", x1, y1, x2, y2)
	}

	_, _, _, _, ok = polyToXYXY(&visionpb.BoundingPoly{}, 100, 100)
	if ok {
		t.Fatal("expected invalid polygon for empty vertices")
	}
}

func TestFaceBoxXYXY_PreferFdBoundingPoly(t *testing.T) {
	face := &visionpb.FaceAnnotation{
		FdBoundingPoly: &visionpb.BoundingPoly{
			Vertices: []*visionpb.Vertex{
				{X: 10, Y: 20},
				{X: 30, Y: 20},
				{X: 30, Y: 40},
				{X: 10, Y: 40},
			},
		},
		BoundingPoly: &visionpb.BoundingPoly{
			Vertices: []*visionpb.Vertex{
				{X: 1, Y: 2},
				{X: 50, Y: 2},
				{X: 50, Y: 60},
				{X: 1, Y: 60},
			},
		},
	}
	x1, y1, x2, y2, ok := faceBoxXYXY(face, 100, 100)
	if !ok {
		t.Fatal("expected valid box")
	}
	if x1 != 10 || y1 != 20 || x2 != 30 || y2 != 40 {
		t.Fatalf("expected fdBoundingPoly to be used, got [%d,%d,%d,%d]", x1, y1, x2, y2)
	}
}

func TestFaceBoxXYXY_FallbackToBoundingPoly(t *testing.T) {
	face := &visionpb.FaceAnnotation{
		BoundingPoly: &visionpb.BoundingPoly{
			Vertices: []*visionpb.Vertex{
				{X: 3, Y: 4},
				{X: 13, Y: 4},
				{X: 13, Y: 14},
				{X: 3, Y: 14},
			},
		},
	}
	x1, y1, x2, y2, ok := faceBoxXYXY(face, 100, 100)
	if !ok || x1 != 3 || y1 != 4 || x2 != 13 || y2 != 14 {
		t.Fatalf("unexpected fallback box: ok=%t rect=[%d,%d,%d,%d]", ok, x1, y1, x2, y2)
	}
}

func TestAddMargin(t *testing.T) {
	x1, y1, x2, y2 := addMargin(10, 20, 30, 60, 100, 100, 0.25)
	if x1 != 5 || y1 != 10 || x2 != 35 || y2 != 70 {
		t.Fatalf("unexpected margin rect: [%d,%d,%d,%d]", x1, y1, x2, y2)
	}

	x1, y1, x2, y2 = addMargin(0, 0, 10, 10, 12, 12, 1.0)
	if x1 != 0 || y1 != 0 || x2 != 12 || y2 != 12 {
		t.Fatalf("expected clamp at bounds, got [%d,%d,%d,%d]", x1, y1, x2, y2)
	}
}

func TestExpandToAspect(t *testing.T) {
	// width expansion branch (curAspect < targetAspect)
	x1, y1, x2, y2 := expandToAspect(10, 10, 30, 50, 100, 100, 1, 1)
	if x1 >= 10 || x2 <= 30 || y1 != 10 || y2 != 50 {
		t.Fatalf("expected width expansion, got [%d,%d,%d,%d]", x1, y1, x2, y2)
	}

	// height expansion branch (curAspect >= targetAspect)
	x1, y1, x2, y2 = expandToAspect(10, 10, 70, 30, 100, 100, 1, 1)
	if y1 >= 10 || y2 <= 30 || x1 != 10 || x2 != 70 {
		t.Fatalf("expected height expansion, got [%d,%d,%d,%d]", x1, y1, x2, y2)
	}

	// invalid size branch
	x1, y1, x2, y2 = expandToAspect(10, 10, 10, 30, 100, 100, 1, 1)
	if x1 != 10 || y1 != 10 || x2 != 10 || y2 != 30 {
		t.Fatalf("expected unchanged on invalid size, got [%d,%d,%d,%d]", x1, y1, x2, y2)
	}
}

func TestAreaAndLikelihoodName(t *testing.T) {
	if got := area(10, 10, 30, 40); got != 600 {
		t.Fatalf("unexpected area: %d", got)
	}
	if got := area(10, 10, 9, 20); got != 0 {
		t.Fatalf("expected zero for negative width/height, got %d", got)
	}

	if got := likelihoodName(visionpb.Likelihood_LIKELY); got != "LIKELY" {
		t.Fatalf("unexpected likelihood name: %s", got)
	}
	if got := likelihoodName(visionpb.Likelihood(99)); got != "LIKELIHOOD_99" {
		t.Fatalf("unexpected fallback likelihood name: %s", got)
	}
}

func TestSlidingPositionsAndWindows(t *testing.T) {
	pos := slidingPositions(1000, 400, 300)
	want := []int{0, 300, 600}
	if len(pos) != len(want) {
		t.Fatalf("unexpected positions len: got=%v want=%v", pos, want)
	}
	for i := range want {
		if pos[i] != want[i] {
			t.Fatalf("unexpected positions: got=%v want=%v", pos, want)
		}
	}

	windows := slidingWindows(1000, 900, 400, 300)
	if len(windows) == 0 {
		t.Fatal("expected non-empty windows")
	}
	last := windows[len(windows)-1]
	if last.Max.X != 1000 || last.Max.Y != 900 {
		t.Fatalf("expected last window to reach image edge, got=%v", last)
	}
}

func TestIsPDFPath(t *testing.T) {
	if !isPDFPath("a.pdf") || !isPDFPath("A.PDF") {
		t.Fatal("expected .pdf/.PDF to be detected as pdf path")
	}
	if isPDFPath("a.jpg") {
		t.Fatal("expected non-pdf to return false")
	}
}

func TestResolveInputImage_NonPDF(t *testing.T) {
	tmp := t.TempDir()
	inPath := filepath.Join(tmp, "sample.jpg")
	writeDummyInputImage(t, inPath)

	got, cleanup, err := resolveInputImage(context.Background(), inPath)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.Bounds().Dx() != 200 || got.Bounds().Dy() != 200 {
		t.Fatalf("unexpected image size: %dx%d", got.Bounds().Dx(), got.Bounds().Dy())
	}
	cleanup()
}

func TestResolveInputImage_PDF_StitchesAllPages(t *testing.T) {
	tmp := t.TempDir()
	scriptDir := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(scriptDir, 0o755); err != nil {
		t.Fatalf("mkdir script dir: %v", err)
	}

	page1 := filepath.Join(tmp, "p1.jpg")
	page2 := filepath.Join(tmp, "p2.jpg")
	writeSolidImage(t, page1, 80, 60)
	writeSolidImage(t, page2, 100, 40)

	scriptPath := filepath.Join(scriptDir, "pdftoppm")
	script := "#!/bin/sh\n" +
		"cp \"$FACECROP_TEST_PAGE1\" \"$3-1.jpg\"\n" +
		"cp \"$FACECROP_TEST_PAGE2\" \"$3-2.jpg\"\n"
	if err := os.WriteFile(scriptPath, []byte(script), 0o755); err != nil {
		t.Fatalf("write fake pdftoppm: %v", err)
	}

	oldPath := os.Getenv("PATH")
	t.Setenv("PATH", scriptDir+string(os.PathListSeparator)+oldPath)
	t.Setenv("FACECROP_TEST_PAGE1", page1)
	t.Setenv("FACECROP_TEST_PAGE2", page2)

	inPDF := filepath.Join(tmp, "in.pdf")
	if err := os.WriteFile(inPDF, []byte("%PDF-1.4"), 0o644); err != nil {
		t.Fatalf("write dummy pdf: %v", err)
	}

	got, cleanup, err := resolveInputImage(context.Background(), inPDF)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	defer cleanup()

	if got.Bounds().Dx() != 100 || got.Bounds().Dy() != 100 {
		t.Fatalf("unexpected stitched size: %dx%d", got.Bounds().Dx(), got.Bounds().Dy())
	}
}

func TestRankCandidates(t *testing.T) {
	candidates := []faceCandidate{
		{FaceIdx: 2, Front: false, Area: 300},
		{FaceIdx: 1, Front: true, Area: 100},
		{FaceIdx: 0, Front: true, Area: 200},
		{FaceIdx: 3, Front: false, Area: 500},
	}

	rankCandidates(candidates)

	gotOrder := []int{candidates[0].FaceIdx, candidates[1].FaceIdx, candidates[2].FaceIdx, candidates[3].FaceIdx}
	wantOrder := []int{0, 1, 3, 2}
	for i := range wantOrder {
		if gotOrder[i] != wantOrder[i] {
			t.Fatalf("unexpected rank order: got %v want %v", gotOrder, wantOrder)
		}
	}
	if !hasFrontCandidate(candidates) {
		t.Fatal("expected hasFrontCandidate=true")
	}
	if hasFrontCandidate([]faceCandidate{{Front: false}, {Front: false}}) {
		t.Fatal("expected hasFrontCandidate=false")
	}
}

func TestCandidateFileName(t *testing.T) {
	c := faceCandidate{
		FaceIdx: 4,
		Front:   true,
		Area:    12345,
		Face: &visionpb.FaceAnnotation{
			DetectionConfidence: 0.9876,
			PanAngle:            1.25,
			TiltAngle:           -2.5,
			RollAngle:           3.75,
		},
	}
	name := candidateFileName(0, true, c)
	if !strings.HasPrefix(name, "rank01_best_face04_") {
		t.Fatalf("unexpected filename prefix: %s", name)
	}
	for _, token := range []string{"front-true", "area-12345", "conf-0.9876", "pan-1.25", "tilt--2.50", "roll-3.75"} {
		if !strings.Contains(name, token) {
			t.Fatalf("expected filename to contain %q, got %s", token, name)
		}
	}
}

type fakeDetector struct {
	faces []*visionpb.FaceAnnotation
	err   error
}

func (f fakeDetector) DetectFaces(_ context.Context, _ string) ([]*visionpb.FaceAnnotation, error) {
	if f.err != nil {
		return nil, f.err
	}
	return f.faces, nil
}

func faceWithBox(x1, y1, x2, y2 int, pan, tilt, roll, conf float32) *visionpb.FaceAnnotation {
	return &visionpb.FaceAnnotation{
		BoundingPoly: &visionpb.BoundingPoly{
			Vertices: []*visionpb.Vertex{
				{X: int32(x1), Y: int32(y1)},
				{X: int32(x2), Y: int32(y1)},
				{X: int32(x2), Y: int32(y2)},
				{X: int32(x1), Y: int32(y2)},
			},
		},
		PanAngle:            pan,
		TiltAngle:           tilt,
		RollAngle:           roll,
		DetectionConfidence: conf,
	}
}

func writeDummyInputImage(t *testing.T, path string) {
	t.Helper()
	img := image.NewNRGBA(image.Rect(0, 0, 200, 200))
	for y := 0; y < 200; y++ {
		for x := 0; x < 200; x++ {
			img.Set(x, y, color.NRGBA{R: 200, G: 100, B: 50, A: 255})
		}
	}
	if err := imaging.Save(img, path); err != nil {
		t.Fatalf("failed to save dummy image: %v", err)
	}
}

func writeSolidImage(t *testing.T, path string, w, h int) {
	t.Helper()
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.NRGBA{R: 20, G: 180, B: 120, A: 255})
		}
	}
	if err := imaging.Save(img, path); err != nil {
		t.Fatalf("failed to save image: %v", err)
	}
}

type countingDetector struct {
	calls int
	face  *visionpb.FaceAnnotation
}

func (d *countingDetector) DetectFaces(_ context.Context, _ string) ([]*visionpb.FaceAnnotation, error) {
	d.calls++
	if d.face == nil {
		return nil, nil
	}
	return []*visionpb.FaceAnnotation{d.face}, nil
}

func TestDetectFacesForImage_UsesSlidingWindowOnLargeImage(t *testing.T) {
	img := image.NewNRGBA(image.Rect(0, 0, 1800, 900))
	cfg := DefaultConfig()
	cfg.DetectMaxDim = 1000
	cfg.WindowSize = 700
	cfg.WindowStep = 500
	cfg.WindowDedupIoU = 0.5

	det := &countingDetector{
		face: faceWithBox(10, 10, 60, 60, 0, 0, 0, 0.9),
	}
	faces, err := detectFacesForImage(context.Background(), det, img, cfg)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if det.calls <= 1 {
		t.Fatalf("expected sliding window to call detector multiple times, calls=%d", det.calls)
	}
	if len(faces) == 0 {
		t.Fatal("expected faces from detector")
	}
}

func TestRectIoUAndDedupeFaces(t *testing.T) {
	if got := rectIoU(0, 0, 10, 10, 0, 0, 10, 10); got != 1.0 {
		t.Fatalf("expected IoU=1.0, got %.4f", got)
	}
	if got := rectIoU(0, 0, 10, 10, 20, 20, 30, 30); got != 0 {
		t.Fatalf("expected IoU=0, got %.4f", got)
	}

	f1 := faceWithBox(0, 0, 100, 100, 0, 0, 0, 0.7)
	f2 := faceWithBox(10, 10, 110, 110, 0, 0, 0, 0.9) // overlaps with f1, higher conf
	f3 := faceWithBox(300, 300, 360, 360, 0, 0, 0, 0.8)
	out := dedupeFaces([]*visionpb.FaceAnnotation{f1, f2, f3}, 1000, 1000, 0.5)
	if len(out) != 2 {
		t.Fatalf("expected 2 faces after dedupe, got %d", len(out))
	}
	boxes := make([]string, 0, len(out))
	for _, f := range out {
		x1, y1, x2, y2, ok := faceBoxXYXY(f, 1000, 1000)
		if !ok {
			t.Fatal("expected valid deduped face box")
		}
		boxes = append(boxes, strconv.Itoa(x1)+","+strconv.Itoa(y1)+","+strconv.Itoa(x2)+","+strconv.Itoa(y2))
	}
	slices.Sort(boxes)
	if !slices.Contains(boxes, "10,10,110,110") || !slices.Contains(boxes, "300,300,360,360") {
		t.Fatalf("unexpected deduped boxes: %v", boxes)
	}
}

func TestCropFacesToDir_SavesRankedCandidates(t *testing.T) {
	tmp := t.TempDir()
	inPath := filepath.Join(tmp, "input.jpg")
	outDir := filepath.Join(tmp, "out")
	writeDummyInputImage(t, inPath)

	cfg := Config{
		TargetW:     64,
		TargetH:     64,
		MarginRatio: 0.1,
		PanThrDeg:   20,
		TiltThrDeg:  20,
		RollThrDeg:  25,
		ConfThr:     0.4,
		ShowScores:  false,
	}
	detector := fakeDetector{
		faces: []*visionpb.FaceAnnotation{
			faceWithBox(10, 10, 150, 150, 0, 0, 28, 0.9), // larger but not front
			faceWithBox(30, 30, 100, 100, 0, 0, 5, 0.9),  // front
		},
	}
	outputs, err := CropFacesToDir(context.Background(), inPath, outDir, cfg, detector)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(outputs) != 2 {
		t.Fatalf("expected 2 outputs, got %d", len(outputs))
	}
	if !outputs[0].Best || outputs[0].Rank != 1 || outputs[0].FaceIdx != 1 || !outputs[0].Front {
		t.Fatalf("unexpected best output: %+v", outputs[0])
	}

	entries, err := os.ReadDir(outDir)
	if err != nil {
		t.Fatalf("readdir failed: %v", err)
	}
	if len(entries) != 2 {
		t.Fatalf("expected 2 files, got %d", len(entries))
	}

	names := []string{entries[0].Name(), entries[1].Name()}
	slices.Sort(names)
	if !strings.Contains(names[0], "rank01_best_face01_front-true") && !strings.Contains(names[1], "rank01_best_face01_front-true") {
		t.Fatalf("expected best file for front=true face01, got %v", names)
	}
}

func TestCropFacesToDir_FallbackToLargestWhenNoFront(t *testing.T) {
	tmp := t.TempDir()
	inPath := filepath.Join(tmp, "input.jpg")
	outDir := filepath.Join(tmp, "out")
	writeDummyInputImage(t, inPath)

	cfg := Config{
		TargetW:     64,
		TargetH:     64,
		MarginRatio: 0.1,
		PanThrDeg:   20,
		TiltThrDeg:  20,
		RollThrDeg:  25,
		ConfThr:     0.4,
		ShowScores:  false,
	}
	detector := fakeDetector{
		faces: []*visionpb.FaceAnnotation{
			faceWithBox(10, 10, 160, 160, 0, 0, 30, 0.9), // larger, not front
			faceWithBox(30, 30, 90, 90, 0, 0, 35, 0.9),   // smaller, not front
		},
	}
	outputs, err := CropFacesToDir(context.Background(), inPath, outDir, cfg, detector)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(outputs) != 2 {
		t.Fatalf("expected 2 outputs, got %d", len(outputs))
	}
	if outputs[0].FaceIdx != 0 || outputs[0].Front {
		t.Fatalf("expected fallback best faceIdx=0 front=false, got %+v", outputs[0])
	}

	entries, err := os.ReadDir(outDir)
	if err != nil {
		t.Fatalf("readdir failed: %v", err)
	}
	if len(entries) != 2 {
		t.Fatalf("expected 2 files, got %d", len(entries))
	}

	found := false
	for _, e := range entries {
		if strings.Contains(e.Name(), "rank01_best_face00_front-false") {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected best fallback file for face00, got entries=%v", entries)
	}
}

func TestCropFacesToDir_DetectorErrors(t *testing.T) {
	tmp := t.TempDir()
	inPath := filepath.Join(tmp, "input.jpg")
	outDir := filepath.Join(tmp, "out")
	writeDummyInputImage(t, inPath)

	wantErr := errors.New("boom")
	_, err := CropFacesToDir(context.Background(), inPath, outDir, DefaultConfig(), fakeDetector{err: wantErr})
	if !errors.Is(err, wantErr) {
		t.Fatalf("expected detector error, got %v", err)
	}
}

func TestCropFacesToDir_NoFacesAndNilDetector(t *testing.T) {
	tmp := t.TempDir()
	inPath := filepath.Join(tmp, "input.jpg")
	outDir := filepath.Join(tmp, "out")
	writeDummyInputImage(t, inPath)

	errCfg := DefaultConfig()
	_, err := CropFacesToDir(context.Background(), inPath, outDir, errCfg, fakeDetector{faces: nil})
	if err == nil || !strings.Contains(err.Error(), "no faces found") {
		t.Fatalf("expected no faces found error, got %v", err)
	}

	_, err = CropFacesToDir(context.Background(), inPath, outDir, errCfg, nil)
	if err == nil || !strings.Contains(err.Error(), "face detector is nil") {
		t.Fatalf("expected nil detector error, got %v", err)
	}
}

func TestCropFacesToDir_InvalidConfig(t *testing.T) {
	tmp := t.TempDir()
	inPath := filepath.Join(tmp, "input.jpg")
	outDir := filepath.Join(tmp, "out")
	writeDummyInputImage(t, inPath)

	cfg := DefaultConfig()
	cfg.ConfThr = 2
	_, err := CropFacesToDir(context.Background(), inPath, outDir, cfg, fakeDetector{})
	if err == nil || !strings.Contains(err.Error(), "confidence threshold") {
		t.Fatalf("expected config validation error, got %v", err)
	}
}
