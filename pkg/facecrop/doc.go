// Package facecrop provides face-candidate extraction and ranking utilities.
//
// It detects multiple faces, scores front-facing suitability, ranks candidates,
// and saves all cropped outputs to a directory. The best-ranked candidate is
// always returned as the first element of the result slice.
//
// Input can be an image file (e.g. JPG/PNG) or a PDF file. For PDF input, all
// pages are rasterized to JPEG and stitched vertically before detection.
// Rasterization requires `pdftoppm` to be available.
//
// Basic usage:
//
//	cfg := facecrop.DefaultConfig()
//	cfg.TargetW = 256
//	cfg.TargetH = 384
//
//	outputs, err := facecrop.CropFacesToDir(
//		context.Background(),
//		"input.jpg",
//		"./outputs",
//		cfg,
//		facecrop.VisionDetector{},
//	)
//	if err != nil {
//		// handle error
//	}
//	best := outputs[0]
//	_ = best.FilePath
//
// The Detector interface allows dependency injection for tests and alternate
// providers. VisionDetector is the production implementation backed by Google
// Cloud Vision API.
package facecrop
