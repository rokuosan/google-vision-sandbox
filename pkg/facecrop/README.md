# facecrop

`facecrop` は、画像から検出した顔候補をランキングし、候補をすべてクロップして保存する Go パッケージです。

## 何をするか

- 顔を複数検出する（`Detector` 経由）
- 正面判定（`pan/tilt/roll/confidence` しきい値）
- 候補をランキングする
- 候補をすべて同じサイズで出力ディレクトリへ保存する
- 最良候補を `[]Output` の先頭で返す

## 公開 API

- `DefaultConfig() Config`
- `(Config) Validate() error`
- `CropFacesToDir(ctx, inPath, outDir, cfg, detector) ([]Output, error)`
- `Detector` interface
- `VisionDetector`（Google Cloud Vision 実装）

## 最小使用例

```go
package main

import (
	"context"
	"log/slog"

	"google-vision-sandbox/pkg/facecrop"
)

func main() {
	cfg := facecrop.DefaultConfig()
	cfg.TargetW = 256
	cfg.TargetH = 384

	outputs, err := facecrop.CropFacesToDir(
		context.Background(),
		"input.jpg",
		"./outputs",
		cfg,
		facecrop.VisionDetector{},
	)
	if err != nil {
		slog.Error("crop failed", "error", err)
		return
	}
	slog.Info("best output", "path", outputs[0].FilePath)
}
```

## ランキングルール

1. `front=true` を優先
2. `area` が大きい順
3. 同点時は元の検出順（`FaceIdx`）が小さい順

## 出力ファイル名

出力ファイル名には、順位・best・正面判定・面積・角度などが入ります。

例:

`rank01_best_face00_front-true_area-41412_conf-0.9922_pan-6.56_tilt--0.60_roll--25.42.jpg`

## テスト時の使い方

`Detector` をモックして `CropFacesToDir` に注入すれば、Vision API なしでユニットテストできます。
