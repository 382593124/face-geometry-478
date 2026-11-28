# Architecture and measurement conventions

```text
MediaPipe inference (caller)
    -> 478 normalized landmarks and inference-buffer dimensions
    -> validation, pixel conversion, inverse in-plane rotation
    -> signed eye angles, fWHR, thirds, and three shape features
    -> shape template comparison and JSON-compatible output
```

The Python entry point is `face_geometry_478.analyze_face`. The ESM entry point is `analyzeFace` in `index.js`. The caller owns decoding, orientation, inference, face selection, and pose-quality decisions. Each implementation checks every point's finite x/y coordinates and accepts coordinates outside [0, 1] because a detector may project an edge beyond the crop. Ignore z for these image-plane measurements. The current contract requires exactly 478 points, including iris landmarks. The metrics use the following subset of indices from the [public MediaPipe keypoint map](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Web#models).

| Reference | Index or indices |
| --- | --- |
| Eye corners, image-left outer to inner | 33, 133 |
| Eye corners, image-right inner to outer | 362, 263 |
| Cheek contour, image-left to image-right | 234, 454 |
| Temple contour, image-left to image-right | 54, 284 |
| Jaw contour, image-left to image-right | 172, 397 |
| Brow height proxy, averaged | 105, 334 |
| Bridge, forehead proxy, nose base, upper lip, chin | 168, 10, 2, 0, 152 |

The width anchors are face-mesh proxies for visible contours. The point labeled forehead proxy is a face-mesh point and can differ from a visible hairline. Use the indices in the orientation returned by the model for the inference buffer. If an overlay is mirrored, keep that reflection in rendering only. A hand-reflected coordinate array needs the corresponding index semantics restored before analysis.

## Pixel coordinates and roll

For normalized input `(x, y)`, compute `(W*x, H*y)`. The image y-axis points down. Let `(dx, dy)` be chin 152 minus bridge 168 in pixels. A clockwise roll from the down axis is `r = atan2(-dx, dy)`. The bridge and chin supply a reference independent of the four eye corners. Their alignment can still be affected by yaw, pitch, landmark error, or real asymmetry. A calibrated caller can provide its own clockwise roll. The returned angle is expressed in degrees in [-180, 180).

Subtract the bridge point from every relevant point. The inverse rotation is:

```text
x' = x*cos(r) + y*sin(r)
y' = -x*sin(r) + y*cos(r)
```

Use leveled coordinates for all measurements. Lengths scale uniformly under an image similarity transform. Normalized x and y are scaled by different dimensions on a rectangular image, which is why slope is calculated after conversion to pixels.

## Canthal tilt

For each eye, compute `atan2(y'_inner - y'_outer, inward_horizontal_run)` and convert to degrees. The inward run is `x'_133 - x'_33` on image-left and `x'_263 - x'_362` on image-right. Both runs are positive on an ordered front-facing input. An outer corner above the inner corner gives a positive angle because smaller y is higher in the image. Return each eye angle and their arithmetic mean.

## fWHR and thirds

Let `B = (y'_105 + y'_334) / 2`, `C = x'_454 - x'_234`, `N = y'_2`, and `J = y'_152`. This fWHR convention is `C / (y'_0 - B)`. Switching to a different vertical endpoint changes the ratio even if the same image and width are used.

For vertical thirds, let `T` be leveled landmark 10 or the y-coordinate of a supplied normalized midline hairline point after leveling it with the other points. The spans are `B - T`, `N - B`, and `J - N`. Divide each by their sum. A measured first third depends on the supplied hairline. The proxy is useful for consistent comparisons with the same convention. The supplied hairline changes the thirds only; shape length always uses point 10.

## Shape baseline

The features are `(J - y'_10) / C`, `(x'_284 - x'_54) / C`, and `(x'_397 - x'_172) / C`. Each is compared to a template in the same order.

| Label | Length / cheek | Temple / cheek | Jaw / cheek |
| --- | ---: | ---: | ---: |
| Oval | 1.43 | 0.89 | 0.80 |
| Round | 1.20 | 0.89 | 0.82 |
| Square | 1.28 | 0.96 | 0.96 |
| Heart | 1.36 | 1.01 | 0.70 |
| Diamond | 1.41 | 0.76 | 0.71 |
| Oblong | 1.66 | 0.92 | 0.85 |

Subtract a template from the input features, divide each difference by its corresponding scale `(0.20, 0.13, 0.15)`, then take the Euclidean norm. The smallest distance wins. Exact computational ties preserve table order. Close calls can change under floating point rounding or small changes in landmark placement. The runner-up margin is its distance minus the winner's distance. This rule covers six useful styling silhouettes with three simple measurements. It has no fitted probabilities and supplies no evidence of population-level accuracy.

## Error behavior and validation

Python raises `ValueError` and JavaScript raises `RangeError` for non-finite numeric input, invalid image dimensions, wrong landmark count, or invalid numeric geometry. Positive spans and the default roll axis must exceed `1e-9 * max(W, H)` in pixels. Reversed eye runs, an inverted inner-eye gap, and out-of-order vertical spans cause the analysis to fail. This protects the divisions from degenerate data. Applications should separately reject low-resolution, occluded, or strongly turned faces. Quantify repeatability with matched photos and endpoint protocols before interpreting small changes.

The formulas are planar measurements. A lens model and camera intrinsics can address calibrated optical distortion. Estimating yaw and pitch separately and fitting a canonical model can produce a more standardized view, with accuracy limited by the fit and the available observations. The [MediaPipe Face Mesh geometry notes](https://github.com/google-ai-edge/mediapipe/wiki/MediaPipe-Face-Mesh) describe the distinction between screen landmarks and its canonical metric geometry space.
