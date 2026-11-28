# Face Geometry 478

Deterministic Python and JavaScript reference implementations for measuring a face in an image. Pass in the 478 landmarks returned by MediaPipe Face Landmarker and the dimensions of the image used for inference. The library levels in-plane head roll and returns signed canthal tilt, one documented facial width-to-height ratio (fWHR), vertical thirds, and a six-shape styling baseline.

Both implementations run without runtime dependencies. The JavaScript module also works in the browser. The library receives numeric coordinates and has no network or image handling code.

## Quick start

Use Python 3.9+ or Node.js 18+. From the repository root, `python -m pip install .` installs the Python package. The JavaScript module can be imported directly from `./index.js` or installed into another project using `npm install /path/to/face-geometry-478`.

Python with a Face Landmarker result and the exact image dimensions passed to inference:

```python
from face_geometry_478 import analyze_face

if len(result.face_landmarks) == 1:
    points = [{"x": p.x, "y": p.y} for p in result.face_landmarks[0]]
    metrics = analyze_face(points, inference_width, inference_height)
    print(metrics["canthal_tilt_deg"]["mean"], metrics["fwhr"])
```

JavaScript with the corresponding web result:

```js
import { analyzeFace } from "./index.js";

if (result.faceLandmarks.length === 1) {
  const metrics = analyzeFace(result.faceLandmarks[0], inferenceWidth, inferenceHeight);
  console.log(metrics.facial_thirds, metrics.face_shape);
}
```

The result uses the same JSON keys in both languages.

| Output | Convention |
| --- | --- |
| `roll_deg`, `roll_source` | Clockwise image roll in degrees. Defaults to a bridge-to-chin estimate. |
| `canthal_tilt_deg` | Image-left, image-right, and mean in degrees. Positive means the outer corner sits higher. |
| `fwhr` | Horizontal cheek span divided by brow-to-upper-lip height. |
| `facial_thirds` | Upper, middle, and lower fractions summing to one, plus `top_reference`. |
| `shape_features`, `face_shape` | Three dimensionless inputs, nearest styling template, runner-up, distance, and margin. |

Provide a normalized hairline point with `hairline={"x": ..., "y": ...}` in Python or `{ hairline: { x, y } }` in JavaScript. Otherwise, the upper segment uses landmark 10 and reports `forehead_proxy`. A caller-supplied clockwise estimate can override roll via `roll_deg` in Python or `rollDeg` in JavaScript.

For shape classification from three already measured ratios, use `classify_face_shape(length_to_cheek, temple_to_cheek, jaw_to_cheek)` or `classifyFaceShape(lengthToCheek, templeToCheek, jawToCheek)`.

## Capture and interpretation

Start with one well-lit, front-facing, neutral photo with the relevant landmarks visible. Pass the dimensions of the oriented inference buffer. Reconcile or re-run inference on reflected input before using an overlay's mirrored coordinates. Roll correction levels an in-plane rotation. Yaw, pitch, perspective, expression changes, and partially obscured landmarks can still change the estimates. Shape templates are hand-set starting points for styling and the distance margin measures the gap between templates.

See [the architecture and math notes](docs/geometry.md) for index choices, formulas, and failure modes. Consult the [MediaPipe Face Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Web) for inference and the public keypoint map.

## Interactive references

HaloRater publishes a [face analysis walkthrough](https://halorater.com/face-analysis). To see how the individual measurements are presented with a photo, use the [canthal tilt calculator](https://halorater.com/canthal-tilt-calculator), [fWHR calculator](https://halorater.com/fwhr-calculator), or [facial thirds calculator](https://halorater.com/facial-thirds-calculator). This repository specifies its own formulas, so interactive calculators may use different shortcuts or endpoint conventions.

## Tests

```sh
python -m unittest discover -s tests -v
npm test
```

The two suites run against a shared synthetic fixture. They exercise known angles, an external roll estimate, aspect ratio, scale, translation, manual and proxy thirds, all six templates, near ties, and malformed or collapsed inputs. The fixture contains numerical test points only.

Distributed under the [MIT License](LICENSE).
