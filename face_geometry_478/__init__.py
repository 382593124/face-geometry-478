"""Deterministic photo geometry for MediaPipe Face Landmarker output."""

import math

__all__ = ["analyze_face", "classify_face_shape"]

_INDEX = {
    "outer_left": 33,
    "inner_left": 133,
    "inner_right": 362,
    "outer_right": 263,
    "cheek_left": 234,
    "cheek_right": 454,
    "jaw_left": 172,
    "jaw_right": 397,
    "temple_left": 54,
    "temple_right": 284,
    "brow_left": 105,
    "brow_right": 334,
    "bridge": 168,
    "forehead": 10,
    "nose_base": 2,
    "upper_lip": 0,
    "chin": 152,
}
_PROTOTYPES = {
    "oval": (1.43, 0.89, 0.80),
    "round": (1.20, 0.89, 0.82),
    "square": (1.28, 0.96, 0.96),
    "heart": (1.36, 1.01, 0.70),
    "diamond": (1.41, 0.76, 0.71),
    "oblong": (1.66, 0.92, 0.85),
}
_FEATURE_SCALES = (0.20, 0.13, 0.15)
_RELATIVE_EPSILON = 1e-9


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _positive(value, name):
    value = _number(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _xy(point, name, width, height):
    try:
        x, y = point["x"], point["y"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"{name} must contain x and y") from error
    return (
        _number(_number(x, f"{name}.x") * width, f"{name} pixel x"),
        _number(_number(y, f"{name}.y") * height, f"{name} pixel y"),
    )


def classify_face_shape(length_to_cheek, temple_to_cheek, jaw_to_cheek):
    """Return the nearest of six editorial templates and its runner-up."""
    features = (
        _positive(length_to_cheek, "length_to_cheek"),
        _positive(temple_to_cheek, "temple_to_cheek"),
        _positive(jaw_to_cheek, "jaw_to_cheek"),
    )
    ranked = sorted(
        (
            (label, math.hypot(*((v - t) / s for v, t, s in zip(features, target, _FEATURE_SCALES))))
            for label, target in _PROTOTYPES.items()
        ),
        key=lambda pair: pair[1],
    )
    (label, best_distance), (runner_up, next_distance) = ranked[:2]
    _number(next_distance, "template distance")
    return {
        "label": label,
        "runner_up": runner_up,
        "distance": best_distance,
        "margin": next_distance - best_distance,
    }


def analyze_face(landmarks, width, height, *, roll_deg=None, hairline=None):
    """Measure one ordered 478-point face using the inference image dimensions.

    Each landmark is a mapping with normalized x and y. A supplied roll_deg is
    clockwise in image coordinates. An optional hairline mapping shares the
    same coordinate system. The return value uses image-left and image-right.
    """
    width = _positive(width, "width")
    height = _positive(height, "height")
    if not isinstance(landmarks, (list, tuple)) or len(landmarks) != 478:
        raise ValueError("expected exactly 478 landmarks for one face")
    pixels = [_xy(point, f"landmark {i}", width, height) for i, point in enumerate(landmarks)]
    points = {name: pixels[i] for name, i in _INDEX.items()}
    chin_x, chin_y = points["chin"]
    bridge_x, bridge_y = points["bridge"]
    dx, dy = chin_x - bridge_x, chin_y - bridge_y
    tolerance = max(width, height) * _RELATIVE_EPSILON

    def span(value, name):
        if _number(value, name) <= tolerance:
            raise ValueError(f"{name} is collapsed or out of order")
        return value

    if roll_deg is None:
        span(math.hypot(dx, dy), "bridge-to-chin axis")
        roll = math.atan2(-dx, dy)
        source = "bridge_to_chin"
    else:
        degrees = math.fmod(_number(roll_deg, "roll_deg"), 360)
        if degrees >= 180:
            degrees -= 360
        elif degrees < -180:
            degrees += 360
        roll = math.radians(degrees)
        source = "provided"

    center_x, center_y = points["bridge"]
    cosine, sine = math.cos(roll), math.sin(roll)

    def level(point):
        x, y = point[0] - center_x, point[1] - center_y
        return x * cosine + y * sine, -x * sine + y * cosine

    p = {name: level(point) for name, point in points.items()}
    outer_l, inner_l = p["outer_left"], p["inner_left"]
    outer_r, inner_r = p["outer_right"], p["inner_right"]
    run_l = span(inner_l[0] - outer_l[0], "image-left eye width")
    span(inner_r[0] - inner_l[0], "inner eye gap")
    run_r = span(outer_r[0] - inner_r[0], "image-right eye width")
    tilt_l = math.degrees(math.atan2(inner_l[1] - outer_l[1], run_l))
    tilt_r = math.degrees(math.atan2(inner_r[1] - outer_r[1], run_r))

    cheek = span(p["cheek_right"][0] - p["cheek_left"][0], "cheek width")
    temples = span(p["temple_right"][0] - p["temple_left"][0], "temple width")
    jaw = span(p["jaw_right"][0] - p["jaw_left"][0], "jaw width")
    brow = (p["brow_left"][1] + p["brow_right"][1]) / 2
    fwhr = cheek / span(p["upper_lip"][1] - brow, "brow-to-upper-lip height")
    chin, nose = p["chin"][1], p["nose_base"][1]
    face_length = span(chin - p["forehead"][1], "forehead-to-chin height")
    top = p["forehead"][1] if hairline is None else level(_xy(hairline, "hairline", width, height))[1]
    upper = span(brow - top, "upper third")
    middle = span(nose - brow, "middle third")
    lower = span(chin - nose, "lower third")
    total = span(upper + middle + lower, "thirds total")
    features = (face_length / cheek, temples / cheek, jaw / cheek)

    return {
        "roll_deg": -180.0 if roll == math.pi else math.degrees(roll),
        "roll_source": source,
        "canthal_tilt_deg": {"image_left": tilt_l, "image_right": tilt_r, "mean": (tilt_l + tilt_r) / 2},
        "fwhr": _number(fwhr, "fWHR"),
        "facial_thirds": {
            "upper": upper / total,
            "middle": middle / total,
            "lower": lower / total,
            "top_reference": "forehead_proxy" if hairline is None else "provided_hairline",
        },
        "shape_features": dict(zip(("length_to_cheek", "temple_to_cheek", "jaw_to_cheek"), features)),
        "face_shape": classify_face_shape(*features),
    }
