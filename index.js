const INDEX = {
  outer_left: 33, inner_left: 133, inner_right: 362, outer_right: 263,
  cheek_left: 234, cheek_right: 454, jaw_left: 172, jaw_right: 397,
  temple_left: 54, temple_right: 284, brow_left: 105, brow_right: 334,
  bridge: 168, forehead: 10, nose_base: 2, upper_lip: 0, chin: 152,
};
const PROTOTYPES = {
  oval: [1.43, 0.89, 0.80],
  round: [1.20, 0.89, 0.82],
  square: [1.28, 0.96, 0.96],
  heart: [1.36, 1.01, 0.70],
  diamond: [1.41, 0.76, 0.71],
  oblong: [1.66, 0.92, 0.85],
};
const FEATURE_SCALES = [0.20, 0.13, 0.15];
const RELATIVE_EPSILON = 1e-9;
const DEGREES = 180 / Math.PI;

function number(value, name) {
  if (!Number.isFinite(value)) throw new RangeError(`${name} must be a finite number`);
  return value;
}

function positive(value, name) {
  if (number(value, name) <= 0) throw new RangeError(`${name} must be positive`);
  return value;
}

function xy(point, name, width, height) {
  return [
    number(number(point?.x, `${name}.x`) * width, `${name} pixel x`),
    number(number(point?.y, `${name}.y`) * height, `${name} pixel y`),
  ];
}

/** Return the nearest of six editorial templates and its runner-up. */
export function classifyFaceShape(lengthToCheek, templeToCheek, jawToCheek) {
  const features = [
    positive(lengthToCheek, "length_to_cheek"),
    positive(templeToCheek, "temple_to_cheek"),
    positive(jawToCheek, "jaw_to_cheek"),
  ];
  const [[label, distance], [runner_up, nextDistance]] = Object.entries(PROTOTYPES)
    .map(([candidate, target]) => [
      candidate, Math.hypot(...features.map((v, i) => (v - target[i]) / FEATURE_SCALES[i])),
    ])
    .sort((a, b) => a[1] - b[1]);
  number(nextDistance, "template distance");
  return { label, runner_up, distance, margin: nextDistance - distance };
}

/** Analyze one ordered array of 478 landmarks in normalized image coordinates. */
export function analyzeFace(landmarks, width, height, { rollDeg = null, hairline = null } = {}) {
  positive(width, "width");
  positive(height, "height");
  if (!Array.isArray(landmarks) || landmarks.length !== 478) {
    throw new RangeError("expected exactly 478 landmarks for one face");
  }
  const pixels = Array.from(landmarks, (point, i) => xy(point, `landmark ${i}`, width, height));
  const points = Object.fromEntries(Object.entries(INDEX).map(([name, i]) => [name, pixels[i]]));
  const [centerX, centerY] = points.bridge;
  const dx = points.chin[0] - centerX;
  const dy = points.chin[1] - centerY;
  const tolerance = Math.max(width, height) * RELATIVE_EPSILON;

  function span(value, name) {
    if (number(value, name) <= tolerance) throw new RangeError(`${name} is collapsed or out of order`);
    return value;
  }

  let roll;
  let source;
  if (rollDeg === null) {
    span(Math.hypot(dx, dy), "bridge-to-chin axis");
    roll = Math.atan2(-dx, dy);
    source = "bridge_to_chin";
  } else {
    let degrees = number(rollDeg, "roll_deg") % 360;
    if (degrees >= 180) degrees -= 360;
    else if (degrees < -180) degrees += 360;
    roll = degrees / DEGREES;
    source = "provided";
  }
  const cos = Math.cos(roll);
  const sin = Math.sin(roll);
  function level([x, y]) {
    x -= centerX;
    y -= centerY;
    return [x * cos + y * sin, -x * sin + y * cos];
  }
  const p = Object.fromEntries(Object.entries(points).map(([name, point]) => [name, level(point)]));
  const { outer_left: outerL, inner_left: innerL, outer_right: outerR, inner_right: innerR } = p;
  const runL = span(innerL[0] - outerL[0], "image-left eye width");
  span(innerR[0] - innerL[0], "inner eye gap");
  const runR = span(outerR[0] - innerR[0], "image-right eye width");
  const tiltL = Math.atan2(innerL[1] - outerL[1], runL) * DEGREES;
  const tiltR = Math.atan2(innerR[1] - outerR[1], runR) * DEGREES;

  const cheek = span(p.cheek_right[0] - p.cheek_left[0], "cheek width");
  const temples = span(p.temple_right[0] - p.temple_left[0], "temple width");
  const jaw = span(p.jaw_right[0] - p.jaw_left[0], "jaw width");
  const brow = (p.brow_left[1] + p.brow_right[1]) / 2;
  const fwhr = cheek / span(p.upper_lip[1] - brow, "brow-to-upper-lip height");
  const chin = p.chin[1];
  const nose = p.nose_base[1];
  const faceLength = span(chin - p.forehead[1], "forehead-to-chin height");
  const top = hairline === null ? p.forehead[1] : level(xy(hairline, "hairline", width, height))[1];
  const upper = span(brow - top, "upper third");
  const middle = span(nose - brow, "middle third");
  const lower = span(chin - nose, "lower third");
  const total = span(upper + middle + lower, "thirds total");
  const features = [faceLength / cheek, temples / cheek, jaw / cheek];

  return {
    roll_deg: roll === Math.PI ? -180 : roll * DEGREES,
    roll_source: source,
    canthal_tilt_deg: { image_left: tiltL, image_right: tiltR, mean: (tiltL + tiltR) / 2 },
    fwhr: number(fwhr, "fWHR"),
    facial_thirds: {
      upper: upper / total,
      middle: middle / total,
      lower: lower / total,
      top_reference: hairline === null ? "forehead_proxy" : "provided_hairline",
    },
    shape_features: { length_to_cheek: features[0], temple_to_cheek: features[1], jaw_to_cheek: features[2] },
    face_shape: classifyFaceShape(...features),
  };
}
