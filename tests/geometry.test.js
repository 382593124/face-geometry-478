import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { analyzeFace, classifyFaceShape } from "../index.js";

const { anchors, expected, hairline, templates } = JSON.parse(
  readFileSync(new URL("./fixture.json", import.meta.url), "utf8"),
);

function sample(angle = 0, scale = 1, [shiftX, shiftY] = [0, 0], width = 720, height = 960) {
  const radians = angle * Math.PI / 180;
  function project(x, y) {
    return {
      x: (360 + scale * ((x - 360) * Math.cos(radians) - (y - 340) * Math.sin(radians)) + shiftX) / width,
      y: (340 + scale * ((x - 360) * Math.sin(radians) + (y - 340) * Math.cos(radians)) + shiftY) / height,
    };
  }

  const points = Array.from({ length: 478 }, () => project(360, 340));
  for (const [index, position] of Object.entries(anchors)) points[index] = project(...position);
  return [points, project(...hairline)];
}

function near(actual, target, tolerance = 1e-10) {
  assert.ok(Math.abs(actual - target) < tolerance, `expected ${actual} to be near ${target}`);
}

function checkThirds(result, spans, reference) {
  const total = spans.reduce((a, b) => a + b, 0);
  assert.equal(result.top_reference, reference);
  near(result.upper, spans[0] / total);
  near(result.middle, spans[1] / total);
  near(result.lower, spans[2] / total);
  near(result.upper + result.middle + result.lower, 1);
}

function checkGeometry(result) {
  near(result.canthal_tilt_deg.image_left, expected.tilt_left);
  near(result.canthal_tilt_deg.image_right, expected.tilt_right);
  near(result.canthal_tilt_deg.mean, (expected.tilt_left + expected.tilt_right) / 2);
  near(result.fwhr, expected.fwhr);
  near(result.shape_features.length_to_cheek, 387 / 270);
  near(result.shape_features.temple_to_cheek, 240 / 270);
  near(result.shape_features.jaw_to_cheek, 216 / 270);
  assert.equal(result.face_shape.label, expected.shape);
}

test("front-facing fixture", () => {
  const [points] = sample();
  const result = analyzeFace(points, 720, 960);
  checkGeometry(result);
  near(result.roll_deg, 0);
  assert.equal(result.roll_source, "bridge_to_chin");
  checkThirds(result.facial_thirds, expected.proxy_thirds, "forehead_proxy");
});

test("roll, scale, translation, and image aspect ratio", () => {
  for (const angle of [-43, 17, 90, 179]) {
    const [points, hairline] = sample(angle, 1.7, [-20, 26], 1200, 700);
    const result = analyzeFace(points, 1200, 700, { hairline });
    near(result.roll_deg, angle);
    checkGeometry(result);
    checkThirds(result.facial_thirds, expected.hairline_thirds, "provided_hairline");
  }
});

test("external roll and a marked hairline", () => {
  const [points, hairline] = sample(-28);
  const result = analyzeFace(points, 720, 960, { rollDeg: 332, hairline });
  near(result.roll_deg, -28);
  assert.equal(result.roll_source, "provided");
  checkGeometry(result);
  checkThirds(result.facial_thirds, expected.hairline_thirds, "provided_hairline");
});

test("half turn wraps to negative 180 degrees", () => {
  const [points] = sample(180);
  const result = analyzeFace(points, 720, 960, { rollDeg: 540 });
  assert.equal(result.roll_deg, -180);
  checkGeometry(result);
});

test("outer corner below the inner corner gives a negative angle", () => {
  const [points] = sample();
  points[33].y = 341 / 960;
  assert.ok(analyzeFace(points, 720, 960).canthal_tilt_deg.image_left < 0);
});

test("all six templates return their label and a runner-up", () => {
  for (const [label, features] of Object.entries(templates)) {
    const result = classifyFaceShape(...features);
    assert.equal(result.label, label);
    assert.notEqual(result.runner_up, label);
    assert.equal(result.distance, 0);
    assert.ok(result.margin > 0);
  }
});

test("reports a near tie between neighboring templates", () => {
  const result = classifyFaceShape(1.315, 0.89, 0.81);
  assert.deepEqual(new Set([result.label, result.runner_up]), new Set(["oval", "round"]));
  near(result.margin, 0);
});

test("rejects invalid input and sparse arrays", () => {
  const [points] = sample();
  for (const [width, height] of [[0, 960], [720, -1], [true, 960], [720, Infinity]]) {
    assert.throws(() => analyzeFace(points, width, height), RangeError);
  }
  const sparse = points.slice();
  delete sparse[477];
  for (const invalid of [points.slice(0, 468), [...points, points[0]], [{}, ...points.slice(1)], sparse]) {
    assert.throws(() => analyzeFace(invalid, 720, 960), RangeError);
  }
  assert.throws(() => analyzeFace(points, 720, 960, { rollDeg: NaN }), RangeError);
  assert.throws(() => classifyFaceShape(1.2, 0, 1), RangeError);
});

test("rejects collapsed or reversed measurements", () => {
  for (const [a, b] of [[152, 168], [234, 454], [33, 133], [2, 152]]) {
    const [points] = sample();
    points[a] = points[b];
    assert.throws(() => analyzeFace(points, 720, 960), RangeError);
  }
  const [points] = sample();
  assert.throws(() => analyzeFace(points, 720, 960, { hairline: points[0] }), RangeError);
  [points[33], points[263]] = [points[263], points[33]];
  assert.throws(() => analyzeFace(points, 720, 960), RangeError);
});
