import json
import math
from pathlib import Path
import unittest

from face_geometry_478 import analyze_face, classify_face_shape


FIXTURE = json.loads(Path(__file__).with_name("fixture.json").read_text())
EXPECTED = FIXTURE["expected"]


def sample(angle=0, scale=1, offset=(0, 0), width=720, height=960):
    angle = math.radians(angle)

    def project(x, y):
        return {
            "x": (360 + scale * ((x - 360) * math.cos(angle) - (y - 340) * math.sin(angle)) + offset[0]) / width,
            "y": (340 + scale * ((x - 360) * math.sin(angle) + (y - 340) * math.cos(angle)) + offset[1]) / height,
        }

    points = [project(360, 340) for _ in range(478)]
    for i, coordinates in FIXTURE["anchors"].items():
        points[int(i)] = project(*coordinates)
    return points, project(*FIXTURE["hairline"])


class GeometryTest(unittest.TestCase):
    def assert_thirds(self, result, spans, reference):
        self.assertEqual(result["top_reference"], reference)
        for key, value in zip(("upper", "middle", "lower"), spans):
            self.assertAlmostEqual(result[key], value / sum(spans), places=11)
        self.assertAlmostEqual(result["upper"] + result["middle"] + result["lower"], 1.0)

    def assert_geometry(self, result):
        tilt = result["canthal_tilt_deg"]
        self.assertAlmostEqual(tilt["image_left"], EXPECTED["tilt_left"], places=10)
        self.assertAlmostEqual(tilt["image_right"], EXPECTED["tilt_right"], places=10)
        self.assertAlmostEqual(tilt["mean"], (EXPECTED["tilt_left"] + EXPECTED["tilt_right"]) / 2)
        self.assertAlmostEqual(result["fwhr"], EXPECTED["fwhr"])
        self.assertEqual(result["face_shape"]["label"], EXPECTED["shape"])
        for name, value in zip(("length_to_cheek", "temple_to_cheek", "jaw_to_cheek"), (387/270, 240/270, 216/270)):
            self.assertAlmostEqual(result["shape_features"][name], value)

    def test_front_facing(self):
        points, _ = sample()
        result = analyze_face(points, 720, 960)
        self.assert_geometry(result)
        self.assertEqual(result["roll_deg"], 0)
        self.assertEqual(result["roll_source"], "bridge_to_chin")
        self.assert_thirds(result["facial_thirds"], EXPECTED["proxy_thirds"], "forehead_proxy")

    def test_roll_scale_translation_and_aspect_ratio(self):
        for angle in (-43, 17, 90, 179):
            with self.subTest(angle=angle):
                points, hairline = sample(angle, 1.7, (-20, 26), 1200, 700)
                result = analyze_face(points, 1200, 700, hairline=hairline)
                self.assertAlmostEqual(result["roll_deg"], angle)
                self.assert_geometry(result)
                self.assert_thirds(result["facial_thirds"], EXPECTED["hairline_thirds"], "provided_hairline")

    def test_external_roll_and_hairline(self):
        points, hairline = sample(-28)
        result = analyze_face(points, 720, 960, roll_deg=332, hairline=hairline)
        self.assertAlmostEqual(result["roll_deg"], -28)
        self.assertEqual(result["roll_source"], "provided")
        self.assert_geometry(result)
        self.assert_thirds(result["facial_thirds"], EXPECTED["hairline_thirds"], "provided_hairline")

    def test_half_turn_wraps_to_negative_180(self):
        points, _ = sample(180)
        result = analyze_face(points, 720, 960, roll_deg=540)
        self.assertEqual(result["roll_deg"], -180)
        self.assert_geometry(result)

    def test_negative_tilt(self):
        points, _ = sample()
        points[33]["y"] = 341 / 960
        self.assertLess(analyze_face(points, 720, 960)["canthal_tilt_deg"]["image_left"], 0)

    def test_all_templates_and_runner_up(self):
        for label, features in FIXTURE["templates"].items():
            with self.subTest(shape=label):
                result = classify_face_shape(*features)
                self.assertEqual(result["label"], label)
                self.assertNotEqual(result["runner_up"], label)
                self.assertEqual(result["distance"], 0)
                self.assertGreater(result["margin"], 0)

    def test_small_template_margin(self):
        result = classify_face_shape(1.315, 0.89, 0.81)
        self.assertEqual({result["label"], result["runner_up"]}, {"oval", "round"})
        self.assertAlmostEqual(result["margin"], 0, places=11)

    def test_bad_schema(self):
        points, _ = sample()
        for width, height in ((0, 960), (720, -1), (True, 960), (720, math.inf)):
            with self.subTest(width=width, height=height), self.assertRaises(ValueError):
                analyze_face(points, width, height)
        for invalid in (points[:468], points + [points[0]], [{}] + points[1:], points[:-1] + [{"x": math.nan, "y": 0}]):
            with self.assertRaises(ValueError):
                analyze_face(invalid, 720, 960)
        with self.assertRaises(ValueError):
            analyze_face(points, 720, 960, roll_deg=math.inf)
        with self.assertRaises(ValueError):
            classify_face_shape(1.2, 0, 1.0)

    def test_collapsed_or_reversed_frames(self):
        for a, b in ((152, 168), (234, 454), (33, 133), (2, 152)):
            points, _ = sample()
            points[a] = points[b]
            with self.subTest(pair=(a, b)), self.assertRaises(ValueError):
                analyze_face(points, 720, 960)
        points, _ = sample()
        points[33], points[263] = points[263], points[33]
        with self.assertRaises(ValueError):
            analyze_face(points, 720, 960)
        points, _ = sample()
        with self.assertRaises(ValueError):
            analyze_face(points, 720, 960, hairline=points[0])


if __name__ == "__main__":
    unittest.main()
