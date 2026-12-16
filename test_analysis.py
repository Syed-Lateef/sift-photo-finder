"""Small, deterministic checks for the core calculations."""

import unittest
import numpy as np
import analyse as a


class TestAnalysis(unittest.TestCase):
    def test_identity(self):
        np.testing.assert_allclose(a.map_points(a.CORNERS, np.eye(3)), a.CORNERS)

    def test_blank_photo(self):
        blank = np.zeros((64, 64, 3), np.uint8)
        with self.assertRaises(ValueError):
            a.locate(blank, blank)

    def test_known_tilt(self):
        img = a.data.coffee()
        pts = np.float32(a.VIEWS["Tilted"])
        scene = a.cv.warpPerspective(
            img, a.cv.getPerspectiveTransform(a.CORNERS, pts), (740, 540)
        )
        h, _, _ = a.locate(img, scene)
        self.assertLess(
            np.linalg.norm(a.map_points(a.CORNERS, h) - pts, axis=1).mean(), 3
        )

    def test_saved_comparison(self):
        import json

        rows = json.loads((a.OUT / "summary.json").read_text())
        self.assertGreaterEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(len(row), 4)
            self.assertTrue(np.isfinite(list(row.values())[1:]).all())


if __name__ == "__main__":
    unittest.main()
