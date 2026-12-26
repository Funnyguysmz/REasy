"""Offline geometry checks. No game data or window required."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.collision.inspection import SegmentScene, contact_sets, horizontal_clearance, sample_path


class InspectionTests(unittest.TestCase):
    def test_clearance(self):
        route = [[0, 0, 0], [1, 0, 0], [1, 0, 1]]
        feet = sample_path(route, spacing=.5)
        self.assertEqual(len(feet), 5)
        self.assertEqual(len(sample_path(route, spacing=.5, repeat_joints=True)), 6)
        boxes = [[[-2, -1, -2], [2, .001, 2]], [[.5, .1, -.1], [.7, 1, .1]]]
        gaps = horizontal_clearance(feet, boxes, height=2., ground_tolerance=.005)
        np.testing.assert_allclose(gaps, [.5, 0, .3, .5, np.sqrt(.9)])
        self.assertTrue(np.isinf(horizontal_clearance(feet, [], height=2.)).all())
        with self.assertRaises(ValueError):
            sample_path(route, spacing=0)
        with self.assertRaises(ValueError):
            horizontal_clearance(feet, [[[1]*3, [0]*3]], height=2.)

    def test_connected(self):
        plane = [[[0, 0, 0], [1, 0, 0], [0, 0, 1]]]
        boxes = [[[0, 0, 0], [.1, .2, .1]], [[0, .2, 0], [.1, .4, .1]],
                 [[0, .4001, 0], [.1, .6, .1]], [[.9, 0, .9], [1, 1, 1]]]
        self.assertEqual(contact_sets(plane, boxes), ({0}, {0, 1}))
        self.assertEqual(contact_sets(plane, boxes, tolerance=.0002), ({0}, {0, 1, 2}))

    def test_segments(self):
        face = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=float)
        scene = SegmentScene({"far": face, "near": face + [0, 0, .5]})
        face[:] = 99
        a, b = [.2, .1, 1], [.2, .1, -1]
        hits = scene.batch([a, b, a], [b, a, a])
        self.assertEqual([h.name if h else None for h in hits], ["near", "far", None])
        self.assertAlmostEqual(hits[0].distance, .5)
        self.assertEqual(scene.cast(a, b, skip=.51).name, "far")
        self.assertIsNone(scene.cast(a, [.2, .1, .5]))
        self.assertIsNone(scene.cast([3, 3, 1], [3, 3, -1]))
        with self.assertRaises(ValueError):
            scene.batch([a], [])
        with self.assertRaises(ValueError):
            scene.cast(a, [1, 2, np.nan])


if __name__ == "__main__":
    unittest.main()
