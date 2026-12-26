"""Synthetic transverse crossing tests in a common coordinate system."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.collision.crossing import TriangleBVH, crossing_pairs


class CrossingTests(unittest.TestCase):
    floor = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    wall = np.array([[.5, 0., -1.], [.5, 0., 1.], [.5, 2., 0.]])

    def test_midpoint(self):
        left = TriangleBVH([self.floor])
        for order in ((0, 1, 2), (1, 2, 0), (1, 0, 2)):
            tri = self.wall[list(order)]
            right = TriangleBVH([tri])
            tri[:] = 0
            for a, b in ((left, right), (right, left)):
                one, = a.crossings(b)
                self.assertEqual((one.left_face, one.right_face), (0, 0))
                np.testing.assert_allclose(one.point, [.5, .75, 0.])
        both = TriangleBVH([self.floor, self.wall])
        self.assertEqual([(h.left_face, h.right_face) for h in both.crossings(both)], [(0, 1)])

    def test_no_interior_segment(self):
        base = TriangleBVH([self.floor])
        for tri in (self.floor, self.floor * .5, self.wall + [0, 1.6, 0],
                    self.wall + [0, 1.5, 0], self.wall - [.5, 0, 0], self.wall + [0, 0, 1],
                    np.zeros((3, 3)), [[.2, .3, -1], [.2, .3, 0], [.2, .3, 1]]):
            self.assertIsNone(base.first_crossing(TriangleBVH([tri])))
        short = TriangleBVH([self.wall + [0, 1.499, 0]])
        self.assertIsNotNone(short.first_crossing(base))
        self.assertIsNone(base.first_crossing(short, tolerance=.002))
        self.assertIsNone(base.first_crossing(TriangleBVH([])))

    def test_pair_scan(self):
        data = dict(floor=TriangleBVH([self.floor]), wall=TriangleBVH([self.wall]),
                    empty=TriangleBVH([]), far=TriangleBVH([self.wall + 9]))
        hits = list(crossing_pairs(data))
        self.assertEqual([(i, j) for i, j, _ in hits], [("floor", "wall")])
        hits = list(crossing_pairs({"a": data["wall"]}, {"b": data["floor"], "c": data["far"]}))
        self.assertEqual([(i, j) for i, j, _ in hits], [("a", "b")])

    def test_large_permutation(self):
        # More face pairs than one narrow-phase batch. Preserve input IDs
        # through median splits, a reflection and a world-space translation.
        n = 1057
        delta = np.zeros((n, 1, 3))
        delta[:, 0, 0] = np.arange(n) * 5.
        order = np.random.default_rng(17).permutation(n)
        matrix = np.array([[.6, .8, 0], [-.8, .6, 0], [0, 0, -1.]])
        offset = [42, .5, -1]
        left = TriangleBVH((self.floor + delta) @ matrix + offset)
        right = TriangleBVH((self.wall + delta[order]) @ matrix + offset)
        hits = list(left.crossings(right))
        self.assertEqual(len(hits), n)
        self.assertEqual({(h.left_face, h.right_face) for h in hits}, set(zip(order, range(n))))
        for h in hits[:10]:
            p = delta[h.left_face, 0] + [.5, .75, 0.]
            np.testing.assert_allclose(h.point, p @ matrix + offset, atol=1e-8)

    def test_general_position(self):
        # Independent segment/triangle solves on seeded, non-coplanar input.
        rng = np.random.default_rng(41)
        a, b = rng.normal(size=(19, 3, 3)), rng.normal(size=(17, 3, 3))

        def pierces(tri, target):
            p, q, r = target
            for i in range(3):
                edge = tri[(i + 1) % 3] - tri[i]
                u, v, t = np.linalg.solve(np.column_stack((q - p, r - p, -edge)), tri[i] - p)
                if min(u, v, 1 - u - v, t, 1 - t) > 0:
                    return True
            return False

        expected = {(i, j) for i, x in enumerate(a) for j, y in enumerate(b)
                    if pierces(x, y) or pierces(y, x)}
        hits = list(TriangleBVH(a).crossings(TriangleBVH(b)))
        self.assertEqual({(h.left_face, h.right_face) for h in hits}, expected)
        for h in hits:
            for x, y, z in (a[h.left_face], b[h.right_face]):
                u, v = np.linalg.lstsq(np.column_stack((y - x, z - x)), h.point - x, rcond=None)[0]
                self.assertGreater(min(u, v, 1 - u - v), 0)
                np.testing.assert_allclose(x + u * (y - x) + v * (z - x), h.point, atol=1e-10)

    def test_invalid(self):
        for values in ([self.floor[0]], [[[1, 2, 3]]], [self.floor + np.nan], [self.wall + np.inf]):
            with self.assertRaises(ValueError):
                TriangleBVH(values)
        floor = TriangleBVH([self.floor])
        for tol in (float("nan"), -1, float("inf")):
            with self.assertRaises(ValueError):
                floor.first_crossing(floor, tolerance=tol)
        with self.assertRaises(TypeError):
            list(crossing_pairs({1: floor, 2: self.wall}))


if __name__ == "__main__":
    unittest.main()
