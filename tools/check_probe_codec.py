"""Synthetic PRB9 / LPRB6 regression tests."""
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.lightprobe.codec import (
    encode_prb9, decode_prb9, locate_probe, encode_lprb6, decode_lprb6,
)
from utils.hash_util import murmur3_hash


class ProbeTests(unittest.TestCase):
    shape = (3, 4, 2)
    grid = np.indices(shape).reshape(3, -1).T * [.5, 2, 3] - [1, 2, 3]

    def test_grid(self):
        raw = encode_prb9(self.grid, self.shape)
        p = decode_prb9(raw)
        self.assertEqual(p.grid_dimensions, (2, 3, 1))
        self.assertEqual(p.tetrahedron_count, 36)
        self.assertEqual(encode_prb9(p.probe_positions, self.shape), raw)
        points = self.grid[p.tetra_probe_indices.reshape(-1, 4)].mean(axis=1)
        for i, point in enumerate(points):
            hit = locate_probe(p, point)
            self.assertEqual(hit.tetra, i)
            np.testing.assert_allclose(hit.weights, [.25] * 4, atol=1e-6)
            self.assertLess(hit.error_m, 1e-6)
        self.assertIsNone(locate_probe(p, self.grid[-1]))
        self.assertIsNone(locate_probe(p, self.grid[0] - 1))
        with self.assertRaises(ValueError):
            locate_probe(p, [np.nan, 0, 0])
        p.grid_indices[:] = 0xffffffff
        self.assertIsNone(locate_probe(p, points[0]))

    def test_grid_rejects(self):
        raw = encode_prb9(self.grid, self.shape)
        start = 8 + len(self.grid) * 16
        for off, fmt, value in [(4, "f", np.nan), (start, "I", 50), (start + 16, "i", 0),
                                (start + 32, "f", 77.), (-4, "I", 80)]:
            damaged = bytearray(raw)
            struct.pack_into("<" + fmt, damaged, off, value)
            with self.assertRaises(ValueError):
                decode_prb9(damaged)
        for bad in (raw[:-1], raw + bytes(4)):
            with self.assertRaises(ValueError):
                decode_prb9(bad)
        for bad in (self.grid[::-1], self.grid[:-1], self.grid ** 2, self.grid * 0):
            with self.assertRaises(ValueError):
                encode_prb9(bad, self.shape)

    def test_light(self):
        colors = np.array([[1., 0, 0], [0, 3., 0], [0, 0, 4.], [1., 0, 0]])
        terms = np.repeat(colors[:, None, :], 12, axis=1)
        blob = encode_lprb6(terms)
        self.assertEqual(len(blob), 16 + 16 + 48 * 3)
        np.testing.assert_array_equal(decode_lprb6(blob, 4).terms_rgb, terms)
        with self.assertRaises(ValueError):
            decode_lprb6(blob, 3)

    def test_light_rejects(self):
        rgb = np.ones((2, 12, 3))
        raw = encode_lprb6(rgb)
        for bad in (raw[:-1], raw + b"!", raw[:-1] + b"!", b"bad"):
            with self.assertRaises(ValueError):
                decode_lprb6(bad)
        for offset, word in ((16, 0), (16, 9), (16, 56), (24, 0xffffffff)):
            bad = bytearray(raw)
            struct.pack_into("<I", bad, offset, word)
            struct.pack_into("<I", bad, 12, murmur3_hash(bad[16:]) & 0xffffffff)
            with self.assertRaises(ValueError):
                decode_lprb6(bad)
        for bad in (-rgb, rgb * np.inf, rgb * 65504, rgb[:, :6], rgb[:0]):
            with self.assertRaises(ValueError):
                encode_lprb6(bad)


if __name__ == "__main__":
    unittest.main()
