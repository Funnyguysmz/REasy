"""Synthetic RE4 OBB extraction tests. Requires only the standard library."""
import math
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.collision import CollisionError, UnsupportedCollisionError, extract_obbs


def put_box(data, pos, center, half, tilted=False):
    c, s = (.6, .8) if tilted else (1., 0.)
    struct.pack_into("<20f", data, pos,
                     1., 0., 0., 0., 0., c, s, 0., 0., -s, c, 0.,
                     *center, 1., *half, 0.)


def put_bounds(data, pos, lo, hi):
    # The last lane may contain arbitrary non-numeric flags.
    struct.pack_into("<3fI3fI", data, pos, *lo, 0xFFFFFFFF, *hi, 0x7FC00000)


def mcol():
    start = 144 + 48 + 3 * 16 + 68 * 4 + 64
    end = start + 2 * 96
    size = end + 36
    tail = (32 + size + 15) & ~15
    raw = bytearray(tail + 36)
    struct.pack_into("<4sIIIQQ", raw, 0, b"MCOL", size, 1, 0, tail, 0)
    body = memoryview(raw)[32:]
    struct.pack_into("<4s9I", body, 0, b"BVHM", 3, 4, 0, 1, 0, 1, 2, 0, 48)
    struct.pack_into("<9Q", body, 40, 144, 192, 240, 0, end, 512, 512, start, 0)
    put_bounds(body, 112, (-20., -20., -20.), (20., 20., 20.))
    put_box(body, start + 16, (2., 3., 4.), (.5, 1., 3.))
    put_box(body, start + 112, (-1., 2., 3.), (2., 3., 4.), True)
    return raw


def rmesh():
    raw = bytearray(362)
    struct.pack_into("<4sIQ", raw, 0, b"RBM ", 0, 16)
    body = memoryview(raw)[16:]
    struct.pack_into("<4s9I", body, 0, b"BVHM", 0, 0, 0, 0, 0, 0, 1, 0, 0)
    struct.pack_into("<9Q", body, 40, 1, 160, 160, 256, 256, 160, 160, 160, 0)
    struct.pack_into("<I", body, 112, 1)
    put_bounds(body, 128, (-3., -3., -1.8), (1., 7., 7.8))
    put_box(body, 176, (-1., 2., 3.), (2., 3., 4.), True)
    struct.pack_into("<Q", body, 256, 304)
    return raw


class BoxTests(unittest.TestCase):
    def test_boxes(self):
        data = mcol()
        source = bytes(data)
        boxes = extract_obbs(data, version=20021)
        self.assertEqual(source, data)
        self.assertEqual(boxes, extract_obbs(memoryview(data)))
        a, b = boxes
        self.assertEqual(a.center, (2., 3., 4.))
        self.assertEqual(a.aabb(), ((1.5, 2., 1.), (2.5, 4., 7.)))
        self.assertEqual((b,), extract_obbs(bytes(rmesh()), version=24013))
        self.assertAlmostEqual(b.axes[1][2], .8)
        self.assertAlmostEqual(b.axes[2][1], -.8)
        self.assertEqual(b.half_extents, (2., 3., 4.))
        for row, expected in zip(b.aabb(), ((-3., -3., -1.8), (1., 7., 7.8))):
            for x, y in zip(row, expected):
                self.assertAlmostEqual(x, y, places=5)
        data[:] = bytes(len(data))
        self.assertEqual(boxes, extract_obbs(source))
        with self.assertRaises(AttributeError):
            b.center = (0., 0., 0.)

    def test_unsupported(self):
        for buf, version in ((mcol(), 24013), (rmesh(), 20021), (mcol(), 1), (rmesh(), 0)):
            with self.assertRaises(UnsupportedCollisionError):
                extract_obbs(buf, version=version)
        for bad in (b"BVHM", b"MCAM", rmesh() + b"\0"):
            with self.assertRaises(UnsupportedCollisionError):
                extract_obbs(bad)

    def test_truncation(self):
        for buf in (mcol(), rmesh()):
            for i in range(len(buf)):
                with self.subTest(length=i), self.assertRaises(CollisionError):
                    extract_obbs(buf[:i])

    def test_invalid_fields(self):
        cases = [
            (mcol, [(4, "I", 0xFFFFFFFF), (16, "Q", 2**48), (32, "4s", b"NONE"),
                    (60, "I", 0xFFFFFFFF), (60, "I", 0), (68, "I", 0), (80, "Q", 32),
                    (104, "Q", 144), (128, "Q", 0), (128, "Q", 2**32 + 576),
                    (144, "f", math.nan), (160, "f", 0.), (624 + 96, "f", 0.)]),
            (rmesh, [(8, "Q", 0), (16, "4s", b"NONE"), (44, "I", 2), (88, "Q", 512),
                     (112, "Q", 0), (128, "I", 0), (144, "f", -4.), (164, "f", math.inf),
                     (192, "f", 0.), (196, "f", 1.), (208, "f", 1.), (240, "f", math.nan),
                     (252, "f", 0.), (256, "f", 0.), (260, "f", -1.), (272, "Q", 0)]),
        ]
        for build, changes in cases:
            for pos, fmt, value in changes:
                with self.subTest(build=build.__name__, pos=pos, value=value):
                    buf = build()
                    struct.pack_into("<" + fmt, buf, pos, value)
                    original = bytes(buf)
                    with self.assertRaises(CollisionError):
                        extract_obbs(buf)
                    self.assertEqual(bytes(buf), original)


if __name__ == "__main__":
    unittest.main()
