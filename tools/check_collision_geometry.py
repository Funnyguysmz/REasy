"""Exercise MCOL geometry and RBM replacement with synthetic in-memory resources."""
from pathlib import Path
from dataclasses import replace
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_collision_obbs import mcol, rmesh
from file_handlers.collision import (CollisionError, extract_obbs, extract_triangles,
                                     replace_single_obb)


def triangle():
    data = mcol()
    # A vertex block with room for one additional vertex. A single face and
    # no oriented boxes. The second table remains at the end of the file.
    size = 336 + 64 + 36
    tail = (32 + size + 15) & ~15
    del data[32 + 144:]
    data.extend(bytes(tail + 36 - len(data)))
    struct.pack_into("<I", data, 4, size)
    struct.pack_into("<Q", data, 16, tail)
    struct.pack_into("<9I", data, 36, 3, 1, 0, 1, 0, 1, 0, 0, 48)
    struct.pack_into("<9Q", data, 72, 144, 192, 256, 0, 400, 336, 336, 400, 0)
    for i in range(3):
        struct.pack_into("<f", data, 32 + 192 + i * 20, 1.)
    struct.pack_into("<3I", data, 32 + 256 + 44, 0, 2, 1)
    return data


class GeometryTests(unittest.TestCase):
    def test_mesh(self):
        buf = triangle()
        self.assertFalse(extract_obbs(buf, version=20021))
        mesh = extract_triangles(buf, version=20021)
        self.assertEqual(mesh.vertices, ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
        self.assertEqual(mesh.triangles, ((0, 2, 1),))
        self.assertEqual(len(extract_triangles(mcol(), version=20021).triangles), 4)
        for off, fmt, val in [(80, "Q", 224), (88, "Q", 240), (224, "f", float("inf")),
                              (224, "f", 999), (272, "I", 2), (332, "I", 3), (356, "I", 1)]:
            bad = bytearray(buf)
            struct.pack_into("<" + fmt, bad, off, val)
            with self.subTest(offset=off), self.assertRaises(CollisionError):
                extract_triangles(bad, version=20021)
        for length in range(len(buf)):
            with self.assertRaises(CollisionError):
                extract_triangles(buf[:length], version=20021)
        with self.assertRaises(CollisionError):
            extract_triangles(rmesh(), version=24013)

    def test_edit(self):
        data = rmesh()
        before = bytes(data)
        box, = extract_obbs(data)
        self.assertEqual(replace_single_obb(data, box, version=24013), before)
        change = replace(box, center=(1., 2., 3.), half_extents=(1.5, 2.25, 3.))
        out = replace_single_obb(data, change, version=24013)
        self.assertEqual(extract_obbs(out), (change,))
        self.assertEqual(data, before)
        for i, (a, b) in enumerate(zip(data, out, strict=True)):
            if a != b:
                self.assertTrue((144 <= i < 176 or 192 <= i < 272) and i % 16 < 12)
        for val in (0, -1, 1e-99, 1e99, float("nan")):
            with self.assertRaises(CollisionError):
                replace_single_obb(data, replace(box, half_extents=(val, 1., 1.)), version=24013)
        with self.assertRaises(CollisionError):
            replace_single_obb(data, replace(box, axes=(box.axes[0],) * 3), version=24013)
        with self.assertRaises(CollisionError):
            replace_single_obb(mcol(), box, version=20021)
        self.assertEqual(data, before)


if __name__ == "__main__":
    unittest.main()
