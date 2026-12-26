"""Synthetic MCOL 20021 primitives and tree diagnostics. No external resources."""
from pathlib import Path
import math
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.collision import (
    Capsule, CollisionError, PointRecord, Sphere, UnsupportedCollisionError,
    extract_obbs, read_mcol,
)


def read(blob):
    return read_mcol(blob, version=20021)


def fixture(*, face=False, sphere=False, capsule=False, box=None):
    """Build independent bounds and records. Store leaves in reverse ID order."""
    limits = ((-10.,) * 3, (10.,) * 3)
    boxes = []
    attrs = struct.pack("<4I", 0, 0, 0xffffffff, 0)
    body = bytearray(144)
    if face:
        boxes.append(((0, 0, 0), (1, 1, 0)))
    if sphere:
        boxes.append(((1, 2, 3), (3, 4, 5)))
    if capsule:
        boxes.append(((-1, -1, -1), (2, 3, 4)))
    if box:
        if box == "flat":
            boxes.append(((-2, 0, -1), (2, 0, 1)))
        elif box == "affine":
            boxes.append(((-2.6, -.8, -1), (2.6, .8, 1)))
        else:
            boxes.append(((-2, -1, -1), (2, 1, 1)))
    nodes = 2 * len(boxes) - 1
    body.extend(struct.pack("<4I", nodes, 0, 0, 0))
    for i in range(len(boxes) - 1):
        body.extend(struct.pack("<3fI3fI", *limits[0], nodes, *limits[1], 0))
    for i in reversed(range(len(boxes))):
        lo, hi = boxes[i]
        body.extend(struct.pack("<3fI3fI", *lo, 0x80000000 | i, *hi, 0))
    offsets = {"first_leaf": 32 + 160 + 32 * (len(boxes) - 1)}
    vertices = len(body)
    if face:
        body.extend(struct.pack("<12f", 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0))
    triangles = len(body)
    if face:
        body.extend(attrs + bytes(28) + struct.pack("<3I", 0, 1, 2) + bytes(24))
    spheres = len(body)
    if sphere:
        body.extend(attrs + struct.pack("<4f", 2, 3, 4, 1))
    capsules = len(body)
    if capsule:
        body.extend(attrs + struct.pack("<12f", 0, 0, 0, 0, 1, 2, 3, 0, 1, 0, 0, 0))
    obbs = len(body)
    if box:
        y = (.6, .8, 0) if box == "affine" else (0, 1, 0)
        body.extend(attrs + struct.pack("<20f", 1, 0, 0, 0, *y, 0, 0, 0, 1, 0, 0, 0, 0, 1,
                                        2, int(box != "flat"), 1, 0))
    end = len(body)
    body.extend(bytes(32))
    struct.pack_into("<4s9I", body, 0, b"BVHM", 3 * face, face, 0, 1, sphere, capsule, bool(box), 0, vertices - 144)
    struct.pack_into("<9Q", body, 40, 144, vertices, triangles, 0, end, spheres, capsules, obbs, 0)
    struct.pack_into("<3fI3fI", body, 112, *limits[0], 0, *limits[1], 0)
    raw = bytearray(struct.pack("<4sIIIQQ", b"MCOL", len(body), 1, 0, len(body) + 32, 0))
    offsets.update(vertices=vertices + 32, triangles=triangles + 32, sphere=spheres + 32,
                   capsule=capsules + 32, box=obbs + 32)
    return raw + body + bytes(32), offsets


class McolTests(unittest.TestCase):
    def test_empty_unsupported_and_corrupt_are_distinct(self):
        for groups in (0, 1):
            empty = read(struct.pack("<4sIIIQQ", b"MCOL", 0, groups, 0, 0, 0))
            self.assertTrue(empty.empty)
            self.assertIsNone(empty.stored_bounds)
        raw, _ = fixture(capsule=True)
        for wrong in (24013, None):
            with self.assertRaises(UnsupportedCollisionError):
                read_mcol(raw, version=wrong)
        with self.assertRaises(UnsupportedCollisionError):
            read(b"RBM " + bytes(28))
        raw[44] = 1
        with self.assertRaises(UnsupportedCollisionError):
            read(raw)
        with self.assertRaises(CollisionError):
            read(b"MCOL" + bytes(29))

    def test_round_only(self):
        raw, _ = fixture(capsule=True)
        result = read(raw)
        self.assertFalse(result.empty)
        self.assertEqual(result.capsules, (Capsule((0, 0, 0), (1, 2, 3), 1),))
        self.assertFalse(result.obbs or result.mesh.triangles)
        self.assertEqual(read(fixture(sphere=True)[0]).spheres, (Sphere((2, 3, 4), 1),))
        with self.assertRaises(UnsupportedCollisionError):
            extract_obbs(raw, version=20021)

    def test_mixed(self):
        raw, offsets = fixture(face=True, capsule=True, sphere=True, box="solid")
        before = bytes(raw)
        result = read(memoryview(raw))
        self.assertEqual(raw, before)
        self.assertEqual(result.mesh.triangles, ((0, 1, 2),))
        self.assertEqual(result.obbs[0].half_extents, (2, 1, 1))
        self.assertEqual(result.capsules[0].aabb(), ((-1, -1, -1), (2, 3, 4)))
        self.assertEqual(result.spheres[0].aabb(), ((1, 2, 3), (3, 4, 5)))
        self.assertFalse(result.face_bounds_mismatches)
        struct.pack_into("<f", raw, offsets["vertices"] + 16, 3.)
        moved = read(raw)
        issue, = moved.face_bounds_mismatches
        self.assertEqual((issue.face, issue.overrun), (0, 2.))
        self.assertEqual(moved.mesh.vertices[1], (3., 0., 0.))

    def test_collapsed_and_skewed_records(self):
        raw, pos = fixture(sphere=True)
        struct.pack_into("<f", raw, pos["sphere"] + 28, 0.)
        for delta in (0, 16):
            struct.pack_into("<3f", raw, pos["first_leaf"] + delta, 2, 3, 4)
        result = read(raw)
        self.assertEqual(result.points, (PointRecord("sphere", 0, (2, 3, 4)),))
        self.assertFalse(result.spheres or result.empty)
        raw, pos = fixture(capsule=True)
        struct.pack_into("<12f", raw, pos["capsule"] + 16, *([0.] * 12))
        for delta in (0, 16):
            struct.pack_into("<3f", raw, pos["first_leaf"] + delta, 0, 0, 0)
        self.assertEqual(read(raw).points, (PointRecord("capsule", 0, (0, 0, 0)),))
        raw, _ = fixture(box="flat")
        result = read(raw)
        self.assertFalse(result.obbs or result.empty)
        flat, = result.planar_boxes
        self.assertEqual(set(flat.corners()), {(x, 0, z) for x in (-2, 2) for z in (-1, 1)})
        raw, _ = fixture(box="affine")
        result = read(raw)
        self.assertFalse(result.obbs or result.empty)
        self.assertAlmostEqual(result.affine_boxes[0].axes[1][0], .6)
        with self.assertRaises(CollisionError):
            extract_obbs(raw, version=20021)

    def test_damage(self):
        raw, pos = fixture(face=True, sphere=True, capsule=True, box="solid")
        for length in range(len(raw)):
            with self.assertRaises(CollisionError):
                read(raw[:length])
        for at, fmt, val in [
            (52, "I", 512), (56, "I", 0), (112, "Q", 0), (120, "Q", 2**40),
            (176, "I", 1), (pos["first_leaf"] + 12, "I", 0x80000002),
            (pos["first_leaf"] + 12, "I", 0x800000ff), (pos["first_leaf"], "f", -3.),
            (pos["sphere"] + 28, "f", -1.), (pos["capsule"] + 48, "f", math.nan),
            (pos["capsule"] + 52, "f", 1.), (pos["capsule"] + 4, "I", 8),
            (pos["box"] + 80, "f", -2.), (pos["box"] + 16, "f", 0.),
            (pos["triangles"] + 44, "I", 3), (pos["triangles"] + 4, "I", 2),
        ]:
            damaged = raw.copy()
            struct.pack_into("<" + fmt, damaged, at, val)
            before = bytes(damaged)
            with self.subTest(at=at, val=val), self.assertRaises(CollisionError):
                read(damaged)
            self.assertEqual(damaged, before)


if __name__ == "__main__":
    unittest.main()
