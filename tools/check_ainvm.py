"""Synthetic AIMP graph tests. No external resources are used."""
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.ainvm import AinvmError, append_island, parse_ainvm


def words(*args):
    return struct.pack(f"<{len(args)}I", *args)


def string(value):
    data = (value + "\0").encode("utf-16-le")
    return words(len(data) // 2) + data + bytes(-len(data) % 4)


def fixture(name="surface"):
    data = bytearray(b"AIMP" + string(name) + string("id") + bytes(20) + words(1))
    directory = len(data)
    data.extend(bytes(56))
    positions = {}

    def mark(section):
        data.extend(bytes(-len(data) % 16))
        positions[section] = len(data)
        struct.pack_into("<Q", data, directory + 8 * section, len(data))

    for fine in (True, False):
        mark(3 if fine else 5)
        group = "via.navigation.map.ContentGroup"
        data.extend(words(2) + string(group + ("Triangle" if fine else "Polygon")) + words(1))
        if not fine:
            data.extend(words(3))
        data.extend(words(0, 1, 2) + bytes([25, 25, 25, 0]) + struct.pack("<3f", 1, 2, 1))
        if not fine:
            data.extend(struct.pack("<6f", 0, 1, 0, 1, 1, 1))
        data.extend(string(group + ("MapBoundary" if fine else "MapAABB")) + words(1))
        data.extend(bytes(56 if fine else 60) + words(0, 3))
        data.extend(struct.pack("<12f", 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0))
        data.extend(words(2, 1))
        data.extend(words(0, 0, 0, 0, int(fine), 0, 0, 1))
        data.extend(words(1, 1, 0, 0, 0, 0, 0, 1))
        data.extend(words(2, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0))
        data.extend(struct.pack("<I10f", 0, 1, 1, 0, 0, 0, 0, 1, 8, 1, 0))
        data.extend(bytes(16) if fine else words(2, 0, 0, 0, 0, 1))
    mark(4)
    data.extend(words(0, 1))
    mark(6)
    data.extend(words(1, 0, 1, 1))
    mark(0)
    data.extend(b"opaque")
    mark(1)
    data.extend(b"RSZ\0")
    mark(2)
    data.extend(bytes(20))
    return data, positions, directory


class NavigationTests(unittest.TestCase):
    points = [[2, 1, 0], [2, 1, 1], [3, 3, 1], [3, 3, 0]]
    faces = [[0, 1, 2], [2, 3, 0]]

    def test_append(self):
        src, offsets, _ = fixture()
        original = bytes(src)
        result = append_island(src, self.points, self.faces)
        self.assertEqual(src, original)
        self.assertTrue(result.endswith(src[offsets[0]:]))
        nav = parse_ainvm(result)
        for g in (nav.fine, nav.coarse):
            self.assertEqual(len(g.cells), 3)
            self.assertEqual(g.nodes[:, 7].tolist(), [1, 1, 1, 1])
            self.assertEqual(g.edges[:, 1:3].tolist(), [[1, 2], [2, 1], [0, 3], [3, 0]])
            self.assertEqual(g.cells[1].flags, bytes([25, 25, 24]))
            self.assertEqual(g.cells[1].indices, (3, 4, 5))
            self.assertEqual(g.bounds[1, 0], 3)
            self.assertFalse(g.nodes.flags.writeable)
        self.assertGreater(nav.fine.cells[1].lengths_squared[2], nav.coarse.cells[1].lengths_squared[2])
        self.assertEqual([row.tolist() for row in nav.coarse.buckets], [[0, 3, 1, 2], [1, 2], [], []])
        self.assertEqual(nav.forward.tolist(), [0, 1, 2, 3])
        self.assertEqual([row.tolist() for row in nav.reverse], [[0], [1], [2], [3]])

    def test_different_header_and_repeat(self):
        src, _, _ = fixture("a longer name to move the directory")
        for n in (2, 3):
            src = append_island(src, np.array(self.points[:3]) + [2 * n, 0, 0], [[0, 1, 2]])
            self.assertEqual(len(parse_ainvm(src).fine.cells), n)

    def test_bad_sections(self):
        raw, at, directory = fixture()
        for off, value in [(0, 0), (4, 0xffffffff), (directory, 0), (at[3], 5),
                           (at[5] + 4, 0xffffffff), (at[4], 1), (at[6] + 4, 2), (at[1], 0)]:
            damaged = raw.copy()
            struct.pack_into("<I", damaged, off, value)
            with self.subTest(offset=off), self.assertRaises(AinvmError):
                parse_ainvm(damaged)
        for bad in (raw[:-1], raw[:12], raw + b"!"):
            with self.assertRaises(AinvmError):
                parse_ainvm(bad)
        with self.assertRaises(AinvmError):
            parse_ainvm(raw, version=19)

    def test_bad_input(self):
        data = fixture()[0]
        for faces in (self.faces * 2, [[0, 2, 1], [2, 3, 0]], [[0, 1, 4]], [[0, 0, 1]], [[0, 1, 2]]):
            with self.assertRaises(AinvmError):
                append_island(data, self.points, faces)
        for y in (np.nan, 9, -1):
            points = np.array(self.points, float)
            points[0, 1] = y
            with self.assertRaises(AinvmError):
                append_island(data, points, self.faces)


if __name__ == "__main__":
    unittest.main()
