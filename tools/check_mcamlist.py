"""Synthetic, dependency-free regression tests for the camera-list reader."""
import math
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.mcamlist import McamlistError, UnsupportedMcamlistError, decode_mcamlist


def fixture():
    # Three keys. Store descriptors independently from their track headers,
    # and let transform and lens channels share the same key times.
    data = bytearray(448)
    struct.pack_into("<I4s", data, 0, 22, b"clst")
    struct.pack_into("<QQ", data, 16, 56, len(data))
    struct.pack_into("<I", data, 48, 1)
    struct.pack_into("<Q", data, 56, 64)
    body = memoryview(data)[64:]
    struct.pack_into("<I4s", body, 0, 12, b"mcam")
    struct.pack_into("<QQ", body, 16, 80, 96)
    struct.pack_into("<Hf", body, 58, 24, 2.0)
    struct.pack_into("<HHII", body, 80, 0, 0xFF03, 0, 112)
    struct.pack_into("<HHII", body, 96, 1, 0xFF01, 1, 160)
    for desc, code, pointer in ((112, 0x4000F2, 208), (132, 0x400112, 256), (160, 0x4000F2, 320)):
        struct.pack_into("<5I", body, desc, code, 3, 192, pointer, 0)
    struct.pack_into("<3H", body, 192, 0, 1, 2)
    for i in range(3):
        struct.pack_into("<3f", body, 208 + i * 12, -i, 2 * i, i + .25)
        struct.pack_into("<4f", body, 256 + i * 16, 0, 0, math.sin(i), math.cos(i))
        struct.pack_into("<3f", body, 320 + i * 12, .5 + .25 * i, 0, 0)
    return data


class CameraTests(unittest.TestCase):
    def test_decode(self):
        buf = fixture()
        original = bytes(buf)
        track = decode_mcamlist(buf)
        self.assertEqual(bytes(buf), original)
        self.assertEqual(track, decode_mcamlist(original))
        self.assertEqual(track.fps, 24)
        self.assertEqual(len(track.frames), 3)
        for i, key in enumerate(track.frames):
            self.assertEqual(key.frame, i)
            self.assertEqual(key.position, (-i, 2 * i, i + .25))
            self.assertAlmostEqual(key.rotation_xyzw[2], math.sin(i))
            self.assertAlmostEqual(key.rotation_xyzw[3], math.cos(i))
            self.assertEqual(key.fov_rad, .5 + .25 * i)
        buf[:] = bytes(len(buf))
        self.assertEqual(track.frames[-1].position, (-2, 4, 2.25))
        with self.assertRaises(AttributeError):
            track.frames[0].frame = 7

    def test_truncation(self):
        buf = fixture()
        for n in range(len(buf)):
            with self.subTest(n=n), self.assertRaises(McamlistError):
                decode_mcamlist(buf[:n])

    def assert_rejected(self, cases, error):
        for pos, fmt, value in cases:
            with self.subTest(pos=pos, value=value):
                buf = fixture()
                struct.pack_into("<" + fmt, buf, pos, value)
                original = bytes(buf)
                with self.assertRaises(error):
                    decode_mcamlist(buf)
                self.assertEqual(bytes(buf), original)

    def test_invalid(self):
        self.assert_rejected([
            (4, "4s", b"none"), (68, "4s", b"junk"), (16, "Q", 8), (56, "Q", 56),
            (24, "Q", 449), (24, "Q", 400), (16, "Q", (1 << 32) + 56),
            (80, "Q", 1 << 40), (88, "Q", 80), (122, "H", 0),
            (124, "f", -1), (124, "f", math.nan), (124, "f", 1.5), (124, "f", 65536),
            (152, "I", 360), (184, "I", 0), (188, "I", 256),
            (188, "I", 2**32 - 4), (272, "f", math.nan), (332, "f", 0),
            (384, "f", math.inf), (396, "f", 0), (408, "f", 3.5),
        ], McamlistError)

    def test_unsupported(self):
        self.assert_rejected([
            (0, "I", 21), (48, "I", 2), (64, "I", 13), (96, "Q", 240),
            (120, "H", 1), (146, "H", 0xFF07), (176, "I", 0x1000F2),
            (180, "I", 2), (192, "I", 12), (196, "I", 0x4000F2),
            (224, "I", 0x400112), (258, "H", 7), (388, "f", .125),
        ], UnsupportedMcamlistError)


if __name__ == "__main__":
    unittest.main()
