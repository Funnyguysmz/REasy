"""Synthetic packet-window regression checks. No codecs or game data needed."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.sound.bnk_parser import parse_bnk
from file_handlers.sound.opus_prefetch import (
    opus_prefetch_size, replace_mono_opus_packets, rewrite_opus_prefetch,
)
from file_handlers.sound.wwise_v132 import new_structured_object


def chunk(key, data):
    return key + struct.pack("<I", len(data)) + data


def wem(count, channels=1, size=3):
    # Packet bodies are inert placeholders with a one-frame TOC.
    fmt = struct.pack("<HHIIHHHHIIIHBB", 0x3041, channels, 48000, 50 * size,
                      0, 0, 16, 960, channels, count * 960 - 312, count, 312, 1, 0)
    seek = struct.pack("<H", size) * count
    data = (bytes([0xF8 if channels == 1 else 0xFC]) + bytes(size - 1)) * count
    return chunk(b"RIFF", b"WAVE" + chunk(b"fmt ", fmt) + chunk(b"seek", seek)
                 + chunk(b"data", data))


def bank(*entries, version=140, codec=0x140001, stream=2):
    objects = bytearray(struct.pack("<I", len(entries)))
    for index, (source_id, length) in enumerate(entries, 1):
        sound = new_structured_object(2, index, 140, {
            "Source/Codec / source plug-in": codec, "Source/Storage type": stream,
            "Source/Source ID": source_id, "Source/In-memory media bytes": length,
        })
        objects.extend(struct.pack("<BI", 2, len(sound)) + sound)
    return (chunk(b"BKHD", struct.pack("<6I", version, 1, 0, 0, 1, 0))
            + chunk(b"TEST", b"HIRC") + chunk(b"HIRC", objects) + chunk(b"TAIL", b"untouched"))


class OpusTests(unittest.TestCase):
    def test_windows(self):
        for count in (1, 5, 6, 7, 90):
            for channels in (1, 2):
                self.assertEqual(opus_prefetch_size(wem(count, channels)),
                                 72 + 2 * count + 3 * min(6, count))
        self.assertEqual(opus_prefetch_size(wem(10), 3), 101)

    def test_bad_media(self):
        raw = wem(8)
        for payload in (raw[:-1], raw + bytes(1), raw.replace(b"seek", b"JUNK"),
                        raw[:64] + bytes(2) + raw[66:], raw[:64] + b"\xff\xff" + raw[66:],
                        raw[:20] + bytes(2) + raw[22:], raw[:48] + bytes(4) + raw[52:]):
            with self.assertRaises(ValueError):
                opus_prefetch_size(payload)
        for count in (-1, 0, True, 2.5):
            with self.assertRaises(ValueError):
                opus_prefetch_size(raw, count)

    def test_template(self):
        packets = [b"\xf8\0\0"] * 8
        self.assertEqual(replace_mono_opus_packets(wem(1), packets, 7368), wem(8))
        self.assertEqual(replace_mono_opus_packets(wem(8), packets, 7368), wem(8))
        for template, parts, frames in ((wem(1, 2), packets, 7368), (wem(1), packets, 0),
                                        (wem(1), packets, 7369), (wem(1), [b"\xfc"], 648),
                                        (wem(1), [b""], 648), (wem(1), [b"\xf8" * 1277], 648)):
            with self.assertRaises(ValueError):
                replace_mono_opus_packets(template, parts, frames)

    def test_edit(self):
        raw = bank((7, 106), (8, 106), (9, 77))
        old = {7: wem(8), 8: wem(8), 9: wem(1)}
        edit, diff = rewrite_opus_prefetch(raw, old, {7: wem(1), 9: wem(8)})
        self.assertEqual(diff, {7: (106, 77), 9: (77, 106)})
        self.assertEqual(edit, bank((7, 77), (8, 106), (9, 106)))
        self.assertEqual([o.sources[0].in_memory_size for o in parse_bnk(edit).objects],
                         [77, 106, 106])
        self.assertEqual(rewrite_opus_prefetch(raw, old, old)[0], raw)

    def test_shared(self):
        raw = bank((7, 106), (7, 106))
        with self.assertRaises(ValueError):
            rewrite_opus_prefetch(raw, {7: wem(8)}, {7: wem(1)})
        out, _ = rewrite_opus_prefetch(raw, {7: wem(8)}, {7: wem(1)}, allow_shared=True)
        self.assertEqual(out, bank((7, 77), (7, 77)))
        with self.assertRaises(ValueError):
            rewrite_opus_prefetch(bank((7, 106), (7, 81)), {7: wem(8)}, {7: wem(1)}, allow_shared=True)

    def test_rejections(self):
        raw = bank((7, 106))
        for data in (raw[:-1], raw + b"x", raw + chunk(b"DATA", b""),
                     raw + chunk(b"HIRC", bytes(4)), bank((7, 106), version=139),
                     bank((7, 106), codec=0x00040001), bank((7, 106), stream=1),
                     bank((7, 107)), bank((8, 106))):
            with self.assertRaises(ValueError):
                rewrite_opus_prefetch(data, {7: wem(8)}, {7: wem(1)})
        with self.assertRaises(ValueError):
            rewrite_opus_prefetch(raw, {7: wem(8)}, {7: wem(8, 2)})
        with self.assertRaises(ValueError):
            rewrite_opus_prefetch(raw, {}, {7: wem(1)})


if __name__ == "__main__":
    unittest.main()
