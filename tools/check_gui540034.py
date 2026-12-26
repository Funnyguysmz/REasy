"""Exercise GUIR codec layouts in memory, without a runtime catalog."""
from pathlib import Path
import struct
import sys
import unittest
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.gui.codec import parse_gui
from file_handlers.gui.errors import GuiFormatError, GuiWriteError
from file_handlers.gui.model import GuiDocument, GuiObject
from file_handlers.gui.serializer import serialize_gui


def sample(version=540034):
    item = GuiObject(uuid.UUID(int=1), uuid.UUID(int=2), "Root", "Panel")
    return GuiDocument(version, item, [], objects=[item])


class GuiTests(unittest.TestCase):
    def test_header_edit_and_roundtrip(self):
        doc = sample()
        raw = serialize_gui(doc)
        version, magic, root, meta, bindings, *_ = struct.unpack_from("<I4s6Q", raw)
        self.assertEqual((version, magic, root, bindings - meta), (540034, b"GUIR", 56, 8))
        parsed = parse_gui(raw)
        self.assertEqual(serialize_gui(parsed), raw)
        parsed.root_object.name = "Renamed"
        self.assertEqual(parse_gui(serialize_gui(parsed)).root_object.name, "Renamed")

    def test_lookup(self):
        doc = sample()
        doc.root_object.lookup = bytes(range(16))
        raw = serialize_gui(doc)
        parsed = parse_gui(raw)
        self.assertEqual(parsed.root_object.lookup, bytes(range(16)))
        self.assertEqual(serialize_gui(parsed), raw)
        parsed.root_object.name = "Unsafe"
        with self.assertRaises(GuiWriteError):
            serialize_gui(parsed)
        parsed.root_object.name = "Root"
        parsed.root_object.lookup = b"short"
        with self.assertRaises(GuiWriteError):
            serialize_gui(parsed)
        doc.version = 530035
        with self.assertRaises(GuiWriteError):
            serialize_gui(doc)

    def test_unknown_sections(self):
        raw = serialize_gui(sample())
        meta, = struct.unpack_from("<Q", raw, 16)
        for offset, fmt, value in [(0, "I", 540035), (16, "Q", 2**48), (meta, "I", 1), (24, "Q", meta)]:
            buf = bytearray(raw)
            struct.pack_into("<" + fmt, buf, offset, value)
            with self.assertRaises(GuiFormatError):
                parse_gui(buf)
        for buf in (raw[:48], raw[:-1], raw + bytes(8)):
            with self.assertRaises(GuiFormatError):
                parse_gui(buf)

    def test_older_layout(self):
        raw = serialize_gui(sample(530035))
        self.assertEqual(serialize_gui(parse_gui(raw)), raw)


if __name__ == "__main__":
    unittest.main()
