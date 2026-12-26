"""Synthetic catalog-free static edits. No assets or application window required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.clip.rules import PropertyType
from file_handlers.gui.codec import parse_gui
from file_handlers.gui.errors import GuiEditError
from file_handlers.gui.model import (
    GuiAnimation, GuiBinding, GuiDocument, GuiObject, GuiParameterReference, GuiProperty,
    GuiSymbol, ZERO_GUID,
)
from file_handlers.gui.serializer import serialize_gui
from file_handlers.gui.static_controls import clone_static_control, new_static_symbol, set_static_values


def guid(number):
    return uuid.UUID(int=number)


class StaticControlTests(unittest.TestCase):
    def setUp(self):
        self.owner = GuiSymbol(guid(2), "Main", "via.gui.Panel")
        root = GuiObject(guid(1), self.owner.guid, "Root", "via.gui.Panel")
        self.donor = GuiObject(guid(3), ZERO_GUID, "Bar", "via.gui.Rect", [
            GuiProperty("Visible", PropertyType.BOOL, True),
            GuiProperty("Position", PropertyType.VEC3, [0, 1, 2]),
        ])
        self.owner.objects.append(self.donor)
        self.doc = GuiDocument(540034, root, [self.owner], objects=[root, self.donor])

    def test_clone_round_trip(self):
        pos = [3, 4, 5]
        clone = clone_static_control(self.doc, self.owner, self.donor, "Track", guid(5),
                                     values={"Position": pos}, index=0)
        set_static_values(self.doc, clone, {"Visible": False})
        pos[0] = 8
        self.assertTrue(self.donor.values()["Visible"])
        self.assertEqual(self.donor.values()["Position"], [0, 1, 2])
        back = parse_gui(serialize_gui(self.doc))
        self.assertEqual([o.name for o in back.symbols[0].objects], ["Track", "Bar"])
        self.assertIs(back.symbols[0].objects[0], back.objects[-1])
        self.assertEqual(back.objects[-1].values(), {"Visible": False, "Position": [3, 4, 5]})

    def test_validation_is_atomic(self):
        original = serialize_gui(self.doc)
        for values in ({"Visible": False, "Position": [1, float("nan"), 3]},
                       {"Visible": False, "Missing": True}, {"Visible": 1}, {"Position": [1, 2]}):
            with self.assertRaises(GuiEditError):
                set_static_values(self.doc, self.donor, values)
            with self.assertRaises(GuiEditError):
                clone_static_control(self.doc, self.owner, self.donor, "Track", guid(4), values=values)
        for name, uid in (("Bar", 4), ("a/b", 4), ("", 4), ("New", 0), ("New", 3)):
            with self.assertRaises(GuiEditError):
                clone_static_control(self.doc, self.owner, self.donor, name, guid(uid))
        self.assertEqual(serialize_gui(self.doc), original)

    def test_retarget(self):
        sub = new_static_symbol(self.doc, self.owner, "Cell", guid(4))
        instance = GuiObject(guid(5), sub.guid, "Item", sub.type_name)
        self.doc.objects.append(instance)
        self.owner.objects.append(instance)
        other = new_static_symbol(self.doc, sub, "Alt", guid(6))
        clone_static_control(self.doc, self.owner, instance, "Copy", guid(7), prototype=other)
        with self.assertRaises(GuiEditError):
            clone_static_control(self.doc, other, instance, "Cycle", guid(8), prototype=self.owner)
        back = parse_gui(serialize_gui(self.doc))
        self.assertEqual(back.objects[-1].prototype_guid, guid(6))

    def test_binding_and_parameter(self):
        bound = GuiProperty("Visible", PropertyType.BOOL, True)
        self.doc.bindings.append(GuiBinding("/Bar", self.donor.type_name, bound))
        with self.assertRaises(GuiEditError):
            set_static_values(self.doc, self.donor, {"Visible": False})
        set_static_values(self.doc, self.donor, {"Visible": False}, allow_bound_defaults=True)
        self.assertTrue(bound.value)
        self.doc.parameter_references.append(GuiParameterReference(
            guid(9), "/Bar", PropertyType.BOOL, -1, self.donor.type_name, "Visible"))
        with self.assertRaises(GuiEditError):
            set_static_values(self.doc, self.donor, {"Visible": True}, allow_bound_defaults=True)

    def test_animated_baseline(self):
        self.donor.baselines["Position"] = 1
        track = SimpleNamespace(name="Visible", children=[], type=PropertyType.BOOL)
        node = SimpleNamespace(name="Bar", properties=[track])
        clip = SimpleNamespace(roots=[SimpleNamespace(children=[node])])
        state = GuiAnimation(guid(8), "Run", False, clip)
        self.owner.animations.append(state)
        self.doc.animations.append(state)
        for values in ({"Visible": False}, {"Position": [3, 4, 5]}):
            with self.assertRaises(GuiEditError):
                set_static_values(self.doc, self.donor, values, allow_bound_defaults=True)
        clone = clone_static_control(self.doc, self.owner, self.donor, "Track", guid(9))
        self.assertEqual(clone.baselines, {})
        self.assertEqual(len(clip.roots[0].children), 1)

    def test_read_only(self):
        self.donor.lookup = bytes(range(16))
        gui = parse_gui(serialize_gui(self.doc))
        with self.assertRaises(GuiEditError):
            new_static_symbol(gui, gui.symbols[0], "Sub", guid(4))
        with self.assertRaises(GuiEditError):
            set_static_values(gui, gui.objects[-1], {"Visible": False})


if __name__ == "__main__":
    unittest.main()
