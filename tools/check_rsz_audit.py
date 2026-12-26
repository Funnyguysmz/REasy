"""Exercise the pure checks on synthetic owner rows, tables and field objects."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as Row
import sys
import unittest
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.rsz.rsz_audit import audit_contexts, audit_delta, audit_structure, context_rows
from file_handlers.rsz.rsz_data_types import (
    ArrayData, BoolData, GameObjectRefData, ObjectData, StringData, StructData, UserDataData,
)


def document():
    """Two game objects referring to a shared user entry."""
    objs = [Row(id=2*i, guid=UUID(int=i+1).bytes_le, parent_id=-1 if not i else 0,
                component_count=1, prefab_id=-1) for i in range(2)]
    types = ("", "User", "via.GameObject", "via.Transform")
    return Row(
        instance_infos=[Row(type_id=t, crc=123) for t in (0, 1, 2, 3, 2, 3)],
        type_registry=Row(get_type_info=lambda i: {"name": types[i]}),
        gameobjects=objs, folder_infos=[], object_table=[2, 3, 4, 5],
        rsz_userdata_infos=[Row(instance_id=1, path="Example/Test.user")],
        get_rsz_userdata_string=lambda entry: entry.path,
        parsed_elements={
            0: {}, 1: {},
            2: {"User": UserDataData(1, "example/test.user"), "Title": StringData("A")},
            3: {},
            4: {"Parent": GameObjectRefData(str(UUID(int=1))),
                "Values": ArrayData([BoolData(False), BoolData(True)])},
            5: {"Ref": ArrayData([ObjectData(2), ObjectData(0)]),
                "Flags": StructData([{"Link": ObjectData(3)}])},
        },
    )


class CheckAudit(unittest.TestCase):
    def setUp(self):
        self.doc = document()

    def codes(self, **options):
        return {i.code for i in audit_structure(self.doc, **options)}

    def test_clean(self):
        self.assertFalse(self.codes(external_guids=(), user_paths=["EXAMPLE\\Test.user"],
                                    require_transform=True, unique_users=True))
        self.assertFalse(audit_delta(self.doc, deepcopy(self.doc)))

    def test_owner(self):
        a, b = self.doc.gameobjects
        a.guid = b.guid
        a.parent_id = 2
        self.assertEqual(self.codes(), {"duplicate_guid", "parent_cycle"})
        a.parent_id = 99
        b.component_count = 5
        self.assertTrue({"missing_parent", "invalid_row", "unowned_slot"} <= self.codes())

    def test_rows(self):
        self.doc.object_table[3] = 2
        self.assertEqual(self.codes(require_transform=True), {"duplicate_root", "row_type"})

    def test_guids(self):
        link = self.doc.parsed_elements[4]["Parent"]
        link.guid_str = str(UUID(int=7))
        self.assertFalse(self.codes())
        self.assertEqual(self.codes(external_guids=()), {"unknown_guid"})
        self.assertFalse(self.codes(external_guids=[UUID(int=7).bytes_le]))

    def test_user(self):
        self.doc.parsed_elements[2]["User"].string = "Else.user"
        self.assertEqual(self.codes(user_paths=()), {"missing_user_path", "wrong_user_path"})
        self.doc.rsz_userdata_infos.clear()
        self.assertEqual(self.codes(), {"unregistered_user"})

    def test_order(self):
        self.doc.parsed_elements[5]["Ref"].values[1].value = 8
        self.doc.parsed_elements[5]["Flags"].values[0]["Link"].value = 5
        self.assertEqual({i.path for i in audit_structure(self.doc)}, {(5, "Ref", 1), (5, "Flags", 0, "Link")})
        self.assertEqual(self.codes(ordered=False), {"missing_reference"})

    def test_delta(self):
        other = deepcopy(self.doc)
        other.parsed_elements[2]["Title"].value = "B"
        other.parsed_elements[4]["Values"].values[1].value = False
        other.parsed_elements[5]["Flags"].values[0]["Link"].value = 2
        issues = audit_delta(self.doc, other, allow_instances=[2], allow_paths=[(4, "Values", 1)])
        self.assertEqual([i.path for i in issues], [(5, "Flags", 0, "Link")])
        other.gameobjects[0].parent_id = 2
        other.instance_infos[2].crc += 1
        self.assertEqual({i.code for i in audit_delta(self.doc, other, allow_instances=[2, 4, 5])},
                         {"instance_type", "layout_changed"})

    def test_append(self):
        other = deepcopy(self.doc)
        other.parsed_elements[6] = {}
        other.instance_infos.append(Row(type_id=1, crc=456))
        self.assertTrue(audit_delta(self.doc, other))
        self.assertFalse(audit_delta(self.doc, other, allow_append=True))
        other.object_table.reverse()
        self.assertTrue(audit_delta(self.doc, other, allow_append=True))

    def test_contexts(self):
        live = list(context_rows(self.doc, [2], reference=None, fields=("Title",)))
        self.doc.parsed_elements[5]["Id"] = ObjectData(2)
        saved = list(context_rows(self.doc, [5], reference="Id", fields=("Title",)))
        self.assertEqual(saved, [(5, ("A",))])
        self.assertFalse(audit_contexts(live, saved))
        rows = live + [(7, ("B",))]
        self.assertFalse(audit_contexts(rows, saved, include=lambda key: key[0] == "A"))
        self.assertEqual({i.code for i in audit_contexts(rows, saved * 2)},
                         {"unpaired_context", "duplicate_context"})
        self.assertEqual(len(audit_contexts([], [])), 2)
        self.doc.parsed_elements[5]["Id"].value = 0
        with self.assertRaises(ValueError):
            list(context_rows(self.doc, [5], reference="Id", fields=("Title",)))


if __name__ == "__main__":
    unittest.main()
