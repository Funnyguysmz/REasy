"""Self-contained tests for the static author, with a synthetic template and no game files."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.mesh.static_mesh import StaticMeshError, build_static_mesh, audit_static_mesh
from file_handlers.mesh.mesh_file import (MeshFile, MeshBuffer, MeshBufferPayload, MeshGroup, Submesh,
                                          MeshLOD, MeshData, mesh_profile_for_versions, MeshMainVersion)
from file_handlers.mesh.canonical_writer import serialize_mesh


def reference():
    mesh = MeshFile()
    mesh.header.version = 220822879
    mesh.header.profile = mesh_profile_for_versions(mesh.header.version, 221108797)
    mesh.header.format_version = MeshMainVersion.RE4
    mesh.material_names = ['plain']
    mesh.names = ['plain']
    mesh.material_indices = [0]
    buf = mesh.mesh_buffer = MeshBuffer(mesh.profile)
    obj, lod, group, sub = MeshData(buf), MeshLOD(buf), MeshGroup(buf), Submesh(buf)
    mesh.meshes, obj.lods, lod.mesh_groups, group.submeshes = [obj], [lod], [group], [sub]
    obj.material_count = obj.uv_count = 1
    obj.bounding_sphere = (.5, .5, 0, .71)
    obj.bounding_box = ((0., 0., 0., 1.), (1., 1., 0., 256.))
    obj.aabb_min_padding = obj.aabb_max_padding = 1
    payload = MeshBufferPayload(declared_vertex_semantics=(0, 1, 2, 5))
    buf.buffer_payloads[0] = payload
    payload.positions.extend([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0])
    payload.normals.extend([0, 0, 1]*4)
    payload.tangents.extend([1, 0, 0]*4)
    payload.tangent_ws.extend([127]*4)
    payload.normal_ws.extend([0]*4)
    payload.uv0.extend([0, 0, 1, 0, 1, 1, 0, 1])
    payload.colors.extend([255]*16)
    payload.faces.extend([0, 1, 2, 0, 2, 3])
    payload.vertex_count = sub.vert_count = group.vertex_count = obj.vertex_counts_by_buffer[0] = 4
    sub.indices_count = group.face_count = obj.index_counts_by_buffer[0] = 6
    return serialize_mesh(mesh).main


def part():
    # Split at every seam, including the UVs. Four triangles enclose a unit tetrahedron.
    pts = np.eye(4, 3)
    q = pts[[[0, 1, 2], [3, 1, 0], [3, 0, 2], [3, 2, 1]]]
    t = q[:, 1] - q[:, 0]
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.cross(t, q[:, 2] - q[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    return dict(positions=q.reshape(-1, 3), triangles=np.arange(12).reshape(-1, 3),
                normals=np.repeat(n, 3, axis=0), tangents=np.repeat(t, 3, axis=0),
                uv0=np.tile([[0., 0.], [1., 0.], [0., .7]], (4, 1)), solid_ranges=[(0, 4)])


class StaticTests(unittest.TestCase):
    def test_closed_part(self):
        source = bytearray(reference())
        data = part()
        check = audit_static_mesh(**data)
        self.assertEqual((check.vertices, check.triangles, check.solids_checked), (12, 4, 1))
        self.assertGreater(check.max_uv_error, 0)
        result = build_static_mesh(source, material="Steel", **data)
        self.assertEqual(source, reference())
        self.assertEqual(result.verified.material_names, ["Steel"])
        self.assertEqual(result.main, build_static_mesh(result.main, material="Steel", **data).main)
        self.assertFalse(result.streaming)
        bounds = result.verified.meshes[0].bounding_box
        self.assertEqual(bounds[0][:3], (0, 0, 0))
        self.assertEqual(bounds[1][:3], (1, 1, 1))

    def test_odd_triangle_and_open_sheet(self):
        data = part()
        data.pop("solid_ranges")
        single = {k: v[:1 if k == "triangles" else 3] for k, v in data.items()}
        result = build_static_mesh(reference(), material="paper", **single)
        draw = result.verified.meshes[0].lods[0].mesh_groups[0].submeshes[0]
        self.assertEqual(draw.indices_count, 3)
        with self.assertRaisesRegex(StaticMeshError, "unpaired"):
            audit_static_mesh(**single, solid_ranges=[(0, 1)])

    def test_reject_bad_solids(self):
        for spans in ([(0, 2), (3, 4)], [(0, 3)], [(0, 2), (2, 4)], [(0, 0), (0, 4)]):
            with self.subTest(parts=spans), self.assertRaises(StaticMeshError):
                audit_static_mesh(**dict(part(), solid_ranges=spans))
        values = part()
        values["triangles"][1] = values["triangles"][0]
        with self.assertRaisesRegex(StaticMeshError, "repeated"):
            audit_static_mesh(**values)
        values = part()
        values["normals"] *= -1
        values["triangles"] = values["triangles"][:, ::-1]
        with self.assertRaisesRegex(StaticMeshError, "volume"):
            audit_static_mesh(**values)

    def test_reject_invalid_geometry(self):
        for channel, val, text in [
                ("normals", [0, 0, 0], "unit"), ("tangents", [np.inf, 0, 1], "finite"),
                ("positions", [0, 1, 0], "degenerate"), ("uv0", [0, np.nan], "finite"),
                ("triangles", [-1, 1, 2], "domain"), ("triangles", [12, 1, 2], "domain"),
                ("uv0", [1, 0], "degenerate"), ("uv0", [.99999, 0], "collapses"),
                ("uv0", [1e6, 0], "overflow"), ("triangles", [0, 2, 1], "normal")]:
            with self.subTest(channel=channel, val=val), self.assertRaisesRegex(StaticMeshError, text):
                values = part()
                values[channel][0] = val
                audit_static_mesh(**values)
        with self.assertRaisesRegex(StaticMeshError, "integer"):
            audit_static_mesh(**dict(part(), triangles=np.ones((1, 3))))
        with self.assertRaisesRegex(StaticMeshError, "orthogonal"):
            audit_static_mesh(**dict(part(), tangents=part()["normals"]))
        with self.assertRaisesRegex(StaticMeshError, "material"):
            build_static_mesh(reference(), material="bad\0name", **part())

    def test_unsupported_template(self):
        # A valid two-UV mesh must not carry a stale second UV channel into a replacement.
        mesh = MeshFile()
        mesh.read(reference(), file_version=221108797)
        buf = mesh.mesh_buffer.buffer_payloads[0]
        buf.declared_vertex_semantics = (0, 1, 2, 3, 5)
        buf.uv1.extend(buf.uv0)
        mesh.meshes[0].uv_count = 2
        template = serialize_mesh(mesh).main
        with self.assertRaisesRegex(StaticMeshError, "one group"):
            build_static_mesh(template, material="test", **part())


if __name__ == "__main__":
    unittest.main()
