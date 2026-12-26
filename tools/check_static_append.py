"""Report only synthetic static MESH round-trip results. No game data required."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.mesh.static_append import append_static_triangles
from file_handlers.mesh.mesh_file import (
    MeshFile, MeshBuffer, MeshData, MeshLOD, MeshGroup, Submesh, MeshBufferPayload, MESH_MAGIC,
)
from file_handlers.mesh.canonical_writer import serialize_mesh
from file_handlers.mesh.profiles import RE4_MESH_PROFILE


def quads(n):
    q = MeshBufferPayload(vertex_count=4*n)
    for i in range(n):
        q.positions.extend([i,0,0, i+1,0,0, i+1,1,0, i,1,0])
        q.normals.extend([0,0,-1]*4)
        q.tangents.extend([1,0,0]*4)
        q.normal_ws.extend([0]*4)
        q.tangent_ws.extend([127]*4)
        q.uv0.extend([0,0, 1,0, 1,1, 0,1])
        q.colors.extend([190,145,0,255]*4)
        q.faces.extend([0,2,1,0,3,2])
    return q


def sample():
    mesh = MeshFile()
    profile = RE4_MESH_PROFILE
    mesh.header.profile = profile
    mesh.header.magic = MESH_MAGIC
    mesh.header.version = 220822879
    buf = MeshBuffer(profile)
    mesh.mesh_buffer = buf
    mesh.material_names = ["a", "b", "c"]
    mesh.names = mesh.material_names[:]
    mesh.material_indices = [0,1,2]
    mesh.meshes = [data := MeshData(buf)]
    data.material_count = 3
    data.uv_count = 1
    data.vertex_counts_by_buffer[0] = 12
    data.index_counts_by_buffer[0] = 18
    data.bounding_box = ((0.,0.,0.,1.), (3.,1.,0.,256.))
    data.bounding_sphere = (1.5,0.5,0.,1.6)
    data.lods = [lod := MeshLOD(buf)]
    lod.mesh_groups = [group := MeshGroup(buf)]
    group.vertex_count = 12
    group.face_count = 18
    for i in range(3):
        draw = Submesh(buf)
        draw.material_index = i
        draw.vert_count, draw.indices_count = 4, 6
        draw.verts_index_offset, draw.faces_index_offset = i*4, i*6
        group.submeshes.append(draw)
    buf.buffer_payloads[0] = quads(3)
    result = serialize_mesh(mesh)
    q = result.verified.mesh_buffer.buffer_payloads[0]
    raw = bytearray(result.main)
    # A legal alternate representation of -1 that gets requantized by a normal write.
    raw[q.source_offset + q.buffer_headers[1].offset + 5*8 + 2] = 0x80
    return bytes(raw)


def read(data):
    mesh = MeshFile()
    mesh.read(data, file_version=221108797)
    return mesh.mesh_buffer.buffer_payloads[0], mesh.meshes[0].lods[0].mesh_groups[0].submeshes


class CheckAppend(unittest.TestCase):
    def setUp(self):
        self.source = sample()
        self.part = quads(1)

    def append(self, i=1, **kwargs):
        return append_static_triangles(self.source, i, self.part, file_version=221108797, **kwargs)

    def test_first_middle_last(self):
        payload, rows = read(self.source)
        for i, draw in enumerate(rows):
            with self.subTest(draw=i):
                back, out = read(self.append(i))
                self.assertEqual([d.material_index for d in out], [0, 1, 2])
                self.assertEqual([d.vert_count for d in out], [8 if j == i else 4 for j in range(3)])
                self.assertEqual([d.indices_count for d in out], [12 if j == i else 6 for j in range(3)])
                for src, dst in zip(payload.buffer_headers, back.buffer_headers, strict=True):
                    w = src.size
                    a = payload.vertex_bytes[src.offset:src.offset + payload.vertex_count*w]
                    b = back.vertex_bytes[dst.offset:dst.offset + back.vertex_count*w]
                    cut = (draw.verts_index_offset + 4)*w
                    self.assertEqual(a, b[:cut] + b[cut+4*w:])
                cut = (draw.faces_index_offset + 6)*2
                self.assertEqual(payload.face_bytes, back.face_bytes[:cut] + back.face_bytes[cut+12:])
                self.assertEqual(list(back.index_values[cut//2:cut//2+6]), [4,6,5,4,7,6])
                self.assertEqual(list(self.part.faces), [0,2,1,0,3,2])

    def test_exact_frame_donor(self):
        back, _ = read(self.append(frame_sources={2:1}))
        start = back.buffer_headers[1].offset
        self.assertEqual(back.vertex_bytes[start + 5*8 + 2], 0x80)
        self.assertEqual(back.vertex_bytes[start + 5*8:start + 6*8],
                         back.vertex_bytes[start + 10*8:start + 11*8])

    def test_bad_draw_or_frame(self):
        for i in (-1, 3):
            with self.assertRaises(ValueError):
                self.append(i)
        for mapping in ({0:-1}, {0:4}, {4:0}):
            with self.assertRaises(ValueError):
                self.append(frame_sources=mapping)

    def test_bad_geometry(self):
        for attr, item in (("positions", float("nan")), ("uv0", 1e7), ("normals", -2.), ("faces", 4)):
            self.part = quads(1)
            getattr(self.part, attr)[0] = item
            with self.assertRaises(ValueError):
                self.append()

    def test_misalignment_and_overflow(self):
        del self.part.faces[3:]
        with self.assertRaises(ValueError):
            self.append()
        self.part = quads(1)
        self.part.vertex_count = 65536
        with self.assertRaises(ValueError):
            self.append()

    def test_wrong_planes_and_version(self):
        self.part.uv1.extend([0.0]*8)
        with self.assertRaises(ValueError):
            self.append()
        with self.assertRaises(ValueError):
            append_static_triangles(self.source, 1, quads(1), file_version=0)


if __name__ == "__main__":
    unittest.main()
