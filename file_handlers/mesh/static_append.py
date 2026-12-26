"""Insert independent triangles in one existing static draw.

The decoded planes and topology use REasy's mesh loader, allocation utilities
and canonical writer. Restore each unchanged vertex from its packed source
plane to avoid lossy SNORM/half round trips. No names, materials or additional
draws are created. Supports only the verified dense RE4 single-group layout.
"""
from array import array
from dataclasses import replace
from operator import index

import numpy as np

from .canonical_writer import serialize_mesh
from .conversion_allocations import _slice_payload, join_payloads
from .mesh_file import MESH_MAGIC, MeshBufferPayload, MeshFile, VertexBufferType
from .profiles import RE4_MESH_PROFILE

_FORMAT = (
    (VertexBufferType.Position, 12),
    (VertexBufferType.NormalsTangents, 8),
    (VertexBufferType.UV0, 4),
    (VertexBufferType.Colors, 4),
)


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _read(data, file_version):
    mesh = MeshFile()
    mesh.read(data, file_version=file_version)
    mesh.assert_import_safe()
    return mesh


def _layout(mesh):
    _check(mesh.header.magic == MESH_MAGIC and mesh.profile is RE4_MESH_PROFILE
           and len(mesh.meshes) == 1 and not mesh.streaming_buffer_count
           and not mesh.bones and not mesh.joint_count and mesh.bounding_boxes is None
           and mesh.shadow_mesh is None and mesh.occluder_mesh is None
           and mesh.blend_shape_data is None and mesh.normal_recalc_data is None,
           "Expected a resident static RE4 mesh without secondary geometry")
    main = mesh.meshes[0]
    _check(len(main.lods) == 1 and len(main.lods[0].mesh_groups) == 1
           and set(mesh.mesh_buffer.buffer_payloads) == {0} and not main.has_32bit_index_buffer,
           "Expected one LOD, group and buffer with 16-bit indices")
    group = main.lods[0].mesh_groups[0]
    payload = mesh.mesh_buffer.buffer_payloads[0]
    expected = []
    offset = 0
    for semantic, stride in _FORMAT:
        expected.append((semantic, stride, offset))
        offset += payload.vertex_count * stride
    _check([(h.type, h.size, h.offset) for h in payload.buffer_headers] == expected
           and 0 <= len(payload.vertex_bytes) - offset < 16 and not payload.unknown_attributes,
           "Expected tightly packed position, frame, UV0 and color planes")
    nv, ni = 0, 0
    for draw in group.submeshes:
        _check(not draw.buffer_index and not draw.is_quad and draw.vert_count > 0
               and draw.indices_count > 0 and draw.indices_count % 6 == 0
               and draw.verts_index_offset == nv and draw.faces_index_offset == ni,
               "Expected disjoint, contiguous draws of paired triangles")
        end = ni + draw.indices_count
        _check(end <= len(payload.index_values)
               and max(payload.index_values[ni:end]) < draw.vert_count, "Invalid source indices")
        nv += draw.vert_count
        ni = end
    _check(group.vertex_count == payload.vertex_count == nv
           and group.face_count == len(payload.index_values) == ni
           and len(payload.face_bytes) == 2 * ni, "Unassigned geometry or hidden index padding")
    return main, group, payload


def _addition(part, first):
    count = index(part.vertex_count)
    _check(0 < count <= 65536 - first, "Draw would exceed the 16-bit local vertex domain")
    _check(not part.uv1 and not part.uv2 and not part.unknown_attributes and not part.is_auxiliary_geometry
           and not any((part.skin_weights, part.extra_skin_weights, part.secondary_skin_weights,
                        part.additional_vertex_weights)), "Cannot add auxiliary, extra UV or skinned data")
    for name, width in (("positions", 3), ("normals", 3), ("tangents", 3), ("normal_ws", 1),
                        ("tangent_ws", 1), ("uv0", 2), ("colors", 4)):
        plane = np.asarray(getattr(part, name))
        _check(plane.shape == (count * width,) and np.isfinite(plane).all(), "Invalid " + name)
        if name in ("normal_ws", "tangent_ws", "colors"):
            _check(plane.dtype == np.uint8, "Expected unsigned bytes in " + name)
        if name in ("normals", "tangents"):
            _check(np.abs(plane).max() <= 1.00001, "Frame component outside SNORM domain")
        if name == "uv0":
            _check(np.abs(plane).max() <= 65504, "UV exceeds finite half range")
    faces = np.asarray(part.index_values)
    _check(faces.ndim == 1 and faces.dtype.kind in "iu" and len(faces) > 0 and len(faces) % 6 == 0
           and faces.min() >= 0 and faces.max() < count, "Expected paired triangles with local indices")
    return replace(part, integer_faces=array("I", (first + int(i) for i in faces)))


def _reject_loss(message):
    raise ValueError(message)


def append_static_triangles(data: bytes, draw_index: int, part: MeshBufferPayload, *,
                            file_version: int, frame_sources=None) -> bytes:
    """Return a new MESH resource without modifying the source or part.

    Supply flat MeshBufferPayload planes with both W byte streams, RGBA bytes,
    UV0 and local indices. The number of added triangles must be positive and
    even so following 16-bit draws need no alignment fixups. frame_sources
    optionally maps new local vertex numbers to old vertex numbers *within the
    chosen draw*. Each mapping overrides one complete packed 8-byte frame.
    Only the original vertex planes and index values are guaranteed byte-exact,
    not producer padding, headers or other canonical serialization details.
    """
    _check(file_version == 221108797, "Unsupported resource version")
    mesh = _read(data, file_version)
    main, group, source = _layout(mesh)
    draw_index = index(draw_index)
    _check(0 <= draw_index < len(group.submeshes), "Draw index out of range")
    draw = group.submeshes[draw_index]
    part = _addition(part, draw.vert_count)
    count, extra = part.vertex_count, len(part.index_values)
    overrides = {}
    for dst, src in (frame_sources or {}).items():
        dst, src = index(dst), index(src)
        _check(0 <= dst < count and 0 <= src < draw.vert_count, "Frame donor out of range")
        overrides[dst] = draw.verts_index_offset + src
    at = draw.verts_index_offset + draw.vert_count
    cut = draw.faces_index_offset + draw.indices_count
    left = _slice_payload(source, 0, at)
    right = _slice_payload(source, at, source.vertex_count)
    left.integer_faces = array("I", source.index_values[:cut])
    right.integer_faces = array("I", source.index_values[cut:])
    joined, _ = join_payloads({0: left, 1: part, 2: right}, _reject_loss)
    mesh.mesh_buffer.buffer_payloads[0] = joined
    for following in group.submeshes[draw_index + 1:]:
        following.verts_index_offset += count
        following.faces_index_offset += extra
    draw.vert_count += count
    draw.indices_count += extra
    group.vertex_count += count
    group.face_count += extra
    main.vertex_counts_by_buffer[0] += count
    main.index_counts_by_buffer[0] += extra
    positions = np.asarray(joined.positions).reshape(-1, 3)
    low, high = positions.min(axis=0), positions.max(axis=0)
    main.bounding_box = ((*low, main.bounding_box[0][3]), (*high, main.bounding_box[1][3]))
    main.bounding_sphere = (*((low + high) / 2), float(np.linalg.norm(high - low) / 2))

    encoded = serialize_mesh(mesh)
    _check(not encoded.streaming, "Unexpected companion")
    _, _, packed = _layout(encoded.verified)
    raw = bytearray(encoded.main)
    start = packed.source_offset
    _check(start > 0 and raw[start:start + len(packed.vertex_bytes)] == packed.vertex_bytes,
           "Invalid vertex payload offset")
    planes = bytearray(packed.vertex_bytes)
    for old, new in zip(source.buffer_headers, packed.buffer_headers, strict=True):
        width = old.size
        a, b = old.offset, new.offset
        old_plane = source.vertex_bytes[a:a + width * source.vertex_count]
        planes[b:b + at*width] = old_plane[:at*width]
        planes[b + (at+count)*width:b + joined.vertex_count*width] = old_plane[at*width:]
        if old.type == VertexBufferType.NormalsTangents:
            for dst, src in overrides.items():
                offset = b + (at+dst)*width
                planes[offset:offset + width] = old_plane[src*width:(src+1)*width]
    raw[start:start + len(planes)] = planes
    result = bytes(raw)
    _, actual_group, actual = _layout(_read(result, file_version))
    _check(actual.vertex_bytes == planes and len(planes) == len(packed.vertex_bytes),
           "Vertex plane read-back mismatch")
    expected = source.face_bytes[:2*cut] + np.asarray(part.index_values, dtype="<u2").tobytes()
    _check(actual.face_bytes == expected + source.face_bytes[2*cut:], "Index read-back mismatch")
    def draws(g):
        return [(s.material_index, s.verts_index_offset, s.vert_count, s.faces_index_offset, s.indices_count)
                for s in g.submeshes]
    _check(draws(actual_group) == draws(group), "Draw metadata changed")
    return result
