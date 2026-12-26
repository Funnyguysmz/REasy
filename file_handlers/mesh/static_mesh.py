"""Author a simple RE4 static draw on a caller-supplied .mesh.221108797 template.

Vertices are distinct at seams. Supply XYZ positions, per-vertex unit normals and
tangents, UV0 pairs and zero-based triangle triples. The output uses white vertex
colours and positive tangent handedness. Optional solid_ranges are half-open
*triangle* intervals covering disjoint parts in draw order. They let touching
parts share points without being welded together for the closed-edge check.
"""

from dataclasses import dataclass

import numpy as np

from .canonical_writer import CanonicalMeshWriteResult, serialize_mesh
from .mesh_file import MESH_MAGIC, MeshFile


class StaticMeshError(ValueError):
    """An input falls outside this single-draw author's accepted contract."""


@dataclass(frozen=True, slots=True)
class StaticMeshAudit:
    vertices: int
    triangles: int
    solids_checked: int
    min_double_area: float
    min_abs_uv_double_area: float
    max_uv_error: float


def _rows(name, values, width, *, integral=False):
    a = np.asarray(values)
    if a.ndim != 2 or a.shape[1] != width or not a.size:
        raise StaticMeshError(f"{name} must contain nonempty rows of width {width}")
    if a.dtype.kind not in ("iu" if integral else "iuf") or not np.isfinite(a).all():
        raise StaticMeshError(f"{name} must contain finite {'integer' if integral else 'real'} values")
    return a if integral else a.astype(np.float64)


def _reject(mask, issue):
    if np.any(mask):
        raise StaticMeshError(f"{issue} at row {int(np.flatnonzero(mask)[0])}")


def _uv_area(uv, indices):
    tri = uv[indices]
    u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def _closed_parts(xyz, indices, ranges):
    if ranges is None:
        return 0
    parts = _rows("solid_ranges", ranges, 2, integral=True)
    start, stop = parts.T
    if (start[0] != 0 or stop[-1] != len(indices) or np.any(start >= stop)
            or not np.array_equal(stop[:-1], start[1:])):
        raise StaticMeshError("solid_ranges must partition the triangles in order")

    # Match seams by exact stored positions. Each welded edge must have
    # exactly two incident faces with opposite winding within its own solid.
    welded = np.unique(xyz, axis=0, return_inverse=True)[1].reshape(-1)[indices]
    ids = np.repeat(np.arange(len(parts)), (stop - start).astype(np.intp))
    edges = np.column_stack((np.repeat(ids, 3), welded.ravel(), welded[:, [1, 2, 0]].ravel()))
    edges = edges[np.lexsort(edges.T[::-1])]
    repeated = np.all(edges[1:] == edges[:-1], axis=1)
    if repeated.any():
        raise StaticMeshError(f"repeated directed edge in solid {edges[repeated.argmax(), 0]}")
    inverse = edges[:, [0, 2, 1]]
    wrong = (edges != inverse[np.lexsort(inverse.T[::-1])]).any(axis=1)
    if wrong.any():
        raise StaticMeshError(f"unpaired edge in solid {edges[wrong.argmax(), 0]}")
    # An opposite pair of coincident faces alone would pass the edge test.
    tri = xyz[indices] - xyz[indices[start, 0]][ids, None, :]
    signed = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
    _reject(np.add.reduceat(signed, start.astype(np.intp)) <= 0, "nonpositive solid volume")
    return len(parts)


def _validated(positions, triangles, normals, tangents, uv0, solid_ranges):
    pos = _rows("positions", positions, 3)
    indices = _rows("triangles", triangles, 3, integral=True)
    n = _rows("normals", normals, 3)
    t = _rows("tangents", tangents, 3)
    uv = _rows("uv0", uv0, 2)
    if not len(pos) == len(n) == len(t) == len(uv):
        raise StaticMeshError("vertex channel counts differ")
    if len(pos) > 65535 or indices.min() < 0 or indices.max() >= len(pos):
        raise StaticMeshError("indices must reference a 16-bit vertex domain")

    with np.errstate(over="ignore"):
        xyz = pos.astype(np.float32).astype(np.float64)
        uv_stored = uv.astype(np.float16).astype(np.float64)
    if not np.isfinite(xyz).all() or not np.isfinite(uv_stored).all():
        raise StaticMeshError("positions or UV0 overflow their storage formats")
    tri = xyz[indices]
    face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(face, axis=1)
    _reject(area == 0, "degenerate triangle after float32 conversion")
    # Allow a signed-normalized byte round trip.
    for channel, label in ((n, "normal"), (t, "tangent")):
        _reject(np.abs(np.linalg.norm(channel, axis=1) - 1) > .01, f"non-unit {label}")
    _reject(np.abs((n * t).sum(axis=1)) > .02, "non-orthogonal normal and tangent")
    _reject((np.einsum("ij,ikj->ik", face, n[indices]) <= 0).any(axis=1),
            "corner normal opposes the face or lies in its plane")

    original, stored = _uv_area(uv, indices), _uv_area(uv_stored, indices)
    _reject(original == 0, "degenerate UV0 triangle")
    _reject(stored == 0, "UV0 triangle collapses at half precision")
    _reject(np.signbit(stored) != np.signbit(original), "UV0 winding flips at half precision")
    count = _closed_parts(xyz, indices, solid_ranges)
    report = StaticMeshAudit(len(pos), len(indices), count, float(area.min()),
                             float(np.abs(stored).min()), float(np.abs(uv - uv_stored).max()))
    return report, (xyz, indices, n, t, uv)


def audit_static_mesh(*, positions, triangles, normals, tangents, uv0, solid_ranges=None) -> StaticMeshAudit:
    """Check storage precision and orientation before writing. Specify ranges for
    closed, outward-oriented parts. Does not check self-intersection or UV overlap.
    """
    return _validated(positions, triangles, normals, tangents, uv0, solid_ranges)[0]


def _draw(mesh):
    if (mesh.header.magic != MESH_MAGIC or mesh.profile.game != "RE4" or mesh.header.version != 220822879
            or mesh.streaming_buffer_count or mesh.bones or mesh.blend_shape_data or mesh.shadow_mesh
            or mesh.occluder_mesh or mesh.normal_recalc_data or mesh.bounding_boxes or mesh.group_pivots
            or mesh.sdf_path or mesh.parts_name_hashes or len(mesh.meshes) != 1
            or mesh.material_indices != [0] or len(mesh.names) != 1 or mesh.material_names != mesh.names
            or mesh.mesh_buffer is None or set(mesh.mesh_buffer.buffer_payloads) != {0}):
        raise StaticMeshError("expected a single unskinned, non-streamed RE4 material draw")
    model = mesh.meshes[0]
    payload = mesh.mesh_buffer.buffer_payloads[0]
    if (len(model.lods) != 1 or len(model.lods[0].mesh_groups) != 1 or model.material_count != 1
            or model.has_32bit_index_buffer or payload.declared_vertex_semantics != (0, 1, 2, 5)
            or payload.unknown_attributes):
        raise StaticMeshError("expected one group with 16-bit triangles, position, normal/tangent, UV0, RGBA")
    group = model.lods[0].mesh_groups[0]
    if len(group.submeshes) != 1:
        raise StaticMeshError("expected one submesh")
    sub = group.submeshes[0]
    if sub.is_quad or sub.buffer_index or sub.material_index or sub.verts_index_offset or sub.faces_index_offset:
        raise StaticMeshError("unsupported submesh layout")
    return model, group, sub, payload


def build_static_mesh(template: bytes, *, material: str, positions, triangles, normals, tangents, uv0,
                      solid_ranges=None) -> CanonicalMeshWriteResult:
    """Replace the entire draw in memory. Returns .main bytes and .verified MeshFile."""
    if not isinstance(material, str) or not material.strip() or "\0" in material:
        raise StaticMeshError("expected a nonempty material name without NULs")
    _, arrays = _validated(positions, triangles, normals, tangents, uv0, solid_ranges)
    xyz, indices, n, t, uv = arrays
    mesh = MeshFile()
    mesh.read(bytes(template), file_version=221108797)
    mesh.assert_import_safe()
    model, group, sub, payload = _draw(mesh)
    mesh.names[0] = mesh.material_names[0] = material
    for name, values in (("positions", xyz), ("normals", n), ("tangents", t), ("uv0", uv),
                         ("faces", indices), ("normal_ws", np.zeros(len(xyz), np.uint8)),
                         ("tangent_ws", np.full(len(xyz), 127, np.uint8)),
                         ("colors", np.full(len(xyz) * 4, 255, np.uint8))):
        target = getattr(payload, name)
        del target[:]
        target.extend(values.ravel().tolist())
    payload.vertex_count = sub.vert_count = group.vertex_count = model.vertex_counts_by_buffer[0] = len(xyz)
    sub.indices_count = group.face_count = model.index_counts_by_buffer[0] = indices.size
    # Derive bounds from the stored float32 plane, including its rounding.
    stored = np.asarray(payload.positions).reshape(-1, 3)
    lo, hi = stored.min(axis=0), stored.max(axis=0)
    with np.errstate(over="ignore"):
        center = (lo + hi) * .5
        radius = float(np.linalg.norm(hi - lo) * .5)
    if not np.isfinite(center).all() or not np.isfinite(radius):
        raise StaticMeshError("bounding sphere exceeds the supported float32 domain")
    model.bounding_box = ((*lo, model.bounding_box[0][3]), (*hi, model.bounding_box[1][3]))
    model.bounding_sphere = (*center, radius)
    result = serialize_mesh(mesh)
    _, _, draw, back = _draw(result.verified)
    # The writer pads odd index counts for alignment outside the actual draw.
    if (result.streaming or result.verified.material_names != [material]
            or not np.array_equal(back.positions, xyz.ravel())
            or not np.array_equal(back.faces[:draw.indices_count], indices.ravel())
            or not np.array_equal(back.uv0, uv.astype(np.float16).ravel())):
        raise StaticMeshError("static mesh changed during serialization")
    # Normals and tangents are now SNORM8. Check orientation on the actual stored values.
    audit_static_mesh(positions=xyz, triangles=indices, normals=np.asarray(back.normals).reshape(-1, 3),
                      tangents=np.asarray(back.tangents).reshape(-1, 3), uv0=uv)
    return result
