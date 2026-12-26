"""RE4 BVHM geometry access. Filters and material semantics stay opaque."""
from dataclasses import dataclass
import math
import struct


class CollisionError(ValueError):
    """A collision resource is truncated or inconsistent."""


class UnsupportedCollisionError(CollisionError):
    """The requested version or binary layout is outside the supported subset."""


Vec3 = tuple[float, float, float]


def _box_bounds(axes, center, half_extents):
    radius = tuple(sum(abs(axis[i]) * h for axis, h in zip(axes, half_extents)) for i in range(3))
    return tuple(c - h for c, h in zip(center, radius)), tuple(c + h for c, h in zip(center, radius))


@dataclass(frozen=True, slots=True)
class OrientedBox:
    """Three local unit axes in rows, centre and positive half lengths in file space."""

    axes: tuple[Vec3, Vec3, Vec3]
    center: Vec3
    half_extents: Vec3

    def aabb(self) -> tuple[Vec3, Vec3]:
        """Return the minimum and maximum XYZ corners in the same coordinate system."""
        return _box_bounds(self.axes, self.center, self.half_extents)


@dataclass(frozen=True, slots=True)
class TriangleMesh:
    """Indexed geometry in resource coordinates. Unreferenced vertices are preserved."""

    vertices: tuple[Vec3, ...]
    triangles: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True, slots=True)
class Sphere:
    center: Vec3
    radius: float

    def aabb(self) -> tuple[Vec3, Vec3]:
        return (tuple(x - self.radius for x in self.center),
                tuple(x + self.radius for x in self.center))


@dataclass(frozen=True, slots=True)
class Capsule:
    """The segment endpoints are the two hemisphere centers."""
    start: Vec3
    end: Vec3
    radius: float

    def aabb(self) -> tuple[Vec3, Vec3]:
        return (tuple(min(a, b) - self.radius for a, b in zip(self.start, self.end)),
                tuple(max(a, b) + self.radius for a, b in zip(self.start, self.end)))


@dataclass(frozen=True, slots=True)
class PlanarBox:
    """A zero-thickness box record. No volume or sidedness is inferred."""
    index: int
    axes: tuple[Vec3, Vec3, Vec3]
    center: Vec3
    half_extents: Vec3

    def corners(self) -> tuple[Vec3, ...]:
        u, v = (tuple(x * h for x in axis) for axis, h in zip(self.axes, self.half_extents) if h)
        return tuple(tuple(c + i * a + j * b for c, a, b in zip(self.center, u, v))
                     for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)))

    def aabb(self) -> tuple[Vec3, Vec3]:
        return _box_bounds(self.axes, self.center, self.half_extents)


@dataclass(frozen=True, slots=True)
class AffineBox:
    """Independent unit rows with shear. Do not use orthogonal-box distance tests."""
    index: int
    axes: tuple[Vec3, Vec3, Vec3]
    center: Vec3
    half_extents: Vec3

    def aabb(self) -> tuple[Vec3, Vec3]:
        return _box_bounds(self.axes, self.center, self.half_extents)


@dataclass(frozen=True, slots=True)
class PointRecord:
    """A collapsed round primitive. No radius is synthesized."""
    kind: str
    index: int
    position: Vec3


@dataclass(frozen=True, slots=True)
class FaceBoundsMismatch:
    face: int
    overrun: float


@dataclass(frozen=True, slots=True)
class McolGeometry:
    """Resource-space geometry. Empty means a recognized header-only resource."""
    mesh: TriangleMesh
    spheres: tuple[Sphere, ...] = ()
    capsules: tuple[Capsule, ...] = ()
    obbs: tuple[OrientedBox, ...] = ()
    planar_boxes: tuple[PlanarBox, ...] = ()
    affine_boxes: tuple[AffineBox, ...] = ()
    points: tuple[PointRecord, ...] = ()
    stored_bounds: tuple[Vec3, Vec3] | None = None
    face_bounds_mismatches: tuple[FaceBoundsMismatch, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.mesh.triangles or self.spheres or self.capsules or self.obbs
                    or self.planar_boxes or self.affine_boxes or self.points)


def _mcol(data, *, all_shapes=False):
    # MCOL wraps a BVHM payload followed by a second table. Its size word
    # describes the payload, not a file version. All BVHM offsets are relative.
    if len(data) < 32 + 144:
        raise CollisionError("Truncated MCOL header")
    _, size, groups, flags, tail, extra = struct.unpack_from("<4sIIIQQ", data)
    if flags or extra or not groups:
        raise UnsupportedCollisionError("Unsupported MCOL container")
    if size < 144 or tail != ((32 + size + 15) & ~15) or tail > len(data):
        raise CollisionError("Invalid MCOL payload bounds")
    body = data[32:32 + size]
    if body[:4] != b"BVHM":
        raise UnsupportedCollisionError("Expected MCOL BVHM section")
    vertices, faces, a, sections, spheres, capsules, count, c, tree_bytes = struct.unpack_from("<9I", body, 4)
    if a or c or not (spheres or capsules or count or faces):
        raise UnsupportedCollisionError("Unsupported BVHM primitive table")
    if sections != groups:
        raise CollisionError("Inconsistent BVHM group count")
    if not all_shapes and (spheres or not (count or faces)):
        # Keep legacy triangle/box-only clients from silently dropping a resource.
        raise UnsupportedCollisionError("Use read_mcol for this BVHM primitive table")
    tree, points, triangles, unused, end, blocks, shapes, start, reserved = struct.unpack_from("<9Q", body, 40)
    if tree != 144 or unused or reserved:
        raise UnsupportedCollisionError("Unsupported MCOL section layout")
    # Some meshes retain unused, zero-filled capacity after the vertex array.
    vertex_end = points + vertices * 16
    face_end = triangles + faces * 68
    if (points != tree + tree_bytes or triangles < vertex_end or (triangles - vertex_end) % 16
            or blocks != (face_end + 15) & ~15 or shapes != blocks + spheres * 32
            or start != shapes + capsules * 64 or (faces and not vertices)
            or (not vertices and triangles != points)):
        raise UnsupportedCollisionError("Unexpected MCOL section offsets or strides")
    if start % 16 or end != start + count * 96 or end > size:
        raise CollisionError("Invalid MCOL oriented box range")
    if size - end < groups * 16 or len(data) - tail != size - end:
        raise CollisionError("Inconsistent MCOL trailing table lengths")
    if any(body[vertex_end:triangles]) or any(body[face_end:blocks]):
        raise UnsupportedCollisionError("Unrecognized data in MCOL array padding")
    return body, start, count, 112


def _rmesh(data):
    # Only the compact, single-OBB RBM layout is supported. Reject larger
    # layouts instead of reading the first primitive as a box.
    if len(data) != 362:
        raise UnsupportedCollisionError("Expected the compact 362-byte RBM layout")
    flags, base = struct.unpack_from("<IQ", data, 4)
    if flags or base != 16:
        raise UnsupportedCollisionError("Unsupported RBM header")
    body = data[base:]
    if body[:4] != b"BVHM" or struct.unpack_from("<9I", body, 4) != (0, 0, 0, 0, 0, 0, 1, 0, 0):
        raise UnsupportedCollisionError("Expected a single RBM oriented box")
    sections = struct.unpack_from("<9Q", body, 40)
    if sections != (1, 160, 160, 256, 256, 160, 160, 160, 0):
        raise UnsupportedCollisionError("Unsupported RBM section layout")
    if struct.unpack_from("<4I", body, 112) != (1, 0, 0, 0):
        raise UnsupportedCollisionError("Unsupported RBM primitive layout")
    if struct.unpack_from("<Q", body, 256)[0] != 304:
        raise CollisionError("Invalid RBM trailing table offset")
    return body, sections[7], 1, 128


def _box(body, offset, index, *, extended=False):
    # Skip the primitive metadata. The remaining 80 bytes hold a row-major
    # homogeneous affine matrix followed by a padded half-extent vector.
    lanes = struct.unpack_from("<20f", body, offset + 16)
    if not all(map(math.isfinite, lanes)):
        raise CollisionError(f"Non-finite OBB at index {index}")
    if lanes[3::4] != (0., 0., 0., 1., 0.):
        raise UnsupportedCollisionError(f"Unsupported affine OBB layout at index {index}")
    x, y, z, center, half = (lanes[i:i+3] for i in range(0, 20, 4))
    if min(half) < 0 or (not min(half) and (not extended or half.count(0.) != 1)):
        raise CollisionError(f"Non-positive OBB half extent at index {index}")
    axes = (x, y, z)
    skew = False
    for i, axis in enumerate(axes):
        if abs(sum(x * x for x in axis) - 1.) > 1e-3:
            raise CollisionError(f"Non-unit box axis at index {index}")
        for other in axes[:i]:
            if abs(sum(a * b for a, b in zip(axis, other))) > 1e-3:
                skew = True
    if skew:
        if not extended or not min(half):
            raise CollisionError(f"Non-orthonormal OBB axes at index {index}")
        det = (x[0] * (y[1] * z[2] - y[2] * z[1]) + x[1] * (y[2] * z[0] - y[0] * z[2])
               + x[2] * (y[0] * z[1] - y[1] * z[0]))
        if abs(det) < 1e-4:
            raise CollisionError(f"Singular box axes at index {index}")
        return AffineBox(index, axes, center, half)
    if not min(half):
        return PlanarBox(index, axes, center, half)
    return OrientedBox(axes, center, half)


def _view(data, version):
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Expected a binary collision resource")
    view = memoryview(data)
    if not view.c_contiguous:
        raise TypeError("Expected a contiguous collision resource")
    view = view.cast("B")
    if len(view) < 4:
        raise CollisionError("Truncated collision signature")
    tag = bytes(view[:4])
    if tag not in (b"MCOL", b"RBM "):
        raise UnsupportedCollisionError("Unknown collision signature")
    expected = 20021 if tag == b"MCOL" else 24013
    if version is not None and (not isinstance(version, int) or version != expected):
        raise UnsupportedCollisionError(f"Expected extension version {expected}")
    return view, tag


def _bounds(body, bounds):
    # The fourth components of the AABB contain flags, not coordinate values.
    lo = struct.unpack_from("<3f", body, bounds)
    hi = struct.unpack_from("<3f", body, bounds + 16)
    if not all(map(math.isfinite, lo + hi)) or any(a > b for a, b in zip(lo, hi)):
        raise CollisionError("Invalid BVHM bounds")
    return lo, hi


def extract_obbs(data: bytes, *, version: int | None = None) -> tuple[OrientedBox, ...]:
    """Extract only the oriented boxes in file order, without applying scene transforms.

    Supply the extension number (20021 for MCOL or 24013 for RMESH) when
    known. Without it, only structural compatibility can be determined.
    Other primitives, collision filters, names and tree semantics are not read.
    """
    view, tag = _view(data, version)
    body, start, count, bounds = _mcol(view) if tag == b"MCOL" else _rmesh(view)
    lo, hi = _bounds(body, bounds)
    result = []
    for i in range(count):
        box = _box(body, start + i * 96, i)
        lower, upper = box.aabb()
        for j in range(3):
            tolerance = max(3e-5, max(abs(lo[j]), abs(hi[j])) * 2e-7)
            if lower[j] < lo[j] - tolerance or upper[j] > hi[j] + tolerance:
                raise CollisionError(f"OBB {i} outside BVHM bounds")
            if tag == b"RBM " and (abs(lower[j] - lo[j]) > tolerance or abs(upper[j] - hi[j]) > tolerance):
                raise CollisionError("Single RBM box disagrees with BVHM bounds")
        result.append(box)
    return tuple(result)


def extract_triangles(data: bytes, *, version: int) -> TriangleMesh:
    """Return indexed faces from MCOL 20021. Never interpret flags or modify the BVH."""
    view, tag = _view(data, version)
    if tag != b"MCOL" or version != 20021:
        raise UnsupportedCollisionError("Expected MCOL 20021")
    body, _, _, bounds = _mcol(view)
    return _triangles(body, *_bounds(body, bounds))


def _triangles(body, lo, hi):
    nv, nf = struct.unpack_from("<II", body, 4)
    v, t = struct.unpack_from("<QQ", body, 48)
    vertices = tuple(struct.iter_unpack("<3f4x", body[v:v + nv * 16]))
    if not all(math.isfinite(x) for point in vertices for x in point):
        raise CollisionError("Non-finite MCOL vertex")
    triangles = tuple(struct.iter_unpack("<44x3I12x", body[t:t + nf * 68]))
    # Only referenced vertices must be inside the active bounds.
    for index in {i for face in triangles for i in face}:
        if index >= nv:
            raise CollisionError("Invalid MCOL vertex index")
        if any(x < a - 1e-4 or x > b + 1e-4 for x, a, b in zip(vertices[index], lo, hi)):
            raise CollisionError("Referenced MCOL vertex outside BVHM bounds")
    return TriangleMesh(vertices, triangles)


def _leaf_bounds(body, total):
    """Index BVHM leaves by primitive ID, independently of their traversal order."""
    tree_size, = struct.unpack_from("<I", body, 36)
    nodes = 2 * total - 1
    if tree_size != 16 + 32 * nodes:
        raise UnsupportedCollisionError("Unknown BVHM node stride or count")
    if struct.unpack_from("<4I", body, 144) != (nodes, 0, 0, 0):
        raise CollisionError("Invalid BVHM node header")
    leaves = [None] * total
    for pos in range(160, 144 + tree_size, 32):
        bounds = _bounds(body, pos)
        marker, = struct.unpack_from("<I", body, pos + 12)
        if marker & 0x80000000:
            index = marker & 0x7fffffff
            if index >= total or leaves[index] is not None:
                raise CollisionError("Bad or duplicate BVHM leaf ID")
            leaves[index] = bounds
    if None in leaves:
        raise CollisionError("Missing BVHM leaves")
    return leaves


def _round_shape(body, offset, capsule):
    values = struct.unpack_from("<12f" if capsule else "<4f", body, offset + 16)
    if not all(map(math.isfinite, values)):
        raise CollisionError("Non-finite round primitive")
    if not capsule:
        shape = Sphere(values[:3], values[3])
    else:
        if values[3] or values[7] or any(values[9:]):
            raise UnsupportedCollisionError("Unsupported capsule padding")
        shape = Capsule(values[:3], values[4:7], values[8])
        if not shape.radius and shape.start != shape.end:
            raise UnsupportedCollisionError("Zero-radius segment")
    if shape.radius < 0:
        raise CollisionError("Negative primitive radius")
    return shape


def _check_shape(shape, leaf, lo, hi):
    lower, upper = shape.aabb()
    for axis in range(3):
        a, b = lower[axis], upper[axis]
        tol = max(1e-4, max(abs(a), abs(b)) * 2e-7)
        if (a < lo[axis] - tol or b > hi[axis] + tol
                or abs(a - leaf[0][axis]) > tol or abs(b - leaf[1][axis]) > tol):
            raise CollisionError("Primitive disagrees with BVHM bounds")


def read_mcol(data: bytes, *, version: int) -> McolGeometry:
    """Read RE4 MCOL 20021 primitives with independent BVHM leaf checks.

    A supported empty resource has empty=True. Unsupported layouts raise
    UnsupportedCollisionError. Invalid records raise CollisionError. Faces
    outside their stored leaves remain available with explicit diagnostics,
    since edited positions can outlive the original spatial index.
    """
    view, tag = _view(data, version)
    if tag != b"MCOL" or version != 20021:
        raise UnsupportedCollisionError("Expected MCOL 20021")
    if len(view) == 32 and struct.unpack_from("<IIIQQ", view, 4) in (
            (0, 0, 0, 0, 0), (0, 1, 0, 0, 0)):
        return McolGeometry(TriangleMesh((), ()))
    body, start, count, bounds = _mcol(view, all_shapes=True)
    lo, hi = _bounds(body, bounds)
    mesh = _triangles(body, lo, hi)
    groups, ns, nc = struct.unpack_from("<3I", body, 16)
    spheres_at, capsules_at = struct.unpack_from("<QQ", body, 80)
    nf = len(mesh.triangles)
    leaves = _leaf_bounds(body, nf + ns + nc + count)
    # Faces may carry a margin. Only flag vertices outside their own leaf.
    mismatches = []
    faces_at, = struct.unpack_from("<Q", body, 56)
    for i, face in enumerate(mesh.triangles):
        if struct.unpack_from("<I", body, faces_at + 68 * i + 4)[0] >= groups:
            raise CollisionError("Invalid BVHM face group")
        low, high = leaves[i]
        overrun = max(max(a - x, x - b) for vertex in face
                      for x, a, b in zip(mesh.vertices[vertex], low, high))
        if overrun > 1e-4:
            mismatches.append(FaceBoundsMismatch(i, overrun))

    spheres, capsules, boxes, planar, affine, points = [], [], [], [], [], []
    index = nf
    for kind, offset, stride, size, output in (
            ("sphere", spheres_at, 32, ns, spheres),
            ("capsule", capsules_at, 64, nc, capsules),
            ("box", start, 96, count, boxes)):
        for i in range(size):
            pos = offset + i * stride
            if struct.unpack_from("<I", body, pos + 4)[0] >= groups:
                raise CollisionError("Invalid BVHM primitive group")
            if kind == "box":
                shape = _box(body, pos, i, extended=True)
            else:
                shape = _round_shape(body, pos, kind == "capsule")
            _check_shape(shape, leaves[index], lo, hi)
            index += 1
            if isinstance(shape, PlanarBox):
                planar.append(shape)
            elif isinstance(shape, AffineBox):
                affine.append(shape)
            elif isinstance(shape, (Sphere, Capsule)) and not shape.radius:
                position = shape.center if isinstance(shape, Sphere) else shape.start
                points.append(PointRecord(kind, i, position))
            else:
                output.append(shape)
    return McolGeometry(mesh, spheres=tuple(spheres), capsules=tuple(capsules), obbs=tuple(boxes),
                        planar_boxes=tuple(planar), affine_boxes=tuple(affine), points=tuple(points),
                        stored_bounds=(lo, hi), face_bounds_mismatches=tuple(mismatches))


def replace_single_obb(data: bytes, box: OrientedBox, *, version: int) -> bytes:
    """Replace the only box in a compact RBM 24013 template, preserving unrelated bytes."""
    if version != 24013:
        raise UnsupportedCollisionError("Expected RMESH 24013")
    original, = extract_obbs(data, version=version)
    if not isinstance(box, OrientedBox):
        raise TypeError("Expected an OrientedBox")
    if len(box.axes) != 3 or any(len(v) != 3 for v in (*box.axes, box.center, box.half_extents)):
        raise CollisionError("Expected three XYZ axes, a center and half extents")
    source = bytes(data)
    out = bytearray(source)
    try:
        for i, vector in enumerate((*box.axes, box.center, box.half_extents)):
            struct.pack_into("<3f", out, 192 + i * 16, *vector)
        # Compute bounds from the serialized single-precision values.
        packed = _box(out, 176, 0)
        if packed == original:
            return source
        for offset, point in zip((144, 160), packed.aabb()):
            struct.pack_into("<3f", out, offset, *point)
    except (struct.error, OverflowError) as exc:
        raise CollisionError("Unrepresentable RBM coordinates") from exc
    if extract_obbs(out, version=version) != (packed,):
        raise CollisionError("RBM failed readback")
    return bytes(out)
