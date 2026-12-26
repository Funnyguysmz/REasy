"""Read oriented boxes from selected RE4 BVHM layouts. No mesh or BVH decoding."""
from dataclasses import dataclass
import math
import struct


class CollisionError(ValueError):
    """A collision resource is truncated or inconsistent."""


class UnsupportedCollisionError(CollisionError):
    """The requested version or binary layout is outside the supported subset."""


Vec3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class OrientedBox:
    """Three local unit axes in rows, centre and positive half lengths in file space."""

    axes: tuple[Vec3, Vec3, Vec3]
    center: Vec3
    half_extents: Vec3

    def aabb(self) -> tuple[Vec3, Vec3]:
        """Return the minimum and maximum XYZ corners in the same coordinate system."""
        radius = tuple(sum(abs(axis[i]) * h for axis, h in zip(self.axes, self.half_extents))
                       for i in range(3))
        lower = tuple(c - h for c, h in zip(self.center, radius))
        upper = tuple(c + h for c, h in zip(self.center, radius))
        return lower, upper


def _mcol(data):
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
    vertices, faces, a, sections, b, primitives, count, c, tree_bytes = struct.unpack_from("<9I", body, 4)
    if a or b or c or sections != groups or not count:
        raise UnsupportedCollisionError("Unsupported BVHM primitive table")
    tree, points, triangles, unused, end, blocks, shapes, start, reserved = struct.unpack_from("<9Q", body, 40)
    if tree != 144 or unused or reserved or blocks != shapes:
        raise UnsupportedCollisionError("Unsupported MCOL section layout")
    if (points != tree + tree_bytes or triangles != points + vertices * 16 or
            blocks != triangles + faces * 68 or start != shapes + primitives * 64):
        raise UnsupportedCollisionError("Unexpected MCOL section offsets or strides")
    if start % 16 or end != start + count * 96 or end > size:
        raise CollisionError("Invalid MCOL oriented box range")
    if size - end < groups * 16 or len(data) - tail != size - end:
        raise CollisionError("Inconsistent MCOL trailing table lengths")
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


def _box(body, offset, index):
    # Skip the primitive metadata. The remaining 80 bytes hold a row-major
    # homogeneous affine matrix followed by a padded half-extent vector.
    lanes = struct.unpack_from("<20f", body, offset + 16)
    if not all(map(math.isfinite, lanes)):
        raise CollisionError(f"Non-finite OBB at index {index}")
    if lanes[3::4] != (0., 0., 0., 1., 0.):
        raise UnsupportedCollisionError(f"Unsupported affine OBB layout at index {index}")
    x, y, z, center, half = (lanes[i:i+3] for i in range(0, 20, 4))
    if min(half) <= 0:
        raise CollisionError(f"Non-positive OBB half extent at index {index}")
    axes = (x, y, z)
    for i, axis in enumerate(axes):
        for j in range(i + 1):
            dot = sum(a * b for a, b in zip(axis, axes[j]))
            if abs(dot - (1.0 if i == j else 0.0)) > 1e-3:
                raise CollisionError(f"Non-orthonormal OBB axes at index {index}")
    return OrientedBox(axes, center, half)


def extract_obbs(data: bytes, *, version: int | None = None) -> tuple[OrientedBox, ...]:
    """Extract only the oriented boxes in file order, without applying scene transforms.

    Supply the extension number (20021 for MCOL or 24013 for RMESH) when
    known. Without it, only structural compatibility can be determined.
    Other primitives, collision filters, names and tree semantics are not read.
    """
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
    body, start, count, bounds = _mcol(view) if tag == b"MCOL" else _rmesh(view)
    # The fourth components of the AABB contain flags, not coordinate values.
    lo = struct.unpack_from("<3f", body, bounds)
    hi = struct.unpack_from("<3f", body, bounds + 16)
    if not all(map(math.isfinite, lo + hi)) or any(a > b for a, b in zip(lo, hi)):
        raise CollisionError("Invalid BVHM bounds")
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
