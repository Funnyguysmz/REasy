"""Read dense, single-motion RE4 camera lists without loading Qt or the game."""

from dataclasses import dataclass
import math
import struct


class McamlistError(ValueError):
    """The camera list is malformed or incomplete."""


class UnsupportedMcamlistError(McamlistError):
    """A version, track layout or encoding is outside the supported subset."""


@dataclass(frozen=True, slots=True)
class CameraFrame:
    frame: int
    position: tuple[float, float, float]
    rotation_xyzw: tuple[float, float, float, float]
    fov_rad: float


@dataclass(frozen=True, slots=True)
class CameraTrack:
    fps: int
    frames: tuple[CameraFrame, ...]


def _span(offset, size, lower, upper, label, alignment=1):
    if offset < lower or offset % alignment or size > upper - offset:
        raise McamlistError(f"Invalid {label} offset or length")
    return offset, offset + size


def _version(data, magic, version):
    actual, tag = struct.unpack_from("<I4s", data)
    if tag != magic:
        raise McamlistError(f"Expected {magic!r} signature")
    if actual != version:
        raise UnsupportedMcamlistError(f"Unsupported {tag!r} version {actual}")


def decode_mcamlist(data: bytes) -> CameraTrack:
    """Decode a clst 22 / mcam 12 byte buffer. Frame numbers start at zero.

    Supports dense uint16 indices, float32 XYZ, XYZW and horizontal lens FOV
    in radians. Values stay in the file coordinate system. No interpolation,
    quaternion sign changes, camera binding or animation retiming is applied.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Expected a binary camera list")
    view = memoryview(data)
    if not view.c_contiguous:
        raise TypeError("Expected a contiguous camera list")
    view = view.cast("B")
    _span(0, 52, 0, len(view), "list header")
    _version(view, b"clst", 22)
    table, end = struct.unpack_from("<QQ", view, 16)
    count, = struct.unpack_from("<I", view, 48)
    if count != 1:
        raise UnsupportedMcamlistError("Expected a single camera motion")
    _span(table, 8, 52, len(view), "motion table", 8)
    start, = struct.unpack_from("<Q", view, table)
    _span(start, 72, table + 8, len(view), "motion header", 8)
    _span(end, 0, start + 72, len(view), "motion end", 16)
    motion = view[start:end]
    _version(motion, b"mcam", 12)
    transform, lens, extra1, extra2 = struct.unpack_from("<4Q", motion, 16)
    flags, fps, last = struct.unpack_from("<HHf", motion, 56)
    if flags or extra1 or extra2:
        raise UnsupportedMcamlistError("Unsupported additional camera channels or flags")
    if not fps or not math.isfinite(last) or not last.is_integer() or not 0 <= last <= 65535:
        raise McamlistError("Invalid camera frame rate or last frame")
    length = int(last) + 1
    regions = []

    def reserve(offset, size, label, alignment=4):
        lo, hi = _span(offset, size, 72, len(motion), label, alignment)
        for a, b, old in regions:
            if lo < b and a < hi:
                if (lo, hi, label, old) == (a, b, "indices", "indices"):
                    return
                raise McamlistError(f"Overlapping {label} and {old}")
        regions.append((lo, hi, label))

    def channels(offset, track, mask, number):
        reserve(offset, 12, "track")
        kind, bits, index, pointer = struct.unpack_from("<HHII", motion, offset)
        if (kind, bits, index) != (track, mask, track):
            raise UnsupportedMcamlistError("Unsupported camera track layout")
        reserve(pointer, number * 20, "channel descriptors")
        return pointer

    def samples(descriptor, encoding, stride):
        code, keys, indices, values, bounds = struct.unpack_from("<5I", motion, descriptor)
        if code != encoding or bounds:
            raise UnsupportedMcamlistError(f"Unsupported camera encoding {code:#x} or bounds")
        if keys != length:
            raise UnsupportedMcamlistError("Expected one key per frame")
        reserve(indices, keys * 2, "indices", 2)
        reserve(values, keys * stride, "values")
        for i, (actual,) in enumerate(struct.iter_unpack("<H", motion[indices:indices + keys * 2])):
            if actual != i:
                raise UnsupportedMcamlistError("Sparse or unordered camera keys")
        return values

    pose = channels(transform, 0, 0xFF03, 2)
    optics = channels(lens, 1, 0xFF01, 1)
    xyz = samples(pose, 0x4000F2, 12)
    xyzw = samples(pose + 20, 0x400112, 16)
    angles = samples(optics, 0x4000F2, 12)
    frames = []
    for i in range(length):
        position = struct.unpack_from("<3f", motion, xyz + 12 * i)
        rotation = struct.unpack_from("<4f", motion, xyzw + 16 * i)
        fov, y, z = struct.unpack_from("<3f", motion, angles + 12 * i)
        if not all(map(math.isfinite, (*position, *rotation, fov, y, z))):
            raise McamlistError(f"Non-finite camera value at frame {i}")
        if abs(math.hypot(*rotation) - 1.0) > 1e-3:
            raise McamlistError(f"Invalid camera quaternion at frame {i}")
        if y or z:
            raise UnsupportedMcamlistError("Unsupported extra lens components")
        if not 0 < fov < math.pi:
            raise McamlistError(f"Invalid field of view at frame {i}")
        frames.append(CameraFrame(i, position, rotation, fov))
    return CameraTrack(fps, tuple(frames))
