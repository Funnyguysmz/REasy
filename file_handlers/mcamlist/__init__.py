"""Read and edit RE4 camera lists without loading Qt or the game."""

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


@dataclass(frozen=True, slots=True)
class CameraChannels:
    """Raw keys in file space, with no inferred interpolation or lens defaults."""

    name: str
    fps: int
    frame_count: int
    positions: tuple[tuple[int, tuple[float, float, float]], ...]
    rotations_xyzw: tuple[tuple[int, tuple[float, float, float, float]], ...]
    fov_rad: tuple[tuple[int, float], ...]


def _name(view, offset, lower, end):
    if not offset:
        return ""
    _span(offset, 2, lower, end, "name", 2)
    for stop in range(offset, end - 1, 2):
        if not view[stop] and not view[stop + 1]:
            try:
                return bytes(view[offset:stop]).decode("utf-16-le")
            except UnicodeError as exc:
                raise McamlistError("Invalid camera name") from exc
    raise McamlistError("Unterminated camera name")


def _bank(data, *, single=False):
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Expected a binary camera list")
    view = memoryview(data)
    if not view.c_contiguous:
        raise TypeError("Expected a contiguous camera list")
    view = view.cast("B")
    _span(0, 52, 0, len(view), "list header")
    _version(view, b"clst", 22)
    reserved, table, end, name, extra = struct.unpack_from("<5Q", view, 8)
    count, = struct.unpack_from("<I", view, 48)
    if reserved or extra or not count or (single and count != 1):
        raise UnsupportedMcamlistError("Unsupported list header or motion count")
    _span(table, 8 * count, 52, len(view), "motion table", 8)
    _name(view, name, 52, table)
    offsets = (*struct.unpack_from(f"<{count}Q", view, table), end)
    _span(end, 0, table + 8 * count, len(view), "motion end", 16)
    if name or count > 1 or end != len(view):
        if len(view) - end != count * 72:
            raise McamlistError("Missing or invalid motion directory")
        for i in range(count):
            if struct.unpack_from("<I", view, end + 72 * i + 8)[0] != i:
                raise McamlistError("Invalid motion directory index")
    for start, stop in zip(offsets, offsets[1:]):
        _span(start, 72, table + 8 * count, stop, "motion", 16)
    return view, table, offsets


def _read(motion, dense):
    _version(motion, b"mcam", 12)
    transform, lens, extra1, extra2 = struct.unpack_from("<4Q", motion, 16)
    flags, fps, last = struct.unpack_from("<HHf", motion, 56)
    if any(motion[8:16]) or flags or extra1 or extra2:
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

    name_at, = struct.unpack_from("<Q", motion, 48)
    _span(transform, 12, 72, len(motion), "transform", 4)
    name = _name(motion, name_at, 72, transform)
    if name_at:
        reserve(name_at, len(name.encode("utf-16-le")) + 2, "name", 2)

    def channels(offset, track, mask, number):
        reserve(offset, 12, "track")
        kind, bits, index, pointer = struct.unpack_from("<HHII", motion, offset)
        if not dense and (kind, bits, index, pointer) == (1, 0xFF00, 1, offset + 12) and track == 1:
            return None
        if (kind, bits, index) != (track, mask, track):
            raise UnsupportedMcamlistError("Unsupported camera track layout")
        reserve(pointer, number * 20, "channel descriptors")
        return pointer

    targets = []

    def samples(descriptor, encoding, fmt):
        code, keys, indices, values, bounds = struct.unpack_from("<5I", motion, descriptor)
        if code not in (0x200000 | encoding, 0x400000 | encoding) or bounds:
            raise UnsupportedMcamlistError(f"Unsupported camera encoding {code:#x} or bounds")
        if dense and keys != length:
            raise UnsupportedMcamlistError("Expected one key per frame")
        if not 1 <= keys <= length:
            raise McamlistError("Invalid camera key count")
        size = 2 if code & 0x400000 else 1
        if not indices and keys == 1:
            times = (0,)
        else:
            reserve(indices, keys * size, "indices", size)
            times = struct.unpack_from(f"<{keys}{'H' if size == 2 else 'B'}", motion, indices)
            if times[-1] >= length or any(a >= b for a, b in zip(times, times[1:])):
                raise UnsupportedMcamlistError("Out-of-range or unordered camera keys")
        stride = struct.calcsize(fmt)
        reserve(values, keys * stride, "values")
        targets.append(values)
        result = tuple(zip(times, struct.iter_unpack(fmt, motion[values:values + keys * stride])))
        if any(not all(map(math.isfinite, v)) for _, v in result):
            raise McamlistError("Non-finite camera key")
        return result

    pose = channels(transform, 0, 0xFF03, 2)
    optics = channels(lens, 1, 0xFF01, 1)
    xyz = samples(pose, 0xF2, "<3f")
    xyzw = samples(pose + 20, 0x112, "<4f")
    angles = samples(optics, 0xF2, "<3f") if optics else ()
    for i, rotation in xyzw:
        if abs(math.hypot(*rotation) - 1.0) > 1e-3:
            raise McamlistError(f"Invalid camera quaternion at frame {i}")
    for i, (fov, y, z) in angles:
        if y or z:
            raise UnsupportedMcamlistError("Unsupported extra lens components")
        if not 0 < fov < math.pi:
            raise McamlistError(f"Invalid field of view at frame {i}")
    raw = CameraChannels(name, fps, length, xyz, xyzw, tuple((i, v[0]) for i, v in angles))
    # Only relocate known layouts with zero padding. Same-size edits can keep opaque bytes.
    cursor = transform
    canonical = pose == transform + 12 and (not optics or optics == lens + 12)
    for lo, hi, _ in sorted(regions):
        if hi <= transform:
            continue
        canonical &= lo >= cursor and lo - cursor < 16 and not any(motion[cursor:lo])
        cursor = hi
    canonical &= len(motion) - cursor < 16 and not any(motion[cursor:])
    return raw, targets, transform if canonical else None


def _all(data, *, single=False, dense=False):
    view, _, offsets = _bank(data, single=single)
    return tuple(_read(view[start:stop], dense)[0] for start, stop in zip(offsets, offsets[1:]))


def read_mcamlist_channels(data: bytes) -> tuple[CameraChannels, ...]:
    """Read clst 22 / mcam 12 keys, including sparse u8/u16 and constant channels."""
    return _all(data)


def _track(raw):
    frames = tuple(CameraFrame(i, pos, rot, angle) for (i, pos), (_, rot), (_, angle)
                   in zip(raw.positions, raw.rotations_xyzw, raw.fov_rad, strict=True))
    return CameraTrack(raw.fps, frames)


def decode_mcamlist(data: bytes) -> CameraTrack:
    """Read one dense camera. XYZ, XYZW and radians stay in file space."""
    return _track(_all(data, single=True, dense=True)[0])


def decode_mcamlist_tracks(data: bytes) -> tuple[CameraTrack, ...]:
    """Read every dense cut. Sparse keys require read_mcamlist_channels instead."""
    return tuple(map(_track, _all(data, dense=True)))


def _pad(buf, alignment=16):
    buf.extend(bytes(-len(buf) % alignment))


def _rewrite(motion, info, track):
    raw, targets, transform = info
    n = len(track.frames)
    if not 1 <= n <= 65536 or not isinstance(track.fps, int) or not 1 <= track.fps <= 65535:
        raise McamlistError("Invalid camera length or fps")
    for i, f in enumerate(track.frames):
        if f.frame != i or len(f.position) != 3 or len(f.rotation_xyzw) != 4:
            raise McamlistError("Expected sequential frames, XYZ and XYZW")
    patch = n == raw.frame_count == len(raw.positions) == len(raw.rotations_xyzw) == len(raw.fov_rad)
    if not patch and transform is None:
        raise UnsupportedMcamlistError("Cannot relocate this motion layout")
    body = bytearray(motion if patch else motion[:transform + 52])
    struct.pack_into("<Hf", body, 58, track.fps, n - 1)
    for channel, (code, fmt) in enumerate(((0x4000F2, "<3f"), (0x400112, "<4f"), (0x4000F2, "<3f"))):
        if patch:
            dest = targets[channel]
        else:
            if channel == 2:
                struct.pack_into("<Q", body, 24, len(body))
                desc = len(body) + 12
                body.extend(struct.pack("<HHII", 1, 0xFF01, 1, desc) + bytes(20))
            else:
                desc = transform + 12 + 20 * channel
            times = len(body)
            body.extend(struct.pack(f"<{n}H", *range(n)))
            _pad(body, 4)
            dest = len(body)
            struct.pack_into("<5I", body, desc, code, n, times, dest, 0)
            body.extend(bytes(n * struct.calcsize(fmt)))
        for f in track.frames:
            values = (f.position, f.rotation_xyzw, (f.fov_rad, 0., 0.))[channel]
            struct.pack_into(fmt, body, dest, *values)
            dest += struct.calcsize(fmt)
    _pad(body)
    return body


def encode_mcamlist(template: bytes, tracks) -> bytes:
    """Replace a prefix of named slots with dense tracks, dropping unused slots.

    Accept one CameraTrack or an iterable. Never infer names, add slots or
    resample sparse keys. Input buffers stay unchanged.
    """
    view, table, offsets = _bank(template)
    tracks = (tracks,) if isinstance(tracks, CameraTrack) else tuple(tracks)
    count = len(tracks)
    if not 0 < count < len(offsets):
        raise UnsupportedMcamlistError("Expected one or more available template slots")
    output = bytearray(view[:table + count * 8])
    _pad(output)
    if offsets[0] != (table + 8 * (len(offsets) - 1) + 15) & ~15 or any(
            view[table + 8 * (len(offsets) - 1):offsets[0]]):
        raise UnsupportedMcamlistError("Unexpected motion table padding")
    struct.pack_into("<I", output, 48, count)
    for i, (start, stop) in enumerate(zip(offsets, offsets[1:])):
        motion = view[start:stop]
        info = _read(motion, False)
        if i < count:
            struct.pack_into("<Q", output, table + i * 8, len(output))
            try:
                output.extend(_rewrite(motion, info, tracks[i]))
            except (struct.error, OverflowError) as exc:
                raise McamlistError("Invalid camera frame value") from exc
    struct.pack_into("<Q", output, 24, len(output))
    output.extend(view[offsets[-1]:offsets[-1] + 72 * count])
    decode_mcamlist_tracks(output)
    return bytes(output)
