"""Opt-in packet windows for streamed WEM Opus in version 140 banks.

This helper does not change the default BNK writer or touch a PCK. Supply full
old and new WEMs for the same locale and rebuild the PCK with pck_codec.
Only use this policy for banks known to count whole packets from the WEM start.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import struct

from tools.riff_metadata import _read_chunks
from .bnk_parser import _split_chunk_records, parse_bnk, rewrite_soundbank


@dataclass(frozen=True, slots=True)
class _Layout:
    fmt: bytes
    channels: int
    sizes: tuple[int, ...]
    start: int

    def window(self, packets: int) -> int:
        if type(packets) is not int or packets < 1:
            raise ValueError("Expected a positive whole packet count")
        return self.start + sum(self.sizes[:packets])


def _layout(wem: bytes) -> _Layout:
    chunks = _read_chunks(wem)
    if [c.chunk_id for c in chunks] != [b"fmt ", b"seek", b"data"]:
        raise ValueError("Expected a complete fmt / seek / data WEM")
    fmt, seek, data = (c.payload for c in chunks)
    if len(fmt) != 36 or struct.unpack_from("<I", wem, 4)[0] != len(wem) - 8:
        raise ValueError("Unsupported WEM format or RIFF length")
    tag, channels, rate = struct.unpack_from("<HHI", fmt)
    samples, count, skip, version, mapping = struct.unpack_from("<IIHBB", fmt, 24)
    if (tag, rate, skip, version, mapping) != (0x3041, 48000, 312, 1, 0) or channels not in (1, 2):
        raise ValueError("Expected mono or stereo WEM Opus at 48 kHz with a 312-sample delay")
    if fmt[16:20] != struct.pack("<HH", 16, 960) or fmt[20] != channels:
        raise ValueError("Expected the 20 ms WEM Opus extension")
    if not samples or count != (samples + skip + 959) // 960 or len(seek) != 2 * count:
        raise ValueError("Inconsistent frame count or seek table")
    start = 12 + 3 * 8 + len(fmt) + len(seek)
    sizes = tuple(n for n, in struct.iter_unpack("<H", seek))
    if not all(sizes) or sum(sizes) != len(data) or start + len(data) != len(wem):
        raise ValueError("Invalid packet size, payload length or trailing data")
    return _Layout(fmt, channels, sizes, start)


def opus_prefetch_size(wem: bytes, packet_count: int = 6) -> int:
    """Count the full header, seek table and up to packet_count whole packets."""
    return _layout(wem).window(packet_count)


def replace_mono_opus_packets(
    template: bytes, packets: Sequence[bytes], sample_count: int,
) -> bytes:
    """Wrap already encoded mono packets in a compatible WEM template.

    The caller encodes 48 kHz PCM in 960-sample blocks, allowing 312 samples
    for delay and padding the final block. Pass the original PCM sample count.
    This checks the one-frame, 20 ms TOC subset, not the compressed payload.
    """
    layout = _layout(template)
    if layout.channels != 1 or type(sample_count) is not int or not 0 < sample_count <= 0xFFFFFFFF:
        raise ValueError("Expected a mono template and positive uint32 sample count")
    if len(packets) != (sample_count + 312 + 959) // 960:
        raise ValueError("Packet count must include encoder delay and end padding")
    sizes = bytearray()
    for p in packets:
        if not isinstance(p, bytes) or not 1 <= len(p) <= 1276 or p[0] not in (0x68, 0x78, 0xD8, 0xF8):
            raise ValueError("Unsupported packet size or mono Opus TOC")
        sizes.extend(struct.pack("<H", len(p)))
    body = b"".join(packets)
    if (sample_count == struct.unpack_from("<I", layout.fmt, 24)[0]
            and sizes == template[64:layout.start - 8] and body == template[layout.start:]):
        return bytes(template)  # Keep the author's byte-rate estimate on a no-op.
    if 64 + len(sizes) + len(body) > 0xFFFFFFFF:
        raise ValueError("WEM exceeds RIFF length limit")
    out = bytearray(template[:60])
    out.extend(struct.pack("<I", len(sizes)))
    out.extend(sizes)
    out.extend(struct.pack("<4sI", b"data", len(body)))
    out.extend(body)
    struct.pack_into("<I", out, 4, len(out) - 8)
    struct.pack_into("<I", out, 28, round(len(body) * 50 / len(packets)))
    struct.pack_into("<II", out, 44, sample_count, len(packets))
    return bytes(out)


def rewrite_opus_prefetch(
    bank: bytes,
    originals: Mapping[int, bytes],
    replacements: Mapping[int, bytes],
    *,
    packet_count: int = 6,
    allow_shared: bool = False,
) -> tuple[bytes, dict[int, tuple[int, int]]]:
    """Update selected streamed Sound lengths. Return bank and old/new sizes by Source ID.

    A replacement must identify one type-2 stream in a Sound object. For
    shared media pass allow_shared=True to update all matching references.
    Ambiguous IDs, incompatible WEMs, unsupported banks and stale windows fail
    before serialization. The original inputs are never modified.
    """
    if not replacements:
        return bytes(bank), {}
    windows = {}
    for key, replacement in replacements.items():
        if type(key) is not int or not 0 < key <= 0xFFFFFFFF or key not in originals:
            raise ValueError(f"Missing original WEM or invalid Source ID {key!r}")
        old, new = _layout(originals[key]), _layout(replacement)
        if old.fmt[:8] != new.fmt[:8] or old.fmt[12:24] != new.fmt[12:24]:
            raise ValueError(f"Incompatible WEM format for Source ID {key}")
        windows[key] = old.window(packet_count), new.window(packet_count)
    chunks, tail = _split_chunk_records(bank)
    names = [c.chunk_id for c in chunks]
    if (tail or names[:1] != [b"BKHD"] or names.count(b"BKHD") != 1
            or names.count(b"HIRC") != 1 or {b"DIDX", b"DATA"}.intersection(names)):
        raise ValueError("Expected one complete, streamed-only BKHD/HIRC bank")
    parsed = parse_bnk(bank)
    if parsed.bank_version != 140 or parsed.warnings or parsed.hirc_trailing:
        raise ValueError("Expected a clean version 140 bank")
    hirc_index = names.index(b"HIRC")
    start = sum(8 + len(c.payload) for c in chunks[:hirc_index]) + 8
    hirc = bytearray(chunks[hirc_index].payload)
    seen = set()
    for obj in parsed.objects:
        if obj.type_id in (2, 11) and (not obj.structure or not obj.structure.complete):
            raise ValueError(f"Incomplete source object {obj.object_id}")
        for source in obj.sources:
            key = source.source_id
            if key not in windows:
                continue
            if ((key in seen and not allow_shared) or obj.type_id != 2 or source.stream_type != 2
                    or source.plugin_id != 0x00140001):
                raise ValueError(f"Ambiguous or unsupported Sound source {key}")
            before, after = windows[key]
            if source.in_memory_size != before:
                raise ValueError(f"Unexpected original prefetch size for Source ID {key}")
            offset = obj.payload_offset + source.payload_offset
            if struct.unpack_from("<II", hirc, offset) != (key, before):
                raise ValueError("Unexpected Source ID or length offset")
            struct.pack_into("<I", hirc, offset + 4, after)
            seen.add(key)
    if missing := windows.keys() - seen:
        raise ValueError(f"Missing Source IDs {sorted(missing)}")
    out = rewrite_soundbank(bank, {}, hirc_payload=bytes(hirc), hirc_source_renames={})
    if out != bank[:start] + bytes(hirc) + bank[start + len(hirc):]:
        raise ValueError("Unexpected change outside requested prefetch sizes")
    reread = parse_bnk(out)
    sizes = [(o.object_id, s.source_id, s.in_memory_size)
             for o in reread.objects for s in o.sources if s.source_id in windows]
    expected = [(o.object_id, s.source_id, windows[s.source_id][1])
                for o in parsed.objects for s in o.sources if s.source_id in windows]
    if reread.warnings or sizes != expected:
        raise ValueError("Prefetch size verification failed")
    return out, windows
