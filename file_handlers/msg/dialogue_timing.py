"""Strict, read-only RE4 dialogue attributes, with optional audio duration checks."""
from dataclasses import dataclass
import math
import re

_NUM = r"[0-9]+(?:\.[0-9]+)?"
_WINDOW = re.compile(rf"<MESTIME\s+({_NUM})\s*,\s*({_NUM})>")
_STARTS = re.compile(rf"<VOTIME\s+({_NUM}(?:\s+{_NUM})*)>")
_END = re.compile(rf"<CONVEND\s+({_NUM})>")


@dataclass(frozen=True, slots=True)
class DialogueTiming:
    """Times are in seconds. Media offsets are independent of subtitle windows."""

    subtitles: tuple[tuple[float, float], ...]
    voices: tuple[float, ...]
    end: float

    def overruns(self, durations, *, tolerance: float = 0.) -> tuple[int, ...]:
        """Return zero-based indices ending after CONVEND, using one duration per VOTIME.

        Pass WemMetadata.duration_seconds from sound.bnk_parser for each resolved
        source. No branch selection, audio decoding or subtitle retiming is implied.
        """
        durations = tuple(durations)
        if len(durations) != len(self.voices):
            raise ValueError("Expected one resolved duration per voice")
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Invalid tolerance")
        if any(d is None or not math.isfinite(d) or d < 0 for d in durations):
            raise ValueError("Expected finite, non-negative audio durations")
        return tuple(i for i, (s, d) in enumerate(zip(self.voices, durations))
                     if s + d > self.end + tolerance)


def parse_dialogue_timing(attribute: str) -> DialogueTiming:
    """Require ordered MESTIME lines, one VOTIME list and a final CONVEND line.

    Pass one complete attribute, not the displayed dialogue text. Unknown
    commands and layouts are rejected. Multiple subtitle windows may share audio.
    """
    lines = [s.strip() for s in attribute.splitlines() if s.strip()]
    if len(lines) < 3:
        raise ValueError("Incomplete dialogue attribute")
    offsets, ending = _STARTS.fullmatch(lines[-2]), _END.fullmatch(lines[-1])
    if not offsets or not ending:
        raise ValueError("Expected VOTIME and CONVEND")
    end = float(ending[1])
    voices = tuple(map(float, offsets[1].split()))
    if not math.isfinite(end) or not 0 < end or voices[-1] > end or tuple(sorted(voices)) != voices:
        raise ValueError("Invalid voice sequence or end time")
    windows = []
    for line in lines[:-2]:
        match = _WINDOW.fullmatch(line)
        if not match:
            raise ValueError("Expected MESTIME")
        start, stop = map(float, match.groups())
        if not 0 <= start < stop <= end or (windows and start < windows[-1][0]):
            raise ValueError("Invalid subtitle window")
        windows.append((start, stop))
    return DialogueTiming(tuple(windows), voices, end)
