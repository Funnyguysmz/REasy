"""Read-only pairing of sequential RE4 CLIP 54 cuts with dense camera slots."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from file_handlers.mcamlist import CameraTrack
from .model import Timeline, walk_nodes, walk_properties


@dataclass(frozen=True, slots=True)
class CameraCut:
    motion_id: int
    first: int
    last: int  # inclusive
    fps: int


def check_camera_cuts(timelines: Iterable[Timeline], tracks: Iterable[CameraTrack],
                      *, resource: str, lead_frames: int | None = None) -> tuple[CameraCut, ...]:
    """Validate one controller and a matching notification sequence across timelines.

    This strict profile plays slots 0..N-1 once, from local frame zero, with a
    final Frame key at the last sample. No loops, held cuts, retiming, sparse
    keys or parallel controllers. The resource name is the path stored in CLIP.
    No bank, key, event or game state is changed.
    """
    entries = tuple(timelines)
    bank = tuple(tracks)
    if len({id(t) for t in entries}) != len(entries):
        raise ValueError("Duplicated timeline")
    if not bank or not entries or any(t.version != 54 for t in entries):
        raise ValueError("Expected CLIP 54 timelines and a nonempty camera list")
    if not isinstance(resource, str) or not resource.lower().endswith(".mcamlist"):
        raise ValueError("Expected a camera resource path without the extension number")
    nodes = list(walk_nodes([root for t in entries for root in t.roots]))

    def by_name(name):
        found = [n for n in nodes if n.name == name]
        if len(found) != 1:
            raise ValueError(f"Expected one {name}, found {len(found)}")
        return found[0]

    def check(node, name, times, values=None):
        props = [p for p in walk_properties(node.properties) if p.name == name]
        if len(props) != 1:
            raise ValueError(f"Missing or ambiguous {node.name}.{name}")
        prop = props[0]
        if prop.extra_keys or [k.frame for k in prop.keys] != times:
            raise ValueError(f"{node.name}.{name} key frames disagree with camera slots")
        if values is not None and [k.value for k in prop.keys] != values:
            raise ValueError(f"{node.name}.{name} values disagree with camera slots")

    cuts = []
    cursor = 0
    for i, track in enumerate(bank):
        if (not isinstance(track, CameraTrack) or not track.frames or
                not isinstance(track.fps, int) or track.fps <= 0 or track.fps != bank[0].fps or
                any(key.frame != j for j, key in enumerate(track.frames))):
            raise ValueError(f"Expected consecutive samples at a shared frame rate in slot {i}")
        cuts.append(CameraCut(i, cursor, cursor + len(track.frames) - 1, track.fps))
        cursor += len(track.frames)
    starts = [cut.first for cut in cuts]
    end = cuts[-1].last
    if starts[-1] == end or any(t.total_frame != end for t in entries):
        raise ValueError("Expected a distinct final key and matching timeline durations")
    camera = by_name("ActorMotionCamera")
    action = by_name("TimelineEventCutChangeAction")
    notify = by_name("TimelineEventCutChangeNotification")
    check(camera, "Resource", [0], [resource])
    check(camera, "MotionID", starts, list(range(len(cuts))))
    check(camera, "Frame", starts + [end], [0] * len(cuts) + [end - starts[-1]])
    check(action, "requestCutChangeAction", starts)
    check(notify, "MaxCutCount", [0], [len(cuts) - 1])
    check(notify, "onFirstFrame", [0])
    check(notify, "onCutChange", starts[1:])
    check(notify, "onCutEnd", [c.last for c in cuts[:-1]])
    check(notify, "onLastFrame", [end])
    if lead_frames is not None:
        if type(lead_frames) is not int or not 0 <= lead_frames <= end:
            raise ValueError("Invalid end notification lead")
        check(notify, "onSomeFramesFromLast", [end - lead_frames])
    return tuple(cuts)
