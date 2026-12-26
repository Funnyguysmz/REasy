"""Synthetic tests for CLIP 54 and MCAM cut checks."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from file_handlers.clip.camera_cuts import check_camera_cuts
from file_handlers.clip.model import Timeline, Node, Property, Key
from file_handlers.mcamlist import CameraFrame, CameraTrack


def prop(name, times, values=None):
    return Property(name=name, keys=[Key(frame=i, value=v) for i, v in
                                     zip(times, values or [None] * len(times), strict=True)])


def sample():
    camera = Node(name="ActorMotionCamera", properties=[
        prop("Resource", [0], ["camera.mcamlist"]), prop("MotionID", [0, 3], [0, 1]),
        prop("Frame", [0, 3, 6], [0., 0., 3.])])
    action = Node(name="TimelineEventCutChangeAction", properties=[prop("requestCutChangeAction", [0, 3])])
    notify = Node(name="TimelineEventCutChangeNotification", properties=[
        prop("MaxCutCount", [0], [1]), prop("onFirstFrame", [0]), prop("onCutChange", [3]),
        prop("onCutEnd", [2]), prop("onLastFrame", [6]), prop("onSomeFramesFromLast", [5])])
    flows = [Timeline(54, total_frame=6, root_order=[notify]),
             Timeline(54, total_frame=6, root_order=[camera, action])]
    frames = tuple(CameraFrame(i, (0., 0., 0.), (0., 0., 0., 1.), 1.) for i in range(4))
    return flows, [CameraTrack(60, frames[:3]), CameraTrack(60, frames)]


def verify(flows, bank):
    return check_camera_cuts(flows, bank, resource="camera.mcamlist", lead_frames=1)


class CameraTests(unittest.TestCase):
    def test_pair(self):
        result = verify(*sample())
        self.assertEqual([(c.motion_id, c.first, c.last) for c in result], [(0, 0, 2), (1, 3, 6)])

    def test_mismatch(self):
        for entry, node, track in [(0, 0, i) for i in range(6)] + [(1, 0, 1), (1, 0, 2), (1, 1, 0)]:
            flows, bank = sample()
            flows[entry].roots[node].properties[track].keys[-1].frame += 1
            with self.subTest(entry=entry, node=node, track=track), self.assertRaises(ValueError):
                verify(flows, bank)
        for prop_id, value in [(0, "other.mcamlist"), (1, 0), (2, 4.)]:
            flows, bank = sample()
            flows[1].roots[0].properties[prop_id].keys[-1].value = value
            with self.assertRaises(ValueError):
                verify(flows, bank)

    def test_invalid_layout(self):
        flows, bank = sample()
        for tracks in [[], bank[:1], [bank[0], replace(bank[1], fps=30)],
                       [bank[0], replace(bank[1], frames=bank[1].frames[::-1])]]:
            with self.assertRaises(ValueError):
                verify(flows, tracks)
        with self.assertRaises(ValueError):
            verify(flows + flows, bank)


if __name__ == "__main__":
    unittest.main()
