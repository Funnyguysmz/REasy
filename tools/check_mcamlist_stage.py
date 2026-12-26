"""Check Stage camera bindings without opening any external resources."""
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QWidget
from check_mcamlist import fixture
from file_handlers.efx.re4r.camera_motion import camera_view, sample_index, view_settings
from file_handlers.efx.re4r.editor import setup
from file_handlers.efx.re4r.native_actor import camera_for
from file_handlers.efx.re4r.screen import Filter
from file_handlers.efx.re4r.stage import Scene
from file_handlers.efx.re4r.studio import Studio
from file_handlers.mcamlist import CameraFrame, decode_mcamlist


def multiply(a, b):
    vec = np.cross(a[:3], b[:3]) + a[:3] * b[3] + b[:3] * a[3]
    return np.r_[vec, a[3] * b[3] - np.dot(a[:3], b[:3])]


def axis(index, angle):
    return np.r_[np.eye(3)[index] * math.sin(angle/2), math.cos(angle/2)]


def projection():
    room = np.array([[0, 0, 1, 2], [0, 1, 0, 3], [-1, 0, 0, 4], [0, 0, 0, 1.]])
    eye = np.array([1., -2., 5.])
    for yaw, pitch, roll in [(0., 0., 0.), (.43, .67, .53), (-1.2, -.7, 1.5),
                             (1.1, math.pi/2, 0), (.4, -math.pi/2, .8)]:
        q = multiply(multiply(axis(1, yaw), axis(0, pitch)), axis(2, roll))
        inverse = q * [-1, -1, -1, 1]
        rotation = np.array([multiply(multiply(q, np.r_[v, 0]), inverse)[:3] for v in np.eye(3)]).T
        key = CameraFrame(0, tuple(eye), tuple(q), math.pi/2)
        for transform in (None, room):
            view = SimpleNamespace(**view_settings(key, 640, 360, transform))
            angles = (math.cos(view.yaw), math.sin(view.yaw), math.cos(view.pitch), math.sin(view.pitch))
            camera, focal = camera_for(view, 640, 360, angles)
            assert abs(focal - 320) < 1e-5
            target = np.eye(4)
            target[:3, :3] = rotation
            target[:3, 3] = eye
            if transform is not None:
                target = transform @ target
            assert np.allclose(camera.view, np.linalg.inv(target)[:3], atol=1e-6)


def main():
    app = setup()
    projection()
    track = decode_mcamlist(fixture())
    assert [sample_index(track, i) for i in (0, 1, 2, 3, 4, 5, 6, 300)] == [0, 0, 0, 1, 1, 2, 2, 2]
    assert sample_index(track, 0, 2) == 2
    sim = SimpleNamespace(driver=None, skipped={}, layers={}, arc=False, frames=[[]]*7,
                          strips=[{}]*7, event_positions={}, meshes=[], ground_y=None)
    scene = Scene(sim, "empty")
    before = scene.image(0, 640, 360)

    class Panel(QWidget):
        screen = Filter()
        native_room = calibrated = camera_world = True
        reference_grade = free_efx = supersample = False
        camera_track = camera_frame = None

        def options(self):
            scene.camera_track = self.camera_track
            scene.camera_frame = self.camera_frame
            scene.camera_world = self.camera_world

    panel = Panel()
    panel.cv = QWidget(panel)
    panel.cv.scene = scene
    window = Studio(panel)
    window.tabs.setCurrentIndex(3)
    with patch("PySide6.QtWidgets.QFileDialog.getOpenFileName", return_value=("synthetic", "")):
        with patch("pathlib.Path.read_bytes", return_value=bytes(fixture())):
            window.load_camera()
        assert scene.camera_track == track and scene.camera_frame is None
        with patch("pathlib.Path.read_bytes", return_value=b"x"):
            window.load_camera()
        assert scene.camera_track == track
    first = scene.image(0, 640, 360)
    second = scene.image(3, 640, 360)
    assert first != second and first != before
    window.cam_frame.setValue(1)
    assert scene.image(0, 640, 360) == second
    window.cam_frame.setValue(-1)
    assert scene.image(0, 640, 360) == first
    window.set_camera(None)
    assert scene.image(0, 640, 360) == before
    scene.camera_track = track
    scene.match_camera = True
    try:
        with camera_view(scene, 4, 640, 360):
            assert scene.reverse and not scene.match_camera
            raise ArithmeticError
    except ArithmeticError:
        pass
    assert not scene.reverse and scene.match_camera
    print("PASS camera import, timeline, manual frame, view restoration and native projection")


if __name__ == "__main__":
    main()
