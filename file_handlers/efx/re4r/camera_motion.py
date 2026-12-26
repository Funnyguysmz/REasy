"""Adapt a decoded camera to Stage's existing native and CPU camera model."""
from contextlib import contextmanager
import math

import numpy as np


def sample_index(track, tick, manual=None):
    # Changing transport speed must not retime an effect relative to its camera.
    index = int(tick * track.fps // 60) if manual is None else int(manual)
    return max(0, min(index, len(track.frames) - 1))


def view_settings(key, width, height, world_to_stage=None):
    """Convert a camera looking along local -Z to Stage's orbit parameters."""
    x, y, z, w = key.rotation_xyzw
    k = 2.0 / (x*x + y*y + z*z + w*w)
    rotation = np.array([
        [1-k*(y*y+z*z), k*(x*y-w*z), k*(x*z+w*y)],
        [k*(x*y+w*z), 1-k*(x*x+z*z), k*(y*z-w*x)],
        [k*(x*z-w*y), k*(y*z+w*x), 1-k*(x*x+y*y)],
    ])
    eye = np.array(key.position, dtype=float)
    if world_to_stage is not None:
        eye = world_to_stage[:3, :3] @ eye + world_to_stage[:3, 3]
        rotation = world_to_stage[:3, :3] @ rotation
    view = rotation.T
    cp = math.hypot(view[2, 0], view[2, 2])
    pitch = math.atan2(view[2, 1], cp)
    if cp > 1e-9:
        yaw = math.atan2(-view[2, 0], view[2, 2])
        roll = math.atan2(-view[0, 1], view[1, 1])
    else:
        yaw = 0.0
        roll = math.atan2(view[1, 0], view[0, 0])
    # Stage's eye is 3.6 * span behind the orbit centre. A short pivot
    # distance keeps its CPU near clamp at 0.025 m, like the D3D camera.
    distance = .025 / .18
    pivot = eye - distance * view[2]
    focal = .5 * width / math.tan(.5 * key.fov_rad)
    return dict(yaw=yaw, pitch=pitch, roll=roll, reverse=True, dx=0., dy=0.,
                span=distance / 3.6, zoom=focal / (3.6 * min(height, .77 * width)),
                pivot_x=float(pivot[0]), center=float(pivot[1]), pivot_z=float(pivot[2]),
                match_camera=False, follow_hip=False)


@contextmanager
def camera_view(scene, tick, width, height):
    track = scene.camera_track
    key = track.frames[sample_index(track, tick, scene.camera_frame)]
    transform = None
    if scene.camera_world and scene.sim.driver:
        from .location import room_code, room_to_actor
        if room_code(scene):
            transform = room_to_actor(scene, 0)
    values = view_settings(key, width, height, transform)
    previous = {name: getattr(scene, name) for name in values}
    try:
        vars(scene).update(values)
        yield
    finally:
        vars(scene).update(previous)
