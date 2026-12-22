"""Optional helpers for puzzles drawn in 3D: perspective camera, lighting, presentation motion.

Nothing in the core depends on this module; 3D puzzle plugins may use it, 2D ones ignore it.
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

from ..core.easing import smoothstep


def rot(axis, ang):
    """Rotation matrix, right-hand rule about `axis` by `ang` radians."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(ang), np.sin(ang)
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


Y_AXIS = np.array([0, 1.0, 0])


class Camera:
    """Pinhole camera looking at the origin from `eye`, y up. Projects into a square box of `box` px."""

    def __init__(self, eye_dir=(0.40, 0.80, 1.0), distance=6.4, focal=1480.0,
                 light=(0.25, 0.9, 0.55), ambient=0.60, diffuse=0.40, specular=18.0):
        d = np.array(eye_dir, dtype=float)
        self.eye = distance * d / np.linalg.norm(d)
        f = -self.eye / np.linalg.norm(self.eye)
        r = np.cross(f, [0, 1, 0])
        r /= np.linalg.norm(r)
        self.f, self.r, self.u = f, r, np.cross(r, f)
        self.focal = focal
        lt = np.array(light, dtype=float)
        self.light = lt / np.linalg.norm(lt)
        self.ambient, self.diffuse, self.specular = ambient, diffuse, specular
        self.eye_dir = self.eye / np.linalg.norm(self.eye)

    def project(self, P, box, ss=1, scale=1.0):
        """scale enlarges the picture (used when the staging brings the puzzle closer)."""
        v = P - self.eye
        x, y, z = v @ self.r, v @ self.u, v @ self.f
        s = self.focal * ss * scale / z
        return np.stack([box * ss / 2 + x * s, box * ss / 2 - y * s], -1)

    def facing(self, normal, point):
        return normal @ (self.eye - point) > 0

    def shade(self, col, n):
        k = self.ambient + self.diffuse * max(0.0, float(n @ self.light))
        h = max(0.0, float(n @ self.eye_dir))
        spec = self.specular * h ** 12
        return tuple(int(min(255, c * k + spec)) for c in col)


def slerp_fn(A, B):
    """f(frac) -> rotation matrix interpolated from A to B."""
    s = Slerp([0, 1], Rot.from_matrix(np.stack([A, B])))
    return lambda f: s([f]).as_matrix()[0]


def intro_sway(t, settle, amplitude_deg=16, speed=1.6):
    """Gentle yaw wobble that dies out by `settle` seconds (used while the title card is up)."""
    sway = np.radians(amplitude_deg) * (1 - smoothstep(t / settle)) * np.sin(t * speed)
    return rot(Y_AXIS, sway)


def outro_spin(u, swing_deg=40, swing_time=1.5, drift_deg_per_s=14):
    """Turn to show the solved puzzle: an eased swing, then a slow continuous drift. u = seconds since start."""
    ang = np.radians(swing_deg) * smoothstep(u / swing_time) * 1 + np.radians(drift_deg_per_s) * max(0, u - swing_time)
    return rot(Y_AXIS, ang)


def spin_pose(cam, spin):
    """Orientation for ViewContext.spin = (yaw, tilt): turned about the vertical, then tipped away from the
    camera so its underside comes into view."""
    yaw, tilt = spin
    return rot(cam.r, -tilt) @ rot(Y_AXIS, yaw)


def held_pose(cam, lift, t, tilt_deg=14.0, sway_deg=2.5):
    """In-hand orientation: tip the puzzle toward the camera as it is picked up, with a slight hand sway.
    lift 0 = resting flat on the mat (identity), 1 = held."""
    if lift <= 0:
        return np.eye(3)
    a = np.radians(sway_deg) * lift
    yaw = a * np.sin(2 * np.pi * 0.41 * t + 0.6)
    pitch = np.radians(tilt_deg) * lift + 0.6 * a * np.sin(2 * np.pi * 0.53 * t)
    return rot(cam.r, pitch) @ rot(Y_AXIS, yaw)
