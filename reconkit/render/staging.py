"""Staging: the puzzle as a physical object on a mat in front of a timer.

Puzzle-agnostic presentation layer between the Timeline and the Compositor. It answers, for any
time t, where the puzzle is (resting on the mat or lifted in the solver's hands), how big it
looks, where its contact shadow is, and how far the camera has pushed in.

The standard choreography (just `[staging] enabled = true`) follows a real attempt:
  intro      resting on the mat behind the timer
  scramble   picked up, held while scrambling, spun to show every side, put back down
             already turned to the solving grip (the inspection rotations play on the way down)
  solve      picked up as the timer starts with the first turn starting while it is still on the way up; dropped as the last turn lands, so the timer stops mid-drop
  outro      resting on the mat; the camera pulls back out

The timing this needs comes from StagingConfig.timeline_defaults(); a project's [timeline] still wins.
`seamless = false` with `scramble_spin_time = 0` is the older choreography: picked up before the timer
starts, dropped after it stops, all pauses set by hand in [timeline].

Plugins receive the lift amount through ViewContext.lift (0 = resting, 1 = held) and may add their
own in-hand presentation (e.g. a 3D puzzle tilting toward the camera). Puzzles that ignore it still
move and scale correctly because the compositor places the image.
"""
import os
from dataclasses import dataclass, fields
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial.transform import Rotation as Rot, Slerp

from ..core.easing import smoothstep


SPIN_SHARE = 0.85     # the put-down starts at this share of the spin, as it settles, so the two run together
FIRST_TURN_AT = 0.55  # the first turn starts at this share of the solve pick-up: about 80% of the way up and still
                      # moving. Full height is at 0.71, but the lift slows down before that and would look like a pause


@dataclass
class StagingConfig:
    enabled: bool = False
    # where the puzzle image is centred / how big it is, in frame pixels (scale 1 = Layout.puzzle_box)
    rest_center: tuple = (540, 1440)
    rest_scale: float = 0.70
    held_center: tuple = (540, 1050)
    held_scale: float = 1.0
    solve_center: tuple = (540, 1140)  # held position during the solve (the solve card is taller)
    contact_y: float = 0.215         # contact point below the image centre, as a share of the drawn size
    # choreography (seconds)
    lift_time: float = 0.55
    place_time: float = 0.50
    solve_pick_lead: Optional[float] = None  # the solve pickup starts this long before the timer; None = timed
                                             # for the first turn (seamless) or the inspection rotation (0 = the timer starts at lift-off)
    seamless: bool = True            # no pause between pick-up and first turn, or last turn and drop
    place_after_scramble: float = 0.10
    scramble_spin_time: float = 1.9  # show every side of the scrambled puzzle before putting it down (0 = off)
    scramble_spin_tilt_deg: float = 90.0  # how far it tips over during the spin, to show the bottom
    motion: str = ""                 # file with measured in-hand motion while the timer runs, e.g. a blindfolded memo:
                                     # rows of "seconds rx ry rz dx dy" (see projects/cube3_bld_wr_1156/assets)
    motion_lead: float = 0.16        # ease into its first row over this long
    motion_shift: tuple = (0.40, 0.15)   # how much of the measured sideways / up-down movement to show (the card is just above)
    motion_mirror: bool = True       # filmed from across the table, so left and right are swapped for our view
    # scramble cover: put over the puzzle after the scramble, swept off to the right as the timer starts
    cover: bool = False
    cover_color: tuple = (243, 176, 190)
    cover_on_time: float = 0.45
    cover_off_at: float = 0.13       # seconds on the timer when it starts to lift
    cover_off_time: float = 0.32     # until it is out of the picture
    drop_overlap: float = 0.03       # seamless: let go this long before the last turn has fully landed
    place_after_solve: float = 0.03  # not seamless: timer stop -> put-down
    drop_after_solve: bool = True    # finish with a quick drop + small bounce instead of a gentle put-down
    drop_time: float = 0.20
    bounce_time: float = 0.13
    bounce: float = 0.05             # bounce height as a share of the full lift
    # gentle in-hand motion
    bob_px: float = 7.0
    bob_hz: float = 0.55
    # camera push-in for the solve
    solve_zoom: float = 1.10
    zoom_anchor: tuple = (540, 1900)
    zoom_in_time: float = 1.2
    zoom_out_time: float = 1.2
    # timer lying on the mat
    timer_3d: bool = True
    timer_width: float = 1120.0      # on-screen width of the timer's front edge at zoom 1
    timer_front_y: float = 1880.0    # screen y of the timer's front edge at zoom 1
    timer_tilt_deg: float = 46.0     # angle between the mat and the view direction
    timer_distance: float = 2.0      # camera distance in timer widths (smaller = stronger perspective)
    timer_thickness: float = 36.0    # height of the timer body, in timer-art pixels
    shadow_alpha: int = 150

    @classmethod
    def from_dict(cls, d: Optional[dict]):
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown [staging] keys: {sorted(unknown)}")
        for k in ("rest_center", "held_center", "solve_center", "zoom_anchor", "motion_shift", "cover_color"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def timeline_defaults(self) -> dict:
        """[timeline] values the choreography needs; the project's own [timeline] overrides them."""
        if not self.enabled:
            return {}
        out = {}
        if self.scramble_spin_time:
            out["scramble_hold"] = SPIN_SHARE * self.scramble_spin_time
        if self.seamless:
            out.update(
                pre_inspection=1.1, inspection_lead=0.85,         # a beat resting on the mat before the solve
                inspection_after=self.place_after_scramble + SPIN_SHARE * self.scramble_spin_time,
                inspection_window=0.8 * self.place_time,          # rests in the solving grip, as in a real attempt
                solve_lead=0.32, solve_tail=0.10,                 # typical; measure them from the solve video if you can
                outro_start=2.7, outro_end=7.7, end=7.9)          # room for the drop before the callout
        return out


@dataclass
class Pose:
    lift: float          # 0 resting .. 1 held
    center: tuple        # image centre in frame pixels (after camera zoom)
    scale: float         # image scale relative to Layout.puzzle_box (after camera zoom)
    zoom: float          # camera push-in factor (1 = none)
    contact: tuple       # mat point under the puzzle, frame pixels
    shadow: float        # contact-shadow strength 0..1
    shadow_scale: float  # contact-shadow size multiplier


def _ramp(t, a, b):
    if b <= a:
        return 1.0 if t >= a else 0.0
    return smoothstep((t - a) / (b - a))


class Stage:
    def __init__(self, cfg: StagingConfig, timeline, base_dir="."):
        self.cfg = c = cfg
        m = timeline.marks
        insp = [e for e in timeline.events if e.phase == "inspection"]
        solve = [e for e in timeline.events if e.phase == "solve"]
        if c.seamless and solve:
            solve_pick = solve[0].t0 - FIRST_TURN_AT * c.lift_time
            put_down = solve[-1].a1 - c.drop_overlap
        else:
            solve_pick = insp[0].a0 - 0.1 if insp else m["solve_start"] - c.lift_time
            put_down = m["solve_end"] + c.place_after_solve
        if c.solve_pick_lead is not None:
            solve_pick = m["solve_start"] - c.solve_pick_lead
        self.spin_start = m["scr_end"] + c.place_after_scramble
        place = self.spin_start + SPIN_SHARE * c.scramble_spin_time
        # (start, end, direction) segments of the lift curve
        self.segments = [
            (m["scr_start"] - c.lift_time, m["scr_start"], +1),
            (place, place + c.place_time, -1),
            (solve_pick, solve_pick + c.lift_time, +1),
            (put_down, put_down + (c.drop_time if c.drop_after_solve else c.place_time), -1),
        ]
        self.solve_pick = solve_pick
        self.motion = self._load_motion(os.path.join(base_dir, c.motion), m["solve_start"]) if c.motion else None
        self.cover_on = self.segments[1][1] + 0.05
        self.cover_off = m["solve_start"] + c.cover_off_at
        self.zoom_in = (m["card_switch"], m["card_switch"] + c.zoom_in_time)
        self.zoom_out = (m["outro_start"] - 0.2, m["outro_start"] - 0.2 + c.zoom_out_time)

    def dropping(self, t):
        return self.cfg.drop_after_solve and t >= self.segments[-1][0]

    def lift(self, t):
        if self.dropping(t):
            c = self.cfg
            a, b, _ = self.segments[-1]
            if t < b:
                return 1.0 - ((t - a) / (b - a)) ** 2          # free fall: accelerates until it hits
            u = (t - b) / c.bounce_time
            return c.bounce * 4 * u * (1 - u) if u < 1 else 0.0
        v = 0.0
        for a, b, d in self.segments:
            if t >= a:
                v = _ramp(t, a, b) if d > 0 else 1.0 - _ramp(t, a, b)
        return v

    def spin(self, t):
        """(yaw, tilt) in radians while the scrambled puzzle is shown off, else None. One full turn, tipping
        over and back on the way, so every side faces the camera and it ends as it started."""
        c = self.cfg
        if not c.scramble_spin_time or not self.spin_start < t < self.spin_start + c.scramble_spin_time:
            return None
        u = (t - self.spin_start) / c.scramble_spin_time
        # this tilt shape gives every face of both a cube and a megaminx a good look (tests/test_staging.py)
        tip = np.sin(np.pi * u ** 1.16) ** 3
        return 2 * np.pi * smoothstep(u), np.radians(c.scramble_spin_tilt_deg) * tip

    def solve_view(self, t):
        """0 up to the end of the scramble, 1 from the moment the puzzle rests in the solving grip."""
        return _ramp(t, *self.segments[1][:2])

    def _load_motion(self, path, t0):
        d = np.loadtxt(path, comments="#")
        rest = np.zeros(d.shape[1])
        first, last = rest.copy(), rest.copy()
        first[0], last[0] = d[0, 0] - self.cfg.motion_lead, d[-1, 0] + 0.04    # starts and ends in the normal grip
        d = np.vstack([first, d, last])
        return t0 + d[:, 0], Slerp(t0 + d[:, 0], Rot.from_rotvec(np.radians(d[:, 1:4]))), d[:, 4:6] / 100

    def hand(self, t):
        """(rotation, (right, up) shift in half edge lengths) from the measured motion, or (None, (0, 0))."""
        if self.motion is None or not self.motion[0][0] < t < self.motion[0][-1]:
            return None, (0.0, 0.0)
        ts, turn, shift = self.motion
        dx, dy = (np.interp(t, ts, shift[:, i]) * self.cfg.motion_shift[i] for i in (0, 1))
        return turn([t]).as_matrix()[0], (-dx if self.cfg.motion_mirror else dx, dy)

    def cover(self, t):
        """(x, y, tilt, near) of the scramble cover, x / y in cover widths from its place over the puzzle, near 1 =
        standing on the mat; None = out of the picture."""
        c = self.cfg
        if not c.cover or t < self.cover_on or t > self.cover_off + c.cover_off_time:
            return None
        if t < self.cover_off:                               # comes in from the right, then down over the puzzle
            u = min(1.0, (t - self.cover_on) / c.cover_on_time)
            away = (1 - u) ** 2
            return 2.3 * away * (1 - u) ** 0.3, 1.15 * np.sin(np.pi / 2 * min(1.0, 2.2 * (1 - u))) * (1 - u) ** 0.35, 0.18 * away, u ** 4
        u = (t - self.cover_off) / c.cover_off_time          # up first, to clear the puzzle, then away to the right
        return 2.6 * u ** 1.9, 1.15 * np.sin(np.pi / 2 * min(1.0, u * 1.5)), 0.32 * u, max(0.0, 1 - 2.5 * u)

    def zoom(self, t):
        z = _ramp(t, *self.zoom_in) * (1.0 - _ramp(t, *self.zoom_out))
        return 1.0 + (self.cfg.solve_zoom - 1.0) * z

    @property
    def landed(self):
        """When the solved puzzle is back on the mat."""
        return self.segments[-1][1] + (self.cfg.bounce_time if self.cfg.drop_after_solve else 0.0)

    def cues(self):
        """[(time, "pickup" | "place" | "drop" | "bounce")] for the audio track."""
        out = [(a, "pickup") if d > 0 else (b - 0.06, "place") for a, b, d in self.segments]
        if self.cfg.drop_after_solve:
            hit = self.segments[-1][1]
            out[-1:] = [(hit, "drop"), (hit + self.cfg.bounce_time, "bounce")]
        if self.cfg.cover:
            out += [(self.cover_on + self.cfg.cover_on_time - 0.03, "cover"), (self.cover_off, "pickup")]
        return out

    def apply_zoom(self, z, x, y):
        ax, ay = self.cfg.zoom_anchor
        return ax + (x - ax) * z, ay + (y - ay) * z

    def pose(self, t, box) -> Pose:
        c = self.cfg
        u = self.lift(t)
        # a pickup travels in a slight arc: it rises first, then comes toward the camera
        rise = smoothstep(min(1.0, u * 1.25))
        grow = smoothstep(max(0.0, (u - 0.15) / 0.85))
        if self.dropping(t):
            rise = grow = u                      # no easing, so the fall keeps its speed into the mat
        hx, hy = c.held_center if t < self.solve_pick else c.solve_center
        cx = c.rest_center[0] + (hx - c.rest_center[0]) * rise
        cy = c.rest_center[1] + (hy - c.rest_center[1]) * rise
        s = c.rest_scale + (c.held_scale - c.rest_scale) * grow
        held = smoothstep(u)
        cy += c.bob_px * held * np.sin(2 * np.pi * c.bob_hz * t)
        cx += 0.5 * c.bob_px * held * np.sin(2 * np.pi * c.bob_hz * 0.63 * t + 1.1)
        sx, sy = self.hand(t)[1]
        cx, cy = cx + 0.2 * box * sx * held, cy - 0.2 * box * sy * held     # half an edge is about 0.2 of the box
        z = self.zoom(t)
        cx, cy = self.apply_zoom(z, cx, cy)
        rx, ry = c.rest_center
        contact = self.apply_zoom(z, rx, ry + c.contact_y * box * c.rest_scale)
        return Pose(lift=u, center=(cx, cy), scale=s * z, zoom=z, contact=contact,
                    shadow=1.0 - 0.75 * held, shadow_scale=1.0 + 0.5 * held)


def contact_shadow(width, height, color, alpha):
    """Soft elliptical shadow sprite, centred."""
    W, H = int(width * 1.8), int(height * 3.2)
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).ellipse([(W - width) / 2, (H - height) / 2, (W + width) / 2, (H + height) / 2], fill=alpha)
    im = im.filter(ImageFilter.GaussianBlur(height * 0.45))
    out = Image.new("RGBA", (W, H), color + (0,))
    out.putalpha(im)
    return out
