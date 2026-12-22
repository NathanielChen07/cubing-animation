"""Frame compositor: background + puzzle (drawn by the plugin) + overlays + timer.

This is the only place that knows the screen layout. Everything puzzle-specific arrives
through Puzzle.render; everything solve-specific through the Timeline and Reconstruction.
"""
from dataclasses import dataclass, fields

from PIL import Image

from ..core.easing import fade, pop_scale
from ..core.puzzle import ViewContext
from .blindfold import Blindfold
from .cards import ScrambleCard, SolveCard
from .cover import Cover, motion_blur
from .draw import gradient_background, paste_clipped, paste_scaled, with_alpha
from .staging import contact_shadow
from .timers import make_timer
from .timers.mat3d import MatTimer
from .titles import TitleCards, make_banner, make_callout


@dataclass
class Layout:
    width: int = 1080
    height: int = 1920
    fps: int = 30
    puzzle_box: int = 900              # square the puzzle is drawn into
    puzzle_center: tuple = (540, 1050)
    supersample: int = 2
    floor_shadow: bool = True
    card_x: int = 72
    card_w: int = 936
    card_y: int = 226
    title_y: int = 236
    timer_y: int = 1600

    @classmethod
    def from_dict(cls, d=None):
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown [layout] keys: {sorted(unknown)}")
        for k in ("puzzle_center",):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


class Compositor:
    def __init__(self, project):
        self.p = p = project
        L, th, tl = p.layout, p.theme, p.timeline
        self.L, self.th, self.tl = L, th, tl
        pcx, pcy = L.puzzle_center
        st = p.staging
        self.stage = p.stage
        floor = L.floor_shadow and self.stage is None        # staging draws its own moving shadow
        self.bg = gradient_background(L.width, L.height, th,
                                      shadow_center=(pcx, pcy + 290) if floor else None).convert("RGBA")
        ov = p.overlays
        self.titles = TitleCards(L.width, th, ov.title, ov.badge, p.stats_values())
        self.callout = make_callout(th, ov.callout) if ov.callout and ov.callout.title else None
        self.banner = make_banner(th, ov.banner, L.width) if ov.banner else None
        self.scramble_card = ScrambleCard(tl, th, L.card_w, ov.scramble_card)
        self.solve_card = SolveCard(tl, th, L.card_w, ov.solve_card, p.step_view)
        if self.stage is not None and st.timer_3d:
            flat = make_timer(ov.timer, th, decimals=ov.timer_decimals, shadow=False)
            self.timer = MatTimer(flat, st, th)
        else:
            self.timer = make_timer(ov.timer, th, decimals=ov.timer_decimals)
        tw, _ = self.timer.size
        self.timer_pos = ((L.width - tw) // 2, L.timer_y)
        if self.stage is not None:
            cube = L.puzzle_box * st.rest_scale * 0.62
            self.contact = contact_shadow(cube, cube * 0.40, tuple(th.bg_shadow), 235)
            self.blindfold = Blindfold(ov.blindfold, L.width, tl.marks) if ov.blindfold else None
            self.cover = None
            if st.cover:                                      # needs a 3D puzzle; it stands there in the solving view
                pz = p.puzzle
                cam = pz.camera_at(1.0) if hasattr(pz, "camera_at") else pz.renderer.cam
                self.cover = Cover(cam, st.cover_color)

    def render_frame(self, fi):
        L, tl, m = self.L, self.tl, self.tl.marks
        t = fi / L.fps
        frame = self.bg.copy()
        fr = tl.frame_at(t)
        if self.stage is None:
            view = ViewContext(t=t, phase=fr.phase, marks=m, size=(L.puzzle_box, L.puzzle_box), supersample=L.supersample)
            pz = self.p.puzzle.render(fr.state, fr.action, fr.progress, view)
            pcx, pcy = L.puzzle_center
            frame.alpha_composite(pz, (pcx - L.puzzle_box // 2, pcy - L.puzzle_box // 2))
        else:
            self._draw_staged(frame, fr, t)
            pcx, pcy = L.puzzle_center

        if self.banner is not None:
            frame.alpha_composite(self.banner, (0, 0))
        a_title = fade(t, -1, m["intro_end"], 0, 0.4)
        if a_title > 0:
            frame.alpha_composite(with_alpha(self.titles.intro, a_title), (0, L.title_y))
            self.titles.draw_badge(frame, t, 0.55, a_title, L.title_y)
        card_pos = (L.card_x - 20, L.card_y - 20)
        a_scr = fade(t, m["intro_end"] + 0.1, m["card_switch"] + 0.25, 0.35, 0.3)
        if a_scr > 0:
            frame.alpha_composite(with_alpha(self.scramble_card.render(t), a_scr), card_pos)
        a_sol = fade(t, m["card_switch"] + 0.25, m["outro_start"], 0.3, 0.4)
        if a_sol > 0:
            frame.alpha_composite(with_alpha(self.solve_card.render(t), a_sol), card_pos)
        a_out = fade(t, m["outro_start"], m["end"] + 1, 0.45, 0)
        if a_out > 0:
            frame.alpha_composite(with_alpha(self.titles.outro, a_out), (0, L.title_y))
            self.titles.draw_badge(frame, t, m["outro_start"] + 0.35, a_out, L.title_y)
        if self.callout is not None:
            tc = m["solve_end"] + 0.12 if self.stage is None else self.stage.landed
            if tc <= t < m["outro_start"] + 0.3:
                u = (t - tc) / 0.3
                a_c = min(1.0, u * 4) * min(1.0, (m["outro_start"] + 0.3 - t) / 0.3)
                paste_scaled(frame, self.callout, L.width / 2, pcy + 10, pop_scale(u, 1.6), a_c)
        if self.stage is None:
            self.timer.draw(frame, self.timer_pos, *self._timer_state(t))
        return frame

    def _timer_state(self, t):
        """(value, running, stopped) shown on the timer at time t."""
        m, result = self.tl.marks, self.tl.recon.result
        if self.p.overlays.timer_final is not None:
            result = self.p.overlays.timer_final
        if t < m["intro_end"]:
            return result, False, True
        if t < m["solve_start"]:
            return 0.0, False, False
        if t < m["solve_end"]:
            return t - m["solve_start"], True, False
        return result, False, True

    def _draw_staged(self, frame, fr, t):
        """Shadow on the mat, the puzzle at its staged pose, then the timer in front of it."""
        L, st = self.L, self.p.staging
        pose = self.stage.pose(t, L.puzzle_box)
        sh = self.contact
        cover = self.stage.cover(t)
        k = pose.zoom * pose.shadow_scale * (1.0 + 0.45 * cover[3] if cover else 1.0)
        if pose.shadow > 0:
            paste_scaled(frame, sh, pose.contact[0], pose.contact[1], k, pose.shadow)
        size = max(2, int(round(L.puzzle_box * pose.scale)))
        view = ViewContext(t=t, phase=fr.phase, marks=self.tl.marks, size=(size, size),
                           supersample=L.supersample, lift=pose.lift, scale=pose.scale, spin=self.stage.spin(t),
                           hand=self.stage.hand(t)[0], solve_view=self.stage.solve_view(t))
        pz = self.p.puzzle.render(fr.state, fr.action, fr.progress, view)
        if pz.size != (size, size):
            pz = pz.resize((size, size), Image.LANCZOS)
        x, y = int(round(pose.center[0] - size / 2)), int(round(pose.center[1] - size / 2))
        if self.blindfold:
            self.blindfold.behind(frame, t)
            pz = self.blindfold.tint(pz, x, y, t)
        paste_clipped(frame, pz, x, y)
        if self.blindfold:
            self.blindfold.in_front(frame, t, 1 / L.fps)
        if cover:
            self._draw_cover(frame, pose, t, cover)
        value, running, stopped = self._timer_state(t)
        if isinstance(self.timer, MatTimer):
            self.timer.draw(frame, self.timer_pos, value, running, stopped, zoom=pose.zoom, anchor=st.zoom_anchor)
        else:
            self.timer.draw(frame, self.timer_pos, value, running, stopped)

    def _draw_cover(self, frame, pose, t, cover):
        L, st = self.L, self.p.staging
        x, y, tilt, _ = cover
        s = st.rest_scale * pose.zoom
        size = int(round(L.puzzle_box * s * 1.5))
        width = 0.62 * L.puzzle_box * s                       # about one cover width on screen
        before = self.stage.cover(t - 1 / L.fps)
        im = motion_blur(self.cover.draw(size, s, (0.0, tilt)), (x - before[0]) * width if before else 0.0)
        cx, cy = self.stage.apply_zoom(pose.zoom, *st.rest_center)
        paste_clipped(frame, im, int(round(cx + x * width - size / 2)), int(round(cy - y * width - size / 2)))

    def frame_bgra(self, fi):
        fr = self.render_frame(fi)
        r, g, b, a = fr.split()
        return Image.merge("RGBA", (b, g, r, a)).tobytes()
