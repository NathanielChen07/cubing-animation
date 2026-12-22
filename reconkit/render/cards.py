"""Scramble and solve cards: notation lists that follow the timeline.

They only use Action.text / Action.is_marker and the step names, so they work for any notation.
Step presentation (big label, colour chips, stage) comes from the puzzle plus project overrides.
"""
from dataclasses import dataclass
from typing import Optional


from ..core.puzzle import StepInfo
from .draw import glass_card, pill_token, text_w


@dataclass
class ScrambleCardConfig:
    title: str = "SCRAMBLE"
    subtitle: str = ""
    footer: str = ""
    per_row: Optional[int] = None      # tokens per row; None = fit to the widest token
    rows: int = 3


@dataclass
class SolveCardConfig:
    title: str = "SOLVE"
    subtitle: str = "REAL-TIME RECONSTRUCTION"
    footer: str = ""
    rows: int = 8
    max_chars: int = 31                # characters per reconstruction row before wrapping
    row_height: int = 39               # raise together with the "recon" font for short solves
    time_prefix: str = ""              # in front of the running time, e.g. "+"


def header(d, card_w, theme, title, sub, right_main, right_dim=""):
    fh, fs, fc = theme.font("head"), theme.font("sub"), theme.font("counter")
    d.text((50, 38), title, font=fh, fill=theme.accent)
    d.text((50 + text_w(fh, title) + 16, 56), sub, font=fs, fill=theme.dim)
    rx = card_w - 10 - text_w(fc, right_main + right_dim)
    d.text((rx, 46), right_main, font=fc, fill=theme.text)
    if right_dim:
        d.text((rx + text_w(fc, right_main), 46), right_dim, font=fc, fill=theme.dim)


def progress_bar(d, card_w, theme, frac):
    x0, x1, y = 50, card_w - 10, 100
    d.rounded_rectangle([x0, y, x1, y + 6], radius=3, fill=theme.track)
    if frac > 0:
        d.rounded_rectangle([x0, y, x0 + max(6, (x1 - x0) * min(frac, 1)), y + 6], radius=3, fill=theme.accent)


class ScrambleCard:
    def __init__(self, timeline, theme, card_w, cfg: ScrambleCardConfig):
        self.tl, self.theme, self.card_w, self.cfg = timeline, theme, card_w, cfg
        self.tokens = [a.text for a in timeline.recon.scramble]
        f = theme.font("scramble")
        per = cfg.per_row
        if not per:
            widest = max((text_w(f, s) for s in self.tokens), default=40)
            per = max(1, int((card_w - 70) // (widest + 24)))
        self.per = per
        self.rows = [self.tokens[i:i + per] for i in range(0, len(self.tokens), per)] or [[]]

    def render(self, t):
        th, m, cfg = self.theme, self.tl.marks, self.cfg
        n = len(self.tokens)
        if t < m["scr_start"]:
            cur = -1
        elif t >= m["scr_end"]:
            cur = n
        else:
            cur = self.tl.current_event(t, "scramble").index
        per = self.per
        crow = min(max(cur, 0), max(n - 1, 0)) // per
        pos_lines = [l.strip() for l in self.tl.recon.scramble_text.splitlines() if l.strip()] if n == 0 else []
        nshow = min(cfg.rows, len(pos_lines)) if n == 0 else min(cfg.rows, len(self.rows))
        first = max(0, min(max(crow - 1, 0), len(self.rows) - nshow))
        h = 132 + 58 * nshow + 24
        shown = min(max(cur + 1, 0), n)
        img, d = glass_card(self.card_w, h, th)
        header(d, self.card_w, th, cfg.title, cfg.subtitle, *((f"{shown:02d}", f" / {n}") if n else ("", "")))
        progress_bar(d, self.card_w, th, shown / n if n else 1)
        f = th.font("scramble")
        cellw = (self.card_w - 70) / per
        if n == 0:  # scramble given as a position, not as moves: show its text
            for r, line in enumerate(pos_lines[:nshow]):
                d.text((54, 132 + r * 58), line.rstrip("/ "), font=f, fill=th.text)
        for r in range(nshow if n else 0):
            ri = first + r
            y = 132 + r * 58
            for c, tok in enumerate(self.rows[ri]):
                gi = ri * per + c
                x = 54 + c * cellw
                if gi < cur:
                    d.text((x, y), tok, font=f, fill=th.done)
                elif gi == cur:
                    pill_token(d, x, y, tok, f, 46, th)
                else:
                    d.text((x, y), tok, font=f, fill=th.text)
        if cfg.footer:
            d.text((50, h - 22), cfg.footer, font=th.font("foot"), fill=th.dim)
        return img


class SolveCard:
    def __init__(self, timeline, theme, card_w, cfg: SolveCardConfig, step_view):
        """step_view(name) -> StepInfo (puzzle defaults merged with project overrides)."""
        self.tl, self.theme, self.card_w, self.cfg = timeline, theme, card_w, cfg
        self.steps = timeline.recon.steps
        self.infos = [step_view(s.name) for s in self.steps]
        self.rec_rows = self._layout()

    def _layout(self):
        rows, fi = [], 0
        for si, st in enumerate(self.steps):
            row, n = [], 0
            for a in st.actions:
                txt = a.text
                if n + len(txt) > self.cfg.max_chars and row:
                    rows.append((si, row))
                    row, n = [], 0
                row.append((fi, txt, a.is_marker))
                n += len(txt) + 1
                fi += 1
            rows.append((si, row))
        return rows

    def render(self, t):
        th, tl, cfg = self.theme, self.tl, self.cfg
        flat = tl.flat
        result = tl.recon.result
        cur = tl.solution_index_at(t)
        el = tl.elapsed(t) if t >= tl.marks["solve_start"] else 0.0
        step = flat[min(max(cur, 0), len(flat) - 1)][0] if flat else 0
        if cur >= len(flat):
            step = len(self.steps) - 1
        h = 470
        img, d = glass_card(self.card_w, h, th)
        header(d, self.card_w, th, cfg.title, cfg.subtitle, f"{cfg.time_prefix}{el:05.2f}")
        progress_bar(d, self.card_w, th, el / result if result else 0)
        # ---- step panel
        lx0, ly0, lx1, ly1 = 44, 126, 340, 126 + 318
        d.rounded_rectangle([lx0, ly0, lx1, ly1], radius=20, fill=th.panel)
        info: StepInfo = self.infos[step]
        fl = th.font("label")
        d.text((lx0 + 22, ly0 + 18), "STEP", font=fl, fill=th.dim)
        d.text((lx0 + 22 + text_w(fl, "STEP "), ly0 + 18), f"{step + 1:02d} / {len(self.steps)}", font=fl,
               fill=th.text)
        big, sm = th.font("stepname"), th.font("stepname_sm")
        fsz = big if text_w(big, info.display) < 250 else sm
        while text_w(fsz, info.display) > 262 and fsz.size > 30:
            fsz = th.font("stepname_sm", fsz.size - 6)
        d.text((lx0 + 20, ly0 + 40), info.display, font=fsz, fill=th.text)
        chip_dx = 50 if len(info.chips) <= 5 else 250 / len(info.chips)
        for k, c in enumerate(info.chips):
            x = lx0 + 24 + k * chip_dx
            d.ellipse([x, ly0 + 178, x + 38, ly0 + 216], fill=tuple(c), outline=th.navy, width=3)
        d.text((lx0 + 22, ly0 + 232), info.stage, font=th.font("stage"), fill=th.accent)
        dot_dx = min(10.6, 253 / max(1, len(self.steps) - 1))  # shrink only when the dots would overflow the panel
        for k in range(len(self.steps)):
            x = lx0 + 24 + k * dot_dx
            done = k < step or cur >= len(flat)
            col = th.text if done else (th.accent if k == step else th.track)
            d.ellipse([x, ly0 + 282, x + 7, ly0 + 289], fill=col)
        # ---- reconstruction text
        rx, ry0, lh, nrows = 368, 130, cfg.row_height, cfg.rows
        crow = 0
        for r, (si, row) in enumerate(self.rec_rows):
            if any(fi <= cur for fi, _, _ in row):
                crow = r
        first = min(max(crow - 2, 0), max(0, len(self.rec_rows) - nrows))
        gap = 15.6
        f = th.font("recon")
        for r in range(nrows):
            ri = first + r
            if ri >= len(self.rec_rows):
                break
            si, row = self.rec_rows[ri]
            y = ry0 + r * lh
            x = rx
            for fi, txt, marker in row:
                tw = text_w(f, txt)
                if fi < cur:
                    d.text((x, y), txt, font=f, fill=th.marker_done if marker else th.done)
                elif fi == cur:
                    pill_token(d, x, y, txt, f, lh - 7, th)
                else:
                    d.text((x, y), txt, font=f, fill=th.marker if marker else th.text)
                x += tw + gap
        if cfg.footer:
            d.text((50, h - 22), cfg.footer, font=th.font("foot"), fill=th.dim)
        return img
