"""Sliding-tile puzzle plugin (15 puzzle and any W x H size). A 2D puzzle with a completely different
state, notation and renderer from the megaminx — it shares only the reconkit core.

State: tuple of tile numbers in reading order, 0 = the gap.
Notation: U D L R = the direction a tile slides (so the gap moves the opposite way); a count
suffix repeats it ("R3" = three tiles slide right). Spaces optional: "RRDLU" or "R2 D L U".
Scramble: either a move sequence from solved, or a position written row by row with "/"
between rows: "15 2 1 12 / 8 5 6 11 / 4 9 10 7 / 3 14 13 0".

Options ([puzzle] table): width, height (default 4x4), scheme ("fringe" | "rows" | "plain").
"""
import re

from PIL import Image, ImageDraw

from reconkit.core.actions import Action
from reconkit.core.puzzle import Puzzle, SoundCue, StepInfo
from reconkit.render.theme import load_font

DIRS = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}   # tile motion (dx, dy)
PALETTE = [(239, 71, 111), (255, 166, 0), (6, 214, 160), (17, 138, 178), (155, 93, 229), (255, 209, 102),
           (241, 91, 181), (0, 187, 249)]


class Sliding(Puzzle):
    name = "sliding"

    def __init__(self, options=None):
        super().__init__(options)
        self.w = int(self.options.get("width", 4))
        self.h = int(self.options.get("height", 4))
        self.n = self.w * self.h
        self.scheme = self.options.get("scheme", "fringe")
        self._start = self.solved()

    # ------------------------------------------------------------------ notation
    def solved(self):
        return tuple(list(range(1, self.n)) + [0])

    def parse_scramble(self, text):
        text = text.strip()
        if "/" in text or re.fullmatch(r"[\d\s]+", text or "x"):
            nums = [int(x) for x in re.findall(r"\d+", text)]
            if sorted(nums) != list(range(self.n)):
                raise ValueError(f"scramble position must contain 0..{self.n - 1} exactly once")
            if not self._solvable(nums):
                raise ValueError("that position cannot be solved")
            self._start = tuple(nums)
            return []
        self._start = self.solved()
        return self.parse_step(text)

    def parse_step(self, text):
        out = []
        for d, k in re.findall(r"([UDLR])(\d*)", text.upper()):
            k = int(k) if k else 1
            out.append(Action(text=f"{d}{k if k > 1 else ''}", kind="move", data=(d, k), weight=0.8 + 0.35 * k,
                              anim=min(0.09 * k, 0.3), size=k))
        return out

    def _solvable(self, tiles):
        arr = [t for t in tiles if t]
        inv = sum(1 for i in range(len(arr)) for j in range(i + 1, len(arr)) if arr[i] > arr[j])
        if self.w % 2:
            return inv % 2 == 0
        gap_row_from_bottom = self.h - tiles.index(0) // self.w
        return (inv + gap_row_from_bottom) % 2 == 1

    # ------------------------------------------------------------------ state
    def initial_state(self):
        return self._start

    def apply(self, state, action):
        d, k = action.data
        dx, dy = DIRS[d]
        s = list(state)
        for _ in range(k):
            g = s.index(0)
            gx, gy = g % self.w, g // self.w
            tx, ty = gx - dx, gy - dy            # the tile that slides into the gap
            if not (0 <= tx < self.w and 0 <= ty < self.h):
                raise ValueError(f"illegal move {action.text}: no tile can slide {d}")
            t = ty * self.w + tx
            s[g], s[t] = s[t], 0
        return tuple(s)

    def is_solved(self, state):
        return state == self.solved()

    # ------------------------------------------------------------------ drawing
    def tile_color(self, t):
        r, c = (t - 1) // self.w, (t - 1) % self.w
        if self.scheme == "rows":
            return PALETTE[r % len(PALETTE)]
        if self.scheme == "plain":
            return (236, 236, 240)
        return PALETTE[min(r, c) % len(PALETTE)]     # fringe: L-shaped bands, the order they are solved

    def render(self, state, action, progress, view):
        box, ss = view.size[0], view.supersample
        S = box * ss
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        cell = S * 0.86 / max(self.w, self.h)
        ox = (S - cell * self.w) / 2
        oy = (S - cell * self.h) / 2
        pad = cell * 0.05
        d.rounded_rectangle([ox - 3 * pad, oy - 3 * pad, ox + cell * self.w + 3 * pad, oy + cell * self.h + 3 * pad],
                            radius=cell * 0.18, fill=(14, 18, 36, 235))
        moving, offset = set(), (0.0, 0.0)
        if action is not None:
            dch, k = action.data
            dx, dy = DIRS[dch]
            # the k tiles in line behind the gap all slide one cell
            s = list(state)
            g = s.index(0)
            gx, gy = g % self.w, g // self.w
            for i in range(1, k + 1):
                tx, ty = gx - dx * i, gy - dy * i
                if 0 <= tx < self.w and 0 <= ty < self.h:
                    moving.add(ty * self.w + tx)
            offset = (dx * progress * cell, dy * progress * cell)
        font = load_font("avenir_condensed", int(cell * 0.5), 8)
        for i, t in enumerate(state):
            if t == 0:
                continue
            x, y = ox + (i % self.w) * cell, oy + (i // self.w) * cell
            if i in moving:
                x, y = x + offset[0], y + offset[1]
            col = self.tile_color(t)
            home = state[i] == i + 1 and i not in moving
            d.rounded_rectangle([x + pad, y + pad + cell * 0.04, x + cell - pad, y + cell - pad + cell * 0.04],
                                radius=cell * 0.14, fill=tuple(int(c * 0.55) for c in col))
            d.rounded_rectangle([x + pad, y + pad, x + cell - pad, y + cell - pad], radius=cell * 0.14, fill=col)
            s = str(t)
            tw = font.getlength(s)
            d.text((x + (cell - tw) / 2, y + cell * 0.2), s, font=font, fill=(255, 255, 255) if not home else (20, 24, 40))
        return img.resize((box, box), Image.LANCZOS)

    # ------------------------------------------------------------------ hints
    def sound_cue(self, action, phase):
        return SoundCue(kind="turn", heavy=False, mid_hits=tuple((i + 1) / action.data[1] for i in range(action.data[1] - 1)))

    def step_info(self, name):
        return StepInfo(display=name.upper())

    def chip_color(self, key):
        if isinstance(key, int):
            return self.tile_color(key)
        return super().chip_color(key)

    def step_goal(self, name, spec=None):
        """spec: tile numbers that must be home after this step (from [verify.goals])."""
        if not spec:
            return None
        tiles = list(spec)
        return lambda st: all(st[t - 1] == t for t in tiles)

    def edit_alphabet(self):
        return [Action(text=d, kind="move", data=(d, 1)) for d in "UDLR"]

    def state_key(self, state):
        return bytes(state)
