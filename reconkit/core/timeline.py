"""Timeline: turns a Reconstruction into timed events and answers "what is on screen at time t".

Puzzle-agnostic: it only knows Actions (weight, anim, kind) and threads opaque states through
Puzzle.apply. Phases of a video:

  intro -> scramble -> pre_solve (inspection rotations) -> solve -> hold -> outro
"""
import bisect
from dataclasses import dataclass, fields
from typing import Any, List, Optional

import numpy as np

from .actions import Action
from .easing import smoothstep


@dataclass
class TimelineConfig:
    intro_end: float = 3.2           # title card fades out here
    scramble_start: float = 3.6
    scramble_move: float = 0.128     # seconds per scramble action
    scramble_anim: float = 0.86      # share of a scramble slot spent animating
    scramble_hold: float = 0.0       # extra time on the scramble card (useful for position scrambles)
    pre_inspection: float = 0.7      # scramble end -> solve card appears ("card_switch")
    inspection_lead: float = 0.5     # card_switch -> first inspection action
    inspection_slot: float = 1.1
    inspection_anim: float = 1.0
    inspection_step: float = 1.3     # spacing of inspection actions; the timer starts after the last one
    inspection_after: Optional[float] = None   # play the inspection actions this long after the last scramble move
    inspection_window: float = 0.4   # ... all within this many seconds (replaces inspection_slot/anim/step)
    solve_lead: float = 0.0          # timer start -> first turn (e.g. still picking the puzzle up)
    solve_tail: float = 0.0          # last turn -> timer stop (e.g. putting it down)
    recognition: float = 0.9         # extra weight on the first action of each step (look-ahead pause)
    anim_cap: float = 0.92           # an animation uses at most this share of its slot
    outro_start: float = 2.2         # offsets from solve_end
    outro_end: float = 7.2
    end: float = 7.4
    require_solved: bool = True

    @classmethod
    def from_dict(cls, d: Optional[dict]):
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown [timeline] keys: {sorted(unknown)}")
        return cls(**d)


@dataclass
class Event:
    t0: float                  # slot start (when the action becomes "current" on cards)
    t1: float                  # slot end
    a0: float                  # animation start
    a1: float                  # animation end (state change lands)
    phase: str                 # "scramble" | "inspection" | "solve"
    index: int                 # index within the scramble, or within the whole solution
    action: Action
    before: Any
    after: Any
    step: int = -1             # solution step index (solution events only)
    step_pos: int = -1         # index of the action inside its step


@dataclass
class Frame:
    """What the puzzle should show at a moment."""
    state: Any
    action: Optional[Action]
    progress: float
    phase: str


class Timeline:
    def __init__(self, puzzle, recon, config: TimelineConfig = None):
        self.puzzle = puzzle
        self.recon = recon
        self.cfg = cfg = config or TimelineConfig()
        self.events: List[Event] = []
        m = self.marks = {}

        state = puzzle.initial_state()
        self.start_state = state
        m["intro_end"] = cfg.intro_end
        t = cfg.scramble_start
        m["scr_start"] = t
        dt = cfg.scramble_move
        for k, a in enumerate(recon.scramble):
            new = puzzle.apply(state, a)
            self.events.append(Event(t, t + dt, t, t + dt * cfg.scramble_anim, "scramble", k, a, state, new))
            state = new
            t += dt
        m["scr_end"] = t
        self.scrambled_state = state
        t += cfg.scramble_hold
        t += cfg.pre_inspection
        m["card_switch"] = t
        t += cfg.inspection_lead

        flat = [(si, ti, a) for si, st in enumerate(recon.steps) for ti, a in enumerate(st.actions)]
        self.flat = flat
        n_insp = puzzle.inspection_count([a for _, _, a in flat])
        early = cfg.inspection_after is not None
        for k in range(n_insp):
            si, ti, a = flat[k]
            new = puzzle.apply(state, a)
            if not early:
                a0, slot, anim = t, cfg.inspection_slot, cfg.inspection_anim
                t += cfg.inspection_step
            else:
                slot = anim = cfg.inspection_window / n_insp
                a0 = m["scr_end"] + cfg.inspection_after + k * slot
            self.events.append(Event(a0, a0 + slot, a0, a0 + anim, "inspection", k, a, state, new, si, ti))
            state = new
        if n_insp == 0 and not early:
            t += cfg.inspection_step
        T0 = t
        m["solve_start"] = T0

        rest = flat[n_insp:]
        slot_start, slot_end = self._allocate(rest, flat[0][0] if flat else 0)
        for k, (si, ti, a) in enumerate(rest):
            t0, t1 = T0 + slot_start[k], T0 + slot_end[k]
            dur = min(a.anim, (t1 - t0) * cfg.anim_cap)
            new = puzzle.apply(state, a)
            self.events.append(Event(t0, t1, t1 - dur, t1, "solve", n_insp + k, a, state, new, si, ti))
            state = new
        self.final_state = state
        if cfg.require_solved and not puzzle.is_solved(state):
            raise ValueError("the reconstruction does not solve the scramble with this puzzle's conventions "
                             "(run `python3 -m reconkit check <project>` to find the step that breaks)")
        m["solve_end"] = T0 + recon.result
        m["outro_start"] = m["solve_end"] + cfg.outro_start
        m["outro_end"] = m["solve_end"] + cfg.outro_end
        m["end"] = m["solve_end"] + cfg.end
        self._a0 = [e.a0 for e in self.events]
        self.solution_events = [e for e in self.events if e.phase != "scramble"]

    # ------------------------------------------------------------------ time allocation
    def _allocate(self, rest, first_step):
        """Spread the timed actions over the split segments in proportion to their weights."""
        cfg, recon = self.cfg, self.recon
        if recon.turn_times:
            return self._measured(rest)
        names = [st.name for st in recon.steps]
        seg_ends = [i for i, nm in enumerate(names) if nm in recon.splits]
        seg_times = [recon.splits[names[i]] for i in seg_ends]
        if not seg_ends or seg_ends[-1] != len(names) - 1:
            seg_ends.append(len(names) - 1)
            seg_times.append(recon.result)
        seg_times[-1] = min(seg_times[-1], recon.result - cfg.solve_tail)
        weights = []
        prev_step = first_step
        for si, ti, a in rest:
            w = a.weight
            if si != prev_step and ti == 0:
                w += cfg.recognition
            prev_step = si
            weights.append(w)
        weights = np.array(weights)
        slot_start = np.zeros(len(rest))
        slot_end = np.zeros(len(rest))
        seg_t0, lo = cfg.solve_lead, 0
        for se, stime in zip(seg_ends, seg_times):
            idx = [i for i, (si, ti, a) in enumerate(rest) if si <= se]
            if not idx:
                continue
            hi = max(idx) + 1
            if hi <= lo:
                continue
            ws = weights[lo:hi]
            cum = np.concatenate([[0], np.cumsum(ws)]) / ws.sum() * (stime - seg_t0) + seg_t0
            slot_start[lo:hi] = cum[:-1]
            slot_end[lo:hi] = cum[1:]
            lo, seg_t0 = hi, stime
        return slot_start, slot_end

    def _measured(self, rest):
        """Slots from [reconstruction] turn_times: each action lands exactly when it did in the solve video."""
        ends = np.array(self.recon.turn_times)
        if len(ends) != len(rest):
            raise ValueError(f"turn_times has {len(ends)} values for {len(rest)} actions after the inspection")
        starts = np.concatenate([[self.cfg.solve_lead], ends[:-1]])
        for i, s in self.recon.turn_starts.items():      # [start, land]: a pause before this action, still on the previous step
            if s < starts[i]:
                raise ValueError(f"turn_times: action {i + 1} starts before the previous one lands")
            starts[i] = s
        if not (ends > starts).all() or ends[-1] > self.recon.result:
            raise ValueError("turn_times must increase from solve_lead and end by the result")
        return starts, ends

    # ------------------------------------------------------------------ queries
    @property
    def n_moves(self):
        return self.recon.move_count

    def phase_at(self, t):
        m = self.marks
        if t < m["scr_start"]:
            return "intro"
        if t < m["scr_end"]:
            return "scramble"
        if t < m["solve_start"]:
            return "pre_solve"
        if t < m["solve_end"]:
            return "solve"
        if t < m["outro_start"]:
            return "hold"
        return "outro"

    def frame_at(self, t) -> Frame:
        phase = self.phase_at(t)
        if t < self.marks["scr_start"] or not self.events:
            return Frame(self.start_state, None, 0.0, phase)
        if t >= self.events[-1].a1:
            return Frame(self.final_state, None, 0.0, phase)
        i = bisect.bisect_right(self._a0, t) - 1
        if i < 0:
            return Frame(self.start_state, None, 0.0, phase)
        e = self.events[i]
        if t < e.a1:
            return Frame(e.before, e.action, smoothstep((t - e.a0) / (e.a1 - e.a0)), phase)
        return Frame(self.events[i + 1].before, None, 0.0, phase)

    def current_event(self, t, phase) -> Optional[Event]:
        """Latest event of `phase` (or of any of a tuple of phases) whose slot has started."""
        phases = (phase,) if isinstance(phase, str) else tuple(phase)
        best = None
        for e in self.events:
            if e.phase in phases and e.t0 <= t:
                best = e
        return best

    def solution_index_at(self, t) -> int:
        """Index into the flat solution of the current action (-1 before, len after the solve)."""
        m = self.marks
        if t < m["solve_start"]:
            first = self.solution_events[0] if self.solution_events else None
            return 0 if first is not None and t >= first.t0 else -1
        if t >= m["solve_end"]:
            return len(self.flat)
        e = self.current_event(t, ("inspection", "solve"))
        return e.index if e else 0

    def elapsed(self, t) -> float:
        return min(max(0.0, t - self.marks["solve_start"]), self.recon.result)

    def n_frames(self, fps):
        return int(self.marks["end"] * fps)
