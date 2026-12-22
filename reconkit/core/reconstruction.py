"""Reconstruction data: metadata, scramble, solution steps, split times.

The solution text format is the common cubing-reconstruction style: one step per line,
with the step name in a trailing `// comment`. What goes before the comment is handed to the
puzzle's parser, so any notation works.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .actions import Action


@dataclass
class Step:
    name: str
    text: str
    actions: List[Action] = field(default_factory=list)


@dataclass
class Reconstruction:
    meta: dict
    scramble_text: str
    scramble: List[Action]
    steps: List[Step]
    result: float                      # final time in seconds
    splits: Dict[str, float] = field(default_factory=dict)  # step name -> time at the END of that step
    turn_times: List[float] = field(default_factory=list)   # when each timed action lands, measured from a video (replaces splits)
    turn_starts: Dict[int, float] = field(default_factory=dict)  # actions that begin after a pause: index -> start ([start, land] in turn_times)

    @property
    def solution(self) -> List[Action]:
        return [a for s in self.steps for a in s.actions]

    @property
    def move_count(self) -> int:
        return sum(a.size for a in self.solution if a.is_move)

    @property
    def tps(self) -> float:
        return self.move_count / self.result if self.result else 0.0


def split_steps(text: str) -> List[Tuple[str, str]]:
    """'moves // name' lines -> [(name, moves)]. Lines without a comment get a numbered name."""
    out = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        if "//" in line:
            body, name = line.split("//", 1)
            name = name.strip()
        else:
            body, name = line, f"Step {len(out) + 1}"
        out.append((name, body))
    return out


def build_reconstruction(cfg: dict, puzzle) -> Reconstruction:
    """Build a Reconstruction from the [meta] and [reconstruction] tables of a project file."""
    meta = dict(cfg.get("meta", {}))
    rc = cfg["reconstruction"]
    scramble_text = rc.get("scramble", "").strip()
    steps = [Step(name, body, puzzle.parse_step(body)) for name, body in split_steps(rc["solution"])]
    result = float(rc.get("result", meta.get("result", 0)))
    splits = {k: float(v) for k, v in rc.get("splits", {}).items()}
    return Reconstruction(meta=meta, scramble_text=scramble_text, scramble=puzzle.parse_scramble(scramble_text),
                          steps=steps, result=result, splits=splits,
                          turn_times=[float(v[1] if isinstance(v, list) else v) for v in rc.get("turn_times", [])],
                          turn_starts={i: float(v[0]) for i, v in enumerate(rc.get("turn_times", [])) if isinstance(v, list)})
