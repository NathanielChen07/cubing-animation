"""Actions: the unit of a reconstruction, as the core framework sees it.

The core never looks inside `data`; only the puzzle that created an Action interprets it.
"""
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class Action:
    text: str                    # how the action is written in the notation / shown on cards
    kind: str = "move"           # "move", "rotation" or any puzzle-defined kind
    data: Any = None             # puzzle-private payload
    weight: float = 1.0          # relative share of time when split times are distributed
    anim: float = 0.15           # longest animation in seconds (shortened if the slot is tighter)
    counts: Optional[bool] = None  # counts toward move count / TPS; default: kind == "move"
    size: int = 1                # how many moves it counts as (e.g. "R3" on a sliding puzzle = 3)

    @property
    def is_move(self) -> bool:
        return self.kind == "move" if self.counts is None else bool(self.counts)

    @property
    def is_marker(self) -> bool:
        """Shown in the marker style on cards (e.g. whole-puzzle rotations)."""
        return self.kind == "rotation"
