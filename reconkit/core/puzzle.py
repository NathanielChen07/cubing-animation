"""The Puzzle interface: everything puzzle-specific plugs in through this class.

The core treats puzzle state as an opaque value. It only ever:
  * asks the puzzle to parse notation into Actions,
  * threads state through `apply`,
  * asks the puzzle to draw a state (optionally part-way through an Action) into an image,
  * asks for display/sound/verification hints.
Nothing here assumes stickers, faces, 3D geometry, permutations or a particular notation.
"""
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

from .actions import Action


@dataclass
class StepInfo:
    """How a solve step is presented on the solve card."""
    display: str                                   # big label, e.g. "WRF", "PLL", "ROW 1"
    stage: str = ""                                # small label, e.g. "F2L PAIR"
    chips: List[Tuple[int, int, int]] = field(default_factory=list)  # colour swatches (RGB)


@dataclass
class SoundCue:
    """What an action should sound like. Audio strategies decide how to realise it."""
    kind: str = "turn"          # "turn", "regrip", "tap" or "none"
    heavy: bool = False         # a big/slow action (e.g. a wide scramble turn)
    mid_hits: tuple = ()        # extra softer hits at these fractions of the animation


@dataclass
class ViewContext:
    """Passed to Puzzle.render so a puzzle can add its own presentation (camera sway etc.)."""
    t: float                    # seconds since the start of the video
    phase: str                  # intro | scramble | pre_solve | solve | hold | outro
    marks: dict                 # timeline marks (see Timeline.marks)
    size: Tuple[int, int]       # output image size in pixels
    supersample: int = 2        # suggested internal supersampling for anti-aliasing
    lift: Optional[float] = None  # staging: 0 = resting on the mat, 1 = held up; None = no staging
    spin: Optional[Tuple[float, float]] = None  # staging: (yaw, tilt) radians while the scramble is shown off
    hand: Any = None            # staging: 3x3 rotation, how the held puzzle is turned in the hands (measured motion)
    solve_view: float = 0.0     # staging: 0 = scramble view, 1 = solving view; changes as the scrambled puzzle is put down
    scale: float = 1.0          # how much larger than the layout's puzzle box the puzzle is drawn


class Puzzle(ABC):
    """Base class for puzzle plugins. Subclass it in puzzles/<name>/ and register it."""

    name = "puzzle"
    shows_spin = False          # True if render() uses ViewContext.spin; otherwise staging skips the spin

    def __init__(self, options: Optional[dict] = None):
        self.options = dict(options or {})

    # ------------------------------------------------------------------ notation
    @abstractmethod
    def parse_scramble(self, text: str) -> List[Action]:
        """Scramble text -> actions (may be empty if the scramble is given as a state)."""

    @abstractmethod
    def parse_step(self, text: str) -> List[Action]:
        """One solve step's notation (without its '// name' comment) -> actions."""

    # ------------------------------------------------------------------ state
    @abstractmethod
    def initial_state(self) -> Any:
        """State before the scramble is applied (normally solved, held for scrambling)."""

    @abstractmethod
    def apply(self, state: Any, action: Action) -> Any:
        """Return the state after `action`. Must not mutate `state`."""

    @abstractmethod
    def is_solved(self, state: Any) -> bool:
        ...

    # ------------------------------------------------------------------ drawing
    @abstractmethod
    def render(self, state: Any, action: Optional[Action], progress: float, view: ViewContext):
        """Draw `state` (with `action` `progress` of the way done, if given) as an RGBA PIL image of view.size."""

    # ------------------------------------------------------------------ optional hooks
    def inspection_count(self, solution: List[Action]) -> int:
        """How many leading solution actions happen during inspection, before the timer starts.
        Default: leading whole-puzzle rotations."""
        n = 0
        for a in solution:
            if a.kind != "rotation":
                break
            n += 1
        return n

    def staging_defaults(self) -> dict:
        """[staging] values that suit how this puzzle is drawn; the project's own [staging] overrides them."""
        return {}

    def step_info(self, name: str) -> StepInfo:
        return StepInfo(display=name)

    def chip_color(self, key) -> Tuple[int, int, int]:
        """Resolve a chip key from the project file (e.g. a colour letter) to RGB."""
        if isinstance(key, (list, tuple)) and len(key) == 3:
            return tuple(int(c) for c in key)
        raise KeyError(f"{self.name}: unknown chip colour {key!r}")

    def sound_cue(self, action: Action, phase: str) -> SoundCue:
        return SoundCue(kind="regrip" if action.kind == "rotation" else "turn")

    def step_goal(self, name: str, spec: Any = None) -> Optional[Callable[[Any], bool]]:
        """Predicate that must hold once step `name` is done (used by `reconkit check/fix`).
        `spec` is the project's [verify.goals] entry for that step, if any. None = no check."""
        return None

    def edit_alphabet(self) -> List[Action]:
        """Candidate actions the correction finder may insert or substitute."""
        return []

    def state_key(self, state: Any) -> bytes:
        """Hashable identity of a state (used to de-duplicate search states)."""
        return pickle.dumps(state)
