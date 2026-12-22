"""Skeleton puzzle plugin. Fill in the five required methods; everything else is optional.

The core never looks inside your state or your Action.data, so use whatever fits the puzzle:
a tuple, a numpy array, a dataclass, a graph... Just never mutate a state in place.
"""
from PIL import Image, ImageDraw

from reconkit.core.actions import Action
from reconkit.core.puzzle import Puzzle, SoundCue, StepInfo  # noqa: F401  (used by the optional hooks)


class MyPuzzle(Puzzle):
    name = "my_puzzle"

    # --- required --------------------------------------------------------------------------
    def parse_scramble(self, text):
        return self.parse_step(text)          # or return [] and set the start state from `text`

    def parse_step(self, text):
        # weight: share of a split this action takes; anim: seconds it animates (at most)
        return [Action(text=tok, kind="move", data=tok, weight=1.0, anim=0.15) for tok in text.split()]

    def initial_state(self):
        raise NotImplementedError

    def apply(self, state, action):
        raise NotImplementedError             # return a NEW state

    def is_solved(self, state):
        raise NotImplementedError

    def render(self, state, action, progress, view):
        """Return an RGBA image of view.size showing `state`, with `action` `progress` (0..1, eased)
        of the way done. view.t / view.phase / view.marks let you add presentation motion."""
        img = Image.new("RGBA", view.size, (0, 0, 0, 0))
        ImageDraw.Draw(img).text((20, 20), str(state), fill=(255, 255, 255))
        return img

    # --- optional --------------------------------------------------------------------------
    # shows_spin = True      if render() handles view.spin (camera3d.spin_pose): the all-sides spin after the scramble
    # def inspection_count(self, solution): leading actions done before the timer starts
    # def step_info(self, name): StepInfo(display, stage, chips)
    # def chip_color(self, key): colour for a chip named in the project file
    # def sound_cue(self, action, phase): SoundCue(kind="turn"|"regrip"|"tap"|"none", heavy, mid_hits)
    # def step_goal(self, name, spec): predicate on state, for `reconkit check` / `fix`
    # def edit_alphabet(self): actions `reconkit fix` may insert or substitute
