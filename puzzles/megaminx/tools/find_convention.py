"""Find the colour-scheme handedness, starting orientation and scramble convention under which a
megaminx reconstruction actually solves its scramble.

Reconstructions name holds by colour ([XY]) but scrambles are written in Pochmann notation whose
meaning (which face R++ turns about, which way the scheme runs) has to be matched to our model.
This brute-forces chirality (2) x orientation (60) x R++ meaning (2) and prints every solving setup;
put the result in the project's [puzzle] table.

usage: python3 puzzles/megaminx/tools/find_convention.py <project dir>
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from reconkit.project import load_project  # noqa: E402
from puzzles.megaminx import model as M  # noqa: E402
from puzzles.megaminx.geometry import apply  # noqa: E402
from puzzles.megaminx.notation import SCRAMBLE_CONVENTIONS, Turn, parse_scramble  # noqa: E402

CANDIDATES = {
    "wca": SCRAMBLE_CONVENTIONS["wca"],
    "r_about_r": {"R": Turn("R", "DBL", -1, 0), "D": Turn("D", "U", -1, 0)},
}


def main(path):
    p = load_project(path, **{"timeline.require_solved": False})
    pz = p.puzzle
    solution = p.recon.solution
    found = []
    for name, conv in CANDIDATES.items():
        SCRAMBLE_CONVENTIONS[name] = conv
        scramble = parse_scramble(p.recon.scramble_text, name)
        for chir in (0, 1):
            base = M.solved_colors(chir)
            for gi, perm in enumerate(M.GPERM):
                start = apply(base, perm)
                st = type(pz.initial_state())(start, pz.hold0)
                for a in scramble + solution:
                    st = pz.apply(st, a)
                if pz.is_solved(st):
                    top = start[M.CENTER_IDX[M.FI["U"]]]
                    front = start[M.CENTER_IDX[M.FI["F"]]]
                    found.append((name, chir, top, front))
    if not found:
        print("no setup solves it: the reconstruction probably has a typo (try `python3 -m reconkit fix`)")
    for name, chir, top, front in found:
        print(f'scramble_convention = "{name}"   chirality = {chir}   start = ["{top}", "{front}"]')


if __name__ == "__main__":
    main(sys.argv[1])
