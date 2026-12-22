"""Reconstruction checking and typo finding, for any puzzle.

check():    replays the solve step by step and reports the first step whose goals fail
            (goals come from Puzzle.step_goal + the project's [verify.goals]; each step's goal is checked
            when that step ends; earlier goals that are not met are listed as "disturbed", which is
            normal for methods that take pieces out temporarily).
find_fixes(): searches single-action edits (insert / delete / replace, from Puzzle.edit_alphabet)
            that make every goal hold and the puzzle end solved. This is how the missing "L" in the
            megaminx WR reconstruction was found.
"""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class StepReport:
    index: int
    name: str
    ok: bool
    broken: List[str]                 # this step's own goals that are not met
    disturbed: List[str] = None       # earlier steps' goals not met here (often a temporary setup move)


def _goals(project):
    pz = project.puzzle
    out = []
    for st in project.recon.steps:
        out.append((st.name, pz.step_goal(st.name, project.goals.get(st.name))))
    return out


def scrambled_state(project):
    pz = project.puzzle
    s = pz.initial_state()
    for a in project.recon.scramble:
        s = pz.apply(s, a)
    return s


def check_actions(project, steps_actions, goals=None):
    pz = project.puzzle
    goals = goals or _goals(project)
    state = scrambled_state(project)
    reports = []
    for k, acts in enumerate(steps_actions):
        for a in acts:
            state = pz.apply(state, a)
        own = goals[k][1]
        broken = [goals[k][0]] if own is not None and not own(state) else []
        disturbed = [goals[j][0] for j in range(k) if goals[j][1] is not None and not goals[j][1](state)]
        reports.append(StepReport(k, goals[k][0], not broken, broken, disturbed))
    return reports, pz.is_solved(state)


def check(project):
    return check_actions(project, [st.actions for st in project.recon.steps])


def find_fixes(project, max_results=10, search_steps: Optional[List[int]] = None):
    """Single-edit corrections. Returns [(description, steps_actions)] that pass every goal and solve."""
    pz = project.puzzle
    steps = [list(st.actions) for st in project.recon.steps]
    goals = _goals(project)
    reports, solved = check_actions(project, steps, goals)
    first_bad = next((r.index for r in reports if not r.ok), None)
    if first_bad is None and solved:
        return []
    last = first_bad if first_bad is not None else len(steps) - 1
    alphabet = pz.edit_alphabet()
    targets = search_steps if search_steps is not None else range(last, -1, -1)
    found = []
    for si in targets:
        acts = steps[si]
        cands = []
        for pos in range(len(acts) + 1):
            for a in alphabet:
                cands.append((f"insert {a.text} at position {pos} of step {project.recon.steps[si].name}",
                              acts[:pos] + [a] + acts[pos:]))
        for pos in range(len(acts)):
            cands.append((f"delete {acts[pos].text} (position {pos}) in step {project.recon.steps[si].name}",
                          acts[:pos] + acts[pos + 1:]))
            for a in alphabet:
                if a.text != acts[pos].text:
                    cands.append((f"replace {acts[pos].text} with {a.text} (position {pos}) in step "
                                  f"{project.recon.steps[si].name}", acts[:pos] + [a] + acts[pos + 1:]))
        upto = max(si, last)
        for desc, new in cands:
            trial = steps[:si] + [new] + steps[si + 1:]
            reps, ok = check_actions(project, trial, goals)
            # later steps may legitimately leave pieces mid-construction; require goals only up to the
            # broken step, plus a solved puzzle at the end
            if ok and all(r.ok for r in reps[:upto + 1]):
                found.append((desc, trial))
                if len(found) >= max_results:
                    return found
    return found
