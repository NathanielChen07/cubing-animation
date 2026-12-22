"""Generate a row-by-row reconstruction for a 4x4 sliding puzzle position (for demos/tests).

Phases: "Row 1" (tiles 1-4), "Row 2" (5-8), "Last 8" (9-15, BFS on the bottom 2x4).
Each phase is a breadth-first search over only the tiles it cares about, so it is quick but not
move-optimal overall.   usage: python3 puzzles/sliding/tools/phase_solver.py "<position>"
"""
import sys
from collections import deque

W = H = 4
MOVES = {"U": (0, -1), "D": (0, 1), "L": (-1, 0), "R": (1, 0)}


def step(s, d):
    dx, dy = MOVES[d]
    g = s.index(0)
    gx, gy = g % W, g // W
    tx, ty = gx - dx, gy - dy
    if not (0 <= tx < W and 0 <= ty < H):
        return None
    t = ty * W + tx
    s = list(s)
    s[g], s[t] = s[t], 0
    return tuple(s)


def phase(s, tiles, locked):
    """BFS until `tiles` are home, never moving a locked tile. Abstracts other tiles away."""
    keep = set(tiles) | {0}
    key = lambda st: tuple(t if t in keep else -1 for t in st)
    goal = lambda st: all(st[t - 1] == t for t in tiles)
    seen = {key(s): None}
    q = deque([(s, "")])
    while q:
        st, path = q.popleft()
        if goal(st):
            return st, path
        for d in "UDLR":
            n = step(st, d)
            if n is None or any(n[t - 1] != t for t in locked):
                continue
            k = key(n)
            if k not in seen:
                seen[k] = 1
                q.append((n, path + d))
    raise RuntimeError("phase unsolvable")


def compress(path):
    out, i = [], 0
    while i < len(path):
        j = i
        while j < len(path) and path[j] == path[i]:
            j += 1
        out.append(path[i] + (str(j - i) if j - i > 1 else ""))
        i = j
    return " ".join(out)


def solve(s):
    lines = []
    s, p = phase(s, [1, 2], [])
    s, p2 = phase(s, [1, 2, 3, 4], [1, 2])
    lines.append((compress(p + p2), "Row 1"))
    s, p = phase(s, [5, 6], [1, 2, 3, 4])
    s, p2 = phase(s, [5, 6, 7, 8], [1, 2, 3, 4, 5, 6])
    lines.append((compress(p + p2), "Row 2"))
    s, p = phase(s, list(range(9, 16)), list(range(1, 9)))
    lines.append((compress(p), "Last 8"))
    return lines


if __name__ == "__main__":
    import re
    s = tuple(int(x) for x in re.findall(r"\d+", sys.argv[1]))
    for moves, name in solve(s):
        print(f"{moves} // {name}")
