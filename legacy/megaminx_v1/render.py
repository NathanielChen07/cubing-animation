"""Render the megaminx WR reconstruction video (1080x1920, vertical)."""
import sys
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.spatial.transform import Rotation as Rot, Slerp

from minx import (STICKERS, NARR, NORMALS, FACE_NAMES, CUT_D, VERTS, NS, rot, layer_mask, perm_for, apply)
from verify import (solved_colors, GPERM, move_perm, wide_perm, reorient, CENTER_IDX, FI, is_solved, ALL)
from solve_data import parse_scramble, parse_recon, SPLITS, FINAL

W, H, FPS = 1080, 1920, 30
SS = 2  # supersampling for the puzzle

# ----------------------------------------------------------------------------- fonts
HN = "/System/Library/Fonts/HelveticaNeue.ttc"
PTM = "/System/Library/Fonts/Supplemental/PTMono.ttc"


def font(path, size, index=0):
    return ImageFont.truetype(path, size, index=index)


F_HEAD = font(HN, 30, 1)
F_TITLE_SM = font(HN, 62, 1)
F_TITLE_BIG = font(HN, 158, 1)
F_MEGA = font(HN, 168, 1)
F_STEP = font(HN, 92, 9)
F_MONO_SCR = font(PTM, 40, 0)
F_MONO_REC = font(PTM, 27, 0)
F_MONO_SM = font(PTM, 21, 0)
F_MONO_XS = font(PTM, 18, 1)
F_MONO_HEAD = font(PTM, 24, 0)

CREAM = (239, 236, 228)
INK = (18, 18, 18)
DONE = (178, 174, 165)
MARK = (70, 96, 160)
MARK_DONE = (172, 180, 200)

COLORS = {
    "W": (242, 242, 238), "Y": (255, 212, 0), "P": (128, 62, 205), "K": (255, 122, 182),
    "R": (222, 28, 40), "O": (255, 136, 28), "B": (28, 72, 205), "C": (92, 200, 242),
    "F": (0, 152, 72), "L": (152, 226, 58), "G": (142, 142, 146), "E": (240, 220, 168),
}

# ----------------------------------------------------------------------------- geometry
EDGES = []
dmin = min(np.linalg.norm(VERTS[i] - VERTS[j]) for i in range(20) for j in range(i + 1, 20))
for i in range(20):
    for j in range(i + 1, 20):
        if abs(np.linalg.norm(VERTS[i] - VERTS[j]) - dmin) < 1e-6:
            EDGES.append((i, j))


def cap_polygon(fi):
    n = NARR[fi]
    pts = []
    for i, j in EDGES:
        a, b = VERTS[i] @ n - CAP_D, VERTS[j] @ n - CAP_D
        if a * b < 0:
            t = a / (a - b)
            pts.append(VERTS[i] + t * (VERTS[j] - VERTS[i]))
    pts = np.array(pts)
    c = pts.mean(0)
    ref = pts[0] - c
    ref2 = np.cross(n, ref)
    ang = np.arctan2((pts - c) @ ref2, (pts - c) @ ref)
    return pts[np.argsort(ang)]


CELL = np.array([s["poly"] for s in STICKERS], dtype=object)
STK_FACE = np.array([s["face"] for s in STICKERS])
def _inset(poly, n, c, g):
    k = len(poly)
    lines = []
    for i in range(k):
        a, b = poly[i], poly[(i + 1) % k]
        m = np.cross(n, b - a); m /= np.linalg.norm(m)
        if (c - a) @ m < 0:
            m = -m
        lines.append((a + g * m, b - a))
    out = []
    for i in range(k):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        ts, *_ = np.linalg.lstsq(A, p2 - p1, rcond=None)
        out.append(p1 + ts[0] * d1)
    return np.array(out)


INSET = [_inset(s["poly"], NARR[s["face"]], s["cent"], 0.022) for s in STICKERS]
MASKS = [layer_mask(i) for i in range(12)]
# true depth of the cut plane (through the cut lines on the neighbouring faces)
_m0 = MASKS[0]
CAP_D = min(v @ NARR[0] for i in np.where(_m0)[0] if STICKERS[i]["face"] != 0 for v in STICKERS[i]["poly"])

# camera
EYE = 6.4 * np.array([0.40, 0.80, 1.0]) / np.linalg.norm([0.40, 0.80, 1.0])
_f = -EYE / np.linalg.norm(EYE)
_r = np.cross(_f, [0, 1, 0]); _r /= np.linalg.norm(_r)
_u = np.cross(_r, _f)
FOCAL = 1480.0
PBOX = 900  # puzzle box size (output px)
PCX, PCY = W // 2, 1050  # puzzle centre on screen
LIGHT = np.array([0.25, 0.9, 0.55]); LIGHT /= np.linalg.norm(LIGHT)


CAPS = [cap_polygon(i) for i in range(12)]


def project(P):
    v = P - EYE
    x, y, z = v @ _r, v @ _u, v @ _f
    s = FOCAL * SS / z
    return np.stack([PBOX * SS / 2 + x * s, PBOX * SS / 2 - y * s], -1)


def shade(col, n):
    k = 0.60 + 0.40 * max(0.0, float(n @ LIGHT))
    h = max(0.0, float(n @ (EYE / np.linalg.norm(EYE))))
    spec = 18 * h ** 12
    return tuple(int(min(255, c * k + spec)) for c in col)


def draw_puzzle(colors, P, move=None, frac=0.0):
    """colors: per-sticker letters. P: presentation rotation (3x3).
    move: dict(plane, side, R_axis, angle) or dict(rotA, rotB) for a whole-puzzle slerp."""
    img = Image.new("RGBA", (PBOX * SS, PBOX * SS), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)

    def draw_group(idx, M, caps):
        for poly, normal in caps:
            nw = M @ normal
            pw = poly @ M.T
            if nw @ (EYE - pw.mean(0)) <= 0:
                continue
            dr.polygon([tuple(p) for p in project(pw)], fill=(10, 10, 10))
        for i in idx:
            nw = M @ NARR[STK_FACE[i]]
            cw = M @ STICKERS[i]["cent"]
            if nw @ (EYE - cw) <= 0:
                continue
            dr.polygon([tuple(p) for p in project(CELL[i] @ M.T)], fill=(16, 16, 16))
            dr.polygon([tuple(p) for p in project(INSET[i] @ M.T)], fill=shade(COLORS[colors[i]], nw))

    if move is None or move.get("kind") == "rot":
        M = P
        if move is not None:
            M = P @ move["slerp"](frac)
        draw_group(range(NS), M, [])
    else:
        fi, side = move["plane"], move["side"]
        mask = MASKS[fi]
        Rp = rot(move["axis"], move["angle"] * frac)
        plus = np.where(mask)[0]
        minus = np.where(~mask)[0]
        n = NARR[fi]
        cap_plus = [(CAPS[fi], -n)]   # bottom of the layer
        cap_minus = [(CAPS[fi], n)]   # top of the remainder
        Mplus = P @ (Rp if side > 0 else np.eye(3))
        Mminus = P @ (Rp if side < 0 else np.eye(3))
        cam_plus = (P @ n) @ EYE > CAP_D
        groups = [(minus, Mminus, cap_minus), (plus, Mplus, cap_plus)]
        if not cam_plus:
            groups.reverse()
        for g in groups:
            draw_group(*g)
    return img.resize((PBOX, PBOX), Image.LANCZOS)


# ----------------------------------------------------------------------------- timeline
def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class Ev:
    pass


def build_timeline():
    base = solved_colors(1)
    state = apply(base, GPERM[1])  # WCA orientation: white top, green front (green sits at BR in our frame)
    P0 = rot(np.array([0, 1.0, 0]), np.radians(-144))
    events = []
    T = {}
    t = 0.0
    T["intro"] = (0.0, 3.2)
    t = 3.6
    # --- scramble
    toks, _ = parse_scramble()
    T["scr_start"] = t
    dt = 0.128
    for k, tok in enumerate(toks):
        e = Ev(); e.t0 = t; e.t1 = t + dt; e.a0 = t; e.a1 = t + dt * 0.86
        e.phase = "scr"; e.idx = k
        e.before = state.copy()
        if tok in ("U", "U'"):
            q = 1 if tok == "U" else -1
            e.move = dict(plane=FI["U"], side=1, axis=NORMALS["U"], angle=-np.radians(72) * q)
            state = apply(state, move_perm("U", q))
        else:
            amt = 2 if tok[1:] == "++" else -2
            if tok[0] == "D":
                e.move = dict(plane=FI["U"], side=-1, axis=NORMALS["D"], angle=-np.radians(72) * amt)
                state = apply(state, wide_perm("D", "U", amt))
            else:
                e.move = dict(plane=FI["R"], side=-1, axis=NORMALS["DBL"], angle=-np.radians(72) * amt)
                state = apply(state, wide_perm("DBL", "R", amt))
        e.P = P0
        events.append(e)
        t += dt
    T["scr_end"] = t
    t += 0.7
    # --- solve
    steps = parse_recon()
    flat = []  # (step_index, token_index_in_step, token)
    for si, st in enumerate(steps):
        for ti, tok in enumerate(st["tokens"]):
            flat.append((si, ti, tok))
    # inspection: first rotation [BW] happens before the timer
    T["card_switch"] = t
    t += 0.5
    si, ti, tok = flat[0]
    newstate, M = reorient(state, *tok[2])
    e = Ev(); e.t0 = t; e.t1 = t + 1.1; e.a0 = t; e.a1 = t + 1.0
    e.phase = "insp"; e.idx = 0; e.before = state.copy()
    rs = Rot.from_matrix(np.stack([P0, M]))
    e.move = dict(kind="rot", slerp=lambda f, s=Slerp([0, 1], rs): s([f]).as_matrix()[0])
    e.P = np.eye(3)
    events.append(e)
    state = newstate
    t += 1.3
    T0 = t
    T["solve_start"] = T0
    # weights per token, grouped into split segments
    seg_ends = [i for i, st in enumerate(steps) if st["name"] in SPLITS]
    seg_times = [SPLITS[steps[i]["name"]] for i in seg_ends]
    rest = flat[1:]
    weights = []
    prev_step = 0
    for si, ti, tok in rest:
        if tok[1] == "rot":
            w = 1.5
        else:
            w = 1.35 if abs(tok[2][1]) == 2 else 1.0
        if si != prev_step and ti == 0:
            w += 0.9  # recognition pause at the start of a step
        prev_step = si
        weights.append(w)
    weights = np.array(weights)
    slot_start = np.zeros(len(rest)); slot_end = np.zeros(len(rest))
    seg_t0 = 0.0
    lo = 0
    for se, stime in zip(seg_ends, seg_times):
        hi = max(i for i, (si, ti, tok) in enumerate(rest) if si <= se) + 1
        ws = weights[lo:hi]
        cum = np.concatenate([[0], np.cumsum(ws)]) / ws.sum() * (stime - seg_t0) + seg_t0
        slot_start[lo:hi] = cum[:-1]; slot_end[lo:hi] = cum[1:]
        lo, seg_t0 = hi, stime
    for k, (si, ti, tok) in enumerate(rest):
        e = Ev(); e.phase = "solve"; e.idx = k + 1; e.step = si; e.tokidx = ti
        e.t0 = T0 + slot_start[k]; e.t1 = T0 + slot_end[k]
        if tok[1] == "rot":
            dur = 0.30
        else:
            dur = 0.20 if abs(tok[2][1]) == 2 else 0.15
        dur = min(dur, (e.t1 - e.t0) * 0.92)
        e.a1 = e.t1; e.a0 = e.t1 - dur
        e.before = state.copy()
        e.P = np.eye(3)
        if tok[1] == "rot":
            newstate, M = reorient(state, *tok[2])
            rs = Rot.from_matrix(np.stack([np.eye(3), M]))
            e.move = dict(kind="rot", slerp=lambda f, s=Slerp([0, 1], rs): s([f]).as_matrix()[0])
            state = newstate
        else:
            face, q = tok[2]
            e.move = dict(plane=FI[face], side=1, axis=NORMALS[face], angle=-np.radians(72) * q)
            state = apply(state, move_perm(face, q))
        events.append(e)
    assert is_solved(state)
    T["solve_end"] = T0 + FINAL
    T["outro"] = (T["solve_end"] + 2.2, T["solve_end"] + 7.2)
    T["end"] = T["solve_end"] + 7.4
    return events, T, state, steps, flat, P0, apply(base, GPERM[1])


EVENTS, TL, FINAL_STATE, STEPS, FLAT, P0, START_STATE = build_timeline()
SCR_TOKS, _ = parse_scramble()
N_MOVES = sum(1 for s, t, tok in FLAT if tok[1] == "move")


def puzzle_at(t):
    """returns (colors, P, move, frac)"""
    if t < TL["scr_start"]:
        a, b = TL["intro"]
        sway = np.radians(16) * (1 - ease((t - 0.0) / (TL["scr_start"] - 0.2))) * np.sin(t * 1.6)
        return START_STATE, rot(np.array([0, 1.0, 0]), sway) @ P0, None, 0
    if t >= EVENTS[-1].a1:
        P = np.eye(3)
        if t > TL["solve_end"] + 0.8:
            u = t - (TL["solve_end"] + 0.8)
            ang = np.radians(40) * ease(u / 1.5) * 1 + np.radians(14) * max(0, u - 1.5)
            P = rot(np.array([0, 1.0, 0]), ang)
        return FINAL_STATE, P, None, 0
    # find the event active or last completed
    cur = None
    for e in EVENTS:
        if e.a0 <= t < e.a1:
            return e.before, e.P, e.move, ease((t - e.a0) / (e.a1 - e.a0))
        if t >= e.a1:
            cur = e
        else:
            break
    if cur is None:
        return START_STATE, P0, None, 0
    # after cur completed: the state is the next event's before
    i = EVENTS.index(cur)
    nxt = EVENTS[i + 1]
    return nxt.before, nxt.P if nxt.phase != "insp" else P0, None, 0


def current_event(t, phase):
    best = None
    for e in EVENTS:
        if e.phase == phase and e.t0 <= t:
            best = e
    return best


# ----------------------------------------------------------------------------- static art
def make_background():
    y = np.linspace(0, 1, H)[:, None]
    x = np.linspace(-1, 1, W)[None, :]
    top = np.array([104, 136, 222.0]); bot = np.array([26, 74, 196.0])
    g = top * (1 - y[..., None]) + bot * y[..., None]
    g = np.broadcast_to(g, (H, W, 3)).copy()
    r = np.sqrt((x * 0.9) ** 2 + ((y - 0.52) * 1.6) ** 2)
    g *= (1.08 - 0.28 * np.clip(r, 0, 1.4))[..., None]
    rng = np.random.default_rng(3)
    g += rng.normal(0, 3.0, (H, W, 1))
    img = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8), "RGB")
    # puzzle shadow
    sh = Image.new("L", (W, H), 0)
    ImageDraw.Draw(sh).ellipse([PCX - 300, PCY + 290, PCX + 300, PCY + 400], fill=120)
    sh = sh.filter(ImageFilter.GaussianBlur(38))
    dark = Image.new("RGB", (W, H), (8, 20, 70))
    img = Image.composite(dark, img, sh)
    return img


def seg_polys(x, y, w, h, t):
    """7-segment polygons for a digit cell at (x,y) size (w,h), thickness t."""
    m = t / 2
    hz = lambda cx, cy: [(cx - w / 2 + m, cy), (cx - w / 2 + t, cy - m), (cx + w / 2 - t, cy - m), (cx + w / 2 - m, cy),
                         (cx + w / 2 - t, cy + m), (cx - w / 2 + t, cy + m)]
    vt = lambda cx, cy0, cy1: [(cx, cy0 + m), (cx + m, cy0 + t), (cx + m, cy1 - t), (cx, cy1 - m), (cx - m, cy1 - t), (cx - m, cy0 + t)]
    cx = x + w / 2
    return {
        "a": hz(cx, y + m), "g": hz(cx, y + h / 2), "d": hz(cx, y + h - m),
        "f": vt(x + m, y, y + h / 2), "b": vt(x + w - m, y, y + h / 2),
        "e": vt(x + m, y + h / 2, y + h), "c": vt(x + w - m, y + h / 2, y + h),
    }


DIGITS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc",
          "7": "abc", "8": "abcdefg", "9": "abcdfg"}

# ----------------------------------------------------------------------------- cards
STAGE = {"Star-1": "WHITE STAR", "WE": "WHITE STAR", "OLL": "LAST LAYER", "PLL": "LAST LAYER"}
for nm in ["WPE", "WEB", "WFP", "WBR", "WRF"]:
    STAGE[nm] = "F2L PAIR"
for nm in ["EL", "ELB", "EOL", "EO", "EPO", "PC", "PCO", "PFC", "FG", "FGC", "FRG", "RK", "RKG", "RBK", "BLK"]:
    STAGE[nm] = "S2L"


def recon_layout():
    """Lay the reconstruction out into rows: list of rows, each a list of (flat_index, text, is_rot)."""
    maxc = 31
    rows = []
    fi = 0
    for si, st in enumerate(STEPS):
        row, n = [], 0
        for ti, tok in enumerate(st["tokens"]):
            txt = tok[0].replace("’", "'")
            if n + len(txt) > maxc and row:
                rows.append((si, row)); row, n = [], 0
            row.append((fi, txt, tok[1] == "rot"))
            n += len(txt) + 1
            fi += 1
        rows.append((si, row))
    return rows


REC_ROWS = recon_layout()


BG = make_background()

# --- v2 overlay design (spliced into render.py between seg_polys and frame_bytes) ---
AVC = "/System/Library/Fonts/Avenir Next Condensed.ttc"
AVN = "/System/Library/Fonts/Avenir Next.ttc"
SFM = "/System/Library/Fonts/SFNSMono.ttf"


def mono(size, weight="Bold"):
    f = ImageFont.truetype(SFM, size)
    f.set_variation_by_name(weight)
    return f


G_HEAD = font(AVC, 42, 8)
G_SUB = font(AVN, 20, 2)
G_FOOT = font(AVN, 20, 5)
G_STEPNAME = font(AVC, 108, 8)
G_STEPNAME_SM = font(AVC, 84, 8)
G_LABEL = font(AVN, 21, 2)
G_STAGE = font(AVN, 22, 0)
G_BIG = font(AVC, 252, 8)
STAMP_VIS_W = 272  # stamp width after rotation, without shadow padding
NUM_X = (W - (G_BIG.getlength("29.93") + 24 + STAMP_VIS_W)) / 2
G_PILL = font(AVC, 36, 8)
G_PILL2 = font(AVN, 30, 2)
G_NAME = font(AVN, 50, 8)
G_EVENT = font(AVN, 26, 5)
G_STATN = font(AVC, 54, 8)
G_STATL = font(AVN, 19, 2)
M_SCR = mono(38, "Bold")
M_REC = mono(26, "Semibold")
M_CNT = mono(30, "Semibold")

ACC = (255, 204, 46)
NAVY = (9, 16, 42)
GLASS = (9, 16, 42, 218)
PANEL = (26, 37, 76, 240)
WHITE = (255, 255, 255)
DIMT = (112, 124, 160)
DONE2 = (78, 90, 128)
MARK2 = (140, 180, 255)
MARK2_DONE = (64, 84, 136)
TRACK = (40, 52, 92)

CARD_X, CARD_W, CARD_Y = 72, 936, 226


def text_w(f, s):
    return f.getlength(s)


def glass_card(h):
    img = Image.new("RGBA", (CARD_W + 40, h + 40), (0, 0, 0, 0))
    sh = Image.new("L", img.size, 0)
    ImageDraw.Draw(sh).rounded_rectangle([20, 28, CARD_W + 20, h + 26], radius=28, fill=120)
    sh = sh.filter(ImageFilter.GaussianBlur(12))
    img.paste((0, 8, 40, 255), (0, 0), sh)
    card = Image.new("RGBA", img.size, (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    cd.rounded_rectangle([20, 20, CARD_W + 19, h + 19], radius=28, fill=GLASS)
    cd.rounded_rectangle([20, 20, CARD_W + 19, h + 19], radius=28, outline=(255, 255, 255, 40), width=2)
    img.alpha_composite(card)
    return img, ImageDraw.Draw(img)


def header(d, title, sub, right_main, right_dim=""):
    d.text((50, 38), title, font=G_HEAD, fill=ACC)
    d.text((50 + text_w(G_HEAD, title) + 16, 56), sub, font=G_SUB, fill=DIMT)
    rx = CARD_W - 10 - text_w(M_CNT, right_main + right_dim)
    d.text((rx, 46), right_main, font=M_CNT, fill=WHITE)
    if right_dim:
        d.text((rx + text_w(M_CNT, right_main), 46), right_dim, font=M_CNT, fill=DIMT)


def progress(d, frac):
    x0, x1, y = 50, CARD_W - 10, 100
    d.rounded_rectangle([x0, y, x1, y + 6], radius=3, fill=TRACK)
    if frac > 0:
        d.rounded_rectangle([x0, y, x0 + max(6, (x1 - x0) * min(frac, 1)), y + 6], radius=3, fill=ACC)


def pill_token(d, x, y, txt, f, h):
    tw = text_w(f, txt)
    d.rounded_rectangle([x - 8, y - 4, x + tw + 8, y + h], radius=10, fill=ACC)
    d.text((x, y), txt, font=f, fill=NAVY)


def scramble_card(t):
    e = current_event(t, "scr")
    if t < TL["scr_start"]:
        cur = -1
    elif t >= TL["scr_end"]:
        cur = len(SCR_TOKS)
    else:
        cur = e.idx
    per = 8
    rows = [SCR_TOKS[i:i + per] for i in range(0, len(SCR_TOKS), per)]
    crow = min(max(cur, 0), len(SCR_TOKS) - 1) // per
    first = min(max(crow - 1, 0), len(rows) - 3)
    h = 330
    shown = min(max(cur + 1, 0), len(SCR_TOKS))
    img, d = glass_card(h)
    header(d, "SCRAMBLE", "WCA OFFICIAL", f"{shown:02d}", f" / {len(SCR_TOKS)}")
    progress(d, shown / len(SCR_TOKS))
    cellw = (CARD_W - 70) / per
    for r in range(3):
        ri = first + r
        y = 132 + r * 58
        for c, tok in enumerate(rows[ri]):
            gi = ri * per + c
            x = 54 + c * cellw
            if gi < cur:
                d.text((x, y), tok, font=M_SCR, fill=DONE2)
            elif gi == cur:
                pill_token(d, x, y, tok, M_SCR, 46)
            else:
                d.text((x, y), tok, font=M_SCR, fill=WHITE)
    d.text((50, h - 22), "Final round  ·  Attempt 4", font=G_FOOT, fill=DIMT)
    return img


def solve_card(t):
    if t < TL["solve_start"]:
        cur = 0 if t >= EVENTS[len(SCR_TOKS)].t0 else -1
        el = 0.0
    else:
        e = current_event(t, "solve")
        cur = e.idx if e else 0
        if t >= TL["solve_end"]:
            cur = len(FLAT)
        el = min(t - TL["solve_start"], FINAL)
    step = FLAT[min(max(cur, 0), len(FLAT) - 1)][0]
    if cur >= len(FLAT):
        step = len(STEPS) - 1
    h = 470
    img, d = glass_card(h)
    header(d, "SOLVE", "REAL-TIME RECONSTRUCTION", f"+{el:05.2f}")
    progress(d, el / FINAL)
    # step panel
    lx0, ly0, lx1, ly1 = 44, 126, 340, 126 + 318
    d.rounded_rectangle([lx0, ly0, lx1, ly1], radius=20, fill=PANEL)
    nm = STEPS[step]["name"]
    d.text((lx0 + 22, ly0 + 18), "STEP", font=G_LABEL, fill=DIMT)
    d.text((lx0 + 22 + text_w(G_LABEL, "STEP "), ly0 + 18), f"{step + 1:02d} / {len(STEPS)}", font=G_LABEL, fill=WHITE)
    disp = "STAR" if nm == "Star-1" else nm
    fsz = G_STEPNAME if text_w(G_STEPNAME, disp) < 250 else G_STEPNAME_SM
    d.text((lx0 + 20, ly0 + 40), disp, font=fsz, fill=WHITE)
    chips = ["W"] if nm in ("Star-1", "WE") else (["Y"] if nm in ("OLL", "PLL") else list(nm))
    for k, c in enumerate(chips):
        x = lx0 + 24 + k * 50
        d.ellipse([x, ly0 + 178, x + 38, ly0 + 216], fill=COLORS[c], outline=NAVY, width=3)
    d.text((lx0 + 22, ly0 + 232), STAGE[nm], font=G_STAGE, fill=ACC)
    for k in range(len(STEPS)):
        x = lx0 + 24 + k * 10.6
        done = k < step or cur >= len(FLAT)
        col = WHITE if done else (ACC if k == step else TRACK)
        d.ellipse([x, ly0 + 282, x + 7, ly0 + 289], fill=col)
    # reconstruction text
    rx, ry0, lh, nrows = 368, 130, 39, 8
    crow = 0
    for r, (si, row) in enumerate(REC_ROWS):
        if any(fi <= cur for fi, _, _ in row):
            crow = r
    first = min(max(crow - 2, 0), max(0, len(REC_ROWS) - nrows))
    gap = 15.6
    for r in range(nrows):
        ri = first + r
        if ri >= len(REC_ROWS):
            break
        si, row = REC_ROWS[ri]
        y = ry0 + r * lh
        x = rx
        for fi, txt, isrot in row:
            tw = text_w(M_REC, txt)
            if fi < cur:
                d.text((x, y), txt, font=M_REC, fill=MARK2_DONE if isrot else DONE2)
            elif fi == cur:
                pill_token(d, x, y, txt, M_REC, 32)
            else:
                d.text((x, y), txt, font=M_REC, fill=MARK2 if isrot else WHITE)
            x += tw + gap
    d.text((50, h - 22), "Juan Pablo Huanqui  ·  Latin America Cubing Tour – Santiago 2017", font=G_FOOT, fill=DIMT)
    return img


def title_card(outro=False):
    img = Image.new("RGBA", (W, 520), (0, 0, 0, 0))
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    d = ImageDraw.Draw(img)
    # pill row
    p1 = "WORLD RECORD"
    p2 = "MEGAMINX  ·  SINGLE"
    w1 = text_w(G_PILL, p1) + 44
    w2 = text_w(G_PILL2, p2)
    x = (W - (w1 + 18 + w2)) / 2
    d.rounded_rectangle([x, 0, x + w1, 56], radius=28, fill=ACC)
    d.text((x + 22, 4), p1, font=G_PILL, fill=NAVY)
    d.text((x + w1 + 18, 10), p2, font=G_PILL2, fill=WHITE)
    # big time
    s = "29.93"
    bw = text_w(G_BIG, s)
    sd.text((NUM_X + 6, 40 + 10), s, font=G_BIG, fill=(0, 10, 60, 150))
    d_big = (NUM_X, 40)
    # name
    nm = "JUAN PABLO HUANQUI"
    sd.text(((W - text_w(G_NAME, nm)) / 2 + 3, 356), nm, font=G_NAME, fill=(0, 10, 60, 150))
    img2 = Image.new("RGBA", img.size, (0, 0, 0, 0))
    img2.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(8)))
    img2.alpha_composite(img)
    img = img2
    d = ImageDraw.Draw(img)
    d.text(d_big, s, font=G_BIG, fill=WHITE)
    d.text(((W - text_w(G_NAME, nm)) / 2, 352), nm, font=G_NAME, fill=WHITE)
    if not outro:
        sub = "Latin America Cubing Tour  ·  Santiago, Chile  ·  2017"
        d.text(((W - text_w(G_EVENT, sub)) / 2, 428), sub, font=G_EVENT, fill=(206, 218, 255))
    else:
        stats = [(str(N_MOVES), "MOVES"), (f"{N_MOVES / FINAL:.2f}", "TPS"), (str(len(STEPS)), "STEPS")]
        bw_, gap = 200, 22
        x0 = (W - (3 * bw_ + 2 * gap)) / 2
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        for k, (n, l) in enumerate(stats):
            bx = x0 + k * (bw_ + gap)
            ld.rounded_rectangle([bx, 424, bx + bw_, 516], radius=18, fill=GLASS)
        img.alpha_composite(layer)
        d = ImageDraw.Draw(img)
        for k, (n, l) in enumerate(stats):
            bx = x0 + k * (bw_ + gap)
            d.text((bx + (bw_ - text_w(G_STATN, n)) / 2, 424), n, font=G_STATN, fill=ACC if k == 1 else WHITE)
            d.text((bx + (bw_ - text_w(G_STATL, l)) / 2, 486), l, font=G_STATL, fill=DIMT)
    return img


TITLE_IN = title_card(False)
TITLE_OUT = title_card(True)
TITLE_Y = 236

# ----------------------------------------------------------------------------- Gen-4 style timer
TIMER_W, TIMER_H = 1040, 250
TIMER_POS = ((W - TIMER_W) // 2, 1600)


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _body_outline(inset=0.0):
    cx = TIMER_W / 2
    xs = np.linspace(14 + inset, TIMER_W - 14 - inset, 400)
    d = np.abs(xs - cx)
    bump = _smooth((215 - d) / 80)           # centre console bulge
    rise = 0.085 * d                         # wings rise toward the ends
    top = 84 - rise + (-50) * bump
    bot = 198 - rise + 34 * bump
    # round the wing tips
    half = TIMER_W / 2 - 14 - inset
    tip = np.clip((d - (half - 46)) / 46, 0, 1)
    pinch = (1 - np.sqrt(np.clip(1 - tip ** 2, 0, 1)))
    mid = (top + bot) / 2
    top = top + (mid - top) * pinch + inset
    bot = bot - (bot - mid) * pinch - inset
    return list(zip(xs, top)) + list(zip(xs[::-1], bot[::-1]))


def _hand_icon(size, mirror=False):
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    s = size / 100
    k = (20, 20, 20)
    d.rounded_rectangle([30 * s, 44 * s, 72 * s, 88 * s], radius=14 * s, fill=k)
    for i, (fx, top) in enumerate([(30, 14), (41, 8), (52, 10), (63, 18)]):
        d.rounded_rectangle([fx * s, top * s, (fx + 9) * s, 60 * s], radius=4.5 * s, fill=k)
    d.polygon([(30 * s, 62 * s), (12 * s, 44 * s), (18 * s, 38 * s), (36 * s, 54 * s)], fill=k)
    if mirror:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    return im


def make_timer():
    img = Image.new("RGBA", (TIMER_W, TIMER_H), (0, 0, 0, 0))
    # drop shadow
    sh = Image.new("L", img.size, 0)
    ImageDraw.Draw(sh).polygon([(x, y + 14) for x, y in _body_outline()], fill=150)
    img.paste((0, 6, 30, 255), (0, 0), sh.filter(ImageFilter.GaussianBlur(10)))
    d = ImageDraw.Draw(img)
    d.polygon(_body_outline(), fill=(14, 14, 16))
    d.polygon(_body_outline(5), fill=(30, 31, 36))
    # blue pixel-mosaic pads
    rng = np.random.default_rng(7)
    cell = 13
    gw, gh = TIMER_W // cell + 1, TIMER_H // cell + 1
    xs = (np.arange(gw)[None, :] * cell) / TIMER_W
    ys = (np.arange(gh)[:, None] * cell) / TIMER_H
    t = np.clip(0.55 * xs + 0.45 * ys + rng.normal(0, 0.16, (gh, gw)), 0, 1)
    t = np.abs(t - 0.5) * 2
    c0, c1 = np.array([22, 58, 168.0]), np.array([104, 212, 255.0])
    mos = c0 * (1 - t[..., None]) + c1 * t[..., None]
    mos *= rng.uniform(0.82, 1.1, (gh, gw, 1))
    mos_img = Image.fromarray(np.clip(mos, 0, 255).astype(np.uint8), "RGB").resize((gw * cell, gh * cell), Image.NEAREST)
    grid = ImageDraw.Draw(mos_img)
    for gx in range(0, gw * cell, cell):
        grid.line([gx, 0, gx, gh * cell], fill=(10, 26, 80), width=1)
    for gy in range(0, gh * cell, cell):
        grid.line([0, gy, gw * cell, gy], fill=(10, 26, 80), width=1)
    pad_mask = Image.new("L", img.size, 0)
    pm = ImageDraw.Draw(pad_mask)
    pm.polygon(_body_outline(13), fill=255)
    pm.rectangle([TIMER_W / 2 - 196, 0, TIMER_W / 2 + 196, TIMER_H], fill=0)
    img.paste(mos_img.crop((0, 0, TIMER_W, TIMER_H)), (0, 0), pad_mask)
    # yellow hand circles
    for side in (-1, 1):
        cx = TIMER_W / 2 + side * 392
        cy = 140 - 0.085 * 392 - 4
        d.ellipse([cx - 44, cy - 44, cx + 44, cy + 44], fill=(14, 14, 16))
        d.ellipse([cx - 39, cy - 39, cx + 39, cy + 39], fill=(250, 212, 36))
        hi = _hand_icon(64, mirror=(side < 0))
        img.alpha_composite(hi, (int(cx - 32), int(cy - 34)))
    # silver centre console (shield shape)
    cx = TIMER_W / 2
    con = Image.new("RGBA", img.size, (0, 0, 0, 0))
    cmask = Image.new("L", img.size, 0)
    cm = ImageDraw.Draw(cmask)
    cm.rounded_rectangle([cx - 200, 42, cx + 200, 150], radius=48, fill=255)
    cm.rounded_rectangle([cx - 160, 90, cx + 160, 222], radius=56, fill=255)
    cm.polygon([(cx - 196, 100), (cx + 196, 100), (cx + 150, 200), (cx - 150, 200)], fill=255)
    cmask = cmask.filter(ImageFilter.GaussianBlur(1.2))
    grad = np.linspace(0, 1, TIMER_H)[:, None]
    metal = (np.array([222, 225, 232.0]) * (1 - grad[..., None]) + np.array([138, 142, 152.0]) * grad[..., None])
    metal = np.broadcast_to(metal, (TIMER_H, TIMER_W, 3)).copy()
    metal += 10 * np.sin(np.linspace(0, 40, TIMER_W))[None, :, None] * 0.3
    con = Image.fromarray(np.clip(metal, 0, 255).astype(np.uint8), "RGB")
    edge = Image.new("L", img.size, 0)
    edge.paste(cmask.filter(ImageFilter.MaxFilter(9)))
    img.paste((12, 12, 14, 255), (0, 0), edge)
    img.paste(con, (0, 0), cmask)
    d = ImageDraw.Draw(img)
    # LCD
    d.rounded_rectangle([cx - 138, 56, cx + 138, 146], radius=12, fill=(40, 42, 48))
    d.rounded_rectangle([cx - 128, 64, cx + 128, 138], radius=8, fill=(176, 186, 166))
    # buttons
    px, py = cx - 128, 190
    d.ellipse([px - 19, py - 19, px + 19, py + 19], fill=(20, 20, 22))
    d.ellipse([px - 14, py - 14, px + 14, py + 14], fill=(214, 34, 40))
    d.arc([px - 7, py - 7, px + 7, py + 7], 300, 240, fill=WHITE, width=3)
    d.line([px, py - 9, px, py - 1], fill=WHITE, width=3)
    yx, yy = cx + 132, 188
    d.ellipse([yx - 20, yy - 20, yx + 20, yy + 20], fill=(20, 20, 22))
    d.ellipse([yx - 15, yy - 15, yx + 15, yy + 15], fill=(250, 212, 36))
    d.text((yx - 8, yy - 15), "C", font=font(AVN, 24, 0), fill=(20, 20, 22))
    for bx, by in ((cx + 160, 84), (cx + 168, 122)):
        d.ellipse([bx - 9, by - 9, bx + 9, by + 9], fill=(26, 26, 30))
    # emblem under the LCD (plain, no lettering)
    d.ellipse([cx - 64, 160, cx + 64, 208], fill=(16, 50, 150), outline=(14, 14, 16), width=3)
    d.ellipse([cx - 50, 168, cx + 50, 200], outline=(120, 190, 255), width=2)
    return img


TIMER = make_timer()


def draw_timer(frame, value, running, stopped):
    tim = TIMER.copy()
    d = ImageDraw.Draw(tim)
    cx = TIMER_W / 2
    s = f"{value:.3f}"
    digits = s.replace(".", "")
    cells = list(digits.rjust(5))
    dw, dh, th, sp = 36, 56, 8, 10
    total = 5 * dw + 4 * sp + 12
    x = cx - total / 2 + 4
    y0 = 73
    ink, ghost = (24, 30, 22), (163, 173, 153)
    for k, ch in enumerate(cells):
        polys = seg_polys(x, y0, dw, dh, th)
        for poly in polys.values():
            d.polygon(poly, fill=ghost)
        if ch != " ":
            for seg in DIGITS[ch]:
                d.polygon(polys[seg], fill=ink)
        x += dw + sp
        if k == 1:  # decimal point after the seconds
            d.rectangle([x - 6, y0 + dh - th, x + 1, y0 + dh], fill=ink)
            x += 8
    # status lights at the left of the LCD
    d.ellipse([cx - 172, 76, cx - 158, 90], fill=(70, 230, 100) if running else (32, 70, 44))
    d.ellipse([cx - 172, 112, cx - 158, 126], fill=(250, 60, 60) if stopped else (80, 34, 34))
    frame.alpha_composite(tim, TIMER_POS)


def with_alpha(img, a):
    if a >= 1:
        return img
    r, g, b, al = img.split()
    al = al.point(lambda v: int(v * a))
    return Image.merge("RGBA", (r, g, b, al))


def fade(t, a, b, tin=0.35, tout=0.35):
    if t < a or t > b:
        return 0.0
    return min(1.0, (t - a) / tin if tin else 1, (b - t) / tout if tout else 1)


def render_frame(fi):
    t = fi / FPS
    frame = BG.convert("RGBA")
    cols, P, mv, frac = puzzle_at(t)
    pz = draw_puzzle(cols, P, mv, frac)
    frame.alpha_composite(pz, (PCX - PBOX // 2, PCY - PBOX // 2))
    a_title = fade(t, -1, TL["intro"][1], 0, 0.4)
    if a_title > 0:
        frame.alpha_composite(with_alpha(TITLE_IN, a_title), (0, TITLE_Y))
        draw_stamp(frame, t, 0.55, a_title)
    a_scr = fade(t, TL["intro"][1] + 0.1, TL["card_switch"] + 0.25, 0.35, 0.3)
    if a_scr > 0:
        frame.alpha_composite(with_alpha(scramble_card(t), a_scr), (CARD_X - 20, CARD_Y - 20))
    a_sol = fade(t, TL["card_switch"] + 0.25, TL["outro"][0], 0.3, 0.4)
    if a_sol > 0:
        frame.alpha_composite(with_alpha(solve_card(t), a_sol), (CARD_X - 20, CARD_Y - 20))
    a_out = fade(t, TL["outro"][0], TL["end"] + 1, 0.45, 0)
    if a_out > 0:
        frame.alpha_composite(with_alpha(TITLE_OUT, a_out), (0, TITLE_Y))
        draw_stamp(frame, t, TL["outro"][0] + 0.35, a_out)
    # callout the moment the timer stops
    tc = TL["solve_end"] + 0.12
    if tc <= t < TL["outro"][0] + 0.3:
        u = (t - tc) / 0.3
        a_c = min(1.0, u * 4) * min(1.0, (TL["outro"][0] + 0.3 - t) / 0.3)
        paste_scaled(frame, CALLOUT, W / 2, PCY + 10, pop_scale(u, 1.6), a_c)
    if t < TL["intro"][1]:
        draw_timer(frame, FINAL, False, True)
    elif t < TL["solve_start"]:
        draw_timer(frame, 0.0, False, False)
    elif t < TL["solve_end"]:
        draw_timer(frame, t - TL["solve_start"], True, False)
    else:
        draw_timer(frame, FINAL, False, True)
    return frame


# ----------------------------------------------------------------------------- "first sub-30" art
G_STAMP_TOP = font(AVN, 23, 8)
G_STAMP_BIG = font(AVC, 82, 8)
BIG_W = text_w(G_BIG, "29.93")


def _with_shadow(img, blur=10, off=(6, 10), alpha=150):
    pad = 40
    out = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", out.size, (0, 0, 0, 0))
    a = img.split()[3].point(lambda v: v * alpha // 255)
    sh.paste((0, 8, 50, 255), (pad + off[0], pad + off[1]), a)
    out.alpha_composite(sh.filter(ImageFilter.GaussianBlur(blur)))
    out.alpha_composite(img, (pad, pad))
    return out


def make_stamp():
    w, h = 246, 146
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=20, fill=ACC)
    d.rounded_rectangle([8, 8, w - 9, h - 9], radius=14, outline=NAVY, width=4)
    t1 = "FIRST EVER"
    d.text(((w - text_w(G_STAMP_TOP, t1)) / 2, 17), t1, font=G_STAMP_TOP, fill=NAVY)
    t2 = "SUB-30"
    d.text(((w - text_w(G_STAMP_BIG, t2)) / 2, 37), t2, font=G_STAMP_BIG, fill=NAVY)
    return _with_shadow(im.rotate(-11, expand=True, resample=Image.BICUBIC), blur=8, off=(5, 8))


def make_callout():
    t1, t2 = "FIRST EVER SUB-30", "THE FIRST MEGAMINX SINGLE UNDER 30 SECONDS"
    f1 = font(AVC, 112, 8)
    while text_w(f1, t1) > 820:
        f1 = font(AVC, f1.size - 4, 8)
    f2 = font(AVN, 27, 2)
    w, h = 900, 214
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=26, fill=ACC)
    d.rounded_rectangle([10, 10, w - 11, h - 11], radius=18, outline=NAVY, width=5)
    d.text(((w - text_w(f1, t1)) / 2, 18), t1, font=f1, fill=NAVY)
    d.rounded_rectangle([60, 146, w - 60, 190], radius=22, fill=NAVY)
    d.text(((w - text_w(f2, t2)) / 2, 152), t2, font=f2, fill=ACC)
    return _with_shadow(im.rotate(4, expand=True, resample=Image.BICUBIC), blur=14, off=(8, 14), alpha=170)


STAMP = make_stamp()
CALLOUT = make_callout()


def pop_scale(u, start=1.8):
    """slam-in: big -> slightly under 1 -> 1."""
    if u >= 1:
        return 1.0
    if u < 0.7:
        v = u / 0.7
        return start + (0.94 - start) * (v * v)
    v = (u - 0.7) / 0.3
    return 0.94 + 0.06 * (1 - (1 - v) ** 2)


def paste_scaled(frame, art, cx, cy, scale, alpha):
    if alpha <= 0:
        return
    if abs(scale - 1) > 1e-3:
        art = art.resize((max(1, int(art.width * scale)), max(1, int(art.height * scale))), Image.BICUBIC)
    frame.alpha_composite(with_alpha(art, min(1.0, alpha)), (int(cx - art.width / 2), int(cy - art.height / 2)))


def draw_stamp(frame, t, t_in, alpha):
    u = (t - t_in) / 0.32
    if u < 0:
        return
    cx = NUM_X + BIG_W + 24 + STAMP_VIS_W / 2
    cy = TITLE_Y + 190
    paste_scaled(frame, STAMP, cx, cy, pop_scale(u), alpha * min(1, u * 4))


def frame_bytes(fi):
    fr = render_frame(fi)
    r, g, b, a = fr.split()
    return Image.merge("RGBA", (b, g, r, a)).tobytes()


if __name__ == "__main__":
    nframes = int(TL["end"] * FPS)
    if len(sys.argv) > 1 and sys.argv[1] == "stills":
        for tt in map(float, sys.argv[2:]):
            render_frame(int(tt * FPS)).convert("RGB").save(f"/private/tmp/claude-501/s/434201919200/scratchpad/still_{tt:05.1f}.png")
        print("timeline", {k: v for k, v in TL.items()}, "frames", nframes)
        sys.exit()
    out = sys.argv[1]
    enc = subprocess.Popen(["/private/tmp/claude-501/s/434201919200/scratchpad/encoder", str(W), str(H), str(FPS), out],
                           stdin=subprocess.PIPE)
    from multiprocessing import Pool
    with Pool(9) as pool:
        for k, buf in enumerate(pool.imap(frame_bytes, range(nframes), chunksize=8)):
            enc.stdin.write(buf)
            if k % 150 == 0:
                print(f"frame {k}/{nframes}", flush=True)
    enc.stdin.close()
    enc.wait()
    print("done", out)
