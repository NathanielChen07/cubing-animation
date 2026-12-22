"""Scramble + reconstruction text and parsing."""
import re

SCRAMBLE = """R-- D++ R-- D-- R-- D-- R-- D++ R++ D++ U
R-- D++ R++ D++ R-- D-- R-- D++ R-- D-- U'
R-- D-- R++ D++ R-- D++ R-- D-- R-- D-- U'
R-- D++ R++ D-- R++ D++ R-- D-- R-- D-- U'
R++ D-- R++ D-- R++ D-- R-- D-- R++ D-- U'
R-- D++ R-- D++ R-- D-- R-- D-- R++ D++ U
R-- D++ R-- D++ R++ D-- R++ D-- R++ D++ U"""

RECON = """[BW] U’ R’ [LE] R2 U’ F2 L dR2 U’ F R’ // Star-1
[YO] U’ [OE] U2 [OP] R2’ // WE
[OP] U2’ R U R’ U’ F R’ F’ R // WPE
[OP] U R’ U’ R U R2’ U’ U’ R2 // WEB
[OP] U [CF] R U R’ // WFP
[GF] U R’ U’ R [KR] R2 U2 F U’ F’ // WBR
[GF] R U’ U’ R2’ [KR] F’ R F // WRF
[KR] R [YL] R2’ F2 // EL
[YL] U’ U’ R2 U’ [KL] U’ R U’ R’ // ELB
[YL] R2’ [YO] R’ U R U’ R U // EOL
[YO] R2’ F U R // EO
[YC] U2’ R U R’ U2 R2 U’ R2’ // EPO
[YC] U’ U’ R’ F R // PC
[KG] R2’ U’ R U U R’ U [YG] R’ U’ U’ R // PCO
[YG] U L R U’ U’ F // PFC
[YG] R2’ F R // FG
[YK] R’ U2’ R U R’ U’ U’ // FGC
[KR] U2 R U’ R’ U2 R2 U’ R’ U2 // FRG
[YK] U’ R’ F R // RK
[YL] R U2 R’ R’ U2’ R // RKG
[YL] U R U’ R’ U’ R F R’ F’ // RBK
[YL] U U R U’ R’ U R U R’ // BLK
[YL] F R U2 R’ U’ U’ F’ U // OLL
[YO] bR’ R bR R’ U’ R’ U R2 U R’ U’ R’ F R F’ // PLL"""

# split times (seconds into the solve) at the END of these steps, from the reconstruction
SPLITS = {"WEB": 6.947, "PFC": 17.904, "RBK": 24.504, "PLL": 29.93}
FINAL = 29.93

FACE_TOKEN = {"U": "U", "R": "R", "F": "F", "L": "L", "dR": "DR", "bR": "BR", "BR": "BR", "DR": "DR"}


def parse_scramble():
    toks = SCRAMBLE.split()
    lines = [l.split() for l in SCRAMBLE.splitlines()]
    return toks, lines


def parse_recon():
    """Returns list of steps: dict(name, tokens=[(display, kind, data)])
    kind 'rot' data=(topColor, frontColor); kind 'move' data=(face, quarter_turns_signed)."""
    steps = []
    for line in RECON.splitlines():
        body, name = line.split("//")
        name = name.strip()
        body = body.replace("’", "'").replace("*", "")
        toks = []
        for t in re.findall(r"\[[A-Z]{2}\]|[a-zA-Z]+2?'?", body):
            if t.startswith("["):
                toks.append((t, "rot", (t[1], t[2])))
                continue
            m = re.fullmatch(r"(dR|bR|U|R|F|L)(2?)('?)", t)
            assert m, t
            face = FACE_TOKEN[m.group(1)]
            amt = 2 if m.group(2) else 1
            if m.group(3):
                amt = -amt
            toks.append((t, "move", (face, amt)))
        steps.append(dict(name=name, tokens=toks))
    return steps


if __name__ == "__main__":
    st = parse_recon()
    n = sum(1 for s in st for t in s["tokens"] if t[1] == "move")
    print(len(st), "steps", n, "moves")
