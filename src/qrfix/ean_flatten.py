"""Clean-room Python port of EAN Check's client-side flatten/redraw pipeline.

Reverse engineered from the public JS bundle served by eancheck.com/qr-code-recovery
(chunk 1zjlez8v29i1k.js).  Implements the grid layout (P), format/mask helpers,
Reed-Solomon erasure decoder (L), bitstream validation, the grid solver (S),
module sampling (es), denoising (ec), classification/doubt maps (ed) and the
finder-square/quad detector (er) with its helpers.

All coordinates follow the JS source: flat row-major arrays indexed y*w + x.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# QR tables
# ---------------------------------------------------------------------------
# total codewords per version (rows = EC level L,M,Q,H)
W_TOTAL = [
    [7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28, 28, 28, 30, 30, 26, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
    [10, 16, 26, 18, 24, 16, 18, 22, 22, 26, 30, 22, 22, 24, 24, 28, 28, 26, 26, 26, 26, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28, 28],
    [13, 22, 18, 26, 18, 24, 18, 22, 20, 24, 28, 26, 24, 20, 30, 24, 28, 28, 26, 30, 28, 30, 30, 30, 30, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
    [17, 28, 22, 16, 22, 28, 26, 26, 24, 28, 24, 28, 22, 24, 24, 30, 28, 28, 26, 28, 30, 24, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
]
# number of blocks per version
Y_BLOCKS = [
    [1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8, 8, 9, 9, 10, 12, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 24, 25],
    [1, 1, 1, 2, 2, 4, 4, 4, 5, 5, 5, 8, 9, 9, 10, 10, 11, 13, 14, 16, 17, 17, 18, 20, 21, 23, 25, 26, 28, 29, 31, 33, 35, 37, 38, 40, 43, 45, 47, 49],
    [1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 8, 10, 12, 16, 12, 17, 16, 18, 21, 20, 23, 23, 25, 27, 29, 34, 34, 35, 38, 40, 43, 45, 48, 51, 53, 56, 59, 62, 65, 68],
    [1, 1, 2, 4, 4, 4, 5, 6, 8, 8, 11, 11, 16, 16, 18, 16, 19, 21, 25, 25, 25, 34, 30, 32, 35, 37, 40, 42, 45, 48, 51, 54, 57, 60, 63, 66, 70, 74, 77, 81],
]
C_LEVEL = [1, 0, 3, 2]  # level 0=L,1=M,2=Q,3=H -> format EC indicator
EC_NAMES = ["L", "M", "Q", "H"]

# GF(256) tables, primitive 0x11d (same as EAN's x/v tables)
_GF_EXP = np.zeros(512, dtype=np.int32)
_GF_LOG = np.zeros(256, dtype=np.int32)
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _GF_EXP[_i + 255] = _x
    _GF_LOG[_x] = _i
    _x = ((_x << 1) ^ 285) if (_x & 128) else (_x << 1)


_EXP_LIST = [int(v) for v in _GF_EXP]
_LOG_LIST = [int(v) for v in _GF_LOG]
_MUL_TBL = [[0 if (a == 0 or b == 0) else _EXP_LIST[_LOG_LIST[a] + _LOG_LIST[b]] for b in range(256)] for a in range(256)]


def _gmul(a: int, b: int) -> int:
    return _MUL_TBL[a][b]


def _ginv(a: int) -> int:
    return int(_GF_EXP[255 - int(_GF_LOG[a])])


# ---------------------------------------------------------------------------
# Layout (P), mask (M), format bits (p)
# ---------------------------------------------------------------------------
_LAYOUTS: Dict[int, dict] = {}


def _alignment_centers(version: int) -> List[int]:
    if version == 1:
        return []
    t = version // 7 + 2
    step = 26 if version == 32 else 2 * math.ceil((4 * version + 4) / (2 * t - 2))
    out = [6]
    pos = 4 * version + 10
    for _ in range(t - 1):
        out.insert(1, pos)
        pos -= step
    return out


def layout(version: int) -> dict:
    """Port of EAN's P(version): module roles, fixed list, data bit order, format/version positions."""
    cached = _LAYOUTS.get(version)
    if cached is not None:
        return cached
    r = 4 * version + 17
    role = np.zeros(r * r, dtype=np.int8)
    fixed: List[Tuple[int, int, bool, str]] = []

    def n(x: int, y: int, dark: bool, group: str):
        if x < 0 or y < 0 or x >= r or y >= r or role[y * r + x] != 0:
            return
        role[y * r + x] = 1 if dark else 2
        fixed.append((x, y, bool(dark), group))

    for cx, cy in [(3, 3), (r - 4, 3), (3, r - 4)]:
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                a = max(abs(dx), abs(dy))
                n(cx + dx, cy + dy, a != 2 and a != 4, "finder")
    al = _alignment_centers(version)
    s = len(al) - 1
    for ti, cy in enumerate(al):
        for oi, cx in enumerate(al):
            if (ti == 0 and (oi == 0 or oi == s)) or (ti == s and oi == 0):
                continue
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    n(cx + dx, cy + dy, max(abs(dx), abs(dy)) != 1, "align")
    for e in range(8, r - 8):
        n(e, 6, e % 2 == 0, "timing")
        n(6, e, e % 2 == 0, "timing")
    n(8, r - 8, True, "timing")

    c = [0] * 15
    d = [0] * 15
    for e in range(15):
        t = e if e < 6 else (e + 1 if e < 8 else 8)
        o = 8 if e < 8 else (7 if e == 8 else 14 - e)
        c[14 - e] = t * r + o
        d[14 - e] = (8 * r + (r - 1 - e)) if e < 8 else ((r - 15 + e) * r + 8)
    for e in c:
        role[e] = 3
    for e in d:
        role[e] = 3
    vb = None
    if version >= 7:
        vb = [np.zeros(18, dtype=np.int32), np.zeros(18, dtype=np.int32)]
        for e in range(18):
            t = r - 11 + e % 3
            a = e // 3
            vb[0][e] = a * r + t
            vb[1][e] = t * r + a
            role[a * r + t] = 3
            role[t * r + a] = 3

    bits: List[int] = []
    f = True
    e = r - 1
    while e > 0:
        if e == 6:
            e = 5
        for t in range(r):
            a = (r - 1 - t) if f else t
            for e2 in (e, e - 1):
                if role[a * r + e2] == 0:
                    bits.append(a * r + e2)
        f = not f
        e -= 2

    lay = {
        "version": version,
        "n": r,
        "role": role,
        "fixed": fixed,
        "bits": np.array(bits, dtype=np.int32),
        "format": [c, d],
        "versionBits": vb,
    }
    _LAYOUTS[version] = lay
    return lay


def mask_bit(mask: int, x: int, y: int) -> bool:
    if mask == 0:
        return (x + y) % 2 == 0
    if mask == 1:
        return y % 2 == 0
    if mask == 2:
        return x % 3 == 0
    if mask == 3:
        return (x + y) % 3 == 0
    if mask == 4:
        return (x // 3 + y // 2) % 2 == 0
    if mask == 5:
        return (x * y) % 2 + (x * y) % 3 == 0
    if mask == 6:
        return ((x * y) % 2 + (x * y) % 3) % 2 == 0
    return (((x + y) % 2 + (x * y) % 3) % 2) == 0


def mask_array(mask: int, n: int) -> np.ndarray:
    """Boolean n*n array of mask bits (True = toggle), flat y*n+x."""
    ys, xs = np.mgrid[0:n, 0:n]
    if mask == 0:
        m = (xs + ys) % 2 == 0
    elif mask == 1:
        m = ys % 2 == 0
    elif mask == 2:
        m = xs % 3 == 0
    elif mask == 3:
        m = (xs + ys) % 3 == 0
    elif mask == 4:
        m = (xs // 3 + ys // 2) % 2 == 0
    elif mask == 5:
        m = (xs * ys) % 2 + (xs * ys) % 3 == 0
    elif mask == 6:
        m = ((xs * ys) % 2 + (xs * ys) % 3) % 2 == 0
    else:
        m = (((xs + ys) % 2 + (xs * ys) % 3) % 2) == 0
    return m.reshape(-1)


def format_bits(level: int, mask: int) -> int:
    r = (C_LEVEL[level] << 3) | mask
    o = r
    for _ in range(10):
        o = (o << 1) ^ ((o >> 9) * 1335)
    return ((r << 10) | (o & 0x3FF)) ^ 21522


def version_bits(version: int) -> int:
    t = version
    for _ in range(12):
        t = ((t << 1) ^ ((t >> 11) * 7973)) & 0xFFFFFFFF
    # JS int32 shift; keep low 18 bits of (version<<12 | t_low12)
    return ((version << 12) | (t & 0xFFF)) & 0x3FFFF


# ---------------------------------------------------------------------------
# Reed-Solomon decoder with erasures (exact port of EAN's L)
# ---------------------------------------------------------------------------
def rs_syndromes(e: Sequence[int], t: int) -> Optional[List[int]]:
    out = [0] * t
    anynz = 0
    MT = _MUL_TBL
    EXP = _EXP_LIST
    for a in range(t):
        xa = EXP[a]
        val = 0
        for b in e:
            val = (MT[val][xa] if val else 0) ^ b
        out[a] = val
        anynz |= val
    return out if anynz else None


def rs_decode_l(e: Sequence[int], t: int, erasures: Sequence[int], syn: Optional[List[int]] = None):
    """Port of EAN's L(e,t,r): decode codeword e with t check symbols and erasure positions.

    Returns (corrected_word, error_count) or None. If syn is provided (non-None syndrome
    list), it is reused instead of recomputing syndromes.
    """
    if len(erasures) > t:
        return None
    if syn is None:
        syn = rs_syndromes(e, t)
        if syn is None:
            return list(e), 0
    a = len(e)
    MT = _MUL_TBL
    EXP = _EXP_LIST
    LOG = _LOG_LIST
    n = [0] * (t + 2)
    n[0] = 1
    for i, pos in enumerate(erasures):
        val = EXP[a - 1 - pos]
        for r in range(i + 1, 0, -1):
            n[r] ^= MT[n[r - 1]][val]
    l = n[:]
    s = len(erasures)
    for i in range(len(erasures), t):
        val = 0
        for r in range(0, i + 1):
            if n[r]:
                val ^= MT[n[r]][syn[i - r]]
        l[1:] = l[:-1]
        l[0] = 0
        if not val:
            continue
        a2 = n[:]
        for r in range(len(a2)):
            if l[r]:
                a2[r] ^= MT[val][l[r]]
        if 2 * s <= i + len(erasures):
            s = i + 1 + len(erasures) - s
            inv = EXP[255 - LOG[val]]
            l = [MT[v][inv] for v in n]
        n = a2
    c = len(n) - 1
    while c > 0 and n[c] == 0:
        c -= 1
    if c != s or 2 * s - len(erasures) > t:
        return None
    d = [0] * t
    for i in range(t):
        acc = 0
        for j in range(0, min(i, c) + 1):
            if n[j]:
                acc ^= MT[n[j]][syn[i - j]]
        d[i] = acc
    word = list(e)
    u = [0] * a
    for pos in erasures:
        u[pos] = 1
    f = 0
    h = 0
    for i in range(a):
        r_exp = (255 - (a - 1 - i)) % 255
        oval = 0
        for j in range(0, c + 1):
            nj = n[j]
            if nj:
                oval ^= EXP[(LOG[nj] + r_exp * j) % 255]
        if oval:
            continue
        lval = 0
        for j in range(t):
            dj = d[j]
            if dj:
                lval ^= EXP[(LOG[dj] + r_exp * j) % 255]
        sval = 0
        for j in range(1, c + 1, 2):
            nj = n[j]
            if nj:
                sval ^= EXP[(LOG[nj] + r_exp * (j - 1)) % 255]
        if not sval:
            return None
        f += 1
        m = MT[MT[lval][EXP[255 - LOG[sval]]]][EXP[a - 1 - i]]
        if m and not u[i]:
            h += 1
        word[i] ^= m
    if f != c or rs_syndromes(word, t) is not None:
        return None
    return word, h


def rs_evidence(length: int, check: int, erasures: int, errors: int) -> float:
    """Port of EAN's N(e,t,r,o): log10 pattern count used as an acceptance threshold."""
    a = (erasures - check) * math.log10(256.0) + errors * math.log10(255.0)
    for i in range(errors):
        a += math.log10((length - erasures - i) / (i + 1))
    return a


def validate_bitstream(m: Sequence[int], version: int, strict_padding: bool) -> bool:
    """Port of EAN's bitstream structural validator (used to accept grid solutions)."""
    total = 8 * len(m)
    pos = 0

    def nbits(k: int) -> int:
        nonlocal pos
        r = 0
        for _ in range(k):
            r = (r << 1) | ((m[pos >> 3] >> (7 - (pos & 7))) & 1)
            pos += 1
        return r

    lvl = 0 if version < 10 else (1 if version < 27 else 2)
    s = 0
    while total - pos >= 4:
        e = nbits(4)
        if e == 0:
            break
        if e == 5:
            continue
        if e == 9 or e == 7:
            if total - pos < 8:
                return False
            t = nbits(8)
            if e == 7 and t >= 128:
                e2 = 16 if t >= 192 else 8
                if t >= 224 or total - pos < e2:
                    return False
                nbits(e2)
            continue
        t = None
        if e == 1:
            t = (10, 12, 14)
        elif e == 2:
            t = (9, 11, 13)
        elif e == 4:
            t = (8, 16, 16)
        elif e == 8:
            t = (8, 10, 12)
        if t is None or total - pos < t[lvl]:
            return False
        r = nbits(t[lvl])
        c = r
        d = 3 if e == 1 else (2 if e == 2 else 1)
        while c > 0:
            tt = min(d, c)
            if e == 1:
                rbits = [0, 4, 7, 10][tt]
            elif e == 2:
                rbits = [0, 6, 11][tt]
            elif e == 4:
                rbits = 8
            else:
                rbits = 13
            if total - pos < rbits:
                return False
            lval = nbits(rbits)
            if e == 1 and lval >= 10 ** tt:
                return False
            if e == 2 and lval >= 45 ** tt:
                return False
            c -= tt
        s += r
    if not s:
        return False
    if strict_padding:
        if (7 & pos) and nbits(8 - (7 & pos)):
            return False
        start = pos >> 3
        for t in range(start, len(m)):
            r = t - start
            expected = 17 if (r % 2) else 236
            if m[t] != expected:
                return False
    return True


# ---------------------------------------------------------------------------
# Fixed-pattern template scoring (K, V, W)
# ---------------------------------------------------------------------------
_TEMPLATES: Dict[int, dict] = {}


def template(version: int) -> dict:
    cached = _TEMPLATES.get(version)
    if cached is not None:
        return cached
    lay = layout(version)
    n = lay["n"]
    fixed = lay["fixed"]
    xy = np.zeros((len(fixed), 2), dtype=np.float32)
    sign = np.zeros(len(fixed), dtype=np.float32)
    part = np.zeros(len(fixed), dtype=np.int32)
    count = np.zeros(5, dtype=np.int32)
    for i, (x, y, dark, group) in enumerate(fixed):
        xy[i, 0] = (x + 0.5) / n
        xy[i, 1] = (y + 0.5) / n
        sign[i] = -1.0 if dark else 1.0
        if group == "timing":
            p = 3
        elif group == "align":
            p = 4
        elif x > n / 2:
            p = 1
        else:
            p = 2 * (1 if y > n / 2 else 0)
        part[i] = p
        count[p] += 1
    step = max(1, int(round(n * n / 1400.0)))
    lat = []
    for e in range(0, n * n, step):
        lat.append((e % n + 0.5) / n)
        lat.append((e // n + 0.5) / n)
    lat_a = np.array(lat, dtype=np.float32)
    out = {"xy": xy, "sign": sign, "part": part, "count": count,
           "lattice": lat_a, "lat_x": lat_a[0::2], "lat_y": lat_a[1::2]}
    _TEMPLATES[version] = out
    return out


def plane_from_gray(gray: np.ndarray) -> dict:
    return {"w": gray.shape[1], "h": gray.shape[0], "data": gray.astype(np.float32)}


def _project_plane(plane: dict, H: np.ndarray, pts: np.ndarray):
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    den = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    px = np.floor((H[0, 0] * x + H[0, 1] * y + H[0, 2]) / den).astype(np.int64)
    py = np.floor((H[1, 0] * x + H[1, 1] * y + H[1, 2]) / den).astype(np.int64)
    ok = (px >= 0) & (py >= 0) & (px < plane["w"]) & (py < plane["h"])
    return px, py, ok


def score_fixed(plane: dict, H: np.ndarray, tpl: dict) -> float:
    """Port of EAN's V(plane, H, K)."""
    px, py, ok = _project_plane(plane, H, tpl["xy"])
    if not ok.any():
        return 0.0
    w = plane["w"]
    idx = np.where(ok, py * w + px, 0)
    vals = plane["data"][idx] * tpl["sign"]
    o = np.bincount(tpl["part"][ok], weights=vals[ok], minlength=5)
    cnt = tpl["count"]
    c = (o[0] / max(1.0, cnt[0]) + o[1] / max(1.0, cnt[1]) + o[2] / max(1.0, cnt[2])) / 3.0
    d = o[3] / max(1.0, cnt[3])
    if cnt[4] > 0:
        return 0.45 * c + 0.35 * d + 0.2 * (o[4] / cnt[4])
    return 0.55 * c + 0.45 * d


def score_lattice(plane: dict, H: np.ndarray, tpl: dict) -> float:
    """Port of EAN's W(plane, H, K): mean absolute intensity over lattice points."""
    x = tpl["lat_x"].astype(np.float64)
    y = tpl["lat_y"].astype(np.float64)
    den = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    px = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / den
    py = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / den
    # floor matches JS Math.floor; clip to bounds like the JS loop's bounds check
    ix = np.floor(px).astype(np.int64)
    iy = np.floor(py).astype(np.int64)
    ok = (ix >= 0) & (iy >= 0) & (ix < plane["w"]) & (iy < plane["h"])
    if not ok.any():
        return 0.0
    return float(np.abs(plane["data"][iy[ok] * plane["w"] + ix[ok]]).sum() / len(x))


# ---------------------------------------------------------------------------
# Homography helpers (_, T, D, Q, et)
# ---------------------------------------------------------------------------
def homography_from_quad(quad: Sequence[dict]) -> np.ndarray:
    """Port of EAN's _(quad): maps (u,v) in [0,1]^2 -> quad [TL,TR,BR,BL]."""
    e = quad
    t = e[1]["x"] - e[2]["x"]
    r = e[3]["x"] - e[2]["x"]
    o = e[0]["x"] - e[1]["x"] + e[2]["x"] - e[3]["x"]
    a = e[1]["y"] - e[2]["y"]
    n = e[3]["y"] - e[2]["y"]
    l = e[0]["y"] - e[1]["y"] + e[2]["y"] - e[3]["y"]
    s = t * n - r * a
    if s == 0:
        s = 1e-9
    c = (o * n - r * l) / s
    d = (t * l - o * a) / s
    return np.array([
        [e[1]["x"] - e[0]["x"] + c * e[1]["x"], e[3]["x"] - e[0]["x"] + d * e[3]["x"], e[0]["x"]],
        [e[1]["y"] - e[0]["y"] + c * e[1]["y"], e[3]["y"] - e[0]["y"] + d * e[3]["y"], e[0]["y"]],
        [c, d, 1.0],
    ], dtype=np.float64)


def homography_apply(H: np.ndarray, u, v):
    den = H[2, 0] * u + H[2, 1] * v + 1.0
    return (H[0, 0] * u + H[0, 1] * v + H[0, 2]) / den, (H[1, 0] * u + H[1, 1] * v + H[1, 2]) / den


def rot_quad(quad, l: int):
    return [quad[(l + i) % 4] for i in range(4)]


def quad_perimeter(quad) -> float:
    return sum(math.hypot(quad[i]["x"] - quad[(i + 1) % 4]["x"], quad[i]["y"] - quad[(i + 1) % 4]["y"]) for i in range(4)) / 4.0


def quad_convex(quad) -> bool:
    mn = float("inf")
    mx = 0.0
    for i in range(4):
        a = quad[i]
        b = quad[(i + 1) % 4]
        c = quad[(i + 2) % 4]
        if not ((b["x"] - a["x"]) * (c["y"] - b["y"]) - (b["y"] - a["y"]) * (c["x"] - b["x"]) > 0):
            return False
        d = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
        mn = min(mn, d)
        mx = max(mx, d)
    return mn > 15 and mx < 8 * mn


# ---------------------------------------------------------------------------
# Box blur (E) and local-contrast planes (zOf)
# ---------------------------------------------------------------------------
def box_blur_plane(plane: dict, radius: int) -> dict:
    """Port of EAN's E(plane, radius): separable box mean with clamped edges."""
    if radius < 1:
        return plane
    w, h = plane["w"], plane["h"]
    src = plane["data"].reshape(h, w).astype(np.float32)
    k = 2 * radius + 1
    out = cv2.blur(src, (k, k), borderType=cv2.BORDER_REPLICATE)
    return {"w": w, "h": h, "data": out.astype(np.float32).reshape(-1)}


def _normalize_plane(plane: dict, size: float) -> dict:
    w, h = plane["w"], plane["h"]
    p = box_blur_plane(plane, int(round(0.25 * size)))
    n = max(4, int(round(5 * size)))
    src = p["data"].reshape(h, w).astype(np.float64)
    # local mean / std over (2n+1)^2 window using integral images (clamped edges)
    ii = np.zeros((h + 1, w + 1), dtype=np.float64)
    ii2 = np.zeros((h + 1, w + 1), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(src, axis=0), axis=1)
    ii2[1:, 1:] = np.cumsum(np.cumsum(src * src, axis=0), axis=1)
    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.maximum(0, ys - n)
    y1 = np.minimum(h, ys + n + 1)
    x0 = np.maximum(0, xs - n)
    x1 = np.minimum(w, xs + n + 1)
    cnt = (y1 - y0)[:, None].astype(np.float64) * (x1 - x0)[None, :].astype(np.float64)
    s = ii[np.ix_(y1, x1)] - ii[np.ix_(y0, x1)] - ii[np.ix_(y1, x0)] + ii[np.ix_(y0, x0)]
    s2 = ii2[np.ix_(y1, x1)] - ii2[np.ix_(y0, x1)] - ii2[np.ix_(y1, x0)] + ii2[np.ix_(y0, x0)]
    mean = s / cnt
    std = np.sqrt(np.maximum(0.0, s2 / cnt - mean * mean)) + 2.0
    norm = np.clip((src - mean) / std, -1.0, 1.0).astype(np.float32)
    return {"w": w, "h": h, "data": norm.reshape(-1)}


class PlaneCache:
    """Port of er.zOf: local-contrast planes at power-of-2 module scales."""

    def __init__(self, gray_plane: dict, sharp: bool = False):
        self.gray = gray_plane
        self.sharp = sharp
        self.cache: Dict[int, dict] = {}

    def z_of(self, size: float) -> dict:
        n = int(round(1.5 * math.log2(max(1.0, size))))
        if n in self.cache:
            return self.cache[n]
        t = 2.0 ** (n / 1.5)
        if self.sharp:
            w, h = self.gray["w"], self.gray["h"]
            g = self.gray["data"].reshape(h, w)
            o = box_blur_plane(self.gray, int(round(0.3 * t)))["data"]
            a = box_blur_plane(box_blur_plane(self.gray, int(round(t))), int(round(0.5 * t)))["data"]
            sharp_data = (128.0 + 4.0 * (o - a)).astype(np.float32)
            plane = {"w": w, "h": h, "data": sharp_data}
        else:
            plane = self.gray
        z = _normalize_plane(plane, t)
        self.cache[n] = z
        return z


# ---------------------------------------------------------------------------
# Grid sampling (es), denoise (ec), classification (ed)
# ---------------------------------------------------------------------------
EN = [0.2, 0.35, 0.5, 0.65, 0.8]
EL = [0.4, 0.5, 0.6]


def sample_grid(pyr: "EaPyramid", cand: dict, offsets: Sequence[float]) -> dict:
    """Port of EAN's es(pyramid, candidate, offsets): sample module grid with fine offsets."""
    quad = cand["quad"]
    version = cand["version"]
    o = 4 * version + 17
    a = math.hypot(quad[0]["x"] - quad[1]["x"], quad[0]["y"] - quad[1]["y"])
    n = pyr.search
    l = a / o
    while n > 0 and l < 4:
        n -= 1
        l *= 2
    s = pyr.levels[n]
    c = float(2 ** (pyr.search - n))
    d = l < 4
    H = homography_from_quad(quad)
    per = len(offsets)
    gray = np.zeros(o * o, dtype=np.float32)
    rgb = np.zeros(o * o * 3, dtype=np.float32)
    spread = np.zeros(o * o, dtype=np.float32)
    outside = np.zeros(o * o, dtype=np.uint8)
    fine = np.full(o * o * per * per, np.nan, dtype=np.float32)
    bend = cand.get("bend")
    sw, sh = s["width"], s["height"]
    data = s["data"]
    # precompute projection for all fine sample points: (row*per + B, col*per + w)
    ys, xs = np.mgrid[0:o, 0:o]
    for row in range(o):
        for col in range(o):
            hcount = 0
            sr = sg = sb = sm = sk = 0.0
            for B in range(per):
                v = (row + offsets[B]) / o
                for w in range(per):
                    u = (col + offsets[w]) / o
                    gx, gy = homography_apply(H, u, v)
                    if bend is not None:
                        bx, by = bend_eval(bend, u, v)
                        gx += bx
                        gy += by
                    P = gx * c - (0.5 if d else 0.0)
                    M = gy * c - (0.5 if d else 0.0)
                    p = int(math.floor(P))
                    x = int(math.floor(M))
                    if p < 0 or x < 0 or p >= sw or x >= sh:
                        continue
                    vv = (x * sw + p) * 4
                    b0 = float(data[vv])
                    b1 = float(data[vv + 1])
                    b2 = float(data[vv + 2])
                    if d:
                        e0 = 4 * (1 if p + 1 < sw else 0)
                        t0 = 4 * sw if x + 1 < sh else 0
                        fr = P - p
                        fo = M - x
                        def bil(off):
                            return (data[vv + off] * (1 - fr) + data[vv + e0 + off] * fr) * (1 - fo) + \
                                   (data[vv + t0 + off] * (1 - fr) + data[vv + e0 + t0 + off] * fr) * fo
                        b0, b1, b2 = float(bil(0)), float(bil(1)), float(bil(2))
                    L = 0.299 * b0 + 0.587 * b1 + 0.114 * b2
                    fine[((row * per + B) * o + col) * per + w] = L
                    sr += b0; sg += b1; sb += b2; sm += L; sk += L * L
                    hcount += 1
            idx = row * o + col
            if 2 * hcount < per * per:
                outside[idx] = 1
                gray[idx] = np.nan
                continue
            gray[idx] = sm / hcount
            spread[idx] = math.sqrt(max(0.0, sk / hcount - (sm / hcount) ** 2))
            rgb[3 * idx] = sr / hcount
            rgb[3 * idx + 1] = sg / hcount
            rgb[3 * idx + 2] = sb / hcount
    return {"n": o, "gray": gray, "rgb": rgb, "spread": spread, "outside": outside,
            "fine": fine, "per": per}


def denoise_ec(e: np.ndarray, n: int, sigma: float, inverted: bool, iterations: int = 25) -> np.ndarray:
    """Port of EAN's ec(e, n, sigma, inverted, iterations): iterative back-projection denoise."""
    radius = int(math.ceil(3 * sigma))
    kernel = np.array([math.exp(-((i - radius) ** 2) / (2.0 * sigma * sigma)) for i in range(2 * radius + 1)], dtype=np.float64)
    ksum = kernel.sum()
    finite = e[~np.isnan(e)]
    if finite.size == 0:
        return e.copy()
    srt = np.sort(finite)
    d = float(srt[int(math.floor(0.01 * len(srt)))])
    i99 = float(srt[int(math.floor(0.99 * len(srt)))])
    u = 0.15 * (i99 - d)
    fill = d if inverted else i99
    h = np.where(np.isnan(e), fill, e).astype(np.float64)
    m = h.copy()
    img = h.reshape(n, n)
    orig = h.reshape(n, n)
    for _ in range(iterations):
        # horizontal blur with fill outside
        pad = np.pad(m.reshape(n, n), ((0, 0), (radius, radius)), mode="constant", constant_values=fill)
        k = np.zeros((n, n), dtype=np.float64)
        for j, wgt in enumerate(kernel):
            k += wgt * pad[:, j:j + n]
        k /= ksum
        padk = np.pad(k, ((radius, radius), (0, 0)), mode="constant", constant_values=fill)
        a = np.zeros((n, n), dtype=np.float64)
        for j, wgt in enumerate(kernel):
            a += wgt * padk[j:j + n, :]
        a /= ksum
        m = np.clip(m.reshape(n, n) + orig - a, d - u, i99 + u).reshape(-1)
    return m.astype(np.float32)


def _line_detect(grid: dict, mid: np.ndarray, inverted: bool) -> np.ndarray:
    """Port of ed's inner fine-grid line detector (detects thin timing lines)."""
    n = grid["n"]
    per = grid["per"]
    fine = grid["fine"]
    l = n * per
    fr = np.arange(l)
    row_mod = fr // per
    col_mod = fr // per
    thr_full = mid.reshape(n, n)[np.ix_(row_mod, col_mod)]
    nanmask = np.isnan(fine.reshape(l, l))
    s = np.where(nanmask, 2, ((fine.reshape(l, l) < thr_full) != inverted)).astype(np.uint8).reshape(-1)
    c = int(round((2 * math.log2(n) + 5) * 2))
    d = np.zeros(n * n, dtype=np.uint8)
    imax = int(math.ceil(0.75 * n))
    step_deg = 1.5 if n > 60 else 2.0
    angles = np.arange(0.0, 180.0, step_deg)
    offs = np.arange(-imax, imax + 0.01, 0.4)
    es = np.arange(-2 * imax, 2 * imax + 2, 1.0)
    for ang in angles:
        t = math.cos(ang * math.pi / 180.0)
        r = math.sin(ang * math.pi / 180.0)
        for off in offs:
            n0 = n / 2.0 - r * off
            u0 = n / 2.0 + t * off
            ix = np.floor(n0 + t * es / 2.0).astype(np.int64)
            iy = np.floor(u0 + r * es / 2.0).astype(np.int64)
            inb = (ix >= 0) & (iy >= 0) & (ix < n) & (iy < n)
            k = np.full(len(es), 3, dtype=np.uint8)
            k[inb] = s[iy[inb] * per * l + ix[inb] * per]
            # find runs of equal k; mark segments of value <2 with length >= c
            ch = np.flatnonzero(k[1:] != k[:-1]) + 1
            starts = np.concatenate(([0], ch))
            ends = np.concatenate((ch, [len(k)]))
            vals = k[starts]
            good = np.flatnonzero((vals < 2) & ((ends - starts) >= c))
            for gi in good:
                st = starts[gi]; en = ends[gi]
                aa = es[st:en]
                px = np.floor(n0 + t * aa / 2.0).astype(np.int64)
                py = np.floor(u0 + r * aa / 2.0).astype(np.int64)
                ok = (px >= 0) & (py >= 0) & (px < n) & (py < n)
                d[py[ok] * n + px[ok]] = 1
    return d


def classify_grid(grid: dict, gray: np.ndarray, inverted: bool, radius: int = 4, fine_lines: bool = False) -> dict:
    """Port of EAN's ed(grid, gray, inverted, radius, fine_lines)."""
    n = grid["n"]
    t = gray.reshape(n, n).astype(np.float32)
    outside = grid["outside"].reshape(n, n).astype(bool)
    # local min/max over (2r+1)^2
    k = 2 * radius + 1
    fmin = cv2.erode(t, np.ones((k, k), np.uint8), borderType=cv2.BORDER_REPLICATE)
    fmax = cv2.dilate(t, np.ones((k, k), np.uint8), borderType=cv2.BORDER_REPLICATE)
    m = np.maximum(1.0, (fmax - fmin) / 2.0).astype(np.float32)
    mid = ((fmin + fmax) / 2.0).astype(np.float32)
    kv = t
    dark = np.zeros(n * n, dtype=np.uint8)
    s = np.ones(n * n, dtype=np.float32)
    valid = ~outside
    dark_flat = np.where(kv < mid, True, False) != inverted
    dark[valid.reshape(-1)] = dark_flat.reshape(-1)[valid.reshape(-1)].astype(np.uint8)
    s_flat = (1.0 - np.minimum(1.0, np.abs(kv - mid) / m)).astype(np.float32)
    s_flat[outside] = 1.0
    s = s_flat.reshape(-1)
    c = m.reshape(-1)
    d = mid.reshape(-1)
    # RGB class averages
    rgb = grid["rgb"].reshape(n, n, 3)
    good = valid & (s_flat < 0.5)
    darkf = dark.reshape(n, n).astype(bool)
    sums = np.zeros((2, 4), dtype=np.float64)
    for cls in (0, 1):
        sel = good & (darkf == bool(cls))
        if sel.any():
            for ch in range(3):
                sums[cls, ch] = rgb[..., ch][sel].sum()
            sums[cls, 3] = sel.sum()
    def uavg(cls, ch):
        return sums[cls, ch] / max(1.0, sums[cls, 3])
    h = [[uavg(0, 0) - uavg(0, 1), uavg(0, 2) - uavg(0, 1)],
         [uavg(1, 0) - uavg(1, 1), uavg(1, 2) - uavg(1, 1)]]
    # same-color square block sizes (m map)
    lflat = dark.reshape(n, n)
    msz = np.zeros((n, n), dtype=np.int32)
    for row in range(n):
        for col in range(n):
            if col and row and lflat[row, col - 1] == lflat[row, col] and lflat[row - 1, col] == lflat[row, col] and lflat[row - 1, col - 1] == lflat[row, col]:
                msz[row, col] = min(msz[row, col - 1], msz[row - 1, col], msz[row - 1, col - 1]) + 1
            else:
                msz[row, col] = 1
    ksz = np.zeros((n, n), dtype=np.int32)
    for row in range(n):
        for col in range(n):
            rv = int(msz[row, col])
            if rv >= 3:
                r0 = max(0, row - rv + 1); c0 = max(0, col - rv + 1)
                ksz[r0:row + 1, c0:col + 1] = np.maximum(ksz[r0:row + 1, c0:col + 1], rv)
    kflat = ksz.reshape(-1)
    # fixed-pattern correction weight w
    version = (n - 17) // 4
    lay = layout(version)
    w = np.zeros(n * n, dtype=np.float32)
    l_flat = dark
    for (x, y, dark_fixed, group) in lay["fixed"]:
        if group == "finder" and not (x != 7 and y != 7 and x != n - 8 and y != n - 8):
            continue
        if bool(l_flat[y * n + x]) != dark_fixed:
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    x2 = x + dx; y2 = y + dy
                    if 0 <= x2 < n and 0 <= y2 < n:
                        w[y2 * n + x2] = max(w[y2 * n + x2], 0.5 - 0.12 * max(abs(dx), abs(dy)))
    # final doubt y
    ymap = np.zeros(n * n, dtype=np.float32)
    rgbf = grid["rgb"].reshape(n, n, 3)
    for idx in range(n * n):
        if outside.reshape(-1)[idx]:
            ymap[idx] = 1.0
            continue
        row, col = divmod(idx, n)
        R = float(rgbf[row, col, 0]); G = float(rgbf[row, col, 1]); B = float(rgbf[row, col, 2])
        rr = (R - G, B - G)
        oo = h[int(l_flat[idx])]
        aa = min(1.0, max(0.0, math.hypot(rr[0] - oo[0], rr[1] - oo[1]) - 8.0) / max(20.0, float(c[idx])))
        nn = min(1.0, float(grid["spread"][idx]) / max(1e-6, float(c[idx])))
        kk = int(kflat[idx])
        dd = 0.97 if kk >= 5 else (0.9 if kk == 4 else 0.45 * (1 if kk == 3 else 0))
        ymap[idx] = 1.0 - (1.0 - 0.8 * float(s[idx])) * (1.0 - 0.9 * aa) * (1.0 - dd) * (1.0 - 0.5 * nn) * (1.0 - float(w[idx]))
    # C: max(y, 0.9 * 3x3 mean of y)
    yy = ymap.reshape(n, n)
    k3 = np.ones((3, 3), np.float32)
    nb = cv2.filter2D(yy, -1, k3 / 9.0, borderType=cv2.BORDER_REPLICATE)
    # filter2D correlation is centered; good
    C = np.maximum(yy, np.minimum(1.0, 0.9 * nb)).reshape(-1)
    if fine_lines:
        tdet = _line_detect(grid, d, inverted).reshape(-1).astype(bool)
        return {"dark": dark, "doubt": [np.where(tdet, np.maximum(C, 0.93), C).astype(np.float32),
                                        np.where(tdet, 1.0, ymap).astype(np.float32)]}
    return {"dark": dark, "doubt": [s, ymap, C]}


# ---------------------------------------------------------------------------
# Grid solver S
# ---------------------------------------------------------------------------
_BLOCK_CACHE: Dict[Tuple[int, int], list] = {}


def _block_structure(version: int, level: int) -> list:
    key = (version, level)
    if key in _BLOCK_CACHE:
        return _BLOCK_CACHE[key]
    lay = layout(version)
    total = len(lay["bits"]) // 8
    nec = W_TOTAL[level][version - 1]
    nblocks = Y_BLOCKS[level][version - 1]
    short_data = total // nblocks - nec
    c = nblocks - (total % nblocks)
    out = []
    for t in range(nblocks):
        rlen = short_data + (0 if t < c else 1)
        places = []
        for e in range(rlen):
            places.append(e * nblocks + t if e < short_data else short_data * nblocks + t - c)
        for e in range(nec):
            places.append(total - nec * nblocks + e * nblocks + t)
        out.append({"length": rlen + nec, "check": nec, "places": places})
    _BLOCK_CACHE[key] = out
    return out


class GridSolver:
    """Port of EAN's S(version) grid layout solver."""

    def __init__(self, version: int):
        self.version = version
        self.lay = layout(version)
        self.solved: Dict[int, list] = {}
        self.missing: Dict[int, int] = {}

    def formats(self, cls: dict) -> List[dict]:
        doubt0 = cls["doubt"][0]
        dark = cls["dark"]
        lay = self.lay
        out = []
        for level in range(4):
            for mask in range(8):
                code = format_bits(level, mask)
                score = 0.0
                for arr in lay["format"]:
                    for i in range(15):
                        bit = (code >> (14 - i)) & 1
                        score += (1.0 if bit == int(dark[arr[i]]) else -1.0) * (1.05 - float(doubt0[arr[i]]))
                out.append({"level": level, "mask": mask, "score": score})
        out.sort(key=lambda x: -x["score"])
        return out[:1] if out[0]["score"] > out[1]["score"] + 6 else out

    def add(self, cls: dict, max_formats: int = 3):
        for f in self.formats(cls)[:max_formats]:
            r = self.add_with(cls, f["level"], f["mask"])
            if r is not None:
                return r
        return None

    def add_with(self, cls: dict, level: int, mask: int):
        lay = self.lay
        version = lay["version"]
        n = lay["n"]
        bits = lay["bits"]
        blocks = _block_structure(version, level)
        key = 8 * level + mask
        solved = self.solved.get(key)
        if solved is None:
            solved = [None] * len(blocks)
            self.solved[key] = solved
        total = len(bits) // 8
        raw = np.zeros(total, dtype=np.int32)
        doubt = cls["doubt"]
        ub = [np.ones(total, dtype=np.float32) for _ in doubt]
        for t in range(8 * total):
            o = int(bits[t])
            l = int(cls["dark"][o]) ^ bool(mask_bit(mask, o % n, o // n))
            raw[t >> 3] = (raw[t >> 3] << 1) | int(l)
            for r in range(len(ub)):
                ub[r][t >> 3] *= 1.0 - 0.5 * float(doubt[r][o])
        fails = 0
        for ti, blk in enumerate(blocks):
            if solved[ti] is not None:
                continue
            r = [int(raw[p]) for p in blk["places"]]
            o = self.solve_block(r, blk, ub)
            if o is not None:
                solved[ti] = o["word"]
                self.missing[key] = max(self.missing.get(key, 0), o["missing"])
            else:
                fails += 1
        if fails:
            return None
        # concatenate data codewords
        m = []
        for ti, blk in enumerate(blocks):
            m.extend(solved[ti][:blk["length"] - blk["check"]])
        missing = self.missing.get(key, 0)
        if not validate_bitstream(m, version, missing > 0):
            return None
        grid = self.draw(solved, blocks, level, mask)
        return {"version": version, "level": level, "mask": mask, "missing": missing,
                "grid": grid, "data": bytes(m)}

    def solve_block(self, e: Sequence[int], blk: dict, doubts: List[np.ndarray]):
        syn = rs_syndromes(e, blk["check"])
        if syn is None:
            return {"word": list(e), "missing": 0}
        for dv in doubts:
            order = sorted(range(len(blk["places"])), key=lambda i: float(dv[blk["places"][i]]))
            step = 2 if blk["check"] > 16 else 1
            o = 1
            while o < blk["check"] - 2 and not (float(dv[blk["places"][order[o - 1]]]) > 0.995):
                er = order[:o]
                r = rs_decode_l(e, blk["check"], er, syn=syn)
                if r is not None and -7.0 > rs_evidence(len(e), blk["check"], o, r[1]):
                    return {"word": r[0], "missing": o}
                o += step
        return None

    def draw(self, solved: list, blocks: list, level: int, mask: int) -> np.ndarray:
        lay = self.lay
        n = lay["n"]
        bits = lay["bits"]
        role = lay["role"]
        total = len(bits) // 8
        raw = np.zeros(total, dtype=np.int32)
        for bi, word in enumerate(solved):
            for j, place in enumerate(blocks[bi]["places"]):
                raw[place] = int(word[j])
        u = np.where(role == 1, 1, 0).astype(np.uint8)
        for idx in range(len(bits)):
            t = int(bits[idx])
            bit = (int(raw[idx >> 3]) >> (7 - (idx & 7))) & 1 if (idx >> 3) < total else 0
            u[t] = bit ^ int(mask_bit(mask, t % n, t // n))
        f = format_bits(level, mask)
        for arr in lay["format"]:
            for j, pos in enumerate(arr):
                u[pos] = (f >> (14 - j)) & 1
        if lay["versionBits"] is not None:
            code = version_bits(self.version)
            for arr in lay["versionBits"]:
                for r, pos in enumerate(arr):
                    u[pos] = (code >> r) & 1
        return u


# ---------------------------------------------------------------------------
# Image pyramid (ea) and bend evaluation (R)
# ---------------------------------------------------------------------------
def bend_eval(bend: dict, t: float, r: float):
    """Port of EAN's R(bend, t, r): bilinear bend displacement lookup."""
    k = bend["k"]
    o = min(k - 1.001, max(0.0, t * (k - 1)))
    a = min(k - 1.001, max(0.0, r * (k - 1)))
    n = int(math.floor(o)); l = int(math.floor(a))
    s = o - n; c = a - l
    d = l * k + n
    dx = bend["dx"]; dy = bend["dy"]
    x = (dx[d] * (1 - s) + dx[d + 1] * s) * (1 - c) + (dx[d + k] * (1 - s) + dx[d + k + 1] * s) * c
    y = (dy[d] * (1 - s) + dy[d + 1] * s) * (1 - c) + (dy[d + k] * (1 - s) + dy[d + k + 1] * s) * c
    return x, y


class EaPyramid:
    """Port of EAN's ea(image): RGBA pyramid downscaled to max side <= 1600."""

    def __init__(self, rgb_image: np.ndarray):
        """rgb_image: HxWx3 uint8 RGB."""
        h, w = rgb_image.shape[:2]
        levels = []
        cur = rgb_image
        while max(cur.shape[1], cur.shape[0]) > 1600:
            hh, ww = cur.shape[0] // 2, cur.shape[1] // 2
            cc = cur[:hh * 2, :ww * 2].astype(np.uint16)
            nxt = ((cc[0::2, 0::2] + cc[0::2, 1::2] + cc[1::2, 0::2] + cc[1::2, 1::2] + 2) >> 2).astype(np.uint8)
            levels.append(nxt)
            cur = nxt
        # levels[0] is the original, appended levels follow; search = last index
        levels = [rgb_image] + levels
        self.levels_rgb = levels
        self.levels = [{"width": lv.shape[1], "height": lv.shape[0],
                        "data": np.concatenate([lv, np.full((lv.shape[0], lv.shape[1], 1), 255, np.uint8)], axis=2).reshape(-1)}
                       for lv in levels]
        self.search = len(levels) - 1

    def to_picture(self, quad):
        t = 2 ** self.search
        return [{"x": p["x"] * t, "y": p["y"] * t} for p in quad]

    def to_search(self, quad):
        t = 2 ** self.search
        return [{"x": p["x"] / t, "y": p["y"] / t} for p in quad]

    def gray_search_plane(self) -> dict:
        lv = self.levels_rgb[self.search]
        gray = (0.299 * lv[..., 0].astype(np.float32) + 0.587 * lv[..., 1].astype(np.float32) +
                0.114 * lv[..., 2].astype(np.float32)).astype(np.float32)
        return {"w": lv.shape[1], "h": lv.shape[0], "data": gray.reshape(-1)}

    def zoom(self, cand: dict):
        """Port of EAN's ea.zoom(candidate) -> (gray plane, back function)."""
        quad = cand["quad"]
        xs = [p["x"] for p in quad]; ys = [p["y"] for p in quad]
        pad = 0.25 * max(max(xs) - min(xs), max(ys) - min(ys))
        a = self.search
        n = quad_perimeter(quad) / (4 * cand["version"] + 17)
        while a > 0 and n < 5:
            a -= 1
            n *= 2
        l = float(2 ** (self.search - a))
        s = min(3, int(math.ceil(6 / n))) if n < 5 else 1
        c = self.levels_rgb[a]
        ch, cw = c.shape[:2]
        d = max(0, int(math.floor((min(xs) - pad) * l)))
        i = max(0, int(math.floor((min(ys) - pad) * l)))
        u = min(cw, int(math.ceil((max(xs) + pad) * l)))
        f = min(ch, int(math.ceil((max(ys) + pad) * l)))
        h = max(1, u - d); m = max(1, f - i)
        crop = c[i:i + m, d:d + u]
        gray_crop = (0.299 * crop[..., 0].astype(np.float32) + 0.587 * crop[..., 1].astype(np.float32) +
                     0.114 * crop[..., 2].astype(np.float32)).astype(np.float32)
        if s != 1:
            gray_crop = cv2.resize(gray_crop, (crop.shape[1] * s, crop.shape[0] * s), interpolation=cv2.INTER_LINEAR)
        plane = {"w": gray_crop.shape[1], "h": gray_crop.shape[0], "data": gray_crop.reshape(-1)}

        def back(cand2: dict):
            q = cand2["quad"]
            return {**cand2, "quad": [{"x": (p["x"] / s + d) / l, "y": (p["y"] / s + i) / l} for p in q]}
        return plane, back


# ---------------------------------------------------------------------------
# Flatten decode driver (subset of EAN's ei/k pipeline)
# ---------------------------------------------------------------------------
def _redraw_decode(solved: dict) -> str:
    """Decode text from a solved clean grid using our bitstream parser."""
    from .decoder import decode_blocks, parse_bitstream
    from . import qrspec
    version = solved["version"]
    ec = EC_NAMES[solved["level"]]
    mask = solved["mask"]
    n = 17 + 4 * version
    bits = solved["grid"].reshape(n, n).astype(bool)
    conf = np.ones((n, n), dtype=np.float32)
    res = decode_blocks(bits, conf, version, ec, mask)
    if not res.get("ok"):
        return ""
    parsed = parse_bitstream(res["data"], version)
    return parsed.get("text", "") if parsed and parsed.get("valid") else ""


def flatten_try_candidate(pyr: "EaPyramid", cand_pic: dict, deadline: float = None,
                          try_flex: bool = True, use_move: bool = False):
    """Try EAN's grid-solve variants for one candidate quad (in picture coords).

    Returns dict(version, level, mask, missing, grid, text, method) or None.
    """
    import time
    version = cand_pic["version"]
    _score = float(cand_pic.get("score", 0.0))
    if version >= 16 and _score < 0.85:
        return None
    if version >= 25 and _score < 0.95:
        return None
    inv = bool(cand_pic.get("inverted", False))
    cand = {**cand_pic, "quad": pyr.to_search(cand_pic["quad"])}
    if use_move:
        try:
            pc = PlaneCache(pyr.gray_search_plane())
            cand = er_move(pc, cand, [1.3, 0.6, 0.3, 0.12])
            cand["quad"] = cand["quad"]
        except Exception:
            pass
    solver = GridSolver(version)

    def solved(out, method):
        if out is None:
            return None
        txt = _redraw_decode(out)
        if not txt:
            return None
        return {"version": version, "level": out["level"], "mask": out["mask"],
                "missing": out["missing"], "grid": out["grid"], "data": out["data"],
                "text": txt, "method": method}

    def check(cls, method):
        if deadline is not None and time.time() > deadline:
            return None
        return solved(solver.add(cls), method)

    # 1) EN offsets, radius 4
    if deadline is not None and time.time() > deadline:
        return None
    o = sample_grid(pyr, cand, EN)
    if deadline is not None and time.time() > deadline:
        return None
    r = check(classify_grid(o, o["gray"], inv, 4), "flatten_en_r4")
    if r:
        return r
    if deadline is not None and time.time() > deadline:
        return None
    # 2) EL offsets, radius 3, plus denoised variants
    a = sample_grid(pyr, cand, EL)
    if deadline is not None and time.time() > deadline:
        return None
    r = check(classify_grid(a, a["gray"], inv, 3), "flatten_el_r3")
    if r:
        return r
    for sigma, iters in ((0.65, 25), (0.85, 25), (1.0, 25), (1.0, 60)):
        if deadline is not None and time.time() > deadline:
            return None
        den = denoise_ec(a["gray"], a["n"], sigma, inv, iters)
        if deadline is not None and time.time() > deadline:
            return None
        r = check(classify_grid(a, den, inv, 4), f"flatten_el_den{sigma}")
        if r:
            return r
    # 3) EN radius 8 and fine-line detector
    if deadline is not None and time.time() > deadline:
        return None
    r = check(classify_grid(o, o["gray"], inv, 8), "flatten_en_r8")
    if r:
        return r
    if deadline is not None and time.time() > deadline:
        return None
    r = check(classify_grid(o, o["gray"], inv, 4, fine_lines=True), "flatten_en_fine")
    if r:
        return r
    if not try_flex:
        return None
    # 4) flex bend refinement (only for strong candidates in EAN)
    score = cand_pic.get("score", 0.0)
    if score < 0.8:
        return None
    try:
        if deadline is not None and time.time() > deadline:
            return None
        flexed = er_flex(pyr, cand, deadline)
        if flexed is None:
            return None
        l = sample_grid(pyr, flexed, EN)
        r = check(classify_grid(l, l["gray"], inv, 4), "flatten_flex_en")
        if r:
            return r
        s = sample_grid(pyr, flexed, EL)
        r = check(classify_grid(s, s["gray"], inv, 3), "flatten_flex_el")
        if r:
            return r
        den = denoise_ec(s["gray"], s["n"], 0.65, inv, 25)
        r = check(classify_grid(s, den, inv, 4), "flatten_flex_den")
        if r:
            return r
    except Exception:
        pass
    return None
