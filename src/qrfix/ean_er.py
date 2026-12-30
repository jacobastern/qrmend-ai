"""Clean-room Python port of EAN Check's flatten detector (`er` class).

Reverse engineered from the public JS bundle served by eancheck.com/qr-code-recovery
(chunk 1zjlez8v29i1k.js): finder-square detection across blurred local-contrast
planes, orientation template scoring/refinement, pair -> quad construction,
outline-based quad detection, and quad settling/refinement (rate/move/flex).
"""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .ean_flatten import (
    PlaneCache,
    box_blur_plane,
    bend_eval,
    homography_apply,
    homography_from_quad,
    layout,
    quad_convex,
    quad_perimeter,
    rot_quad,
    score_fixed,
    score_lattice,
    template,
)


def _sign(v: float) -> float:
    return 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)


def _dist(a: dict, b: dict) -> float:
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def _norm(a: dict) -> float:
    return math.hypot(a["x"], a["y"])


def _add(p: dict, t: dict, r: float = 1.0) -> dict:
    return {"x": p["x"] + t["x"] * r, "y": p["y"] + t["y"] * r}


# ---------------------------------------------------------------------------
# Finder template U / X and initial orientations j
# ---------------------------------------------------------------------------
def _build_templates():
    U = []
    for e in range(7):
        for t in range(7):
            r = 2 != max(abs(t - 3), abs(e - 3))
            for o in (-0.22, 0.22):
                for a in (-0.22, 0.22):
                    U.append({"x": t - 3 + a, "y": e - 3 + o, "s": -1.0 if r else 1.0})
    X = []
    for i in range(0, len(U), 4):
        # JS Math.round: values are integers +/- 0.22 -> round to integer
        u = U[i]
        X.append({"x": float(math.floor(u["x"] + 0.5)), "y": float(math.floor(u["y"] + 0.5)), "s": u["s"]})
    return U, X


U_TPL, X_TPL = _build_templates()


def _tpl_arrays(tpl):
    return (np.array([p["x"] for p in tpl], dtype=np.float64),
            np.array([p["y"] for p in tpl], dtype=np.float64),
            np.array([p["s"] for p in tpl], dtype=np.float64))


U_XY = _tpl_arrays(U_TPL)
X_XY = _tpl_arrays(X_TPL)


def _build_orientations():
    out = []
    for e in (1.0, 0.6, 0.38):
        ts = [0.0] if e == 1.0 else np.arange(0.0, 180.0, 22.5 if e < 0.5 else 45.0)
        for t in ts:
            for r in range(0, 90, 15):
                o = t * math.pi / 180.0
                a = r * math.pi / 180.0
                co, so = math.cos(o), math.sin(o)
                ca, sa = math.cos(a), math.sin(a)

                def n(tx, ry):
                    v = (tx * co + ry * so) * (e - 1.0)
                    return {"x": tx + v * co, "y": ry + v * so}
                out.append({"u": n(ca, sa), "v": n(-sa, ca)})
    return out


ORIENT = _build_orientations()
ORIENT_U = np.array([[o["u"]["x"], o["u"]["y"]] for o in ORIENT], dtype=np.float64)
ORIENT_V = np.array([[o["v"]["x"], o["v"]["y"]] for o in ORIENT], dtype=np.float64)


def _z_eval(plane: dict, tx: float, ty: float, ux: float, uy: float, vx: float, vy: float,
            tpl_xy=U_XY) -> float:
    """Port of EAN's Z(plane, t, r, o, a)."""
    px, py, s = tpl_xy
    ax = np.floor(tx + ux * px + vx * py).astype(np.int64)
    ay = np.floor(ty + uy * px + vy * py).astype(np.int64)
    ok = (ax >= 0) & (ay >= 0) & (ax < plane["w"]) & (ay < plane["h"])
    n = int(ok.sum())
    if n < 0.4 * len(px):
        return 0.0
    h = plane["data"][ay[ok] * plane["w"] + ax[ok]]
    sv = s[ok]
    l = float(sv.sum())
    ss = float((sv * sv).sum())
    c = float(h.sum())
    d = float((h * h).sum())
    i = float((sv * h).sum())
    u = ss - l * l / n
    f = d - c * c / n
    den = math.sqrt(max(1e-12, u * (f + 4.0 * n)))
    return (i - l * c / n) / den


def _z_eval_many(plane: dict, cx: float, cy: float, ux: np.ndarray, uy: np.ndarray,
                 vx: np.ndarray, vy: np.ndarray, tpl_xy=X_XY) -> np.ndarray:
    """Vectorized Z over many (u,v) orientation pairs (shapes Nx2 arrays)."""
    px, py, s = tpl_xy
    # ax: (M, P)
    ax = np.floor(cx + ux[:, None] * px[None, :] + vx[:, None] * py[None, :]).astype(np.int64)
    ay = np.floor(cy + uy[:, None] * px[None, :] + vy[:, None] * py[None, :]).astype(np.int64)
    ok = (ax >= 0) & (ay >= 0) & (ax < plane["w"]) & (ay < plane["h"])
    n = ok.sum(axis=1)
    safe = np.maximum(1, n)
    h = np.where(ok, plane["data"][np.clip(ay, 0, plane["h"] - 1) * plane["w"] + np.clip(ax, 0, plane["w"] - 1)], 0.0)
    sv = np.where(ok, s[None, :], 0.0)
    l = sv.sum(axis=1)
    ss = (sv * sv).sum(axis=1)
    c = h.sum(axis=1)
    d = (h * h).sum(axis=1)
    i = (sv * h).sum(axis=1)
    u = ss - l * l / safe
    f = d - c * c / safe
    den = np.sqrt(np.maximum(1e-12, u * (f + 4.0 * safe)))
    out = (i - l * c / safe) / den
    out[n < 0.4 * len(px)] = 0.0
    return out


def _z_rows(plane: dict, rows: np.ndarray, tpl_xy=X_XY) -> np.ndarray:
    """Z correlation for a batch of square parameter rows [cx,cy,ux,uy,vx,vy]."""
    px, py, s = tpl_xy
    ax = np.floor(rows[:, 0:1] + rows[:, 2:3] * px[None, :] + rows[:, 4:5] * py[None, :]).astype(np.int64)
    ay = np.floor(rows[:, 1:2] + rows[:, 3:4] * px[None, :] + rows[:, 5:6] * py[None, :]).astype(np.int64)
    w = plane["w"]; hh = plane["h"]
    data = plane["data"]
    if ax.min() >= 0 and ay.min() >= 0 and ax.max() < w and ay.max() < hh:
        # fast path: all template points inside the plane
        h = data[ay * w + ax].astype(np.float64)
        n = float(px.size)
        l = float(s.sum())
        c = h.sum(axis=1)
        d = (h * h).sum(axis=1)
        i = (h * s[None, :]).sum(axis=1)
        u = n - l * l / n
        f = d - c * c / n
        return (i - l * c / n) / np.sqrt(np.maximum(1e-12, u * (f + 4.0 * n)))
    ok = (ax >= 0) & (ay >= 0) & (ax < w) & (ay < hh)
    n = ok.sum(axis=1)
    safe = np.maximum(1, n)
    h = np.where(ok, data[np.clip(ay, 0, hh - 1) * w + np.clip(ax, 0, w - 1)], 0.0)
    sv = np.where(ok, s[None, :], 0.0)
    l = sv.sum(axis=1)
    c = h.sum(axis=1)
    d = (h * h).sum(axis=1)
    i = (sv * h).sum(axis=1)
    u = n - l * l / safe
    f = d - c * c / safe
    den = np.sqrt(np.maximum(1e-12, u * (f + 4.0 * safe)))
    out = (i - l * c / safe) / den
    out[n < 0.4 * len(px)] = 0.0
    return out


def _refine_square(plane: dict, t: dict) -> dict:
    """Port of EAN's $(plane, t): coordinate-descent refinement of a finder square."""
    r = -1.0 if t["match"] < 0 else 1.0
    o = np.array([t["c"]["x"], t["c"]["y"], t["u"]["x"], t["u"]["y"], t["v"]["x"], t["v"]["y"]], dtype=np.float64)
    use_u = False
    l = 0.0
    for e in (0.5, 0.22, 0.1):
        if e < 0.2:
            if l < 0.45:
                return {**t, "match": 0.0}
            use_u = True
        tpl_xy = U_XY if use_u else X_XY
        l = r * float(_z_rows(plane, o[None, :], tpl_xy)[0])
        for _ in range(6):
            improved = False
            for a_idx in range(6):
                step = t["size"] * e * (1.0 if a_idx < 2 else 0.28)
                rows = np.repeat(o[None, :], 2, axis=0)
                rows[0, a_idx] += step
                rows[1, a_idx] -= step
                vals = r * _z_rows(plane, rows, tpl_xy)
                if vals[0] > l + 1e-4:
                    o = rows[0].copy()
                    l = float(vals[0])
                    improved = True
                elif vals[1] > l + 1e-4:
                    o = rows[1].copy()
                    l = float(vals[1])
                    improved = True
            if not improved:
                break
    uvec = {"x": float(o[2]), "y": float(o[3])}
    vvec = {"x": float(o[4]), "y": float(o[5])}
    return {"c": {"x": float(o[0]), "y": float(o[1])}, "u": uvec, "v": vvec,
            "size": math.sqrt(abs(uvec["x"] * vvec["y"] - uvec["y"] * vvec["x"])),
            "match": r * l, "inverted": r < 0}


# ---------------------------------------------------------------------------
# Finder-square detection (er.squares)
# ---------------------------------------------------------------------------
def _detect_squares_bin(binary: np.ndarray, w: int, h: int, min_size: float):
    """Port of the run-length 1:3:1 finder scanner inside er.squares."""
    clusters: Dict[int, dict] = {}

    def add(x: float, y: float, size: float, vertical: bool):
        n = max(2.0, size)
        l = int(math.floor(2.0 * math.log2(n) + 0.5))
        key = (4096 * int(math.floor(y / n / 1.5)) + int(math.floor(x / n / 1.5))) * 64 + 2 * l + (1 if vertical else 0)
        c = clusters.get(key)
        if c is not None:
            c["count"] += 1
            c["x"] += (x - c["x"]) / c["count"]
            c["y"] += (y - c["y"]) / c["count"]
            c["m"] += (size - c["m"]) / c["count"]
        else:
            clusters[key] = {"x": x, "y": y, "m": size, "count": 1, "vertical": vertical}

    for vertical in (False, True):
        if not vertical:
            # scan rows
            seqs = binary
            nrows = h
        else:
            seqs = binary.T
            nrows = w
        for row in range(nrows):
            seq = seqs[row]
            changes = np.flatnonzero(seq[1:] != seq[:-1]) + 1
            if changes.size == 0:
                starts = [0]
                ends = [len(seq)]
            else:
                starts = [0] + changes.tolist()
                ends = changes.tolist() + [len(seq)]
            i = len(starts)
            if i < 4:
                continue
            L = starts + [len(seq)]
            # e from 1 while e+1 < i
            for e in range(1, i - 1):
                t = L[e] - L[e - 1]
                s2 = L[e + 1] - L[e]
                c2 = L[e + 2] - L[e + 1]
                d2 = (t + s2 + c2) / 5.0
                if d2 < min_size:
                    continue
                if s2 < 2.1 * d2 or s2 > 3.9 * d2 or t < 0.45 * d2 or t > 1.7 * d2 or c2 < 0.45 * d2 or c2 > 1.7 * d2:
                    continue
                u2 = (L[e - 1] - L[e - 2]) if e >= 2 else 0
                f2 = (L[e + 3] - L[e + 2]) if e + 2 < i else 0
                if (u2 and u2 < 0.45 * d2) or (f2 and f2 < 0.45 * d2):
                    continue
                h2 = (L[e] + L[e + 1]) / 2.0
                if vertical:
                    add(float(row), h2, d2, True)
                else:
                    add(h2, float(row), d2, False)
    return list(clusters.values())


def er_squares(plane: dict, limit: int = 350, deadline: float = None):
    """Port of er.squares(): finder squares (c,u,v,size,match,inverted)."""
    w, h = plane["w"], plane["h"]
    r = max(w, h)
    planes = [plane, box_blur_plane(plane, 1), box_blur_plane(plane, 2)]
    acc = []

    def n(plane_idx: int, blur_radius: int, soft: float):
        pl = planes[plane_idx]
        blurred = box_blur_plane(pl, blur_radius)
        binary = (pl["data"].reshape(h, w) < blurred["data"].reshape(h, w) - 1.0)
        for l in _detect_squares_bin(binary, w, h, soft):
            if l["count"] >= 2:
                acc.append({**l, "soft": soft})

    n(0, max(8, int(round(r / 14.0))), 1.0)
    if deadline is not None and time.time() > deadline:
        return []
    n(1, max(6, int(round(r / 40.0))), 1.5)
    if deadline is not None and time.time() > deadline:
        return []
    n(1, int(round(r / 6.0)), 1.5)
    if deadline is not None and time.time() > deadline:
        return []
    n(2, max(8, int(round(r / 18.0))), 3.0)
    acc.sort(key=lambda e: -(e["count"] / math.sqrt(e["m"])))
    l = []
    s = 0
    for e in acc:
        if s > limit:
            break
        if deadline is not None and time.time() > deadline:
            break
        r2 = {"x": e["x"], "y": e["y"]}
        if any(_dist(sq["c"], r2) < 1.2 * sq["size"] and abs(sq["match"]) > 0.8 for sq in l):
            continue
        s += 1
        a2 = planes[2 if e["m"] > 8 else (1 if e["m"] > 3 else 0)]
        # orientation candidates
        nrm = ORIENT_U[:, 0] * ORIENT_V[:, 1] - ORIENT_U[:, 1] * ORIENT_V[:, 0]
        if e["vertical"]:
            o2 = e["m"] * np.maximum(np.abs(-ORIENT_V[:, 0] / nrm), np.abs(ORIENT_U[:, 0] / nrm))
        else:
            o2 = e["m"] * np.maximum(np.abs(ORIENT_V[:, 1] / nrm), np.abs(-ORIENT_U[:, 1] / nrm))
        ux = ORIENT_U[:, 0] * o2
        uy = ORIENT_U[:, 1] * o2
        vx = ORIENT_V[:, 0] * o2
        vy = ORIENT_V[:, 1] * o2
        matches = _z_eval_many(a2, e["x"], e["y"], ux, uy, vx, vy, X_XY)
        cands = []
        for idx in range(len(ORIENT)):
            cands.append({"c": r2, "u": {"x": float(ux[idx]), "y": float(uy[idx])},
                          "v": {"x": float(vx[idx]), "y": float(vy[idx])},
                          "size": math.sqrt(abs(float(ux[idx] * vy[idx] - uy[idx] * vx[idx]))),
                          "match": float(matches[idx]), "inverted": False})
        d = max(cands[:6], key=lambda q: abs(q["match"]))
        ii = max(cands, key=lambda q: abs(q["match"]))
        if 0.3 > abs(ii["match"]):
            continue
        u = _refine_square(a2, d)
        if 0.8 > abs(u["match"]) and abs(ii["match"]) > abs(d["match"]):
            e2 = _refine_square(a2, ii)
            if abs(e2["match"]) > abs(u["match"]) + 0.06:
                u = e2
        f = _norm(u["u"])
        hh = _norm(u["v"])
        if (0.55 > abs(u["match"]) or max(f, hh) > 6 * min(f, hh) or
                u["size"] * u["size"] < 0.35 * f * hh):
            continue
        m = -1
        for idx, sq in enumerate(l):
            if _dist(sq["c"], u["c"]) < 2 * max(sq["size"], u["size"]):
                m = idx
                break
        if m < 0:
            l.append(u)
        elif abs(l[m]["match"]) < abs(u["match"]):
            l[m] = u
    l.sort(key=lambda q: -abs(q["match"]))
    return l[:24]


# ---------------------------------------------------------------------------
# Pair -> quad construction (ee)
# ---------------------------------------------------------------------------
def _basis(sq: dict, vec: dict) -> dict:
    r = sq["u"]["x"] * sq["v"]["y"] - sq["u"]["y"] * sq["v"]["x"]
    if r == 0:
        r = 1e-12
    return {"a": (vec["x"] * sq["v"]["y"] - vec["y"] * sq["v"]["x"]) / r,
            "b": (sq["u"]["x"] * vec["y"] - sq["u"]["y"] * vec["x"]) / r}


def _versions_for(length: float, tol: float):
    out = []
    for v in range(1, 41):
        if abs(4 * v + 17 - length) <= max(5.0, length * tol):
            out.append(v)
    return out


def _line_intersect(e: dict, t: dict, r: dict, o: dict):
    a = t["x"] * o["y"] - t["y"] * o["x"]
    if abs(a) < 0.2 * _norm(t) * _norm(o):
        return None
    n = ((r["x"] - e["x"]) * o["y"] - (r["y"] - e["y"]) * o["x"]) / a
    return _add(e, t, n)


def _mid(a: dict, b: dict) -> dict:
    return {"x": (a["x"] + b["x"]) / 2.0, "y": (a["y"] + b["y"]) / 2.0}


def er_pairs_quads(squares: List[dict]) -> List[dict]:
    """Port of EAN's ee(squares): build candidate quads from finder-square pairs."""
    t_out = []

    def emit(version: int, quad: List[dict], inverted: bool):
        a = quad if ((quad[1]["x"] - quad[0]["x"]) * (quad[3]["y"] - quad[0]["y"]) -
                     (quad[1]["y"] - quad[0]["y"]) * (quad[3]["x"] - quad[0]["x"])) >= 0 else \
            [quad[0], quad[3], quad[2], quad[1]]
        if quad_convex(a):
            t_out.append({"version": version, "quad": a, "inverted": inverted})

    for ti in range(len(squares)):
        for oi in range(ti + 1, len(squares)):
            a = squares[ti]
            n = squares[oi]
            if a["inverted"] != n["inverted"] or a["size"] > 2.5 * n["size"] or n["size"] > 2.5 * a["size"]:
                continue
            l = {"x": n["c"]["x"] - a["c"]["x"], "y": n["c"]["y"] - a["c"]["y"]}
            s = _basis(a, l)
            c = _basis(n, {"x": -l["x"], "y": -l["y"]})
            d = max(abs(s["a"]), abs(s["b"]))
            i = max(abs(c["a"]), abs(c["b"]))
            u = math.sqrt(d * i)
            if u < 10 or u > 190 or d > 2.2 * i or i > 2.2 * d:
                continue
            f_ratio = min(abs(s["a"]), abs(s["b"])) / d
            h_ratio = min(abs(c["a"]), abs(c["b"])) / i

            def mvec(sq, tr):
                if abs(tr["a"]) > abs(tr["b"]):
                    return _add({"x": 0.0, "y": 0.0}, sq["u"], _sign(tr["a"]))
                return _add({"x": 0.0, "y": 0.0}, sq["v"], _sign(tr["b"]))

            def kvec(sq, tr):
                return sq["v"] if abs(tr["a"]) > abs(tr["b"]) else sq["u"]

            if f_ratio < 0.35 and h_ratio < 0.35:
                tt = mvec(a, s)
                oo = mvec(n, c)
                dd = {"x": -oo["x"], "y": -oo["y"]}
                for o_sign in (1.0, -1.0):
                    def iv(vec):
                        sg = _sign(l["x"] * vec["y"] - l["y"] * vec["x"]) * o_sign or 1.0
                        return {"x": vec["x"] * sg, "y": vec["y"] * sg}
                    fa = iv(kvec(a, s))
                    fn = iv(kvec(n, c))
                    for ver in _versions_for(u + 7, 0.12):
                        side = 4 * ver + 17
                        cc = _add(_add(a["c"], tt, -3.5), fa, -3.5)
                        uu = _add(_add(n["c"], dd, 3.5), fn, -3.5)
                        mm = _add(_add(a["c"], tt, -3.5), fa, side - 3.5)
                        kk = _add(_add(n["c"], dd, 3.5), fn, side - 3.5)
                        emit(ver, [cc, uu, kk, mm], a["inverted"])
                        B = _mid(fa, fn)
                        w = {"x": l["x"] / (side - 7), "y": l["y"] / (side - 7)}
                        for evec in (B, iv({"x": -w["y"], "y": w["x"]})):
                            tt2 = _add(_add(a["c"], w, -3.5), evec, -3.5)
                            nn2 = _add(tt2, w, side)
                            emit(ver, [tt2, nn2, _add(nn2, evec, side), _add(tt2, evec, side)], a["inverted"])
                        for (sq, i2, B2) in ((a, mm, kk), (n, kk, mm)):
                            if sq is a:
                                m_obj_e = tt
                                m_obj_f = fa
                            else:
                                m_obj_e = {"x": -dd["x"], "y": -dd["y"]}
                                m_obj_f = fn
                            kk2 = _add(_add(i2, m_obj_e, 3.5), m_obj_f, -3.5)
                            for t3 in squares:
                                if t3 is a or t3 is n or t3["inverted"] != a["inverted"]:
                                    continue
                                if _dist(t3["c"], kk2) > 0.3 * side * sq["size"]:
                                    continue
                                evecs = [t3["u"], t3["v"], {"x": -t3["u"]["x"], "y": -t3["u"]["y"]},
                                         {"x": -t3["v"]["x"], "y": -t3["v"]["y"]}]
                                def dmax(vec):
                                    best = evecs[0]
                                    bv = best["x"] * vec["x"] + best["y"] * vec["y"]
                                    for rv in evecs[1:]:
                                        val = rv["x"] * vec["x"] + rv["y"] * vec["y"]
                                        if val > bv:
                                            bv = val
                                            best = rv
                                    return best
                                i3 = dmax(m_obj_e)
                                w3 = dmax(m_obj_f)
                                y3 = _add(_add(t3["c"], i3, -3.5), w3, 3.5)
                                C = uu if sq is a else cc
                                g = cc if sq is a else uu
                                P = _add(_add(C, y3), g, -1.0)
                                M = _line_intersect(y3, i3, C, fn if sq is a else fa)
                                for e4 in (P, M, _mid(P, M) if M is not None else None):
                                    if e4 is None:
                                        continue
                                    if _dist(e4, B) > side * sq["size"]:
                                        continue
                                    if sq is a:
                                        emit(ver, [cc, uu, e4, y3], a["inverted"])
                                    else:
                                        emit(ver, [cc, uu, y3, e4], a["inverted"])
            elif f_ratio > 0.55 and h_ratio > 0.55:
                for ver in _versions_for(u + 7, 0.12):
                    side = 4 * ver + 17
                    ovec = _add({"x": 0.0, "y": 0.0}, a["u"], _sign(s["a"]))
                    lvec = _add({"x": 0.0, "y": 0.0}, a["v"], _sign(s["b"]))
                    dvec = _add({"x": 0.0, "y": 0.0}, n["u"], _sign(c["a"]))
                    ivec = _add({"x": 0.0, "y": 0.0}, n["v"], _sign(c["b"]))
                    if abs(ovec["x"] * dvec["x"] + ovec["y"] * dvec["y"]) / _norm(dvec) < \
                       abs(ovec["x"] * ivec["x"] + ovec["y"] * ivec["y"]) / _norm(ivec):
                        dvec, ivec = ivec, dvec
                    u2 = _add(_add(a["c"], ovec, -3.5), lvec, -3.5)
                    f2 = _add(_add(n["c"], dvec, -3.5), ivec, -3.5)
                    h2 = _line_intersect(u2, ovec, f2, ivec)
                    if h2 is None:
                        h2 = _add(u2, ovec, side)
                    m2 = _line_intersect(u2, lvec, f2, dvec)
                    if m2 is None:
                        m2 = _add(u2, lvec, side)
                    emit(ver, [u2, h2, f2, m2], a["inverted"])
    return t_out


# ---------------------------------------------------------------------------
# Candidate rating, moving, flexing and settling (er.rate/move/flex/settle)
# ---------------------------------------------------------------------------
def er_rate(pc: PlaneCache, cand: dict) -> dict:
    quad = cand["quad"]
    version = cand["version"]
    t = pc.z_of(quad_perimeter(quad) / (4 * version + 17))
    tpl = template(version)
    o = -1.0 if cand.get("inverted", False) else 1.0
    best = -9.0
    best_l = 0
    for l in range(4):
        s = o * score_fixed(t, homography_from_quad(rot_quad(quad, l)), tpl)
        if s > best:
            best = s
            best_l = l
    q2 = rot_quad(quad, best_l)
    return {"version": version, "inverted": bool(cand.get("inverted", False)),
            "quad": q2, "score": best + 0.6 * score_lattice(t, homography_from_quad(q2), tpl)}


def er_move(pc: PlaneCache, cand: dict, steps: Sequence[float]) -> dict:
    version = cand["version"]
    o = quad_perimeter(cand["quad"]) / (4 * version + 17)
    z = pc.z_of(o)
    tpl = template(version)
    lsign = -1.0 if cand.get("inverted", False) else 1.0
    s = [{"x": p["x"], "y": p["y"]} for p in cand["quad"]]

    def cscore():
        H = homography_from_quad(s)
        return lsign * score_fixed(z, H, tpl) + 0.6 * score_lattice(z, H, tpl)

    d = cscore()
    for step in steps:
        for _ in range(5):
            changed = False
            for r in range(4):
                for axis in ("x", "y"):
                    for delta in (step * o, -step * o):
                        s[r][axis] += delta
                        e = cscore()
                        if e > d + 1e-4:
                            d = e
                            changed = True
                            break
                        s[r][axis] -= delta
            if not changed:
                break
    return {**cand, "quad": s, "score": d}


def er_flex(pyr, cand: dict, deadline: float = None) -> Optional[dict]:
    """Port of EAN's er.flex(candidate): optimize a bend grid on top of the quad homography."""
    version = cand["version"]
    lay = layout(version)
    n = lay["n"]
    quad = cand["quad"]
    o = quad_perimeter(quad) / n
    pc = PlaneCache(pyr.gray_search_plane())
    a = pc.z_of(o)
    H0 = homography_from_quad(quad)
    l = np.zeros(n * n, dtype=np.int8)
    for (x, y, dark, _g) in lay["fixed"]:
        l[y * n + x] = -1 if (bool(dark) != bool(cand.get("inverted", False))) else 1
    # base module positions
    s = np.zeros((n * n, 2), dtype=np.float32)
    for e in range(n * n):
        px, py = homography_apply(H0, (e % n + 0.5) / n, (math.floor(e / n) + 0.5) / n)
        s[e, 0] = px
        s[e, 1] = py
    c = {"k": 2, "dx": np.zeros(4, dtype=np.float32), "dy": np.zeros(4, dtype=np.float32)}
    aw, ah = a["w"], a["h"]
    adata = a["data"].reshape(ah, aw)

    def bend_xy(bend, t, r):
        k = bend["k"]
        oo = min(k - 1.001, max(0.0, t * (k - 1)))
        aa = min(k - 1.001, max(0.0, r * (k - 1)))
        nn = int(math.floor(oo)); ll = int(math.floor(aa))
        ss = oo - nn; cc = aa - ll
        d = ll * k + nn
        dx = bend["dx"]; dy = bend["dy"]
        x = (dx[d] * (1 - ss) + dx[d + 1] * ss) * (1 - cc) + (dx[d + k] * (1 - ss) + dx[d + k + 1] * ss) * cc
        y = (dy[d] * (1 - ss) + dy[d + 1] * ss) * (1 - cc) + (dy[d + k] * (1 - ss) + dy[d + k + 1] * ss) * cc
        return x, y

    for e in (3, max(4, int(round(n / 9.0)) + 1), max(5, int(round(n / 5.5)) + 1)):
        r = {"k": e, "dx": np.zeros(e * e, dtype=np.float32), "dy": np.zeros(e * e, dtype=np.float32)}
        for idx in range(e * e):
            oo = bend_xy(c, (idx % e) / (e - 1), (idx // e) / (e - 1))
            r["dx"][idx] = oo[0]
            r["dy"][idx] = oo[1]
        c = r
        nstep = n / (e - 1)

        def d(idx):
            dcol = idx % e
            irow = idx // e
            uu = 0.0
            ff = 0.0
            h0 = max(0, int(math.floor((dcol - 1) * nstep)))
            m0 = min(n, int(math.ceil((dcol + 1) * nstep)))
            k0 = max(0, int(math.floor((irow - 1) * nstep)))
            B0 = min(n, int(math.ceil((irow + 1) * nstep)))
            for row in range(k0, B0):
                for col in range(h0, m0):
                    wgt = max(0.0, 1 - abs((col + 0.5) / nstep - dcol)) * max(0.0, 1 - abs((row + 0.5) / nstep - irow))
                    if wgt < 0.05:
                        continue
                    h = row * n + col
                    mx, my = bend_xy(c, (col + 0.5) / n, (row + 0.5) / n)
                    kx = int(math.floor(s[h, 0] + mx))
                    ky = int(math.floor(s[h, 1] + my))
                    ww = 1.5 * wgt if l[h] else wgt
                    ff += ww
                    if kx < 0 or ky < 0 or kx >= aw or ky >= ah:
                        continue
                    yv = float(adata[ky, kx])
                    uu += ww * yv * float(l[h]) if l[h] else ww * abs(yv)
            w2 = 0.0
            for (t2, a2) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if dcol + t2 < 0 or irow + a2 < 0 or dcol + t2 >= e or irow + a2 >= e:
                    continue
                ni = idx + a2 * e + t2
                w2 += ((c["dx"][idx] - c["dx"][ni]) ** 2 + (c["dy"][idx] - c["dy"][ni]) ** 2) / (o * o)
            return uu / max(1.0, ff) - 0.06 * w2

        for step in (0.4, 0.2, 0.1):
            for _rep in range(3):
                if deadline is not None and time.time() > deadline:
                    return None
                changed = False
                for idx in range(e * e):
                    cur = d(idx)
                    for arr in (c["dx"], c["dy"]):
                        for delta in (step * o, -step * o):
                            arr[idx] += delta
                            val = d(idx)
                            if val > cur + 1e-4:
                                cur = val
                                changed = True
                                break
                            arr[idx] -= delta
                if not changed:
                    break
    return {**cand, "bend": c}


def er_settle(pc: PlaneCache, cands: List[dict], max_n: int, stop: Callable[[], bool]) -> List[dict]:
    if not cands:
        return []
    rated = []
    for c in cands:
        if stop():
            break
        rated.append(er_rate(pc, c))
    rated.sort(key=lambda c: -c["score"])
    a = []
    for e in rated:
        if len(a) >= max_n:
            break
        r = quad_perimeter(e["quad"]) / (4 * e["version"] + 17)
        dup = False
        for t in a:
            if t["version"] == e["version"] and all(_dist(t["quad"][i], e["quad"][i]) < 0.8 * r for i in range(4)):
                dup = True
                break
        if not dup:
            a.append(e)
    out = []
    for e in a:
        if stop():
            break
        t = er_move(pc, e, [1.3, 0.6, 0.3, 0.12])
        if quad_convex(t["quad"]):
            out.append(t)
    out.sort(key=lambda c: -c["score"])
    return out


# ---------------------------------------------------------------------------
# fromPairs / fromSingles / fromOutline / fromCorners
# ---------------------------------------------------------------------------
class ErDetector:
    def __init__(self, plane: dict, sharp: bool = False, limit: int = 350, deadline: float = None):
        self.plane = plane
        self.sharp = sharp
        self.limit = limit
        self.deadline = deadline
        self.pc = PlaneCache(plane, sharp=sharp)
        self._squares = None

    def _out(self):
        return self.deadline is not None and time.time() > self.deadline

    def squares(self):
        if self._squares is None:
            self._squares = er_squares(self.plane, self.limit, deadline=self.deadline)
        return self._squares

    def from_pairs(self, stop: Callable[[], bool]) -> List[dict]:
        sq = self.squares()
        if len(sq) < 2 or stop():
            return []
        return er_settle(self.pc, er_pairs_quads(sq), 26, stop)

    def from_singles(self, stop: Callable[[], bool]) -> List[dict]:
        cands = []
        for sq in self.squares()[:5]:
            if stop() or self._out() or abs(sq["match"]) < 0.7:
                break
            cands.extend(self._singles_for_square(sq))
        return er_settle(self.pc, cands, 14, stop)

    def _singles_for_square(self, sq: dict) -> List[dict]:
        out = []
        z = self.pc.z_of(sq["size"])

        def neg(v):
            return {"x": -v["x"], "y": -v["y"]}

        for (a, n) in ((sq["u"], sq["v"]), (neg(sq["v"]), sq["u"]),
                       (neg(sq["u"]), neg(sq["v"])), (sq["v"], neg(sq["u"]))):
            lst = []
            for gridn in (29, 57):
                fit = self._fit_single(z, sq, a, n, gridn)
                vers = range(1, 6) if gridn == 29 else range(5, 21)
                for ver in vers:
                    side = 4 * ver + 17
                    quad = [fit["o"], _add(fit["o"], fit["e"], side),
                            _add(_add(fit["o"], fit["e"], side), fit["g"], side),
                            _add(fit["o"], fit["g"], side)]
                    if quad_convex(quad):
                        lst.append({"version": ver, "quad": quad, "inverted": sq["inverted"]})
            out.extend(lst)
        return out

    def _fit_single(self, plane: dict, sq: dict, a: dict, nvec: dict, gridn: int):
        w, h = plane["w"], plane["h"]
        pdata = plane["data"].reshape(h, w)
        n6 = [sq["c"]["x"] - 3.5 * a["x"] - 3.5 * nvec["x"],
              sq["c"]["y"] - 3.5 * a["y"] - 3.5 * nvec["y"],
              a["x"], a["y"], nvec["x"], nvec["y"]]
        rr, cc = np.mgrid[0:gridn, 0:gridn]
        rr = rr.ravel().astype(np.float64)
        cc = cc.ravel().astype(np.float64)
        in7 = (rr < 7) & (cc < 7)
        ring = np.maximum(np.abs(cc - 3), np.abs(rr - 3)) == 2
        sign = np.where(in7, np.where(ring, 1.0, -1.0) * (-1.0 if sq["inverted"] else 1.0), 1.0)
        use_abs = ~in7
        c0 = cc + 0.5
        r0 = rr + 0.5

        def lfun(limit: int) -> float:
            # JS evaluates only rows/cols < limit
            m = (rr < limit) & (cc < limit)
            px = np.floor(n6[0] + n6[2] * c0 + n6[4] * r0).astype(np.int64)
            py = np.floor(n6[1] + n6[3] * c0 + n6[5] * r0).astype(np.int64)
            ok = m & (px >= 0) & (py >= 0) & (px < w) & (py < h)
            if not ok.any():
                return 0.0
            vals = pdata[py[ok], px[ok]].astype(np.float64)
            sg = sign[ok]
            ab = use_abs[ok]
            return float(np.where(ab, np.abs(vals), vals * sg).sum())

        e_cur = 12
        while True:
            r = lfun(e_cur)
            for o2 in (0.35, 0.15):
                for _rep in range(3):
                    changed = False
                    for s_idx in range(6):
                        c = sq["size"] * o2 / (1.0 if s_idx < 2 else e_cur)
                        for delta in (c, -c):
                            n6[s_idx] += delta
                            val = lfun(e_cur)
                            if val > r + 0.01:
                                r = val
                                changed = True
                                break
                            n6[s_idx] -= delta
                    if not changed:
                        break
            if e_cur >= gridn:
                break
            e_cur = min(gridn, int(math.ceil(1.4 * e_cur)))
        return {"o": {"x": n6[0], "y": n6[1]}, "e": {"x": n6[2], "y": n6[3]},
                "g": {"x": n6[4], "y": n6[5]}}

    def from_corners(self, quad: List[dict], stop: Callable[[], bool]) -> List[dict]:
        r = quad
        if (r[1]["x"] - r[0]["x"]) * (r[2]["y"] - r[0]["y"]) - (r[1]["y"] - r[0]["y"]) * (r[2]["x"] - r[0]["x"]) < 0:
            r = [r[0], r[3], r[2], r[1]]
        if not quad_convex(r):
            return []
        o = quad_perimeter(r)
        a = []
        # match detected squares (from ee(squares)) to the given corners
        for e in er_pairs_quads(self.squares()):
            q = e["quad"]
            for t in range(4):
                rq = rot_quad(q, t)
                if all(_dist(rq[i], r[i]) < 0.12 * o for i in range(4)):
                    a.append(e)
                    break
        for e in range(1, 41):
            if o / (4 * e + 17) < 1.4:
                break
            for inv in (False, True):
                a.append({"version": e, "quad": r, "inverted": inv})
        return er_settle(self.pc, a, 40, stop)

    def from_outline(self, stop: Callable[[], bool]) -> List[dict]:
        quad = self._outline_quad()
        if quad is None:
            return []
        return self.from_corners(quad, stop)

    def _outline_quad(self):
        plane = self.plane
        w, h = plane["w"], plane["h"]
        t = max(1, int(round(max(w, h) / 160.0)))
        r = w // t
        o = h // t
        if r < 20 or o < 20:
            return None
        src = plane["data"].reshape(h, w).astype(np.float64)
        a = np.zeros((o, r), dtype=np.float64)
        for n in range(o * t):
            for o2 in range(r * t):
                a[n // t, o2 // t] += src[n, o2] / (t * t)
        nplane = {"w": r, "h": o, "data": a.reshape(-1).astype(np.float32)}
        l = box_blur_plane(box_blur_plane(nplane, int(round(max(r, o) / 3.0))), 2)
        s = box_blur_plane(nplane, 2)
        diff = np.abs(s["data"] - l["data"])
        d = float(diff.mean())
        c = (s["data"] < l["data"] - 0.3 * d - 1.0).reshape(o, r)
        # connected components (4-neighborhood)
        visited = np.zeros((o, r), dtype=bool)
        best_comp = []
        for y in range(o):
            for x in range(r):
                if not c[y, x] or visited[y, x]:
                    continue
                stack = [(y, x)]
                visited[y, x] = True
                comp = []
                while stack:
                    cy, cx = stack.pop()
                    comp.append(cy * r + cx)
                    for (dx, dy) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx2 = cx + dx
                        ny2 = cy + dy
                        if nx2 < 0 or ny2 < 0 or nx2 >= r or ny2 >= o or visited[ny2, nx2] or not c[ny2, nx2]:
                            continue
                        visited[ny2, nx2] = True
                        stack.append((ny2, nx2))
                if len(comp) > len(best_comp):
                    best_comp = comp
        if len(best_comp) < 60:
            return None
        u = np.array(best_comp, dtype=np.int64)
        xs = (u % r).astype(np.float64) + 0.5
        ys = (u // r).astype(np.float64) + 0.5
        best = None
        best_area = float("inf")
        for deg in range(90):
            ang = deg * math.pi / 180.0
            co = math.cos(ang)
            si = math.sin(ang)
            i = xs * co + ys * si
            uu = ys * co - xs * si
            mn_i, mx_i = float(i.min()), float(i.max())
            mn_u, mx_u = float(uu.min()), float(uu.max())
            area = (mx_i - mn_i) * (mx_u - mn_u)
            if area >= best_area:
                continue
            best_area = area

            def pt(e2, r2):
                return {"x": (e2 * co - r2 * si) * t, "y": (e2 * si + r2 * co) * t}
            best = [pt(mn_i, mn_u), pt(mx_i, mn_u), pt(mx_i, mx_u), pt(mn_i, mx_u)]
        if best is None or len(best_comp) < 0.55 * best_area:
            return None
        m = _dist(best[0], best[1])
        k = _dist(best[1], best[2])
        if max(m, k) < 1.6 * min(m, k) and quad_convex(best):
            return best
        return None


def _quad_dup(a: dict, b: dict) -> bool:
    edge = _dist(a["quad"][0], a["quad"][1])
    ca = _mid(a["quad"][0], a["quad"][2])
    cb = _mid(b["quad"][0], b["quad"][2])
    return _dist(ca, cb) < 0.4 * edge


def iter_quad_stages(pyr, deadline: float = None):
    """Yield candidate-quad lists in EAN's pipeline order: main, zoomed, singles, outline."""
    if deadline is None:
        stop = lambda: False
    else:
        def stop():
            return time.time() > deadline
    plane = pyr.gray_search_plane()
    er = ErDetector(plane, sharp=False, limit=350, deadline=deadline)
    main = er.from_pairs(stop)
    main.sort(key=lambda c: -c["score"])
    if main:
        yield main
    if stop():
        return
    zoomed = []
    small = []
    for c in main:
        mod = quad_perimeter(c["quad"]) / (4 * c["version"] + 17)
        if mod >= 4.5:
            zoomed.append(c)
        elif len(small) < 4 and not any(_quad_dup(c, q) for q in small):
            small.append(c)
    newz = []
    for c in small:
        if stop():
            break
        try:
            zplane, back = pyr.zoom(c)
            er2 = ErDetector(zplane, sharp=False, limit=120, deadline=deadline)
            for q in er2.from_pairs(stop):
                newz.append(back(q))
        except Exception:
            pass
    if newz:
        newz.sort(key=lambda c: -c["score"])
        yield newz
    if stop():
        return
    allc = sorted(main + newz, key=lambda c: -c["score"])
    if not allc or allc[0]["score"] < 1.2:
        singles = er.from_singles(stop)
        new_s = [c for c in singles if not any(_quad_dup(c, q) for q in allc)]
        if new_s:
            yield new_s
    if stop():
        return
    if not allc or allc[0]["score"] < 0.9:
        er_sharp = ErDetector(plane, sharp=True, limit=350, deadline=deadline)
        outline = er_sharp.from_outline(stop)
        if outline:
            yield outline


def iter_quad_batches(pyr, deadline: float = None, limit: int = 350):
    """Yield candidate-quad batches lazily: main, singles (if weak), zoomed one quad at a time, outline."""
    if deadline is None:
        stop = lambda: False
    else:
        def stop():
            return time.time() > deadline
    plane = pyr.gray_search_plane()
    er = ErDetector(plane, sharp=False, limit=limit, deadline=deadline)
    main = er.from_pairs(stop)
    main.sort(key=lambda c: -c["score"])
    allc = list(main)
    small = []
    for c in main:
        mod = quad_perimeter(c["quad"]) / (4 * c["version"] + 17)
        if mod < 4.5 and len(small) < 4 and not any(_quad_dup(c, q) for q in small):
            small.append(c)
    main_deferred = bool(main) and main[0]["score"] < 1.0 and len(small) > 0
    if main and not main_deferred:
        yield "main", main
    if stop():
        return
    # zoom small quads (module < 4.5 px) one at a time
    for c in small:
        if stop():
            break
        newz = []
        try:
            zplane, back = pyr.zoom(c)
            er2 = ErDetector(zplane, sharp=False, limit=120, deadline=deadline)
            for q in er2.from_pairs(stop):
                newz.append(back(q))
        except Exception:
            pass
        if newz:
            newz.sort(key=lambda c: -c["score"])
            allc.extend(newz)
            yield "zoom", newz
    if stop():
        return
    if main_deferred:
        yield "main", main
        if stop():
            return
    best = max((c["score"] for c in allc), default=0.0)
    if best < 1.2:
        singles = er.from_singles(stop)
        singles.sort(key=lambda c: -c["score"])
        allc.extend(singles)
        if singles:
            yield "singles", singles
    if stop():
        return
    if best < 0.9:
        sh = ErDetector(plane, sharp=True, limit=limit, deadline=deadline)
        outline = sh.from_outline(stop)
        if outline:
            yield "outline", outline


def detect_quads_ean(pyr, deadline: float = None, stop: Callable[[], bool] = None) -> List[dict]:
    """Run EAN's flatten detector on the search-level image; returns candidate dicts (search coords)."""
    if stop is None:
        def stop():
            return deadline is not None and time.time() > deadline
    plane = pyr.gray_search_plane()
    er = ErDetector(plane, sharp=False, limit=350, deadline=deadline)
    cands = er.from_pairs(stop)
    # zoom small quads (<4.5 px/module) like EAN's B(...)
    zoomed = []
    small = []
    for c in cands:
        mod = quad_perimeter(c["quad"]) / (4 * c["version"] + 17)
        if mod >= 4.5:
            zoomed.append(c)
        elif len(small) < 4 and not any(
                all(_dist(small_q["quad"][i], c["quad"][i]) < 0.4 * _dist(c["quad"][0], c["quad"][1]) for i in range(4))
                for small_q in small):
            small.append(c)
    for c in small:
        if stop():
            break
        try:
            zplane, back = pyr.zoom(c)
            er2 = ErDetector(zplane, sharp=False, limit=120, deadline=deadline)
            for q in er2.from_pairs(stop):
                zoomed.append(back(q))
        except Exception:
            pass
    zoomed.sort(key=lambda c: -c["score"])
    if not zoomed or zoomed[0]["score"] < 1.0:
        singles = er.from_singles(stop)
        cands = list(zoomed) + [c for c in singles if not any(
            all(_dist(c["quad"][i], z["quad"][i]) < 0.4 * _dist(c["quad"][0], c["quad"][1]) for i in range(4))
            for z in zoomed)]
        cands.sort(key=lambda c: -c["score"])
    else:
        cands = zoomed
    if not cands or cands[0]["score"] < 0.9:
        if not stop():
            er_sharp = ErDetector(plane, sharp=True, limit=350, deadline=deadline)
            cands = list(cands) + er_sharp.from_outline(stop)
    cands.sort(key=lambda c: -c["score"])
    return cands
