"""Clean-room Python port of EAN Check's finder-pattern detector and triple scoring.

Based on the public client-side JS in 3t9s2s11n84rl.js (finder detector `s`, triple builder `c`,
version/grid helpers) and 1zjlez8v29i1k.js. The detector scans local-contrast binary images across
an image pyramid for 1:1:3:1:1 finder patterns, verifies them vertically/horizontally, merges
candidates, and builds right-angle finder triples.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class Finder:
    x: float
    y: float
    size: float
    hits: int = 1
    spread: float = 0.0
    level: int = 0
    scale: float = 1.0


def build_pyramid(gray: np.ndarray, min_side: int = 48) -> List[np.ndarray]:
    levels = [gray.astype(np.uint8, copy=False)]
    cur = levels[0]
    while min(cur.shape[:2]) >= 2 * 24:
        h, w = cur.shape[:2]
        h2, w2 = h // 2, w // 2
        cur = cur[:h2 * 2, :w2 * 2]
        a = cur[0::2, 0::2].astype(np.uint16)
        b = cur[0::2, 1::2].astype(np.uint16)
        c = cur[1::2, 0::2].astype(np.uint16)
        d = cur[1::2, 1::2].astype(np.uint16)
        nxt = ((a + b + c + d + 2) >> 2).astype(np.uint8)
        levels.append(nxt)
        cur = nxt
    return levels


def _z_ratio(r0: int, r1: int, r2: int, r3: int, r4: int, tol: float = 0.7) -> float:
    total = r0 + r1 + r2 + r3 + r4
    if total < 7:
        return 0.0
    mod = (r0 + 2 * r1 + 2 * r2 + 2 * r3 + r4) / 12.0
    f = mod * tol
    if (abs(r0 + r1 - 2 * mod) > 1.2 * f or abs(r3 + r4 - 2 * mod) > 1.2 * f or
            abs(r1 + r2 - 4 * mod) > 1.6 * f or abs(r2 + r3 - 4 * mod) > 1.6 * f or
            r0 > 2.2 * mod or r4 > 2.2 * mod or r1 > 1.8 * mod or r3 > 1.8 * mod or
            r2 < 1.6 * mod or r2 > 4.4 * mod):
        return 0.0
    return float(mod)


def _scan_axis(bin_img: np.ndarray, x: int, y: int, dx: int, dy: int, max_run: int, tol: float = 0.7):
    """Port of EAN U(...): scan 5 runs through a dark center along (dx,dy)."""
    h, w = bin_img.shape
    # backward from center
    cx, cy = x, y
    c2 = 0
    while 0 <= cx < w and 0 <= cy < h and bin_img[cy, cx] == 1 and c2 <= max_run:
        c2 += 1
        cx -= dx
        cy -= dy
    if not (0 <= cx < w and 0 <= cy < h):
        return None
    c1 = 0
    while 0 <= cx < w and 0 <= cy < h and bin_img[cy, cx] == 0 and c1 <= max_run:
        c1 += 1
        cx -= dx
        cy -= dy
    if not (0 <= cx < w and 0 <= cy < h) or c1 > max_run:
        return None
    c0 = 0
    while 0 <= cx < w and 0 <= cy < h and bin_img[cy, cx] == 1 and c0 <= max_run:
        c0 += 1
        cx -= dx
        cy -= dy
    if c0 > max_run:
        return None
    # forward from center + one step
    cx, cy = x + dx, y + dy
    fwd = 0
    while 0 <= cx < w and 0 <= cy < h and bin_img[cy, cx] == 1 and fwd <= max_run:
        fwd += 1
        cx += dx
        cy += dy
    if not (0 <= cx < w and 0 <= cy < h):
        return None
    c2 += fwd
    c3 = 0
    while 0 <= cx < w and 0 <= cy < h and bin_img[cy, cx] == 0 and c3 <= max_run:
        c3 += 1
        cx += dx
        cy += dy
    if not (0 <= cx < w and 0 <= cy < h) or c3 > max_run:
        return None
    c4 = 0
    while 0 <= cx < w and 0 <= cy < h and bin_img[cy, cx] == 1 and c4 <= max_run:
        c4 += 1
        cx += dx
        cy += dy
    if c4 > max_run:
        return None
    mod = _z_ratio(c0, c1, c2, c3, c4, tol)
    if mod <= 0:
        return None
    total = c0 + c1 + c2 + c3 + c4
    # center offset relative to the starting pixel along the scan axis:
    # backward center dark run count = c2 - fwd; forward = fwd
    # center of central run = (fwd - (c2 - fwd)) / 2 = fwd - c2/2 (in pixel steps)
    center = fwd - c2 / 2.0
    spread = (c0 - c1 + c4 - c3) / 8.0 / mod
    return {'center': center, 'total': total, 'size': mod, 'spread': spread}


def _local_dark_mask(gray: np.ndarray, t: int) -> np.ndarray:
    """Local-contrast dark mask: (gray+3)*area < local box sum (truncated at edges)."""
    g = gray.astype(np.float32)
    k = (2 * t + 1, 2 * t + 1)
    s = cv2.boxFilter(g, -1, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    area = cv2.boxFilter(np.ones_like(g), -1, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    return (((g + 3.0) * area) < s).astype(np.uint8)


def find_finders_ean(gray: np.ndarray, start_level: int = 0, max_hits: int = 80) -> List[Finder]:
    levels = build_pyramid(gray)
    all_finders: List[Finder] = []
    for n in range(start_level, len(levels)):
        lev = levels[n]
        h, w = lev.shape
        if min(w, h) < 21:
            break
        scale = float(1 << n)
        for t in (6, 20):
            if 2 * t > min(w, h):
                continue
            dark = _local_dark_mask(lev, t)
            row_finders: List[Finder] = []
            max_run = int(math.ceil(6 * 0.7 * 0.45)) + 2  # placeholder; actual max run depends on module size
            # Scan rows for 5-run 1:1:3:1:1 patterns
            for y in range(h):
                row = dark[y]
                if not row.any():
                    continue
                changes = np.flatnonzero(row[1:] != row[:-1]) + 1
                starts = np.concatenate(([0], changes))
                ends = np.concatenate((changes, [w]))
                vals = row[starts]
                nr = len(starts)
                if nr < 5:
                    continue
                # vectorized prefilter for sequences 1,0,1,0,1 with valid 1:1:3:1:1 ratios
                mask = ((vals[:-4] == 1) & (vals[1:-3] == 0) & (vals[2:-2] == 1) &
                        (vals[3:-1] == 0) & (vals[4:] == 1))
                if not mask.any():
                    continue
                lens = ends - starts
                kk = np.flatnonzero(mask)
                r0 = lens[kk]; r1 = lens[kk + 1]; r2 = lens[kk + 2]; r3 = lens[kk + 3]; r4 = lens[kk + 4]
                total_a = r0 + r1 + r2 + r3 + r4
                mod_a = (r0 + 2 * r1 + 2 * r2 + 2 * r3 + r4) / 12.0
                f_a = mod_a * 0.7
                ok_a = ((total_a >= 7) &
                        (np.abs(r0 + r1 - 2 * mod_a) <= 1.2 * f_a) &
                        (np.abs(r3 + r4 - 2 * mod_a) <= 1.2 * f_a) &
                        (np.abs(r1 + r2 - 4 * mod_a) <= 1.6 * f_a) &
                        (np.abs(r2 + r3 - 4 * mod_a) <= 1.6 * f_a) &
                        (r0 <= 2.2 * mod_a) & (r4 <= 2.2 * mod_a) &
                        (r1 <= 1.8 * mod_a) & (r3 <= 1.8 * mod_a) &
                        (r2 >= 1.6 * mod_a) & (r2 <= 4.4 * mod_a))
                for ii in np.flatnonzero(ok_a):
                    k = int(kk[ii])
                    mod = float(mod_a[ii])
                    total = int(total_a[ii])
                    cx = 0.5 * (starts[k + 2] + ends[k + 2])  # pixel-center coordinate
                    xi = int(round(cx - 0.5))
                    if xi < 0 or xi >= w:
                        continue
                    mr = int(math.ceil(6 * total * 0.45)) + 2
                    u = _scan_axis(dark, xi, y, 0, 1, mr, 0.7)
                    if u is None or u['total'] > 6 * total or total > 6 * u['total']:
                        continue
                    cy = y + u['center'] + 0.5
                    yi = int(round(cy - 0.5))
                    if yi < 0 or yi >= h:
                        continue
                    mh = int(math.ceil(0.8 * total)) + 2
                    hscan = _scan_axis(dark, xi, yi, 1, 0, mh, 0.7)
                    if hscan is None:
                        continue
                    fx = xi + hscan['center'] + 0.5
                    fsize = 0.5 * (hscan['size'] + u['size'])
                    fspread = 0.5 * (hscan['spread'] + u['spread'])
                    # merge into row_finders
                    merged = False
                    for f in row_finders:
                        if (abs(f.x - fx) <= 1.5 * f.size + 1 and abs(f.y - cy) <= 1.5 * f.size + 1):
                            ratio = fsize / f.size
                            if 0.6 < ratio < 1.67:
                                f.x = (f.x * f.hits + fx) / (f.hits + 1)
                                f.y = (f.y * f.hits + cy) / (f.hits + 1)
                                f.size = (f.size * f.hits + fsize) / (f.hits + 1)
                                f.spread = (f.spread * f.hits + fspread) / (f.hits + 1)
                                f.hits += 1
                                merged = True
                                break
                    if not merged:
                        row_finders.append(Finder(fx, cy, fsize, 1, fspread, n, scale))
            for f in row_finders:
                if f.size < 0.8 or f.size > 1.2 * t:
                    continue
                ox = (f.x + 0.5) * scale - 0.5
                oy = (f.y + 0.5) * scale - 0.5
                osz = f.size * scale
                merged = False
                for g in all_finders:
                    ratio = osz / g.size
                    if 0.6 < ratio < 1.67 and max(abs(g.x - ox), abs(g.y - oy)) < 2 * min(g.size, osz) + 1:
                        g.hits += f.hits
                        merged = True
                        break
                if not merged:
                    all_finders.append(Finder(ox, oy, osz, f.hits, f.spread, n, scale))
    all_finders = [f for f in all_finders if f.hits >= 2]
    all_finders.sort(key=lambda f: -f.hits)
    return all_finders[:max_hits]


def triples_from_finders(finders: List[Finder], max_finders: int = 40, max_triples: int = 80):
    r = finders[:max_finders]
    triples = []
    n = len(r)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a = [r[i], r[j], r[k]]
                mn = min(x.size for x in a)
                mx = max(x.size for x in a)
                if mx > 3.2 * mn:
                    continue
                d01 = math.hypot(a[0].x - a[1].x, a[0].y - a[1].y)
                d02 = math.hypot(a[0].x - a[2].x, a[0].y - a[2].y)
                d12 = math.hypot(a[1].x - a[2].x, a[1].y - a[2].y)
                if d12 >= d01 and d12 >= d02:
                    o, p1, p2 = a[0], a[1], a[2]
                elif d02 >= d01 and d02 >= d12:
                    o, p1, p2 = a[1], a[0], a[2]
                else:
                    o, p1, p2 = a[2], a[0], a[1]
                cx = p1.x - o.x; cy = p1.y - o.y
                px = p2.x - o.x; py = p2.y - o.y
                g = math.hypot(cx, cy); m = math.hypot(px, py)
                if g < 1e-6 or m < 1e-6:
                    continue
                w = (g + m) / 2.0 / ((a[0].size + a[1].size + a[2].size) / 3.0)
                if w < 5 or w > 260:
                    continue
                ratio = g / m if g > m else m / g
                if ratio > 5:
                    continue
                v = (cx * px + cy * py) / (g * m)
                if abs(v) > 0.95:
                    continue
                if cx * py - cy * px > 0:
                    tr, bl = p1, p2
                else:
                    tr, bl = p2, p1
                cost = abs(v) + (ratio - 1) + (mx / mn - 1) * 0.5 + 6.0 / min(o.hits, p1.hits, p2.hits)
                triples.append({'tl': o, 'tr': tr, 'bl': bl, 'cost': cost, 'w': w})
    triples.sort(key=lambda x: x['cost'])
    return triples[:max_triples]


def _bilinear(gray: np.ndarray, x, y):
    h, w = gray.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = x - x0
    fy = y - y0
    g = gray.astype(np.float32)
    return (g[y0, x0] * (1 - fx) + g[y0, x0 + 1] * fx) * (1 - fy) + \
           (g[y0 + 1, x0] * (1 - fx) + g[y0 + 1, x0 + 1] * fx) * fy


def edge_distance(gray: np.ndarray, x: float, y: float, dx: float, dy: float, mod: float):
    """Port of EAN's E(...): find the 3rd dark/light transition outward from a finder center."""
    s = max(0.5, mod / 8.0)
    h = int(math.ceil(6.5 * mod / s))
    if h < 4:
        return None
    ts = np.arange(h, dtype=np.float32) * s
    vals = _bilinear(gray, x + dx * ts, y + dy * ts)
    m = ts < 4.5 * mod
    if not m.any():
        return None
    lo = float(vals[m].min())
    hi = float(vals[m].max())
    if hi - lo < 12:
        return None
    thr = (lo + hi) / 2.0
    if vals[0] > thr:
        return None
    state = bool(vals[0] <= thr)
    trans = 0
    for t in range(1, h):
        dark = bool(vals[t] <= thr)
        if dark != state:
            trans += 1
            if trans == 3:
                v0 = float(vals[t - 1]); v1 = float(vals[t])
                frac = (thr - v0) / (v1 - v0) if v1 != v0 else 0.5
                dist = (t - 1 + frac) * s
                if dist < 2 * mod or dist > 6 * mod:
                    return None
                return dist
            state = dark
    return None


def refine_triple(gray: np.ndarray, tr: dict, use_edges: bool = True):
    """Refine finder centers/sizes using edge scans; returns centers, edge points and module size."""
    tl, trp, bl = tr['tl'], tr['tr'], tr['bl']
    pts = [np.array([tl.x, tl.y], dtype=np.float64),
           np.array([trp.x, trp.y], dtype=np.float64),
           np.array([bl.x, bl.y], dtype=np.float64)]
    mod = float((tl.size + trp.size + bl.size) / 3.0)
    r = pts[1] - pts[0]
    l = pts[2] - pts[0]
    r = r / max(1e-6, np.linalg.norm(r))
    l = l / max(1e-6, np.linalg.norm(l))
    edges = []
    if use_edges:
        for _ in range(2):
            newpts = []
            edges = []
            sizes = []
            for ci, p in enumerate(pts):
                ep = {}
                for name, d in [('rp', r), ('rm', -r), ('lp', l), ('lm', -l)]:
                    ep[name] = edge_distance(gray, p[0], p[1], d[0], d[1], mod)
                q = p.copy()
                if ep['rp'] is not None and ep['rm'] is not None:
                    q = q + r * (ep['rp'] - ep['rm']) / 2.0
                    sizes.append((ep['rp'] + ep['rm']) / 7.0)
                if ep['lp'] is not None and ep['lm'] is not None:
                    q = q + l * (ep['lp'] - ep['lm']) / 2.0
                    sizes.append((ep['lp'] + ep['lm']) / 7.0)
                if sizes:
                    mod = float(np.mean(sizes))
                ep_pts = {}
                for name, d in [('rp', r), ('rm', -r), ('lp', l), ('lm', -l)]:
                    if ep[name] is not None:
                        ep_pts[name] = q + d * ep[name]
                newpts.append(q)
                edges.append((ci, ep_pts))
            pts = newpts
    return pts, edges, mod


def homography_from_refined(pts, edges, version: int):
    from .geometry import _fit_homography
    N = 17 + 4 * version
    src = []
    dst = []
    wts = []
    center_mod = [(3.5, 3.5), (N - 3.5, 3.5), (3.5, N - 3.5)]
    for ci, p in enumerate(pts):
        src.append(center_mod[ci]); dst.append((p[0], p[1])); wts.append(1.0)
    if edges:
        for ci, ep_pts in edges:
            cu, cv = center_mod[ci]
            for name, (du, dv) in [('rp', (3.5, 0)), ('rm', (-3.5, 0)), ('lp', (0, 3.5)), ('lm', (0, -3.5))]:
                if name in ep_pts:
                    src.append((cu + du, cv + dv))
                    dst.append((ep_pts[name][0], ep_pts[name][1]))
                    wts.append(1.0)
    H = _fit_homography(src, dst, wts)
    if H is None:
        M = cv2.getAffineTransform(np.float32([[3.5, 3.5], [N - 3.5, 3.5], [3.5, N - 3.5]]),
                                   np.float32(pts))
        H = np.vstack([M, [0, 0, 1]])
    return H


def fit_from_triple(gray: np.ndarray, tr: dict, version: int, use_edges: bool = True):
    pts, edges, mod = refine_triple(gray, tr, use_edges=use_edges)
    return homography_from_refined(pts, edges, version), mod


def ean_grid_candidates(gray: np.ndarray, max_candidates: int = 12, start_level: int = None,
                        deadline: float = None):
    """Detect QR grids with EAN's finder detector, all 3 origin choices, edge fitting and version scoring."""
    import time
    from .geometry import GridCandidate, refine_with_alignments, evaluate_grid
    h, w = gray.shape[:2]
    if start_level is None:
        start_level = 1 if gray.size > 6_000_000 else 0
    finders = find_finders_ean(gray, start_level=start_level)
    if len(finders) < 3:
        return []
    triples = triples_from_finders(finders)
    if not triples:
        return []
    cands = []
    seen = set()

    def origins(tr):
        a, b, c = tr['tl'], tr['tr'], tr['bl']
        out = []
        for o, p1, p2 in ((a, b, c), (b, a, c), (c, a, b)):
            cx = p1.x - o.x; cy = p1.y - o.y
            px = p2.x - o.x; py = p2.y - o.y
            if cx * py - cy * px > 0:
                trp, blp = p1, p2
            else:
                trp, blp = p2, p1
            g = math.hypot(trp.x - o.x, trp.y - o.y)
            m = math.hypot(blp.x - o.x, blp.y - o.y)
            if g < 1e-6 or m < 1e-6:
                continue
            ratio = g / m if g > m else m / g
            v = ((trp.x - o.x) * (blp.x - o.x) + (trp.y - o.y) * (blp.y - o.y)) / (g * m)
            out.append({'tl': o, 'tr': trp, 'bl': blp,
                        'cost': abs(v) + (ratio - 1.0), 'w': (g + m) / 2.0 / max(1.0, (o.size + trp.size + blp.size) / 3.0)})
        return out

    for tr0 in triples[:7]:
        if deadline is not None and time.time() > deadline:
            break
        for tr in origins(tr0):
            if deadline is not None and time.time() > deadline:
                break
            pts, edges, mod = refine_triple(gray, tr, use_edges=True)
            # accurate version estimate from edge-fitted module size
            d1 = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            d2 = math.hypot(pts[2][0] - pts[0][0], pts[2][1] - pts[0][1])
            versions = []
            if mod > 0.5:
                wmod = 0.5 * (d1 + d2) / mod + 7.0
                v_est = int(round((wmod - 17.0) / 4.0))
                for dv in (0, -1, 1, -2, 2):
                    v = v_est + dv
                    if 1 <= v <= 40 and v not in versions:
                        versions.append(v)
            v_old = int(round((tr['w'] - 10.0) / 4.0))
            for dv in (0, -1, 1, -2, 2):
                v = v_old + dv
                if 1 <= v <= 40 and v not in versions:
                    versions.append(v)
            quick = []
            for v in versions:
                H0 = homography_from_refined(pts, edges, v)
                try:
                    fs0 = evaluate_grid(gray, H0, v)[0]
                except Exception:
                    fs0 = 0.0
                quick.append((fs0, v, H0))
            quick.sort(key=lambda x: -x[0])
            for fs0, v, H0 in quick[:2]:
                if fs0 < 0.42:
                    continue
                if deadline is not None and time.time() > deadline:
                    break
                try:
                    H1, _al, _na = refine_with_alignments(gray, H0, v, float(max(1.0, mod)))
                except Exception:
                    H1 = H0
                try:
                    fs = evaluate_grid(gray, H1, v)[0]
                except Exception:
                    fs = fs0
                if fs < max(0.45, fs0 - 0.05):
                    H1, fs = H0, fs0
                key = (v, round(float(H1[0, 2]) / 4.0), round(float(H1[1, 2]) / 4.0))
                if key in seen:
                    continue
                seen.add(key)
                score = fs - 0.015 * float(tr['cost'])
                cands.append(GridCandidate(version=v, N=17 + 4 * v, H=H1, score=score, fixed_score=fs,
                                           finder_centers=np.float32([[tr['tl'].x, tr['tl'].y],
                                                                      [tr['tr'].x, tr['tr'].y],
                                                                      [tr['bl'].x, tr['bl'].y]])))
    cands.sort(key=lambda c: -c.score)
    return cands[:max_candidates]
