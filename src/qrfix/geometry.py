"""QR grid detection, homography fitting and module sampling."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .qrspec import alignment_positions, function_pattern, format_positions, version_positions, read_version_info


@dataclass
class GridCandidate:
    version: int
    N: int
    H: np.ndarray  # 3x3 mapping module coords (u=col+0.5, v=row+0.5) -> image (x,y)
    score: float
    fixed_score: float = 0.0
    finder_centers: np.ndarray = None
    align_centers: np.ndarray = None


def _finder_template(mw: float, mh: Optional[float] = None) -> np.ndarray:
    mh = mw if mh is None else mh
    t = np.ones((7, 7), np.float32)
    t[0, :] = 0; t[6, :] = 0; t[:, 0] = 0; t[:, 6] = 0
    t[2:5, 2:5] = 0
    w = max(7, int(round(7 * mw)))
    h = max(7, int(round(7 * mh)))
    im = cv2.resize(t, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(im, (5, 5), 0)


def _align_template(mw: float, mh: Optional[float] = None) -> np.ndarray:
    mh = mw if mh is None else mh
    t = np.ones((5, 5), np.float32)
    t[0, :] = 0; t[4, :] = 0; t[:, 0] = 0; t[:, 4] = 0
    t[2, 2] = 0
    w = max(5, int(round(5 * mw)))
    h = max(5, int(round(5 * mh)))
    im = cv2.resize(t, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(im, (5, 5), 0)


def _nms_peaks(peaks, radius):
    peaks = sorted(peaks, key=lambda p: -p[0])
    kept = []
    for p in peaks:
        if all((p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 > radius ** 2 for q in kept):
            kept.append(p)
    return kept



def _subpixel_template_center(gray_f: np.ndarray, cx: float, cy: float, tpl: np.ndarray,
                              S: int = 4, pad_frac: float = 0.35):
    """Refine a template match center to subpixel accuracy by upsampling a local ROI."""
    th, tw = tpl.shape
    pad = int(max(tw, th) * pad_frac) + 2
    x0 = max(0, int(round(cx - tw / 2.0)) - pad); y0 = max(0, int(round(cy - th / 2.0)) - pad)
    x1 = min(gray_f.shape[1], int(round(cx + tw / 2.0)) + pad); y1 = min(gray_f.shape[0], int(round(cy + th / 2.0)) + pad)
    roi = gray_f[y0:y1, x0:x1]
    if roi.shape[0] < 4 or roi.shape[1] < 4:
        return cx, cy, 0.0
    roi_up = cv2.resize(roi, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    tpl_up = cv2.resize(tpl, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    if roi_up.shape[0] < tpl_up.shape[0] or roi_up.shape[1] < tpl_up.shape[1]:
        return cx, cy, 0.0
    res = cv2.matchTemplate(roi_up, tpl_up, cv2.TM_CCOEFF_NORMED)
    _, mxv, _, loc = cv2.minMaxLoc(res)
    rx = x0 + (loc[0] + tpl_up.shape[1] / 2.0) / S
    ry = y0 + (loc[1] + tpl_up.shape[0] / 2.0) / S
    return float(rx), float(ry), float(mxv)


def find_finder_candidates(gray: np.ndarray, max_scales: int = 22):
    """Template-match finder patterns over scales. Returns list of (score, cx, cy, module_px)."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 0)
    h, w = g.shape
    min_dim = min(h, w)
    m_min = max(2.8, min_dim * 0.008)
    m_max = min_dim * 0.055
    scales = np.geomspace(m_min, m_max, max_scales)
    peaks = []
    for m in scales:
        tpl = _finder_template(m)
        th, tw = tpl.shape
        if th >= h or tw >= w:
            continue
        res = cv2.matchTemplate(g, tpl, cv2.TM_CCOEFF_NORMED)
        # top local maxima for this scale
        flat = res.ravel()
        k = min(18, flat.size)
        idxs = np.argpartition(flat, -k)[-k:]
        for idx in idxs:
            sc = float(flat[idx])
            if sc < 0.32:
                continue
            y, x = divmod(int(idx), res.shape[1])
            peaks.append((sc, x + tw / 2.0, y + th / 2.0, float(m)))
    # NMS using each peak's finder size
    peaks.sort(key=lambda p: -p[0])
    kept = []
    for p in peaks:
        if all((p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 > (max(p[3], q[3]) * 2.2) ** 2 for q in kept):
            kept.append(p)
    kept = kept[:36]
    # subpixel refinement of top peaks
    refined = []
    for idx, (sc, cx, cy, m) in enumerate(kept):
        if idx < 18:
            tpl = _finder_template(m)
            rx, ry, rsc = _subpixel_template_center(g, cx, cy, tpl, S=4, pad_frac=0.3)
            if rsc > 0.2:
                cx, cy = rx, ry
        refined.append((sc, float(cx), float(cy), float(m)))
    return refined


def _fit_homography(src, dst, weights=None):
    src = np.asarray(src, np.float32)
    dst = np.asarray(dst, np.float32)
    if len(src) < 4:
        return None
    if weights is not None:
        # duplicate points proportionally to weights as a cheap weighted fit
        ws = np.asarray(weights, np.float32)
        ws = np.clip(ws, 0.01, 1.0)
        idx = []
        for i, wv in enumerate(ws):
            reps = max(1, int(round(wv * 4)))
            idx.extend([i] * reps)
        src = src[idx]; dst = dst[idx]
    H, _ = cv2.findHomography(src, dst, 0)
    return H


def _project(H, u, v):
    p = H @ np.array([u, v, 1.0])
    return p[:2] / p[2]


def _fixed_core(version: int):
    N = 17 + 4 * version
    _, fixed = function_pattern(version, "M", 0)
    # exclude format/version info positions from scoring (unknown ec/mask/version-bits depend on truth)
    core = fixed.copy()
    c1, c2 = format_positions(N)
    for r, c in c1 + c2:
        core[r, c] = False
    if version >= 7:
        v1, v2 = version_positions(N)
        for r, c in v1 + v2:
            core[r, c] = False
    vals, _ = function_pattern(version, "M", 0)
    return vals, core


_CORE_CACHE = {}


def get_fixed_core(version: int):
    if version not in _CORE_CACHE:
        _CORE_CACHE[version] = _fixed_core(version)
    return _CORE_CACHE[version]



def sample_module_means_fast(gray: np.ndarray, H: np.ndarray, N: int, rad: int = 0):
    """Vectorized bilinear sampling of module centers via cv2.remap."""
    u, v = np.meshgrid(np.arange(N, dtype=np.float32) + 0.5, np.arange(N, dtype=np.float32) + 0.5)
    pts = np.stack([u, v], axis=-1).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(N, N, 2)
    mx = proj[..., 0].astype(np.float32)
    my = proj[..., 1].astype(np.float32)
    vals = cv2.remap(gray.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return vals


def sample_module_means(gray: np.ndarray, H: np.ndarray, N: int, rad: int = 1):
    vals = np.zeros((N, N), np.float32)
    h, w = gray.shape
    for r in range(N):
        for c in range(N):
            x, y = _project(H, c + 0.5, r + 0.5)
            xi, yi = int(round(x)), int(round(y))
            if xi < 0 or yi < 0 or xi >= w or yi >= h:
                vals[r, c] = 255
                continue
            vals[r, c] = gray[max(0, yi - rad):min(h, yi + rad + 1),
                              max(0, xi - rad):min(w, xi + rad + 1)].mean()
    return vals


def _fixed_separation(gray: np.ndarray, H: np.ndarray, version: int):
    """Return (score, acc) where score rewards separation between expected dark/light fixed modules."""
    N = 17 + 4 * version
    vals, core = get_fixed_core(version)
    means = sample_module_means_fast(gray, H, N)
    dark = means[core & vals]
    light = means[core & (~vals)]
    if dark.size == 0 or light.size == 0:
        return -1e9, 0.0
    # robust separation: light modules should be much brighter than dark modules
    sep = float(np.median(light) - np.median(dark))
    # fixed pattern classification accuracy using Otsu-like midpoint
    thr = 0.5 * (float(np.median(light)) + float(np.median(dark)))
    acc = float(((means < thr)[core] == vals[core]).mean())
    # combine: separation in intensity units + accuracy bonus
    return sep + acc * 80.0, acc


def evaluate_grid(gray: np.ndarray, H: np.ndarray, version: int):
    """Score a candidate grid by separation/agreement of spec-fixed core modules."""
    N = 17 + 4 * version
    vals, core = get_fixed_core(version)
    means = sample_module_means_fast(gray, H, N)
    samples = means[core]
    if samples.size == 0:
        return 0.0, means
    thr = 0.5 * (float(np.median(samples[vals[core]])) + float(np.median(samples[~vals[core]])))
    acc = float(((means < thr)[core] == vals[core]).mean())
    return acc, means


def _corners_from_H_local(H: np.ndarray, N: int):
    src = np.float32([[[0, 0]], [[N, 0]], [[N, N]], [[0, N]]])
    return cv2.perspectiveTransform(src, H.astype(np.float64)).reshape(4, 2)


def _H_from_corners_local(corners: np.ndarray, N: int):
    src = np.float32([[0, 0], [N, 0], [N, N], [0, N]])
    return cv2.getPerspectiveTransform(src, np.float32(corners)).astype(np.float64)


def optimize_homography(gray: np.ndarray, H: np.ndarray, version: int, maxiter: int = 60, quick: bool = False):
    """Refine homography by maximizing separation/agreement of spec-fixed modules (subpixel grid alignment)."""
    from scipy.optimize import minimize
    N = 17 + 4 * version
    c0 = _corners_from_H_local(H, N).astype(np.float64)

    vals, core = get_fixed_core(version)
    dark_mask = core & vals
    light_mask = core & (~vals)

    def objective(x):
        corners = x.reshape(4, 2)
        Hc = _H_from_corners_local(corners, N)
        means = sample_module_means_fast(gray, Hc, N)
        # smooth objective: maximize mean brightness gap between expected light and dark fixed modules
        return -(float(np.mean(means[light_mask])) - float(np.mean(means[dark_mask])))

    # Powell optimization over 8 corner coordinates (in pixels)
    res = minimize(objective, c0.ravel(), method="Powell",
                   options={"xtol": 0.08, "ftol": 1e-4, "maxiter": maxiter if not quick else 10,
                            "maxfev": (min(maxiter, 25) * 40 if not quick else 220)})
    Hopt = _H_from_corners_local(res.x.reshape(4, 2), N)
    f0 = -objective(c0.ravel())
    f1 = -objective(res.x)
    if f1 > f0 + 1e-3:
        return Hopt, float(f1 - f0)
    return H, 0.0


def refine_homography_points(gray: np.ndarray, H0: np.ndarray, version: int,
                             base_src, base_dst, module_px: float = None,
                             search_frac: float = 1.1, min_corr: float = 0.32):
    """Match 5x5 alignment patterns near predictions of H0 and fit homography using measured points.
    base_src/base_dst: measured correspondences (e.g., finder centers)."""
    N = 17 + 4 * version
    apos = alignment_positions(version)
    if len(apos) <= 1:
        return H0, np.zeros((0, 2), np.float32), 0
    g = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 0)
    h, w = g.shape
    p0 = _project(H0, 0, 0)
    px = _project(H0, 1, 0) - p0
    py = _project(H0, 0, 1) - p0
    mx = float(np.linalg.norm(px)); my = float(np.linalg.norm(py))
    if mx < 1 or my < 1 or mx > w or my > h:
        return H0, np.zeros((0, 2), np.float32), 0
    tpl = _align_template(mx, my)
    th, tw = tpl.shape
    src_pts = [(float(u), float(v)) for u, v in base_src]
    dst_pts = [(float(x), float(y)) for x, y in base_dst]
    weights = [2.0] * len(src_pts)
    align_found = []
    win = int(max(tw, th) * search_frac)
    for pr in apos:
        for pc in apos:
            if (pr, pc) in ((6, 6), (6, N - 7), (N - 7, 6)):
                continue
            cx, cy = _project(H0, pc + 0.5, pr + 0.5)
            if not (-win < cx < w + win and -win < cy < h + win):
                continue
            x0 = max(0, int(cx - win / 2 - tw / 2)); y0 = max(0, int(cy - win / 2 - th / 2))
            x1 = min(w, int(cx + win / 2 + tw / 2)); y1 = min(h, int(cy + win / 2 + th / 2))
            if x1 - x0 < tw or y1 - y0 < th:
                continue
            roi = g[y0:y1, x0:x1]
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, mxv, _, loc = cv2.minMaxLoc(res)
            if mxv >= min_corr:
                ax = x0 + loc[0] + tw / 2.0
                ay = y0 + loc[1] + th / 2.0
                if mxv >= 0.5:
                    rax, ray, rsc = _subpixel_template_center(g, ax, ay, tpl, S=4, pad_frac=0.3)
                    if rsc > 0.2:
                        ax, ay = rax, ray
                else:
                    rsc = mxv
                src_pts.append((pc + 0.5, pr + 0.5))
                dst_pts.append((ax, ay))
                weights.append(float(max(mxv, rsc)) * 1.5)
                align_found.append((ax, ay))
    if len(src_pts) >= 4:
        H2 = _fit_homography(src_pts, dst_pts, weights)
    elif len(src_pts) == 3:
        M = cv2.getAffineTransform(np.float32(src_pts), np.float32(dst_pts))
        H2 = np.vstack([M, [0, 0, 1]]).astype(np.float64)
    else:
        H2 = None
    if H2 is not None:
        return H2, np.array(align_found, np.float32), len(align_found)
    return H0, np.array(align_found, np.float32), len(align_found)


def refine_with_alignments(gray: np.ndarray, H: np.ndarray, version: int, module_px: float, search_frac: float = 1.0):
    """Backward-compatible helper: use the three finder centers from H as base correspondences."""
    N = 17 + 4 * version
    base_src = [(3.5, 3.5), (N - 3.5, 3.5), (3.5, N - 3.5)]
    base_dst = [_project(H, u, v) for u, v in base_src]
    return refine_homography_points(gray, H, version, base_src, base_dst, module_px, search_frac=search_frac)


def _fixed_separation(gray: np.ndarray, H: np.ndarray, version: int):
    """Return (score, acc) where score rewards separation between expected dark/light fixed modules."""
    N = 17 + 4 * version
    vals, core = get_fixed_core(version)
    means = sample_module_means_fast(gray, H, N)
    dark = means[core & vals]
    light = means[core & (~vals)]
    if dark.size == 0 or light.size == 0:
        return -1e9, 0.0
    # robust separation: light modules should be much brighter than dark modules
    sep = float(np.median(light) - np.median(dark))
    # fixed pattern classification accuracy using Otsu-like midpoint
    thr = 0.5 * (float(np.median(light)) + float(np.median(dark)))
    acc = float(((means < thr)[core] == vals[core]).mean())
    # combine: separation in intensity units + accuracy bonus
    return sep + acc * 80.0, acc


def evaluate_grid(gray: np.ndarray, H: np.ndarray, version: int):
    """Score a candidate grid by separation/agreement of spec-fixed core modules."""
    N = 17 + 4 * version
    vals, core = get_fixed_core(version)
    means = sample_module_means_fast(gray, H, N)
    samples = means[core]
    if samples.size == 0:
        return 0.0, means
    thr = 0.5 * (float(np.median(samples[vals[core]])) + float(np.median(samples[~vals[core]])))
    acc = float(((means < thr)[core] == vals[core]).mean())
    return acc, means


def _corners_from_H_local(H: np.ndarray, N: int):
    src = np.float32([[[0, 0]], [[N, 0]], [[N, N]], [[0, N]]])
    return cv2.perspectiveTransform(src, H.astype(np.float64)).reshape(4, 2)


def _H_from_corners_local(corners: np.ndarray, N: int):
    src = np.float32([[0, 0], [N, 0], [N, N], [0, N]])
    return cv2.getPerspectiveTransform(src, np.float32(corners)).astype(np.float64)


def optimize_homography(gray: np.ndarray, H: np.ndarray, version: int, maxiter: int = 60, quick: bool = False):
    """Refine homography by maximizing separation/agreement of spec-fixed modules (subpixel grid alignment)."""
    from scipy.optimize import minimize
    N = 17 + 4 * version
    c0 = _corners_from_H_local(H, N).astype(np.float64)

    vals, core = get_fixed_core(version)
    dark_mask = core & vals
    light_mask = core & (~vals)

    def objective(x):
        corners = x.reshape(4, 2)
        Hc = _H_from_corners_local(corners, N)
        means = sample_module_means_fast(gray, Hc, N)
        # smooth objective: maximize mean brightness gap between expected light and dark fixed modules
        return -(float(np.mean(means[light_mask])) - float(np.mean(means[dark_mask])))

    # Powell optimization over 8 corner coordinates (in pixels)
    res = minimize(objective, c0.ravel(), method="Powell",
                   options={"xtol": 0.08, "ftol": 1e-4, "maxiter": maxiter if not quick else 10,
                            "maxfev": (min(maxiter, 25) * 40 if not quick else 220)})
    Hopt = _H_from_corners_local(res.x.reshape(4, 2), N)
    f0 = -objective(c0.ravel())
    f1 = -objective(res.x)
    if f1 > f0 + 1e-3:
        return Hopt, float(f1 - f0)
    return H, 0.0


def refine_with_alignments(gray: np.ndarray, H: np.ndarray, version: int, module_px: float, search_frac: float = 0.75):
    """Refine homography by matching 5x5 alignment patterns near predicted positions."""
    N = 17 + 4 * version
    apos = alignment_positions(version)
    if len(apos) <= 1:
        return H, np.zeros((0, 2), np.float32), 0
    g = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 0)
    h, w = g.shape
    # estimate anisotropic module size from H
    p0 = _project(H, 0, 0)
    px = _project(H, 1, 0) - p0
    py = _project(H, 0, 1) - p0
    mx = float(np.linalg.norm(px))
    my = float(np.linalg.norm(py))
    tpl = _align_template(mx, my)
    th, tw = tpl.shape
    src_pts, dst_pts, weights = [], [], []
    # finder centers first
    for (u, v) in [(3.5, 3.5), (N - 3.5, 3.5), (3.5, N - 3.5)]:
        src_pts.append((u, v)); dst_pts.append(_project(H, u, v)); weights.append(1.5)
    align_found = []
    win = int(max(tw, th) * search_frac)
    for pr in apos:
        for pc in apos:
            if (pr, pc) in ((6, 6), (6, N - 7), (N - 7, 6)):
                continue
            cx, cy = _project(H, pc + 0.5, pr + 0.5)
            x0 = max(0, int(cx - win / 2 - tw / 2)); y0 = max(0, int(cy - win / 2 - th / 2))
            x1 = min(w, int(cx + win / 2 + tw / 2)); y1 = min(h, int(cy + win / 2 + th / 2))
            if x1 - x0 < tw or y1 - y0 < th:
                continue
            roi = g[y0:y1, x0:x1]
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, mxv, _, loc = cv2.minMaxLoc(res)
            if mxv >= 0.42:
                ax = x0 + loc[0] + tw / 2.0
                ay = y0 + loc[1] + th / 2.0
                src_pts.append((pc + 0.5, pr + 0.5))
                dst_pts.append((ax, ay))
                weights.append(float(mxv))
                align_found.append((ax, ay))
    if len(src_pts) >= 4:
        H2 = _fit_homography(src_pts, dst_pts, weights)
        if H2 is not None:
            return H2, np.array(align_found, np.float32), len(align_found)
    return H, np.array(align_found, np.float32), len(align_found)


def detect_grids(gray: np.ndarray, max_candidates: int = 3, optimize: bool = True) -> List[GridCandidate]:
    """Detect QR grids from a grayscale image (no decoding required)."""
    h, w = gray.shape
    peaks = find_finder_candidates(gray)
    if len(peaks) < 3:
        return []
    top = peaks[:16]
    triplets = []
    n = len(top)
    for i in range(n):
        for j in range(n):
            if j == i:
                continue
            for k in range(n):
                if k == i or k == j:
                    continue
                _, x1, y1, m1 = top[i]
                _, x2, y2, m2 = top[j]
                _, x3, y3, m3 = top[k]
                vx, vy = x2 - x1, y2 - y1
                wx, wy = x3 - x1, y3 - y1
                l1 = np.hypot(vx, vy); l2 = np.hypot(wx, wy)
                if l1 < 20 or l2 < 20:
                    continue
                cosang = (vx * wx + vy * wy) / (l1 * l2 + 1e-6)
                cross = vx * wy - vy * wx
                if cross <= 0 or abs(cosang) > 0.28:
                    continue
                ratio = min(l1, l2) / max(l1, l2)
                if ratio < 0.78:
                    continue
                mm = np.mean([m1, m2, m3])
                if max(abs(m1 - mm), abs(m2 - mm), abs(m3 - mm)) / mm > 0.35:
                    continue
                score = top[i][0] + top[j][0] + top[k][0] - abs(cosang) * 2 + ratio
                triplets.append((score, top[i], top[j], top[k], l1, l2))
    triplets.sort(key=lambda t: -t[0])
    candidates = []
    seen = set()
    for score, pTL, pTR, pBL, l1, l2 in triplets[:4]:
        m_est = float(np.mean([pTL[3], pTR[3], pBL[3]]))
        d_est = 0.5 * (l1 + l2)
        n_est = d_est / max(m_est, 1e-3) + 7.0
        v_est = (n_est - 17.0) / 4.0
        if v_est < 0.4 or v_est > 40.6:
            continue
        dst = np.float32([[pTL[1], pTL[2]], [pTR[1], pTR[2]], [pBL[1], pBL[2]]])
        # Score all plausible versions with the affine fit from the three finder centers
        ver_scores = []
        v_lo = max(1, int(np.floor(v_est)) - 6)
        v_hi = min(40, int(np.ceil(v_est)) + 6)
        for ver in range(v_lo, v_hi + 1):
            N = 17 + 4 * ver
            src = np.float32([[3.5, 3.5], [N - 3.5, 3.5], [3.5, N - 3.5]])
            M = cv2.getAffineTransform(src, dst)
            H0 = np.vstack([M, [0, 0, 1]])
            sc, acc = _fixed_separation(gray, H0, ver)
            ver_scores.append((sc, acc, ver, H0))
        ver_scores.sort(key=lambda t: -t[0])
        # also add versions near v_est in case fixed patterns are damaged
        top_versions = ver_scores[:1] if ver_scores and ver_scores[0][1] > 0.72 else ver_scores[:2]
        for sc0, acc0, ver, H0 in top_versions:
            if acc0 < 0.42:
                continue
            N = 17 + 4 * ver
            # refine with alignment patterns (only keep if it improves separation)
            H1, aligns, na = refine_with_alignments(gray, H0, ver, m_est)
            best_H, best_sc, best_aligns, best_na = H0, sc0, aligns, 0
            if na > 0:
                sc1, acc1 = _fixed_separation(gray, H1, ver)
                if sc1 > sc0 + 0.5:
                    best_H, best_sc, best_aligns, best_na = H1, sc1, aligns, na
            key = (ver, round(float(best_H[0, 2])), round(float(best_H[1, 2])))
            if key in seen:
                continue
            seen.add(key)
            acc = evaluate_grid(gray, best_H, ver)[0]
            total = float(score) * 0.3 + acc * 2.5 + min(best_na, 6) * 0.08 + min(max(best_sc, 0), 200) * 0.01
            candidates.append(GridCandidate(version=ver, N=N, H=best_H, score=total, fixed_score=acc,
                                            finder_centers=np.float32([[pTL[1], pTL[2]], [pTR[1], pTR[2]], [pBL[1], pBL[2]]]),
                                            align_centers=best_aligns))
    # --- Two-finder hypotheses (handles occluded/damaged third finder) ---
    best_3f = max((c.fixed_score for c in candidates), default=0.0)
    if best_3f < 0.85:
        top = peaks[:12]
        pairs = []
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                s1, x1, y1, m1 = top[i]; s2, x2, y2, m2 = top[j]
                L = float(np.hypot(x2 - x1, y2 - y1))
                if L < 30:
                    continue
                m_avg = 0.5 * (m1 + m2)
                m_cons = min(m1, m2) / max(m1, m2)
                if m_cons < 0.65:
                    continue
                pairs.append((s1 + s2 + m_cons, (x1, y1), (x2, y2), m_avg, L, m_cons))
        pairs.sort(key=lambda t: -t[0])
        for pscore, p1, p2, m_avg, L, m_cons in pairs[:5]:
            p1a = np.array(p1, np.float64); p2a = np.array(p2, np.float64)
            v = p2a - p1a
            # hypotheses in terms of finder centers: (kind, TL_img, TR_img, BL_img, extra_finder?)
            hyp = []
            for a, b in ((p1a, p2a), (p2a, p1a)):
                vv = b - a
                for sgn in (1, -1):
                    wvec = sgn * np.array([-vv[1], vv[0]])
                    # horizontal side: a=TL, b=TR, predicted BL=a+w
                    hyp.append(("side", a, b, a + wvec))
                    # vertical side: a=TL, b=BL, predicted TR=a+w
                    hyp.append(("sidev", a, a + wvec, b))
            # diagonal hypothesis: p1=TR, p2=BL (two cyclic orders)
            c = 0.5 * (p1a + p2a); half = 0.5 * (p2a - p1a)
            rot = np.array([-half[1], half[0]])
            A = c + rot; B = c - rot
            hyp.append(("diag", A, p1a, p2a))  # A=TL, p1=TR, p2=BL
            hyp.append(("diag", A, p2a, p1a))
            for typ, TLp, TRp, BLp in hyp:
                allpts = np.float64([TLp, TRp, BLp])
                if allpts[:, 0].min() < -0.25 * w or allpts[:, 0].max() > 1.25 * w or allpts[:, 1].min() < -0.25 * h or allpts[:, 1].max() > 1.25 * h:
                    continue
                if typ in ("side", "sidev"):
                    n_est = L / max(m_avg, 1e-3) + 7.0
                else:
                    n_est = L / (np.sqrt(2.0) * max(m_avg, 1e-3)) + 7.0
                v_est = (n_est - 17.0) / 4.0
                if v_est < 0.4 or v_est > 40.6:
                    continue
                for ver in range(max(1, int(round(v_est)) - 1), min(40, int(round(v_est)) + 1) + 1):
                    N = 17 + 4 * ver
                    # build affine directly from the three finder-center correspondences
                    src_fc = np.float32([[3.5, 3.5], [N - 3.5, 3.5], [3.5, N - 3.5]])
                    dst_fc = np.float32([TLp, TRp, BLp])
                    M = cv2.getAffineTransform(src_fc, dst_fc)
                    H0 = np.vstack([M, [0, 0, 1]]).astype(np.float64)
                    # measured base correspondences: only the two peaks we actually detected
                    if typ == "side":
                        # detected pair is (a=TL, b=TR) for one of the orderings
                        # figure out which ordering generated this hyp
                        pass
                    # Determine which two of (TLp,TRp,BLp) equal p1a,p2a
                    pts = [TLp, TRp, BLp]
                    src_all = [(3.5, 3.5), (N - 3.5, 3.5), (3.5, N - 3.5)]
                    base_src, base_dst = [], []
                    for (gx, gy), imgp in zip(src_all, pts):
                        if np.allclose(imgp, p1a) or np.allclose(imgp, p2a):
                            base_src.append((gx, gy)); base_dst.append(imgp)
                    sc0, acc0 = _fixed_separation(gray, H0, ver)
                    if acc0 < 0.48:
                        continue
                    H1, aligns, na = refine_homography_points(gray, H0, ver, base_src, base_dst, m_avg,
                                                              search_frac=1.2, min_corr=0.30)
                    sc1, acc1 = _fixed_separation(gray, H1, ver) if na > 0 else (sc0, acc0)
                    if sc1 > sc0 + 0.5:
                        best_H, best_sc, best_acc, best_aligns, best_na = H1, sc1, acc1, aligns, na
                    else:
                        best_H, best_sc, best_acc, best_aligns, best_na = H0, sc0, acc0, aligns, 0
                    if best_acc < 0.55:
                        continue
                    key = (ver, round(float(best_H[0, 2])), round(float(best_H[1, 2])))
                    if key in seen:
                        continue
                    seen.add(key)
                    total = pscore * 0.25 + best_acc * 3.0 + min(best_na, 6) * 0.15 + min(max(best_sc, 0), 200) * 0.008
                    candidates.append(GridCandidate(version=ver, N=N, H=best_H, score=total, fixed_score=best_acc,
                                                    finder_centers=np.float32([p1, p2]),
                                                    align_centers=best_aligns))

    # Validate version information bits for version >= 7 candidates; contradicting grids are penalised.
    for c in candidates:
        if c.version >= 7:
            means = sample_module_means_fast(gray, c.H, c.N)
            lo, hi = float(np.percentile(means, 2)), float(np.percentile(means, 98))
            if hi > lo:
                norm = np.clip((means - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
                th, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                thr = lo + (th / 255.0) * (hi - lo)
                bits = means < thr
                vi = read_version_info(bits, c.N)
                if vi[0][1] != c.version and vi[0][0] <= 5:
                    c.score -= 8.0
                elif vi[0][1] == c.version:
                    c.score += 0.6
    candidates.sort(key=lambda c: -c.score)
    # Add transposed (mirror across main diagonal) variants of top candidates to resolve TR/BL orientation ambiguity
    extra_mirror = []
    Tmat = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
    for c in candidates[:8]:
        Hm = c.H @ Tmat
        accm = evaluate_grid(gray, Hm, c.version)[0]
        extra_mirror.append(GridCandidate(version=c.version, N=c.N, H=Hm, score=c.score * 0.985,
                                          fixed_score=accm, finder_centers=c.finder_centers,
                                          align_centers=c.align_centers))
    candidates.extend(extra_mirror)
    candidates.sort(key=lambda c: -c.score)
    # deduplicate by version/position (compare full corner set, so mirrored candidates are kept separately)
    out = []
    for c in candidates:
        cc = _corners_from_H_local(c.H, c.N)
        if all(not (c.version == o.version and np.linalg.norm(cc - _corners_from_H_local(o.H, o.N)) < 6) for o in out):
            out.append(c)
        if len(out) >= max_candidates:
            break
    # Optional subpixel homography optimization on the top candidate(s): keep BOTH original and optimized grids
    # because damage (glare/stains) can make the separation objective prefer a slightly shifted grid.
    if optimize and out:
        extra = []
        for idx in range(min(2, len(out))):
            c = out[idx]
            Hopt, gain = optimize_homography(gray, c.H, c.version, maxiter=(22 if idx == 0 else 12), quick=(idx > 0))
            if gain > 0 and np.linalg.norm(_corners_from_H_local(Hopt, c.N) - _corners_from_H_local(c.H, c.N)) > 0.3:
                acc_opt = evaluate_grid(gray, Hopt, c.version)[0]
                extra.append(GridCandidate(version=c.version, N=c.N, H=Hopt, score=c.score - 0.02,
                                           fixed_score=acc_opt, finder_centers=c.finder_centers,
                                           align_centers=c.align_centers))
        out = out + extra
        out.sort(key=lambda c: -c.score)
    return out


def rectified(gray_or_bgr: np.ndarray, H: np.ndarray, N: int, S: int = 20, border: int = 0) -> np.ndarray:
    """Warp image to a rectified N*S (+2*border*S) square, module (c,r) spans [c*S,(c+1)*S)."""
    M = H @ np.array([[1.0 / S, 0, 0], [0, 1.0 / S, 0], [0, 0, 1]], dtype=np.float64)
    # if border desired, shift mapping: output pixel (x,y) -> module coord ((x - border*S)/S, ...)
    if border:
        M = M @ np.array([[1, 0, -border], [0, 1, -border], [0, 0, 1]], dtype=np.float64)
    out_size = (N + 2 * border) * S
    return cv2.warpPerspective(gray_or_bgr, M, (out_size, out_size),
                               flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


def module_feature_maps(rect_gray: np.ndarray, N: int, S: int = 20, border: int = 0):
    """Compute several per-module features from a rectified grayscale image.
    Returns dict name -> NxN float32 array."""
    if border:
        rect_gray = rect_gray[border * S:(border + N) * S, border * S:(border + N) * S]
    b = rect_gray.reshape(N, S, N, S).transpose(0, 2, 1, 3)  # (N,N,S,S)
    c0, c1 = int(S * 0.22), int(S * 0.78)
    cen = b[:, :, c0:c1, c0:c1].reshape(N, N, -1)
    feats = {}
    feats["mean"] = b.mean(axis=(2, 3))
    feats["median"] = np.median(b.reshape(N, N, -1), axis=2)
    feats["cen_mean"] = cen.mean(axis=2)
    feats["cen_median"] = np.median(cen, axis=2)
    for p in (5, 10, 20, 30, 40):
        feats[f"p{p}"] = np.percentile(cen, p, axis=2)
    srt = np.sort(cen, axis=2)
    half = srt.shape[2] // 2
    feats["darkhalf"] = srt[:, :, :half].mean(axis=2)
    # local contrast: module mean relative to 5x5 neighborhood median of means
    m = feats["mean"]
    blur = cv2.blur(m, (5, 5), borderType=cv2.BORDER_REPLICATE)
    feats["rel_mean"] = m - blur
    # texture / std
    feats["std"] = cen.std(axis=2)
    return feats


def homography_from_corners(corners: np.ndarray, N: int):
    """corners: 4 points (TL, TR, BR, BL) of the symbol outer boundary in image coords."""
    src = np.float32([[0, 0], [N, 0], [N, N], [0, N]])
    dst = np.float32(corners)
    H = cv2.getPerspectiveTransform(src, dst)
    return H


def optimize_homography_accuracy(gray: np.ndarray, H: np.ndarray, version: int, maxiter: int = 50):
    """Refine homography corners by maximizing fixed-pattern classification accuracy (Powell)."""
    from scipy.optimize import minimize
    N = 17 + 4 * version
    vals, core = get_fixed_core(version)
    c0 = _corners_from_H_local(H, N).astype(np.float64)

    def objective(x):
        Hc = _H_from_corners_local(x.reshape(4, 2), N)
        means = sample_module_means_fast(gray, Hc, N)
        dark = means[core & vals]
        light = means[core & (~vals)]
        if dark.size == 0 or light.size == 0:
            return 1.0
        thr = 0.5 * (float(np.median(dark)) + float(np.median(light)))
        acc = float(((means < thr)[core] == vals[core]).mean())
        sep = float(np.median(light) - np.median(dark)) / 255.0
        return -(acc + 0.02 * min(sep, 1.0))

    res = minimize(objective, c0.ravel(), method="Powell",
                   options={"xtol": 0.05, "ftol": 1e-5, "maxiter": maxiter, "maxfev": maxiter * 60})
    H2 = _H_from_corners_local(res.x.reshape(4, 2), N)
    return H2, float(-res.fun)
