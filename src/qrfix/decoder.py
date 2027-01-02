"""Robust QR decoder: grid detection, format/version decoding, RS errors+erasures, bitstream parsing."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import reedsolo
from .rs import rs_decode_block, ReedSolomonError

from . import qrspec
from .ean_port import (
    adaptive_threshold_js,
    backproject_js,
    gaussian_blur_js,
    otsu_js,
    resize_box_js,
    threshold_js,
    to_gray_js,
    unsharp_js,
    upscale2_js,
)
from .geometry import (
    GridCandidate,
    sample_module_means_fast,
    detect_grids,
    evaluate_grid,
    get_fixed_core,
    homography_from_corners,
    module_feature_maps,
    rectified,
    refine_with_alignments,
    sample_module_means,
)


@dataclass
class DecodeResult:
    ok: bool
    text: str = ""
    bytes_data: bytes = b""
    version: int = 0
    N: int = 0
    ec: str = ""
    mask: int = -1
    matrix: Optional[np.ndarray] = None  # clean NxN bool matrix (True=dark)
    H: Optional[np.ndarray] = None  # module coords -> image coords
    corners: Optional[np.ndarray] = None  # TL,TR,BR,BL image coords
    method: str = ""
    used: int = 0
    redundancy: int = 0
    fixed_score: float = 0.0
    block_info: List[dict] = field(default_factory=list)
    parsed: Optional[dict] = None
    elapsed: float = 0.0
    debug: Dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Bitstream parsing
# ----------------------------------------------------------------------------
def parse_bitstream(data: bytes, version: int = 0):
    """Parse QR data codewords into segments/text. Returns dict with valid flag."""
    bits = "".join(f"{b:08b}" for b in data)
    nbits = len(bits)
    p = 0
    segments = []
    text_parts = []
    ok = True
    reason = ""
    while p + 4 <= nbits:
        mode = int(bits[p:p + 4], 2); p += 4
        if mode == 0:  # terminator
            break
        try:
            if mode == 1:  # numeric
                cbits = 10 if version < 10 else 12
                cnt = int(bits[p:p + cbits], 2); p += cbits
                seg = []
                while cnt >= 3:
                    seg.append(f"{int(bits[p:p + 10], 2):03d}"); p += 10; cnt -= 3
                if cnt == 2:
                    seg.append(f"{int(bits[p:p + 7], 2):02d}"); p += 7
                elif cnt == 1:
                    seg.append(f"{int(bits[p:p + 4], 2):01d}"); p += 4
                s = "".join(seg)
                segments.append({"mode": "numeric", "text": s})
                text_parts.append(s)
            elif mode == 2:  # alphanumeric
                cbits = 9 if version < 10 else 11
                cnt = int(bits[p:p + cbits], 2); p += cbits
                seg = []
                while cnt >= 2:
                    v = int(bits[p:p + 11], 2); p += 11
                    if v >= 45 * 45:
                        raise ValueError("bad alnum pair")
                    seg.append(qrspec.ALPHANUM[v // 45] + qrspec.ALPHANUM[v % 45]); cnt -= 2
                if cnt == 1:
                    v = int(bits[p:p + 6], 2); p += 6
                    if v >= 45:
                        raise ValueError("bad alnum char")
                    seg.append(qrspec.ALPHANUM[v])
                s = "".join(seg)
                segments.append({"mode": "alphanumeric", "text": s})
                text_parts.append(s)
            elif mode == 4:  # byte
                cbits = 8 if version < 10 else 16
                cnt = int(bits[p:p + cbits], 2); p += cbits
                if p + 8 * cnt > nbits:
                    raise ValueError("byte segment overflow")
                bs = bytes(int(bits[p + 8 * i:p + 8 * i + 8], 2) for i in range(cnt))
                p += 8 * cnt
                try:
                    s = bs.decode("utf-8")
                except UnicodeDecodeError:
                    if all((32 <= b < 127) or b in (9, 10, 13) for b in bs):
                        s = bs.decode("latin1")
                    else:
                        raise ValueError("non-UTF8 binary payload")
                segments.append({"mode": "byte", "text": s, "bytes": bs})
                text_parts.append(s)
            elif mode == 3:  # kanji (Shift-JIS)
                cbits = 8 if version < 10 else 10
                cnt = int(bits[p:p + cbits], 2); p += cbits
                if p + 13 * cnt > nbits:
                    raise ValueError("kanji overflow")
                raw_bytes = bytearray()
                for _k in range(cnt):
                    v = int(bits[p:p + 13], 2); p += 13
                    if v < 0x1F00:
                        sj = v + 0x8140
                    else:
                        sj = v + 0xC140
                    raw_bytes.append((sj >> 8) & 0xFF)
                    raw_bytes.append(sj & 0xFF)
                try:
                    s = raw_bytes.decode("shift_jis")
                except Exception:
                    raise ValueError("invalid kanji payload")
                segments.append({"mode": "kanji", "text": s})
                text_parts.append(s)
            elif mode == 7:  # ECI
                first = int(bits[p:p + 8], 2); p += 8
                if first & 0x80 == 0:
                    p -= 0
                elif first & 0xC0 == 0x80:
                    p += 8
                elif first & 0xE0 == 0xC0:
                    p += 16
                segments.append({"mode": "eci"})
            elif mode == 5:  # FNC1 first
                segments.append({"mode": "fnc1_first"})
            elif mode == 9:  # FNC1 second
                p += 8
                segments.append({"mode": "fnc1_second"})
            elif mode == 8:  # structured append
                p += 16
                segments.append({"mode": "structured_append"})
            else:
                ok = False
                reason = f"unknown mode {mode}"
                break
        except Exception as e:
            ok = False
            reason = f"parse error: {e}"
            break
    # Strict padding check: after the terminator, remaining bits to the next byte boundary must be zero,
    # then remaining bytes must alternate 0xEC, 0x11 starting with 0xEC.
    pad_ok = True
    rem_bits = nbits - p
    if rem_bits < 0:
        pad_ok = False
    else:
        align = (-p) % 8
        if align > 0:
            if align > rem_bits:
                # terminator did not have room for full alignment; remaining bits must be zero
                if "1" in bits[p:]:
                    pad_ok = False
                align = rem_bits
            elif "1" in bits[p:p + align]:
                pad_ok = False
        byte_start = (p + align) // 8
        rem = data[byte_start:]
        for i, b in enumerate(rem):
            expected = 0xEC if i % 2 == 0 else 0x11
            if b != expected:
                pad_ok = False
                break
    text = "".join(text_parts)
    # printable / text sanity check
    printable = 0
    total_chars = 0
    for ch in text:
        total_chars += 1
        if ch in "\n\r\t" or ord(ch) >= 0x20:
            printable += 1
    printable_ratio = printable / max(1, total_chars)
    valid = bool(ok and text != "" and printable_ratio >= 0.98)
    return {
        "valid": valid,
        "text": text,
        "segments": segments,
        "reason": reason,
        "bits_consumed": p,
        "padding_ok": pad_ok,
        "printable_ratio": printable_ratio,
    }


# ----------------------------------------------------------------------------
# Reed-Solomon block decoding with progressive erasures
# ----------------------------------------------------------------------------
def read_codewords(bits: np.ndarray, version: int, ec: str, mask: int):
    total_cw = sum(t for t, d in qrspec.blocks_spec(version, ec))
    pos = qrspec.data_positions(version, ec, mask)[:total_cw * 8]
    out = []
    for i in range(0, len(pos), 8):
        v = 0
        for j in range(8):
            r, c = pos[i + j]
            b = bool(bits[r, c]) ^ qrspec.mask_bit(mask, r, c)
            v = (v << 1) | int(b)
        out.append(v)
    return out, pos


def deinterleave(codewords, blocks):
    data_blocks = [[] for _ in blocks]
    ec_blocks = [[] for _ in blocks]
    idx = 0
    max_data = max(d for t, d in blocks)
    for i in range(max_data):
        for bi, (t, d) in enumerate(blocks):
            if i < d:
                data_blocks[bi].append(codewords[idx]); idx += 1
    max_ec = max(t - d for t, d in blocks)
    for i in range(max_ec):
        for bi, (t, d) in enumerate(blocks):
            if i < t - d:
                ec_blocks[bi].append(codewords[idx]); idx += 1
    if idx != len(codewords):
        raise ValueError("codeword count mismatch")
    return [data_blocks[bi] + ec_blocks[bi] for bi in range(len(blocks))]


def decode_blocks(bits: np.ndarray, conf: np.ndarray, version: int, ec: str, mask: int,
                  max_erasures: Optional[int] = None, try_all_blocks=True):
    """Decode all blocks. Returns dict with ok, data bytes, block info, used."""
    blocks = qrspec.blocks_spec(version, ec)
    cw_map, _ = qrspec.build_cw_map(version, ec)
    try:
        cw, pos = read_codewords(bits, version, ec, mask)
        blocks_cw = deinterleave(cw, blocks)
    except Exception as e:
        return {"ok": False, "error": str(e), "blocks": [], "data": b"", "used": 0, "redundancy": 0, "n_blocks_ok": 0}
    # per-block local codeword -> interleaved index
    block_cws = [[] for _ in blocks]
    for idx, (bi, li) in cw_map.items():
        block_cws[bi].append((li, idx))
    for b in block_cws:
        b.sort()
    total_used = 0
    total_nec = 0
    all_ok = True
    data_parts = []
    infos = []
    import math as _math
    for bi, block in enumerate(blocks_cw):
        t, d = blocks[bi]
        nec = t - d
        total_nec += nec
        # reliability per codeword = min conf over 8 modules (least confident first)
        rel = []
        for li, idx in block_cws[bi]:
            cs = [float(conf[pos[idx * 8 + j]]) for j in range(8)]
            rel.append((min(cs), li))
        rel.sort()
        maxs = nec if max_erasures is None else min(nec, max_erasures)
        found = None
        best_ev = -1e9
        # Try erasure counts in EAN-style progression (0, 2, 4, ...), pick the highest-evidence RS solution
        sched = list(range(0, maxs + 1))
        # include odd erasure counts only if even schedule fails to yield strong evidence
        data_len = d
        for s in sched:
            if s > 0 and rel and rel[min(s - 1, len(rel) - 1)][0] > 0.95 and best_ev >= 6:
                break
            er = sorted(li for _, li in rel[:s]) if s > 0 else None
            try:
                full = rs_decode_block(block, nec, er)
            except ReedSolomonError:
                continue
            er_set = set(er) if er else set()
            e_out = sum(1 for i in range(t) if i not in er_set and full[i] != block[i])
            used = 2 * e_out + s
            if used > nec:
                continue
            # EAN evidenceBits(l, v, t, y): 8*(v - t) - log2(sum_{e=1..y} C(l-v-e+1, e) * 255^e)
            npat = 1.0
            comb = 1.0
            for e in range(1, e_out + 1):
                # C(data_len - e + 1, e) iteratively
                if e == 1:
                    comb = float(max(1, data_len))
                else:
                    comb = comb * max(1.0, data_len - e + 1) / e
                npat += comb * (255.0 ** e)
            ev = 8.0 * (nec - s) - _math.log2(max(1.0, npat))
            if ev > best_ev:
                best_ev = ev
                e_in = sum(1 for i in er_set if full[i] != block[i]) if er_set else 0
                found = (list(full[:d]), dict(s=s, e_out=e_out, e_in=e_in, used=used, full=full, evidence=ev))
            if best_ev >= 40 and s >= 2:
                break
        if found is None:
            all_ok = False
            infos.append({"ok": False, "total": t, "data": d, "ec": nec})
            data_parts.append(bytes(block[:d]))
        else:
            dec_data, info = found
            total_used += info["used"]
            info.update({"ok": True, "total": t, "data": d, "ec": nec, "block_index": bi})
            infos.append(info)
            data_parts.append(bytes(dec_data))
    data = b"".join(data_parts)
    return {"ok": all_ok, "data": data, "blocks": infos, "used": total_used, "redundancy": total_nec,
            "n_blocks_ok": sum(1 for i in infos if i["ok"])}


# ----------------------------------------------------------------------------
# Core matrix decoding
# ----------------------------------------------------------------------------
def _score_solution(res, parsed, fixed_score, version, ec, mask, fmt_dist):
    # higher is better
    used_frac = res["used"] / max(1, res["redundancy"])
    score = 0.0
    if res["ok"]:
        score += 100.0
    else:
        score += 20.0 * res.get("n_blocks_ok", 0)
    if parsed and parsed.get("valid"):
        score += 60.0
    if parsed and parsed.get("padding_ok"):
        score += 15.0
    score += (1.0 - used_frac) * 30.0
    score += fixed_score * 25.0
    score -= fmt_dist * 2.0
    return score


def decode_matrix_candidates(bits: np.ndarray, conf: np.ndarray, version: int, ec: str, mask: int,
                             fixed_score: float = 0.0, fmt_dist: int = 0):
    res = decode_blocks(bits, conf, version, ec, mask)
    parsed = None
    matrix = None
    if res["ok"]:
        parsed = parse_bitstream(res["data"], version)
        if parsed and parsed.get("padding_ok") and parsed.get("valid"):
            try:
                matrix = qrspec.matrix_from_data_bytes(res["data"], version, ec, mask)
            except Exception:
                matrix = None
    score = _score_solution(res, parsed, fixed_score, version, ec, mask, fmt_dist)
    return score, res, parsed, matrix


def _thresholds_for_feature(f: np.ndarray):
    """Return candidate thresholds for a module feature map."""
    vals = f[np.isfinite(f)]
    if vals.size == 0:
        return []
    lo, hi = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
    if hi <= lo:
        return [lo]
    # Otsu on normalized feature
    norm = np.clip((f - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr_otsu = lo + (otsu / 255.0) * (hi - lo)
    qs = [0.35, 0.42, 0.50, 0.58, 0.65]
    thrs = [thr_otsu] + [float(np.quantile(vals, q)) for q in qs]
    # dedupe close thresholds
    out = []
    span = hi - lo
    for t in thrs:
        if all(abs(t - u) > span * 0.015 for u in out):
            out.append(t)
    return out


FEATURE_NAMES = ["mean", "median", "cen_mean", "cen_median", "p10", "p20", "p30", "darkhalf", "rel_mean"]



def sample_module_means_fast(gray: np.ndarray, H: np.ndarray, N: int):
    """Vectorized bilinear sampling of module centers via cv2.remap."""
    u, v = np.meshgrid(np.arange(N, dtype=np.float32) + 0.5, np.arange(N, dtype=np.float32) + 0.5)
    pts = np.stack([u, v], axis=-1).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(pts, H.astype(np.float64)).reshape(N, N, 2)
    mx = proj[..., 0].astype(np.float32)
    my = proj[..., 1].astype(np.float32)
    vals = cv2.remap(gray.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return vals


def _threshold_bits_otsu(vals: np.ndarray):
    lo, hi = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
    if hi <= lo:
        return np.zeros_like(vals, dtype=bool), lo
    norm = np.clip((vals - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    th, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = lo + (th / 255.0) * (hi - lo)
    return vals < thr, thr


def _make_strategy(f: np.ndarray, thr: float):
    bits = f < thr
    conf = np.abs(f - thr)
    s = float(np.percentile(conf, 90)) + 1e-6
    return bits, conf / s


def _box_sum_2d(arr: np.ndarray, r: int) -> np.ndarray:
    h, w = arr.shape
    n = arr.astype(np.float64)
    ii = np.zeros((h + 1, w + 1), np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(n, axis=0), axis=1)
    ys = np.arange(h); xs = np.arange(w)
    y0 = np.maximum(0, ys - r); y1 = np.minimum(h, ys + r + 1)
    x0 = np.maximum(0, xs - r); x1 = np.minimum(w, xs + r + 1)
    return (ii[np.ix_(y1, x1)] - ii[np.ix_(y0, x1)] - ii[np.ix_(y1, x0)] + ii[np.ix_(y0, x0)]).astype(np.float32)


def _ean_residual(raw: np.ndarray, N: int, r: int = 4, clamp: bool = True) -> np.ndarray:
    """Port of EAN custom-reader `_(t,e,r,l)` local-threshold residual normalisation."""
    n = N * N
    flat = raw.reshape(-1).astype(np.float32)
    srt = np.sort(flat)
    lo = float(srt[int(0.05 * n)]); hi = float(srt[int(0.95 * n)])
    a = max(1.0, (hi - lo) / 2.0)
    ones = np.ones((N, N), np.float32)
    u = _box_sum_2d(ones, r)
    s = _box_sum_2d(raw, r)
    hthr = (s / np.maximum(u, 1e-6)).astype(np.float32)
    y = np.zeros_like(raw); d = np.zeros_like(raw); c = np.zeros_like(raw)
    for _ in range(2):
        dark = raw < hthr
        d = np.where(dark, raw, 0.0).astype(np.float32)
        c = dark.astype(np.float32)
        lsum = _box_sum_2d(d, r)
        o = _box_sum_2d(c, r)
        e_cnt = u - o
        with np.errstate(divide='ignore', invalid='ignore'):
            mean_d = np.where(o > 0, lsum / np.maximum(o, 1e-6), np.nan)
            mean_l = np.where(e_cnt > 0, (s - lsum) / np.maximum(e_cnt, 1e-6), np.nan)
        mean_d = np.where(np.isnan(mean_d), np.minimum(lo, mean_l - 2 * a), mean_d)
        mean_l = np.where(np.isnan(mean_l), np.maximum(hi, mean_d + 2 * a), mean_l)
        too_close = (mean_l - mean_d) < 0.3 * a
        mid_hi = (mean_d + mean_l) / 2 > (lo + hi) / 2
        mean_d = np.where(too_close & mid_hi, mean_l - 1.2 * a, mean_d)
        mean_l = np.where(too_close & (~mid_hi), mean_d + 1.2 * a, mean_l)
        hthr = ((mean_d + mean_l) / 2).astype(np.float32)
        y = ((mean_l - mean_d) / 2).astype(np.float32)
    res = (hthr - raw) / np.maximum(y, 1e-3) * 1.25
    if clamp:
        res = np.clip(res, -1.0, 1.0)
    return res.astype(np.float32)


def _ean_sampling(gray: np.ndarray, H: np.ndarray, N: int):
    """Port of EAN custom-reader `N(t,e)`: pyramid-aware, module-size aware subpixel sampling + spread."""
    u, v = np.meshgrid(np.arange(N, dtype=np.float32) + 0.5, np.arange(N, dtype=np.float32) + 0.5)
    # estimate module size in full-res pixels
    try:
        p0 = H @ np.array([0.5, 0.5, 1.0]); p1 = H @ np.array([1.5, 0.5, 1.0])
        q0 = p0[:2] / p0[2]; q1 = p1[:2] / p1[2]
        mod_px = float(np.linalg.norm(q1 - q0))
    except Exception:
        mod_px = 4.0
    # build pyramid levels (2x2 average) like EAN B(...)
    levels = [gray.astype(np.uint8, copy=False)]
    cur = levels[0]
    while min(cur.shape[:2]) >= 48:
        h, w = cur.shape[:2]; h2, w2 = h // 2, w // 2
        if h2 == 0 or w2 == 0:
            break
        cc = cur[:h2 * 2, :w2 * 2]
        nxt = ((cc[0::2, 0::2].astype(np.uint16) + cc[0::2, 1::2].astype(np.uint16) +
                cc[1::2, 0::2].astype(np.uint16) + cc[1::2, 1::2].astype(np.uint16) + 2) >> 2).astype(np.uint8)
        levels.append(nxt)
        cur = nxt
    c = 0
    while c + 1 < len(levels) and mod_px / float(1 << (c + 1)) >= 2.5:
        c += 1
    p = 1.0 / float(1 << c)
    M = 0.5 * p - 0.5
    lev = levels[c].astype(np.float32)
    def sample_at(du, dv):
        pts = np.stack([u + du, v + dv], axis=-1).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(N, N, 2)
        mx = (proj[..., 0] * p + M).astype(np.float32)
        my = (proj[..., 1] * p + M).astype(np.float32)
        return cv2.remap(lev, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    raw = sample_at(0.0, 0.0).astype(np.float32)
    if mod_px * p < 2.0:
        return raw, np.zeros_like(raw)
    offs = [(0.0, 0.0), (0.25, 0.25), (-0.25, 0.25), (0.25, -0.25), (-0.25, -0.25)]
    samples = [sample_at(du, dv) for du, dv in offs]
    stack = np.stack(samples, axis=0)
    raw = stack.mean(axis=0).astype(np.float32)
    spread = (stack.max(axis=0) - stack.min(axis=0)).astype(np.float32)
    return raw, spread


def _ean_strategies(gray: np.ndarray, H: np.ndarray, N: int, version: int):
    """EAN-style normalised residual strategy (with spread weighting and optional uniform-block downweighting)."""
    raw, spread = _ean_sampling(gray, H, N)
    res = _ean_residual(raw, N, 4, clamp=False)
    # spread weighting j(...)
    flat = raw.reshape(-1)
    srt = np.sort(flat)
    p05 = float(srt[int(0.05 * len(srt))]); p95 = float(srt[int(0.95 * len(srt))])
    scale = max(1.0, p95 - p05)
    w = 1.0 - 0.6 * np.minimum(1.0, spread / scale)
    weighted = res * w
    out = []
    bits = weighted > 0
    conf = np.abs(weighted).astype(np.float32)
    out.append(("ean_residual", bits, conf))
    # L(...) uniform-block downweighting (3x3/4x4 blocks of same sign)
    sign = weighted > 0
    block_mark = np.zeros((N, N), np.uint8)
    for e in (3, 4):
        if e > N:
            continue
        for r0 in range(0, N - e + 1):
            for c0 in range(0, N - e + 1):
                blk = sign[r0:r0 + e, c0:c0 + e]
                if blk.all() or (~blk).all():
                    block_mark[r0:r0 + e, c0:c0 + e] = np.maximum(block_mark[r0:r0 + e, c0:c0 + e], e)
    if block_mark.any():
        scaled = weighted.copy()
        scaled[block_mark == 4] *= 0.1
        scaled[block_mark == 3] *= 0.6
        out.append(("ean_residual_blocks", scaled > 0, np.abs(scaled).astype(np.float32)))
    # transposed residual (mirrored symbol fallback)
    out.append(("ean_residual_T", (weighted.T > 0), np.abs(weighted.T).astype(np.float32)))
    return out


def decode_from_grid(gray: np.ndarray, cand: GridCandidate, ai_model=None, S: int = 20,
                     verbose: bool = False, try_all_masks: bool = False, full: bool = True,
                     deadline: float = None, known_fmt: Optional[Tuple[str, int]] = None,
                     fast_only: bool = False):
    """Try to decode a QR from a detected grid candidate (staged feature/threshold search)."""
    N = cand.N
    rect = rectified(gray, cand.H, N, S=S)
    feats = module_feature_maps(rect, N, S=S)
    fm = feats["mean"]
    init_bits, _ = _threshold_bits_otsu(fm)
    # For v>=7, validate candidate version against version information bits
    if cand.version >= 7 and known_fmt is None:
        vi = qrspec.read_version_info(init_bits, N)
        if vi[0][1] != cand.version and vi[0][0] <= 4:
            return None
    fmt = qrspec.read_format_info(init_bits, N)
    fmt_cands = []
    if known_fmt is not None:
        fmt_cands.append((0, known_fmt[0], known_fmt[1]))
    for d, ec, m, copy in fmt:
        if not any(c[1] == ec and c[2] == m for c in fmt_cands):
            fmt_cands.append((d, ec, m))
    if not fmt_cands:
        return None
    # Primary format candidates: if known_fmt supplied (e.g. from ZXing detection on a damaged code), trust it first.
    if known_fmt is not None:
        primary_fmt = [(0, known_fmt[0], known_fmt[1])]
    elif fmt[0][1] == fmt[1][1] and fmt[0][2] == fmt[1][2]:
        primary_fmt = [(min(fmt[0][0], fmt[1][0]), fmt[0][1], fmt[0][2])]
    else:
        primary_fmt = fmt_cands[:2]
    # Alternative EC levels for the same mask(s): protects against damaged format info
    alt_fmt = []
    masks_to_try = list(dict.fromkeys([fmt[0][2], fmt[1][2]]))
    for m in masks_to_try:
        for ec in ("L", "M", "Q", "H"):
            if not any(pc[1] == ec and pc[2] == m for pc in primary_fmt):
                # estimate format distance for this (ec, mask)
                alt_fmt.append((3, ec, m))
    fmt_cands = primary_fmt

    # --- Build staged strategy list ---
    fast_strategies = []
    if ai_model is not None:
        try:
            from .ai import predict_module_probs
            probs = predict_module_probs(rect, N, S=S, model=ai_model)
            fast_strategies.append(("ai_classifier", probs > 0.5, np.abs(probs - 0.5) * 2.0))
        except Exception:
            pass
    try:
        for ename, ebits, econf in _ean_strategies(gray, cand.H, N, cand.version):
            fast_strategies.append((ename, ebits, econf))
    except Exception:
        pass
    feature_names = ("mean", "median", "cen_mean", "p20", "darkhalf", "rel_mean")
    for fname in feature_names:
        f = feats[fname]
        thrs = _thresholds_for_feature(f)
        fast_strategies.append((fname, *_make_strategy(f, thrs[0])))
    for fname in ("mean", "p20", "median"):
        f = feats[fname]
        vals = f[np.isfinite(f)]
        for q in (0.42, 0.58):
            t = float(np.quantile(vals, q))
            fast_strategies.append((fname, *_make_strategy(f, t)))

    def eval_strategies(strategies, fmt_list):
        nonlocal best
        for (fd, ec, mask) in fmt_list:
            for fname, bits, conf in strategies:
                if deadline is not None and time.time() > deadline:
                    return False
                score, res, parsed, matrix = decode_matrix_candidates(bits, conf, cand.version, ec, mask,
                                                                      fixed_score=cand.fixed_score, fmt_dist=fd)
                ok_c = bool(res["ok"] and parsed and parsed.get("valid") and parsed.get("padding_ok")
                            and matrix is not None)
                if ok_c and res["redundancy"] > 0 and res["used"] >= res["redundancy"]:
                    # zero-margin decode: demand strong independent evidence
                    if fd > 1 or cand.fixed_score < 0.80:
                        ok_c = False
                if ok_c:
                    # prefer valid decodes over invalid candidates
                    if best is None or (not best[8]) or score > best[0]:
                        best = (score, res, parsed, matrix, ec, mask, fd, fname, ok_c)
                    # early exit: valid, non-full-capacity decode with a plausible format
                    if fd <= 1 and (res["used"] < res["redundancy"] or fd == 0):
                        return True
                else:
                    if best is None:
                        best = (score, res, parsed, matrix, ec, mask, fd, fname, ok_c)
                    elif not best[8] and score > best[0]:
                        best = (score, res, parsed, matrix, ec, mask, fd, fname, ok_c)
        return False

    best = None
    relaxed = known_fmt is not None
    if eval_strategies(fast_strategies, fmt_cands):
        pass
    if fast_only:
        if best is None:
            return None
        score, res, parsed, matrix, ec, mask, fd, fname, ok_c = best
        return {
            "score": score, "res": res, "parsed": parsed, "matrix": matrix if ok_c else None,
            "ec": ec, "mask": mask, "fmt_dist": fd, "feature": fname, "ok": ok_c,
            "version": cand.version, "H": cand.H, "fixed_score": cand.fixed_score,
        }
    elif alt_fmt and (best is None or not best[8]) and (cand.fixed_score >= 0.72 or relaxed):
        # try alternative EC levels with the top few strategies
        core_strategies = fast_strategies[:8]
        eval_strategies(core_strategies, alt_fmt)
    if (best is None or not best[8]) and (cand.fixed_score >= 0.75 or relaxed):
        # exhaustive format fallback: damaged format-info modules can corrupt EC level and mask bits
        tried = {(ec, m) for _, ec, m in fmt_cands} | {(ec, m) for _, ec, m in alt_fmt}
        all_fmt = [(4, ec, m) for m in range(8) for ec in ("L", "M", "Q", "H") if (ec, m) not in tried]
        if all_fmt:
            # key strategies only for the brute-force all-format fallback
            key_names = ("ai_classifier", "ean_residual", "ean_residual_blocks", "mean", "median", "cen_mean")
            key_strats = [st for st in fast_strategies if st[0] in key_names]
            eval_strategies(key_strats, all_fmt)
    if (best is None or not best[8]) and full and (cand.fixed_score >= 0.75 or relaxed):
        # limited fallback search only when the grid looks reliable but fast strategies failed
        extra = []
        for fname in ("rel_mean", "p10", "p30"):
            f = feats[fname]
            for thr in _thresholds_for_feature(f)[1:3]:
                extra.append((fname, *_make_strategy(f, thr)))
        eval_strategies(extra, fmt_cands)
    if best is None:
        return None
    score, res, parsed, matrix, ec, mask, fd, fname, ok_c = best
    return {
        "score": score, "res": res, "parsed": parsed, "matrix": matrix if ok_c else None,
        "ec": ec, "mask": mask, "fmt_dist": fd, "feature": fname, "ok": ok_c,
        "version": cand.version, "H": cand.H, "fixed_score": cand.fixed_score,
    }


# ----------------------------------------------------------------------------
# ZXing fast path + geometry/format recovery
# ----------------------------------------------------------------------------
def _zxing_variants(image_bgr: np.ndarray):
    import zxingcpp
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    variants = [("orig", gray)]
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        variants.append(("clahe", clahe))
        variants.append(("otsu", cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]))
        variants.append(("inv", 255 - gray))
        variants.append(("up2", cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)))
    except Exception:
        pass
    return variants


def _capacity_data_bytes(version: int, ec: str) -> int:
    blocks = qrspec.blocks_spec(version, ec)
    return sum(d for t, d in blocks)


def _corner_orientations(corners: np.ndarray):
    """All 8 dihedral orderings of 4 symbol corners (rotation + mirror/transpose)."""
    c = np.asarray(corners, dtype=np.float32)
    out = []
    seen = set()
    for rev in (False, True):
        base = c[::-1] if rev else c
        for k in range(4):
            cand = np.roll(base, k, axis=0)
            key = tuple(np.round(cand, 2).ravel())
            if key not in seen:
                seen.add(key)
                out.append(cand)
    return out


def _result_from_zxing(image_bgr: np.ndarray, zres, elapsed: float):
    """Fast path for an image zxing already decoded: recover version, mask, geometry and exact matrix."""
    import qrcode as _qrcode
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    p = zres.position
    corners0 = np.float32([[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                           [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]])
    text = zres.text
    extra = getattr(zres, "extra", None) or {}
    ec_extra = extra.get("ECLevel") or getattr(zres, "ec_level", None)
    if ec_extra not in ("L", "M", "Q", "H"):
        ec_extra = None
    mask_extra = extra.get("DataMask")
    if not isinstance(mask_extra, int) or mask_extra not in range(8):
        mask_extra = None
    ver_s = str(extra.get("Version", ""))
    v_extra = int(ver_s) if ver_s.isdigit() and 1 <= int(ver_s) <= 40 else None
    versions = [v_extra] if v_extra else list(range(1, 41))
    orientations = _corner_orientations(corners0)
    best = None
    best_geom = None
    raw_bytes = getattr(zres, "bytes", None)
    payloads = []
    if raw_bytes:
        try:
            payloads.append(bytes(raw_bytes))
        except Exception:
            pass
    payloads.append(text)

    def _build_qr(v, ec, m):
        qbest = None
        for payload in payloads:
            try:
                qr = _qrcode.QRCode(version=v, error_correction=qrspec.EC_CONST[ec], mask_pattern=m, border=0)
                qr.add_data(payload, optimize=0)
                qr.make(fit=False)
                mat = np.array([[bool(x) for x in row] for row in qr.modules], dtype=bool)
                return qr, mat
            except Exception:
                continue
        return None, None

    for corners in orientations:
        for v in versions:
            N = 17 + 4 * v
            H = homography_from_corners(corners, N)
            means = sample_module_means_fast(gray, H, N)
            bits, _ = _threshold_bits_otsu(means)
            vals, core = get_fixed_core(v)
            core_acc = float((bits[core] == vals[core]).mean())
            if best_geom is None or core_acc > best_geom[0]:
                best_geom = (core_acc, v, H, corners.copy(), bits)
            min_acc = 0.45 if v_extra else 0.72
            if core_acc < min_acc:
                continue
            fmt_list = []
            if ec_extra and mask_extra is not None:
                fmt_list.append((0, ec_extra, mask_extra))
            try:
                fmt = qrspec.read_format_info(bits, N)
                for fd, fec, fmask, _copy in fmt:
                    if fec in ("L", "M", "Q", "H") and not any(c[1] == fec and c[2] == fmask for c in fmt_list):
                        fmt_list.append((fd, fec, fmask))
            except Exception:
                pass
            if not fmt_list:
                continue
            rect = rectified(gray, H, N, S=16)
            feats = module_feature_maps(rect, N, S=16)
            for fname in ("mean", "p20", "darkhalf"):
                f = feats[fname]
                b, _ = _threshold_bits_otsu(f)
                for (fd, ec, m) in fmt_list[:4]:
                    qr, mat = _build_qr(v, ec, m)
                    if qr is None:
                        continue
                    agree = float((mat == b).mean())
                    core_ok = float((mat[core] == b[core]).mean())
                    score = agree + 0.3 * core_ok
                    if best is None or score > best[0]:
                        best = (score, agree, core_ok, v, H, corners.copy(), ec, m, mat, qr, fname)
                    if agree >= 0.92:
                        break
                if best is not None and best[1] >= 0.92:
                    break
            if best is not None and best[1] >= 0.92:
                break
        if best is not None and best[1] >= 0.92:
            break
    zx_valid = bool(getattr(zres, "valid", False))
    if best is None:
        # ZXing's own RS checksum is valid, but the photo is too small/rotated to sample the grid cleanly.
        # Trust the checksum-validated payload and reconstruct the matrix from its reported format.
        if not (zx_valid and v_extra and ec_extra and mask_extra is not None and best_geom is not None):
            return None
        core_acc, v, H, corners, bits = best_geom
        qr, mat = _build_qr(v, ec_extra, mask_extra)
        if qr is None:
            return None
        ec, m_c = ec_extra, mask_extra
        agree_val = float((mat == bits).mean()) if bits is not None else 0.0
        best = (0.0, agree_val, core_acc, v, H, corners, ec, m_c, mat, qr, "checksum")
    score, agree, core_ok, v, H, corners, ec, m_c, mat, qr, fname = best
    if agree < 0.80 and not (zx_valid and v_extra and ec_extra and mask_extra is not None):
        return None
    # extract data bytes from qr.data_cache (interleaved full codewords)
    try:
        blocks = qrspec.blocks_spec(v, ec)
        full_blocks = deinterleave(list(qr.data_cache), blocks)
        data_bytes = b"".join(bytes(fb[:d]) for fb, (t, d) in zip(full_blocks, blocks))
    except Exception:
        data_bytes = b""
    parsed = parse_bitstream(data_bytes, v) if data_bytes else {"valid": True, "text": text, "padding_ok": True, "segments": []}
    if not parsed.get("valid"):
        parsed = {"valid": True, "text": text, "padding_ok": True, "segments": []}
    method = f"zxing+reencode({agree:.2f})" if agree >= 0.80 else f"zxing+checksum({agree:.2f})"
    return DecodeResult(ok=True, text=text, bytes_data=data_bytes, version=v, N=17 + 4 * v, ec=ec, mask=m_c,
                        matrix=mat, H=H, corners=corners, method=method,
                        used=0, redundancy=0, fixed_score=agree, parsed=parsed, elapsed=elapsed,
                        block_info=[])


def _corners_from_H(H: np.ndarray, N: int):
    src = np.float32([[[0, 0]], [[N, 0]], [[N, N]], [[0, N]]])
    return cv2.perspectiveTransform(src, H).reshape(4, 2)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _resize_max_side(image: np.ndarray, max_side: int):
    h, w = image.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return image, 1.0
    sc = max_side / float(m)
    out = cv2.resize(image, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))),
                     interpolation=cv2.INTER_AREA)
    return out, sc


def _unsharp(gray: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(0.3, sigma))
    return cv2.addWeighted(gray, 1.0 + amount, blur, -amount, 0)


def _background_estimate(gray: np.ndarray, sigma: float) -> np.ndarray:
    h, w = gray.shape[:2]
    if sigma > 24:
        f = max(1, int(sigma / 4))
        small = cv2.resize(gray, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=max(1.0, sigma / f))
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(gray, (0, 0), sigmaX=max(0.3, sigma))


def _flatten_illum(gray: np.ndarray, sigma: float) -> np.ndarray:
    bg = _background_estimate(gray, sigma)
    return cv2.divide(gray, np.maximum(bg, 1), scale=255)


def _rl_deconvolve(gray: np.ndarray, sigma: float, iters: int = 6) -> np.ndarray:
    """Richardson-Lucy deconvolution with a Gaussian PSF (undo defocus blur)."""
    img = gray.astype(np.float32) / 255.0
    est = img.copy()
    for _ in range(iters):
        conv = cv2.GaussianBlur(est, (0, 0), sigmaX=max(0.4, sigma))
        ratio = img / np.maximum(conv, 1e-4)
        est = est * cv2.GaussianBlur(ratio, (0, 0), sigmaX=max(0.4, sigma))
        np.clip(est, 0.0, 1.0, out=est)
    return np.clip(est * 255.0, 0, 255).astype(np.uint8)


def _adaptive_bin(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    block = int(max(15, min(99, (min(h, w) // 8) | 1)))
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, 5)


def _scale_decode_result(res: DecodeResult, factor: float) -> DecodeResult:
    if factor == 1.0:
        return res
    if res.H is not None:
        res.H = np.diag([factor, factor, 1.0]) @ np.asarray(res.H, dtype=np.float64)
    if res.corners is not None:
        res.corners = (np.asarray(res.corners, dtype=np.float32) * factor).astype(np.float32)
    return res


def _decode_from_zxing_error(gray: np.ndarray, zr, ai_model, deadline, t0: float):
    """Use ZXing's detected geometry/format on a checksum-failed QR and run our RS erasure decoder."""
    extra = getattr(zr, "extra", None) or {}
    ver_s = str(extra.get("Version", ""))
    if not ver_s.isdigit():
        return None
    version = int(ver_s)
    if version < 1 or version > 40:
        return None
    ec = extra.get("ECLevel") or getattr(zr, "ec_level", None)
    if ec not in ("L", "M", "Q", "H"):
        ec = None
    mask = extra.get("DataMask")
    if not isinstance(mask, int) or mask not in range(8):
        mask = None
    pos = getattr(zr, "position", None)
    if pos is None:
        return None
    corners = np.float32([[pos.top_left.x, pos.top_left.y], [pos.top_right.x, pos.top_right.y],
                          [pos.bottom_right.x, pos.bottom_right.y], [pos.bottom_left.x, pos.bottom_left.y]])
    if np.ptp(corners[:, 0]) < 8 or np.ptp(corners[:, 1]) < 8:
        return None
    N = 17 + 4 * version
    known_fmt = (ec, mask) if (ec is not None and mask is not None) else None
    # Rank corner orientations by fixed-pattern agreement (handles rotated/mirrored symbols and ZXing's
    # image-order corner reporting).
    orient_scored = []
    for c in _corner_orientations(corners):
        H = homography_from_corners(c, N)
        try:
            fs = evaluate_grid(gray, H, version)[0]
        except Exception:
            fs = 0.0
        orient_scored.append((fs, H))
    orient_scored.sort(key=lambda t: -t[0])
    for oi, (fs0, H) in enumerate(orient_scored[:2]):
        trials = [H]
        if oi == 0:
            try:
                side = 0.25 * (np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3]) +
                               np.linalg.norm(corners[2] - corners[1]) + np.linalg.norm(corners[3] - corners[0]))
                module_px = side / max(1, N)
                if module_px >= 1.0:
                    H2, _al, na = refine_with_alignments(gray, H, version, module_px)
                    if na > 0 and not np.allclose(H2, H):
                        trials.append(H2)
            except Exception:
                pass
        for Ht in trials:
            if deadline is not None and time.time() > deadline:
                break
            try:
                fs = evaluate_grid(gray, Ht, version)[0]
            except Exception:
                fs = fs0
            cand = GridCandidate(version=version, N=N, H=Ht, score=1.0, fixed_score=fs)
            out = decode_from_grid(gray, cand, ai_model=ai_model, S=20, full=True, deadline=deadline,
                                   known_fmt=known_fmt)
            if out is None or not out.get("ok"):
                continue
            return DecodeResult(ok=True, text=out["parsed"]["text"], bytes_data=out["res"]["data"],
                                version=version, N=N, ec=out["ec"], mask=out["mask"], matrix=out["matrix"],
                                H=out["H"], corners=_corners_from_H(out["H"], N),
                                method=f"flatten+rs({out['feature']})",
                                used=out["res"]["used"], redundancy=out["res"]["redundancy"],
                                fixed_score=out["fixed_score"],
                                block_info=[{k: v2 for k, v2 in b.items() if k != "full"} for b in out["res"]["blocks"]],
                                parsed=out["parsed"], elapsed=time.time() - t0)
    return None


def _zxing_sweep(image_bgr: np.ndarray, ai_model=None, deadline: float = None, verbose: bool = False, phase: str = 'all'):
    """Multi-variant ZXing-C++ sweep + flatten/redraw of checksum-failed detections (EAN-style)."""
    import zxingcpp
    t0 = time.time()
    orig_gray = _to_gray(image_bgr)
    work_bgr, s_work = _resize_max_side(image_bgr, 1600)
    work_gray = _to_gray(work_bgr)
    wh, ww = work_gray.shape[:2]
    wm = max(wh, ww)
    # scale from work coords to original coords
    work_to_orig = 1.0 / s_work

    def out_of_time():
        return deadline is not None and time.time() > deadline

    def read(g, binarizer=None, try_denoise=False):
        kwargs = dict(formats=zxingcpp.BarcodeFormat.QRCode, try_rotate=True, try_downscale=True,
                      try_invert=True, text_mode=zxingcpp.TextMode.Plain, try_denoise=try_denoise,
                      return_errors=True)
        if binarizer == "global":
            kwargs["binarizer"] = zxingcpp.Binarizer.GlobalHistogram
        try:
            return zxingcpp.read_barcodes(g, **kwargs)
        except Exception:
            return []

    errors = []
    seen_err = set()
    best_fallback = None

    def try_variant(name, g, coord_scale, opts=None):
        nonlocal best_fallback
        if out_of_time():
            return None
        opts = opts or {}
        results = read(g, **opts)
        valid_cands = []
        for zr in results:
            if getattr(zr, "valid", False) and getattr(zr, "text", ""):
                res = _result_from_zxing(g, zr, time.time() - t0)
                if res is not None and res.ok:
                    res = _scale_decode_result(res, coord_scale)
                    res.method = f"zxing:{name}+{res.method}"
                    res.elapsed = time.time() - t0
                    valid_cands.append(res)
                    if "reencode" in res.method and res.fixed_score >= 0.94:
                        break
                # valid decode but matrix re-encode verification failed: try our RS decoder on its geometry
                if getattr(zr, "position", None) is not None and getattr(zr, "extra", None):
                    key = (name, str(getattr(zr, "extra", {}).get("Version")),
                           tuple(round(v, 1) for p in [zr.position.top_left, zr.position.top_right,
                                                        zr.position.bottom_right, zr.position.bottom_left]
                                 for v in (p.x, p.y)))
                    if key not in seen_err:
                        seen_err.add(key)
                        errors.append((name, _to_gray(g), zr, coord_scale))
        if valid_cands:
            # Prefer a re-encoded matrix verification, then highest matrix agreement (handles multi-code photos).
            valid_cands.sort(key=lambda r: (1 if "reencode" in r.method else 0, float(r.fixed_score or 0)), reverse=True)
            return valid_cands[0]
        for zr in results:
            if getattr(zr, "valid", False):
                continue
            fmt = str(getattr(zr, "format", "")).replace(" ", "")
            if fmt not in ("QRCode", "QRCodeModel2"):
                continue
            if getattr(zr, "position", None) is None or not getattr(zr, "extra", None):
                continue
            try:
                p = zr.position
                key = (name, str(zr.extra.get("Version")),
                       tuple(round(v, 1) for q in [p.top_left, p.top_right, p.bottom_right, p.bottom_left]
                             for v in (q.x, q.y)))
            except Exception:
                continue
            if key in seen_err:
                continue
            seen_err.add(key)
            errors.append((name, _to_gray(g), zr, coord_scale))
        return None

    cache = {}
    def prep():
        if 'v' not in cache:
            M0 = max(orig_gray.shape[:2])
            v = to_gray_js(resize_box_js(image_bgr, 1600))
            b = to_gray_js(resize_box_js(image_bgr, 1000))
            A = to_gray_js(image_bgr)
            cache.update({'M0': M0, 'v': v, 'b': b, 'A': A,
                          'L': max(1.0, M0 / 1600.0), 'N': max(1.0, M0 / 1000.0),
                          'z': otsu_js(v)})
        return cache

    def fast_variants():
        # legacy 1000px variants first (preserve fast path + multi-code ordering)
        base1000, s1000 = _resize_max_side(image_bgr, 1000)
        g1000 = _to_gray(base1000)
        to_orig_1000 = 1.0 / s1000
        yield ("orig1000", g1000, to_orig_1000, {})
        try:
            yield ("clahe1000", cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g1000), to_orig_1000, {})
        except Exception:
            pass
        try:
            b3 = cv2.GaussianBlur(g1000, (3, 3), 0)
            yield ("otsu1000", cv2.threshold(b3, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], to_orig_1000, {})
        except Exception:
            pass
        yield ("inv1000", 255 - g1000, to_orig_1000, {"try_denoise": True})
        up1000 = cv2.resize(g1000, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        yield ("up2_1000", up1000, 0.5 * to_orig_1000, {})
        # cheap EAN cleaned variants
        pr = prep(); v = pr['v']; b = pr['b']; L = pr['L']; Nsc = pr['N']; z = pr['z']
        yield ("ean_smooth_light", adaptive_threshold_js(gaussian_blur_js(v, 1.5), .1, 3), L, {})
        yield ("ean_sharpen_strong", unsharp_js(v, 8, 5), L, {"try_denoise": True})
        yield ("ean_even_small", adaptive_threshold_js(v, .05, 5), L, {"try_denoise": True})
        yield ("ean_even_large", adaptive_threshold_js(v, .25, 3), L, {"try_denoise": True})
        yield ("ean_unblur_light", backproject_js(b, 1.5), Nsc, {"binarizer": "global", "try_denoise": True})
        yield ("ean_unblur_strong", backproject_js(b, 5.0), Nsc, {"binarizer": "global", "try_denoise": True})
        yield ("ean_smooth", gaussian_blur_js(v, 1.0), L, {})
        yield ("ean_darkest", threshold_js(v, max(15, z - 40)), L, {})
        yield ("ean_faint", threshold_js(v, min(240, z + 40)), L, {})
        yield ("ean_upscale2", upscale2_js(v), L / 2.0, {})
        yield ("ean_denoise_orig", image_bgr, 1.0, {"try_denoise": True})
        # our v2 variants (restored: these carry many of the 390 deterministic v2 wins)
        yield ("orig", work_gray, work_to_orig, {})
        try:
            yield ("clahe", cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(work_gray), work_to_orig, {})
        except Exception:
            pass
        yield ("unsharp", _unsharp(work_gray, 3.0, 1.5), work_to_orig, {"try_denoise": True})
        yield ("unsharp_strong", _unsharp(work_gray, 8.0, 5.0), work_to_orig, {"try_denoise": True})
        yield ("flat_large", _flatten_illum(work_gray, max(10.0, wm * 0.25)), work_to_orig, {"try_denoise": True})
        yield ("flat_small", _flatten_illum(work_gray, max(4.0, wm * 0.05)), work_to_orig, {"try_denoise": True})
        try:
            yield ("adaptive", _adaptive_bin(work_gray), work_to_orig, {})
        except Exception:
            pass
        try:
            blur3 = cv2.GaussianBlur(work_gray, (3, 3), 0)
            yield ("otsu", cv2.threshold(blur3, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], work_to_orig, {})
        except Exception:
            pass
        yield ("inv", 255 - work_gray, work_to_orig, {"try_denoise": True})
        meanv = float(work_gray.mean())
        yield ("darkest", np.where(work_gray <= max(15.0, meanv - 40.0), 0, 255).astype(np.uint8), work_to_orig, {})
        yield ("faint", np.where(work_gray <= min(240.0, meanv + 40.0), 0, 255).astype(np.uint8), work_to_orig, {})
        yield ("denoise", cv2.medianBlur(work_gray, 3), work_to_orig, {"try_denoise": True})
        if wm <= 1600:
            up = cv2.resize(work_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            yield ("up2", up, 0.5 * work_to_orig, {})
        # Richardson-Lucy deconvolution at <=1000px (v2 variants; cheap and high-yield)
        if not out_of_time():
            small, s_small = _resize_max_side(work_gray, 1000)
            small_to_orig = s_small * work_to_orig
            yield ("rl_1.5", _rl_deconvolve(small, 1.5), small_to_orig,
                   {"binarizer": "global", "try_denoise": True})
            if not out_of_time():
                yield ("rl_5", _rl_deconvolve(small, 5.0), small_to_orig,
                       {"binarizer": "global", "try_denoise": True})
        # EAN full-size variants (capped at 2600px for very large photos)
        if pr['M0'] > 1600 and not out_of_time():
            A = pr['A']
            full_scale = 1.0
            if pr['M0'] > 2600:
                sc_full = 2600.0 / pr['M0']
                A = cv2.resize(A, (max(1, int(round(A.shape[1] * sc_full))), max(1, int(round(A.shape[0] * sc_full)))),
                               interpolation=cv2.INTER_AREA)
                full_scale = 1.0 / sc_full
            yield ("ean_full_sharpen", unsharp_js(A, 2, 3), full_scale, {"try_denoise": True})
            if not out_of_time():
                yield ("ean_full_sharpen_strong", unsharp_js(A, 8, 5), full_scale, {"try_denoise": True})
            if not out_of_time():
                yield ("ean_full_even_large", adaptive_threshold_js(A, .25, 3), full_scale, {"try_denoise": True})
            if not out_of_time():
                yield ("ean_full_even_small", adaptive_threshold_js(A, .05, 5), full_scale, {"try_denoise": True})
        # v2 full-size variants
        if max(orig_gray.shape[:2]) > 1600 and not out_of_time():
            yield ("full_unsharp", _unsharp(orig_gray, 2.0, 3.0), 1.0, {"try_denoise": True})
            if not out_of_time():
                yield ("full_unsharp_strong", _unsharp(orig_gray, 8.0, 5.0), 1.0, {"try_denoise": True})
            if not out_of_time():
                yield ("full_flat_large", _flatten_illum(orig_gray, max(10.0, max(orig_gray.shape[:2]) * 0.25)),
                       1.0, {"try_denoise": True})
            if not out_of_time():
                yield ("full_flat_small", _flatten_illum(orig_gray, max(4.0, max(orig_gray.shape[:2]) * 0.05)),
                       1.0, {"try_denoise": True})

    def slow_variants():
        if False:
            yield ("none", work_gray, work_to_orig, {})

    sweep_start = time.time()
    variant_deadline = deadline
    if phase == 'fast' and deadline is not None:
        rem = deadline - sweep_start
        if rem > 0.2:
            variant_deadline = sweep_start + rem * 0.65
    if phase == 'fast':
        variant_iter = fast_variants()
    elif phase == 'slow':
        variant_iter = slow_variants()
    else:
        def _all_variants():
            yield from fast_variants()
            yield from slow_variants()
        variant_iter = _all_variants()
    for name, g, coord_scale, opts in variant_iter:
        if variant_deadline is not None and time.time() > variant_deadline:
            break
        res = try_variant(name, g, coord_scale, opts)
        if res is not None:
            return res

    # 5) flatten + redraw: use ZXing's detection geometry on checksum failures, decode with our RS erasure engine
    max_err = 4
    prio = {'orig1000': 0, 'up2_1000': 1, 'clahe1000': 2, 'unsharp_strong': 3, 'unsharp': 4,
            'orig': 5, 'clahe': 6, 'flat_small': 7, 'flat_large': 8, 'full_unsharp_strong': 9,
            'full_unsharp': 10, 'up2': 11, 'adaptive': 12, 'otsu1000': 13, 'inv1000': 14,
            'ean_sharpen_strong': 15, 'ean_even_small': 16, 'ean_even_large': 17}
    errors.sort(key=lambda e: prio.get(e[0], 50))
    for name, g, zr, coord_scale in errors[:max_err]:
        if out_of_time():
            break
        res = _decode_from_zxing_error(g, zr, ai_model, deadline, t0)
        if res is not None and res.ok:
            res = _scale_decode_result(res, coord_scale)
            res.method = f"zxing_flatten:{name}+{res.method}"
            res.elapsed = time.time() - t0
            return res
    return best_fallback


def _flatten_result(pyr, cpic: dict, r: dict, t0: float, prefix: str, score: float):
    """Build a DecodeResult from a solved EAN flatten grid."""
    from .ean_flatten import EC_NAMES, homography_from_quad
    v = r["version"]
    N = 17 + 4 * v
    Hn = homography_from_quad(cpic["quad"])
    H = Hn @ np.diag([float(N), float(N), 1.0])
    corners = _corners_from_H(H, N)
    data = r.get("data", b"")
    parsed = parse_bitstream(data, v) if data else None
    if not parsed or not parsed.get("valid"):
        parsed = {"valid": True, "text": r["text"], "padding_ok": True, "segments": []}
    ec = EC_NAMES[r["level"]]
    try:
        blocks = qrspec.blocks_spec(v, ec)
        redundancy = sum(t - d for t, d in blocks)
        block_info = [{"ok": True, "total": t, "data": d, "ec": t - d} for t, d in blocks]
    except Exception:
        redundancy = 0
        block_info = []
    return DecodeResult(ok=True, text=r["text"], bytes_data=data, version=v, N=N, ec=ec,
                        mask=r["mask"], matrix=r["grid"].reshape(N, N).astype(bool),
                        H=H, corners=corners,
                        method=f"{prefix}({r['method']})",
                        used=int(r.get("missing", 0)), redundancy=redundancy,
                        fixed_score=float(score), block_info=block_info, parsed=parsed,
                        elapsed=time.time() - t0)


def _try_ean_custom(gray: np.ndarray, ai_model, deadline, t0: float, image_bgr=None):
    """EAN-inspired finder detector + edge-fitted homography + our AI/RS grid decoder."""
    from .ean_finder import ean_grid_candidates
    from .geometry import optimize_homography, optimize_homography_accuracy, evaluate_grid
    cands = ean_grid_candidates(gray, max_candidates=8, deadline=deadline)
    # if the best candidate is weak, do not spend the whole custom budget on failures
    if cands and cands[0].fixed_score < 0.72 and deadline is not None:
        deadline = min(deadline, time.time() + 1.2)
    pyr = None
    flat_cache = {}

    def flatten_on_finder(cand, out_fs):
        nonlocal pyr
        if image_bgr is None:
            return None
        if deadline is not None and time.time() > deadline:
            return None
        try:
            if pyr is None:
                from .ean_flatten import EaPyramid
                pyr = EaPyramid(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
            key = (cand.version, tuple(np.round(_corners_from_H(cand.H, cand.N).reshape(-1), 1).tolist()))
            if key in flat_cache:
                return flat_cache[key]
            corners = _corners_from_H(cand.H, cand.N)
            quad = [{"x": float(p[0]), "y": float(p[1])} for p in corners]
            cpic = {"version": cand.version, "quad": quad, "inverted": False, "score": float(cand.fixed_score)}
            from .ean_flatten import flatten_try_candidate
            r = flatten_try_candidate(pyr, cpic, deadline=deadline, try_flex=False)
            res = _flatten_result(pyr, cpic, r, t0, "ean_reader+flatten", cand.fixed_score) if r else None
            flat_cache[key] = res
            return res
        except Exception:
            return None

    def make_result(out, v):
        N = 17 + 4 * v
        return DecodeResult(ok=True, text=out["parsed"]["text"], bytes_data=out["res"]["data"],
                            version=v, N=N, ec=out["ec"], mask=out["mask"], matrix=out["matrix"],
                            H=out["H"], corners=_corners_from_H(out["H"], N),
                            method=f"ean_reader+rs({out['feature']})",
                            used=out["res"]["used"], redundancy=out["res"]["redundancy"],
                            fixed_score=out["fixed_score"],
                            block_info=[{k: v2 for k, v2 in b.items() if k != "full"} for b in out["res"]["blocks"]],
                            parsed=out["parsed"], elapsed=time.time() - t0)

    for ci, cand in enumerate(cands):
        if deadline is not None and time.time() > deadline:
            break
        # 1) quick primary-format decode
        out = decode_from_grid(gray, cand, ai_model=ai_model, S=20, full=True,
                               deadline=deadline, fast_only=True)
        if out is not None and out.get("ok"):
            return make_result(out, cand.version)
        # 1b) for high-confidence grids, try EAN's grid-solver (sampling/classification/RS erasures) on this quad first
        if ci == 0 and cand.fixed_score >= 0.9:
            fr = flatten_on_finder(cand, cand.fixed_score)
            if fr is not None and fr.ok:
                return fr
        # 2) optimize promising top candidates with both objectives; quick decode on each
        trials = []
        if ci < 2 and cand.fixed_score >= 0.68 and (deadline is None or time.time() < deadline - 0.5):
            for opt_fn in (optimize_homography_accuracy, optimize_homography):
                if deadline is not None and time.time() > deadline - 0.3:
                    break
                try:
                    if opt_fn is optimize_homography:
                        Hopt, _g = optimize_homography(gray, cand.H, cand.version, maxiter=60, quick=False)
                    else:
                        Hopt, _v = optimize_homography_accuracy(gray, cand.H, cand.version, maxiter=30)
                    try:
                        fs2 = evaluate_grid(gray, Hopt, cand.version)[0]
                    except Exception:
                        fs2 = cand.fixed_score
                    tc = GridCandidate(version=cand.version, N=cand.N, H=Hopt,
                                       score=max(cand.score, fs2), fixed_score=fs2)
                    out = decode_from_grid(gray, tc, ai_model=ai_model, S=20, full=True,
                                           deadline=deadline, fast_only=True)
                    if out is not None and out.get("ok"):
                        return make_result(out, cand.version)
                    trials.append(tc)
                except Exception:
                    pass
        # 3) full decode pass on the direct grid + best optimized grid for the top candidates only
        if ci < 2 and cand.fixed_score >= 0.6:
            trials.sort(key=lambda c: -c.fixed_score)
            full_list = [cand] + trials[:1]
            for tc in full_list:
                if deadline is not None and time.time() > deadline:
                    break
                out = decode_from_grid(gray, tc, ai_model=ai_model, S=20, full=True,
                                       deadline=deadline, fast_only=False)
                if out is not None and out.get("ok"):
                    return make_result(out, cand.version)
    return None


def _density_peaks(gray: np.ndarray, max_peaks: int = 4):
    """Find high-edge-density regions (candidate small-QR locations); downscales large images for speed."""
    h, w = gray.shape[:2]
    if max(h, w) > 1800:
        sc = 1800.0 / max(h, w)
        sw = max(1, int(round(w * sc))); sh = max(1, int(round(h * sc)))
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = gray; sw, sh = w, h
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.abs(gx) + np.abs(gy)
    win = max(20, int(min(sh, sw) * 0.04))
    dens = cv2.boxFilter(mag, -1, (win, win), normalize=True)
    peaks = []
    d = dens.copy()
    for _ in range(max_peaks):
        y, x = np.unravel_index(np.argmax(d), d.shape)
        val = float(d[y, x])
        if val <= 1.0:
            break
        peaks.append((int(round(x * w / float(sw))), int(round(y * h / float(sh))), val))
        rad = int(win * 2)
        d[max(0, y - rad):min(sh, y + rad + 1), max(0, x - rad):min(sw, x + rad + 1)] = 0
    return peaks


def _fine_crops(image_bgr: np.ndarray, peaks, radius_frac: float = 0.09, target: int = 600):
    h, w = image_bgr.shape[:2]
    r = int(min(h, w) * radius_frac)
    out = []
    for (x, y, _v) in peaks:
        x0 = max(0, x - r); x1 = min(w, x + r)
        y0 = max(0, y - r); y1 = min(h, y + r)
        if x1 - x0 < 60 or y1 - y0 < 60:
            continue
        crop = image_bgr[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        sc = target / float(max(ch, cw))
        if sc > 6.0:
            sc = 6.0
        if sc < 1.0:
            sc = 1.0
        if abs(sc - 1.0) > 1e-3:
            up = cv2.resize(crop, (max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))),
                            interpolation=cv2.INTER_CUBIC)
        else:
            up = crop
        out.append((up, x0, y0, sc))
    return out


def _try_fine_zxing(image_bgr: np.ndarray, ai_model, deadline, t0: float):
    """Cheap check: decode small QR codes found in upscaled high-density crops via ZXing."""
    h, w = image_bgr.shape[:2]
    if max(h, w) < 900:
        return None
    import zxingcpp
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    peaks = _density_peaks(gray, 3)
    fine_deadline = min(deadline, time.time() + 0.7) if deadline is not None else time.time() + 0.7
    for up, x0, y0, sc in _fine_crops(image_bgr, peaks):
        if time.time() > fine_deadline:
            break
        gray_up = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        try:
            var_list = [up]
            var_list.append(adaptive_threshold_js(gray_up, .05, 5))
            var_list.append(adaptive_threshold_js(gray_up, .25, 3))
            var_list.append(adaptive_threshold_js(gaussian_blur_js(gray_up, 1.5), .1, 3))
        except Exception:
            var_list = [up]
        for vimg in var_list:
            try:
                results = zxingcpp.read_barcodes(vimg, formats=zxingcpp.BarcodeFormat.QRCode, try_rotate=True,
                                                 try_downscale=True, try_invert=True,
                                                 text_mode=zxingcpp.TextMode.Plain, return_errors=True)
            except Exception:
                continue
            for zr in results:
                if not (getattr(zr, "valid", False) and getattr(zr, "text", "")):
                    continue
                res = _result_from_zxing(vimg, zr, time.time() - t0)
                if res is not None and res.ok:
                    M = np.array([[1.0 / sc, 0.0, float(x0)], [0.0, 1.0 / sc, float(y0)], [0.0, 0.0, 1.0]])
                    if res.H is not None:
                        res.H = M @ res.H
                    if res.corners is not None:
                        res.corners = np.asarray(res.corners, dtype=np.float32) / sc + np.array([x0, y0], dtype=np.float32)
                    res.method = f"fine:{res.method}"
                    res.elapsed = time.time() - t0
                    return res
            if time.time() > fine_deadline:
                break
    return None


def _try_fine_flatten(image_bgr: np.ndarray, deadline, t0: float):
    """Try the flatten solver on upscaled high-density crops (tiny QR codes in large photos)."""
    from .ean_flatten import EaPyramid, flatten_try_candidate
    from .ean_er import iter_quad_batches
    h, w = image_bgr.shape[:2]
    if max(h, w) < 900:
        return None
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    peaks = _density_peaks(gray, 3)
    for up, x0, y0, sc in _fine_crops(image_bgr, peaks):
        if deadline is not None and time.time() > deadline:
            break
        try:
            pyr = EaPyramid(cv2.cvtColor(up, cv2.COLOR_BGR2RGB))
            for bname, batch in iter_quad_batches(pyr, deadline=deadline, limit=120):
                if deadline is not None and time.time() > deadline:
                    break
                for c in batch[:2]:
                    if deadline is not None and time.time() > deadline:
                        break
                    cpic = {**c, "quad": pyr.to_picture(c["quad"])}
                    cand_deadline = deadline
                    if deadline is not None:
                        cand_deadline = min(deadline, time.time() + max(0.8, min(2.5, (deadline - time.time()) * 0.6)))
                    try:
                        r = flatten_try_candidate(pyr, cpic, deadline=cand_deadline, try_flex=False)
                    except Exception:
                        r = None
                    if r and r.get("text"):
                        res = _flatten_result(pyr, cpic, r, t0, "fine_flatten", float(c.get("score", 0.0)))
                        M = np.array([[1.0 / sc, 0.0, float(x0)], [0.0, 1.0 / sc, float(y0)], [0.0, 0.0, 1.0]])
                        res.H = M @ res.H
                        res.corners = np.asarray(res.corners, dtype=np.float32) / sc + np.array([x0, y0], dtype=np.float32)
                        return res
        except Exception:
            continue
    return None


def _try_ean_flatten(image_bgr: np.ndarray, deadline, t0: float):
    """EAN flatten/redraw pipeline: er finder-square detector + grid solve + clean redraw."""
    from .ean_flatten import EaPyramid, flatten_try_candidate
    from .ean_er import iter_quad_batches
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pyr = EaPyramid(rgb)
    tried = set()

    def sig(c):
        q = c["quad"]
        return (c["version"], tuple((round(p["x"] * 10), round(p["y"] * 10)) for p in q))

    for bname, batch in iter_quad_batches(pyr, deadline=deadline):
        if deadline is not None and time.time() > deadline:
            break
        for c in batch[:3]:
            if deadline is not None and time.time() > deadline:
                break
            sg = sig(c)
            if sg in tried:
                continue
            tried.add(sg)
            cpic = {**c, "quad": pyr.to_picture(c["quad"])}
            if deadline is not None:
                cand_deadline = min(deadline, time.time() + max(1.0, min(3.5, (deadline - time.time()) * 0.6)))
            else:
                cand_deadline = None
            try:
                r = flatten_try_candidate(pyr, cpic, deadline=cand_deadline, try_flex=False)
            except Exception:
                r = None
            if not r or not r.get("text"):
                continue
            return _flatten_result(pyr, cpic, r, t0, "ean_flatten", float(c.get("score", 0.0)))
    return None


def _try_flatten_tail(image_bgr: np.ndarray, deadline, t0: float):
    """Retry the expensive flatten stage with remaining budget after cheaper paths fail."""
    if deadline is not None and time.time() >= deadline - 0.15:
        return None
    try:
        tail_deadline = (deadline - 0.05) if deadline is not None else None
        res = _try_ean_flatten(image_bgr, tail_deadline, t0)
        if res is not None and res.ok:
            res.elapsed = time.time() - t0
            return res
        if deadline is None or time.time() < deadline - 0.35:
            fine = _try_fine_flatten(image_bgr, (deadline - 0.05) if deadline is not None else None, t0)
            if fine is not None and fine.ok:
                fine.elapsed = time.time() - t0
                return fine
    except Exception:
        pass
    return None


def decode_image(image_bgr: np.ndarray, ai_model=None, use_zxing: bool = True, try_invert: bool = True,
                 max_grid_candidates: int = 4, verbose: bool = False, force_custom: bool = False,
                 time_budget: float = 15.0) -> DecodeResult:
    t0 = time.time()
    deadline = t0 + time_budget if time_budget else None
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    h0, w0 = image_bgr.shape[:2]

    # 1) fast ZXing sweep (cheap variants) first; keep easy images fast.
    if use_zxing and not force_custom:
        fast_deadline = None
        if deadline is not None:
            fast_deadline = min(deadline, t0 + min(3.0, max(1.5, float(time_budget or 15.0) * 0.18)))
        res = _zxing_sweep(image_bgr, ai_model=ai_model, deadline=fast_deadline, verbose=verbose, phase='fast')
        if res is not None and res.ok:
            res.elapsed = time.time() - t0
            return res
        # 1a2) cheap fine-region check: tiny QR codes in large photos (upscaled high-density crops)
        if deadline is None or time.time() < deadline - 0.2:
            try:
                fine_res = _try_fine_zxing(image_bgr, ai_model,
                                           min(deadline, time.time() + 1.0) if deadline is not None else None, t0)
                if fine_res is not None and fine_res.ok:
                    fine_res.elapsed = time.time() - t0
                    return fine_res
            except Exception:
                pass

    # 1b) EAN-style custom finder detector + edge-fitted grid + AI/RS decode on full-resolution image
    if (not force_custom) and (deadline is None or time.time() < deadline):
        try:
            gray_full = _to_gray(image_bgr)
            custom_deadline = deadline
            if deadline is not None and time_budget:
                custom_deadline = min(deadline, t0 + max(2.5, float(time_budget) * 0.50))
            ean_res = _try_ean_custom(gray_full, ai_model, custom_deadline, t0, image_bgr=image_bgr)
            if ean_res is not None and ean_res.ok:
                ean_res.elapsed = time.time() - t0
                return ean_res
            if try_invert and (deadline is None or time.time() < deadline - 1.0):
                ean_res = _try_ean_custom(255 - gray_full, ai_model, custom_deadline, t0, image_bgr=image_bgr)
                if ean_res is not None and ean_res.ok:
                    ean_res.elapsed = time.time() - t0
                    return ean_res
        except Exception:
            pass

    # 1b2) EAN flatten/redraw pipeline. Give it a bounded initial slice so the
    # cheaper custom-grid path below still gets a chance before the budget is gone.
    if (not force_custom) and (deadline is None or time.time() < deadline):
        try:
            flat_deadline = deadline
            if deadline is not None:
                flat_deadline = (deadline - 2.6) if deadline is not None else None
                slice_secs = max(1.5, min(5.0, float(time_budget or 15.0) * 0.25))
                flat_deadline = min(flat_deadline, time.time() + slice_secs)
            flat_res = _try_ean_flatten(image_bgr, flat_deadline, t0)
            if flat_res is not None and flat_res.ok:
                flat_res.elapsed = time.time() - t0
                return flat_res
            # tiny QR in large photos: run the flatten solver on upscaled density crops.
            # Keep this bounded so the custom grid path still gets a turn.
            if deadline is None or time.time() < deadline - 1.0:
                fine_deadline = None
                if deadline is not None:
                    fine_deadline = min(deadline - 1.0, time.time() + max(2.0, min(14.0, float(time_budget or 15.0) * 0.70)))
                fine_flat = _try_fine_flatten(image_bgr, fine_deadline, t0)
                if fine_flat is not None and fine_flat.ok:
                    fine_flat.elapsed = time.time() - t0
                    return fine_flat
        except Exception:
            pass

    # 1c) remaining slower ZXing variants + flatten/redraw of checksum failures
    if use_zxing and not force_custom and (deadline is None or time.time() < deadline):
        res = _zxing_sweep(image_bgr, ai_model=ai_model, deadline=deadline, verbose=verbose, phase='slow')
        if res is not None and res.ok:
            res.elapsed = time.time() - t0
            return res

    # 2) Downscale large photos for fast custom grid analysis; scale geometry back afterwards for repair.
    if max(h0, w0) > 1000:
        if deadline is not None and deadline - time.time() <= 0.05:
            return DecodeResult(ok=False, method="timeout", elapsed=time.time() - t0)
        sc = 1000.0 / max(h0, w0)
        small = cv2.resize(image_bgr, (max(1, int(round(w0 * sc))), max(1, int(round(h0 * sc)))),
                           interpolation=cv2.INTER_AREA)
        rem = max(0.05, deadline - time.time()) if deadline is not None else 0
        res = decode_image(small, ai_model=ai_model, use_zxing=False, try_invert=try_invert,
                           max_grid_candidates=max_grid_candidates, verbose=verbose, force_custom=force_custom,
                           time_budget=rem)
        if res.ok and res.H is not None:
            res.H = np.diag([1.0 / sc, 1.0 / sc, 1.0]) @ res.H
            if res.corners is not None:
                res.corners = np.asarray(res.corners, dtype=np.float32) / sc
        if not res.ok and not force_custom:
            tail = _try_flatten_tail(image_bgr, deadline, t0)
            if tail is not None:
                return tail
        res.elapsed = time.time() - t0
        return res
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 3) custom robust path
    def try_polarity(g, full_first=True, strict=False):
        nonlocal best
        grids = detect_grids(g, max_candidates=max_grid_candidates)
        if not grids:
            return False, 0.0
        top_fixed = grids[0].fixed_score
        for gi, cand in enumerate(grids):
            if deadline is not None and time.time() > deadline:
                break
            if gi > 0 and cand.fixed_score < max(0.7, top_fixed - 0.12):
                continue
            out = decode_from_grid(g, cand, ai_model=ai_model, S=20, full=(full_first and gi == 0),
                                   deadline=deadline)
            if out is None:
                continue
            ok = bool(out.get("ok"))
            if strict and (out["fmt_dist"] > 1 or out["fixed_score"] < 0.78):
                ok = False
            score = out["score"]
            if best is None or (ok and not best[11]) or (ok == best[11] and score > best[0]):
                best = (score, out["res"], out["parsed"], out["matrix"] if ok else None, out["version"], out["ec"],
                        out["mask"], out["fmt_dist"], out["feature"], out["H"], out["fixed_score"], ok)
            if ok:
                return True, top_fixed
        return False, top_fixed

    best = None
    ok_orig, top_fixed = try_polarity(gray)
    if not ok_orig and try_invert and top_fixed < 0.75 and (deadline is None or time.time() < deadline):
        try_polarity(255 - gray, strict=True)
    if (best is None or not best[11]) and not force_custom:
        tail = _try_flatten_tail(image_bgr, deadline, t0)
        if tail is not None:
            return tail
    if best is None:
        return DecodeResult(ok=False, method="custom", elapsed=time.time() - t0)
    score, res, parsed, matrix, v, e_c, m_c, fd, fname, H, fscore, ok = best
    if not ok:
        return DecodeResult(ok=False, method=f"custom({fname})", elapsed=time.time() - t0,
                            version=v, ec=e_c, mask=m_c, fixed_score=fscore,
                            debug={"score": score, "feature": fname})
    N = 17 + 4 * v
    corners = _corners_from_H(H, N)
    return DecodeResult(ok=True, text=parsed["text"], bytes_data=res["data"], version=v, N=N, ec=e_c, mask=m_c,
                        matrix=matrix, H=H, corners=corners, method=f"custom+rs({fname})",
                        used=res["used"], redundancy=res["redundancy"], fixed_score=fscore,
                        block_info=[{k: v2 for k, v2 in b.items() if k != "full"} for b in res["blocks"]],
                        parsed=parsed, elapsed=time.time() - t0,
                        debug={"score": score, "fmt_dist": fd})


def _result_from_zxing_corners(image_bgr, corners, text, ec_level, elapsed, variant):
    """Wrap zxing result with explicit corners (for scaled variants)."""
    class _P:
        def __init__(self, x, y):
            self.x = x; self.y = y
    class _Pos:
        def __init__(self, c):
            self.top_left = _P(c[0][0], c[0][1]); self.top_right = _P(c[1][0], c[1][1])
            self.bottom_right = _P(c[2][0], c[2][1]); self.bottom_left = _P(c[3][0], c[3][1])
    class _Z:
        def __init__(self):
            self.position = _Pos(corners); self.text = text; self.ec_level = ec_level
    return _result_from_zxing(image_bgr, _Z(), elapsed)
