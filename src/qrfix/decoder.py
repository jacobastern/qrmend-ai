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
def parse_bitstream(data: bytes):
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
                cnt = int(bits[p:p + 10], 2); p += 10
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
                cnt = int(bits[p:p + 9], 2); p += 9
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
                cnt = int(bits[p:p + 8], 2); p += 8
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
                cnt = int(bits[p:p + 8], 2); p += 8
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
        # First try zero erasures (fast)
        try:
            full = rs_decode_block(block, nec, None)
            e_out = sum(1 for i in range(t) if full[i] != block[i])
            if 2 * e_out <= nec:
                found = (list(full[:d]), dict(s=0, e_out=e_out, used=2 * e_out, full=full))
        except ReedSolomonError:
            pass
        if found is None:
            for s in range(1, maxs + 1):
                er = sorted(li for _, li in rel[:s])
                try:
                    full = rs_decode_block(block, nec, er)
                    er_set = set(er)
                    e_out = sum(1 for i in range(t) if i not in er_set and full[i] != block[i])
                    used = 2 * e_out + s
                    if used <= nec:
                        e_in = sum(1 for i in er_set if full[i] != block[i])
                        found = (list(full[:d]), dict(s=s, e_out=e_out, e_in=e_in, used=used, full=full))
                        break
                except ReedSolomonError:
                    continue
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
        parsed = parse_bitstream(res["data"])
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


def decode_from_grid(gray: np.ndarray, cand: GridCandidate, ai_model=None, S: int = 20,
                     verbose: bool = False, try_all_masks: bool = False, full: bool = True,
                     deadline: float = None, known_fmt: Optional[Tuple[str, int]] = None):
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
    for fname in ("mean", "median", "cen_mean", "p20", "darkhalf", "rel_mean"):
        f = feats[fname]
        thrs = _thresholds_for_feature(f)
        fast_strategies.append((fname, *_make_strategy(f, thrs[0])))
        if fname in ("mean", "p20", "median"):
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
    elif alt_fmt and (best is None or not best[8]) and (cand.fixed_score >= 0.72 or relaxed):
        # try alternative EC levels with the top few strategies
        core_strategies = fast_strategies[:4]
        eval_strategies(core_strategies, alt_fmt)
    if (best is None or not best[8]) and (cand.fixed_score >= 0.85 or relaxed):
        # exhaustive format fallback: damaged format-info modules can corrupt EC level and mask bits
        tried = {(ec, m) for _, ec, m in fmt_cands} | {(ec, m) for _, ec, m in alt_fmt}
        all_fmt = [(4, ec, m) for m in range(8) for ec in ("L", "M", "Q", "H") if (ec, m) not in tried]
        if all_fmt:
            eval_strategies(fast_strategies[:2], all_fmt)
    if (best is None or not best[8]) and full and (cand.fixed_score >= 0.85 or relaxed):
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
                    try:
                        qr = _qrcode.QRCode(version=v, error_correction=qrspec.EC_CONST[ec], mask_pattern=m, border=0)
                        qr.add_data(text, optimize=0)
                        qr.make(fit=False)
                        mat = np.array([[bool(x) for x in row] for row in qr.modules], dtype=bool)
                    except Exception:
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
        try:
            qr = _qrcode.QRCode(version=v, error_correction=qrspec.EC_CONST[ec_extra], mask_pattern=mask_extra, border=0)
            qr.add_data(text, optimize=0)
            qr.make(fit=False)
            mat = np.array([[bool(x) for x in row] for row in qr.modules], dtype=bool)
        except Exception:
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
    parsed = parse_bitstream(data_bytes) if data_bytes else {"valid": True, "text": text, "padding_ok": True, "segments": []}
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


def _zxing_sweep(image_bgr: np.ndarray, ai_model=None, deadline: float = None, verbose: bool = False):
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
                        errors.append((name, g, zr, coord_scale))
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
            errors.append((name, g, zr, coord_scale))
        return None

    def variants():
        # 0) 1000px variants first: preserve the original fast path's scale behavior and multi-code ordering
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
        # 1) cheap high-yield variants on 1600px-normalized image
        yield ("orig", work_gray, work_to_orig, {})
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(work_gray)
            yield ("clahe", clahe, work_to_orig, {})
        except Exception:
            pass
        yield ("unsharp", _unsharp(work_gray, 3.0, 1.5), work_to_orig, {"try_denoise": True})
        yield ("unsharp_strong", _unsharp(work_gray, 8.0, 5.0), work_to_orig, {"try_denoise": True})
        yield ("flat_large", _flatten_illum(work_gray, max(10.0, wm * 0.25)), work_to_orig, {"try_denoise": True})
        yield ("flat_small", _flatten_illum(work_gray, max(4.0, wm * 0.05)), work_to_orig, {"try_denoise": True})
        yield ("adaptive", _adaptive_bin(work_gray), work_to_orig, {})
        blur3 = cv2.GaussianBlur(work_gray, (3, 3), 0)
        otsu = cv2.threshold(blur3, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        yield ("otsu", otsu, work_to_orig, {})
        yield ("inv", 255 - work_gray, work_to_orig, {"try_denoise": True})
        meanv = float(work_gray.mean())
        yield ("darkest", np.where(work_gray <= max(15.0, meanv - 40.0), 0, 255).astype(np.uint8),
               work_to_orig, {})
        yield ("faint", np.where(work_gray <= min(240.0, meanv + 40.0), 0, 255).astype(np.uint8),
               work_to_orig, {})
        yield ("denoise", cv2.medianBlur(work_gray, 3), work_to_orig, {"try_denoise": True})
        # 2) 2x upscale (EAN does this on the 1600px normalized image)
        if wm <= 1600:
            up = cv2.resize(work_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            yield ("up2", up, 0.5 * work_to_orig, {})
        # 3) Richardson-Lucy deconvolution at <=1000px with GlobalHistogram (EAN's unblur variants)
        if not out_of_time():
            small, s_small = _resize_max_side(work_gray, 1000)
            small_to_orig = s_small * work_to_orig
            yield ("rl_1.5", _rl_deconvolve(small, 1.5), small_to_orig,
                   {"binarizer": "global", "try_denoise": True})
            yield ("rl_5", _rl_deconvolve(small, 5.0), small_to_orig,
                   {"binarizer": "global", "try_denoise": True})
        # 4) full-size variants when the original is larger than 1600px
        if max(orig_gray.shape[:2]) > 1600 and not out_of_time():
            yield ("full_unsharp", _unsharp(orig_gray, 2.0, 3.0), 1.0, {"try_denoise": True})
            yield ("full_unsharp_strong", _unsharp(orig_gray, 8.0, 5.0), 1.0, {"try_denoise": True})
            yield ("full_flat_large", _flatten_illum(orig_gray, max(10.0, max(orig_gray.shape[:2]) * 0.25)),
                   1.0, {"try_denoise": True})
            yield ("full_flat_small", _flatten_illum(orig_gray, max(4.0, max(orig_gray.shape[:2]) * 0.05)),
                   1.0, {"try_denoise": True})

    for name, g, coord_scale, opts in variants():
        res = try_variant(name, g, coord_scale, opts)
        if res is not None:
            return res

    # 5) flatten + redraw: use ZXing's detection geometry on checksum failures, decode with our RS erasure engine
    for name, g, zr, coord_scale in errors[:6]:
        if out_of_time():
            break
        res = _decode_from_zxing_error(g, zr, ai_model, deadline, t0)
        if res is not None and res.ok:
            res = _scale_decode_result(res, coord_scale)
            res.method = f"zxing_flatten:{name}+{res.method}"
            res.elapsed = time.time() - t0
            return res
    return best_fallback


def decode_image(image_bgr: np.ndarray, ai_model=None, use_zxing: bool = True, try_invert: bool = True,
                 max_grid_candidates: int = 4, verbose: bool = False, force_custom: bool = False,
                 time_budget: float = 15.0) -> DecodeResult:
    t0 = time.time()
    deadline = t0 + time_budget if time_budget else None
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    h0, w0 = image_bgr.shape[:2]

    # 1) fast path: multi-variant ZXing-C++ sweep + flatten/redraw of checksum failures (up to 1600px/full-size).
    # Give the sweep a bounded share of the budget so the custom AI/RS path always gets a chance on hard photos.
    if use_zxing and not force_custom:
        sweep_deadline = deadline
        if deadline is not None and time_budget:
            sweep_deadline = min(deadline, t0 + max(2.5, float(time_budget) * 0.55))
        res = _zxing_sweep(image_bgr, ai_model=ai_model, deadline=sweep_deadline, verbose=verbose)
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
