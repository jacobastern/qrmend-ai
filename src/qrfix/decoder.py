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
                     deadline: float = None):
    """Try to decode a QR from a detected grid candidate (staged feature/threshold search)."""
    N = cand.N
    rect = rectified(gray, cand.H, N, S=S)
    feats = module_feature_maps(rect, N, S=S)
    fm = feats["mean"]
    init_bits, _ = _threshold_bits_otsu(fm)
    # For v>=7, validate candidate version against version information bits
    if cand.version >= 7:
        vi = qrspec.read_version_info(init_bits, N)
        if vi[0][1] != cand.version and vi[0][0] <= 4:
            return None
    fmt = qrspec.read_format_info(init_bits, N)
    fmt_cands = []
    for d, ec, m, copy in fmt:
        if not any(c[1] == ec and c[2] == m for c in fmt_cands):
            fmt_cands.append((d, ec, m))
    if not fmt_cands:
        return None
    # Primary format candidates: if both copies agree, use that; else try both.
    if fmt[0][1] == fmt[1][1] and fmt[0][2] == fmt[1][2]:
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
    if eval_strategies(fast_strategies, fmt_cands):
        pass
    elif alt_fmt and (best is None or not best[8]) and cand.fixed_score >= 0.72:
        # try alternative EC levels with the top few strategies
        core_strategies = fast_strategies[:4]
        eval_strategies(core_strategies, alt_fmt)
    if (best is None or not best[8]) and cand.fixed_score >= 0.85:
        # exhaustive format fallback: damaged format-info modules can corrupt EC level and mask bits
        tried = {(ec, m) for _, ec, m in fmt_cands} | {(ec, m) for _, ec, m in alt_fmt}
        all_fmt = [(4, ec, m) for m in range(8) for ec in ("L", "M", "Q", "H") if (ec, m) not in tried]
        if all_fmt:
            eval_strategies(fast_strategies[:2], all_fmt)
    if (best is None or not best[8]) and full and cand.fixed_score >= 0.85:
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


def _result_from_zxing(image_bgr: np.ndarray, zres, elapsed: float):
    """Fast path for an image zxing already decoded: recover version, mask, geometry and exact matrix."""
    import qrcode as _qrcode
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    p = zres.position
    corners = np.float32([[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                          [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]])
    ec = zres.ec_level if zres.ec_level in ("L", "M", "Q", "H") else "M"
    text = zres.text
    text_bytes = len(text.encode("utf-8"))
    cands = []
    for v in range(1, 41):
        N = 17 + 4 * v
        H = homography_from_corners(corners, N)
        means = sample_module_means_fast(gray, H, N)
        bits, _ = _threshold_bits_otsu(means)
        vals, core = get_fixed_core(v)
        acc = float((bits[core] == vals[core]).mean())
        if acc < 0.72:
            continue
        fmt = qrspec.read_format_info(bits, N)
        fd, fec, fmask, _ = fmt[0]
        vscore = 0.0
        if v >= 7:
            vi = qrspec.read_version_info(bits, N)
            vscore = (1.0 - vi[0][0] / 18.0) if vi[0][1] == v else -0.6
        # prefer ec matching zxing's reported level and small format distance
        ec_bonus = 0.08 if fec == ec else 0.0
        cands.append((acc + 0.15 * vscore + ec_bonus - 0.03 * fd, v, H, acc, bits))
    cands.sort(key=lambda t: -t[0])
    for (_, v, H, acc, bits) in cands[:3]:
        N = 17 + 4 * v
        # refine with rectified features for a better bit matrix
        rect = rectified(gray, H, N, S=16)
        feats = module_feature_maps(rect, N, S=16)
        best_enc = None
        for fname in ("mean", "p20", "darkhalf"):
            f = feats[fname]
            b, _ = _threshold_bits_otsu(f)
            for m in range(8):
                try:
                    qr = _qrcode.QRCode(version=v, error_correction=qrspec.EC_CONST[ec], mask_pattern=m, border=0)
                    qr.add_data(text, optimize=0)
                    qr.make(fit=False)
                    mat = np.array([[bool(x) for x in row] for row in qr.modules], dtype=bool)
                except Exception:
                    continue
                agree = float((mat == b).mean())
                # also check agreement on core fixed modules
                vals, core = get_fixed_core(v)
                core_ok = float((mat[core] == b[core]).mean())
                score = agree + 0.3 * core_ok
                if best_enc is None or score > best_enc[0]:
                    best_enc = (score, agree, m, mat, qr, fname)
            if best_enc is not None and best_enc[1] > 0.9:
                break
        if best_enc is None:
            continue
        score, agree, m_c, mat, qr, fname = best_enc
        if agree < 0.80:
            continue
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
        return DecodeResult(ok=True, text=text, bytes_data=data_bytes, version=v, N=N, ec=ec, mask=m_c,
                            matrix=mat, H=H, corners=corners, method=f"zxing+reencode({agree:.2f})",
                            used=0, redundancy=0, fixed_score=agree, parsed=parsed, elapsed=elapsed,
                            block_info=[])
    # last-resort fallback removed: do not accept unverified zxing text without matrix verification
    return None


def _corners_from_H(H: np.ndarray, N: int):
    src = np.float32([[[0, 0]], [[N, 0]], [[N, N]], [[0, N]]])
    return cv2.perspectiveTransform(src, H).reshape(4, 2)


def decode_image(image_bgr: np.ndarray, ai_model=None, use_zxing: bool = True, try_invert: bool = True,
                 max_grid_candidates: int = 4, verbose: bool = False, force_custom: bool = False,
                 time_budget: float = 15.0) -> DecodeResult:
    t0 = time.time()
    deadline = t0 + time_budget if time_budget else None
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    # Downscale large photos for fast analysis; scale geometry back afterwards so repair works at full resolution.
    h0, w0 = image_bgr.shape[:2]
    if max(h0, w0) > 1000:
        sc = 1000.0 / max(h0, w0)
        small = cv2.resize(image_bgr, (max(1, int(round(w0 * sc))), max(1, int(round(h0 * sc)))),
                           interpolation=cv2.INTER_AREA)
        res = decode_image(small, ai_model=ai_model, use_zxing=use_zxing, try_invert=try_invert,
                           max_grid_candidates=max_grid_candidates, verbose=verbose, force_custom=force_custom,
                           time_budget=time_budget)
        if res.ok and res.H is not None:
            res.H = np.diag([1.0 / sc, 1.0 / sc, 1.0]) @ res.H
            if res.corners is not None:
                res.corners = np.asarray(res.corners, dtype=np.float32) / sc
        res.elapsed = time.time() - t0
        return res
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 1) fast path: zxingcpp on variants
    if use_zxing and not force_custom:
        import zxingcpp
        for vname, var in _zxing_variants(image_bgr):
            try:
                results = zxingcpp.read_barcodes(var, formats=zxingcpp.BarcodeFormat.QRCode)
            except Exception:
                results = []
            for zr in results:
                if not zr.valid or not zr.text:
                    continue
                if vname == "up2":
                    p = zr.position
                    corners = np.float32([[p.top_left.x / 2, p.top_left.y / 2], [p.top_right.x / 2, p.top_right.y / 2],
                                          [p.bottom_right.x / 2, p.bottom_right.y / 2], [p.bottom_left.x / 2, p.bottom_left.y / 2]])
                    res = _result_from_zxing_corners(image_bgr, corners, zr.text, zr.ec_level, time.time() - t0, vname)
                else:
                    res = _result_from_zxing(image_bgr, zr, time.time() - t0)
                if res is not None and res.ok:
                    return res

    # 2) custom robust path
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
