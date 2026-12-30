"""URL guessing module combining QR pixel probabilities and LLM priors.

Pipeline (invoked when the deterministic decoder fails):
  1. Pixel evidence: best grid candidates + AI module probabilities + format info.
  2. Pixel-side candidates: raw byte extraction ignoring RS + beam search over URL characters
     using per-bit module probabilities (QR pixel side).
  3. URL-side candidates: DeepSeek vision proposes plausible URLs from the image + raw fragments.
  4. Candidate scoring: encode each candidate URL into the exact QR version/EC/mask and compute
     module-level log-likelihood under the pixel probability map (including EC bits).
  5. Combine: log P(candidate | evidence) ~ log P_LLM(candidate) + lambda * log P_pixels(QR(candidate)).
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from . import qrspec
from .decoder import read_codewords, deinterleave, parse_bitstream, decode_image
from .geometry import detect_grids, rectified, module_feature_maps
from .ai import predict_module_probs

DEFAULT_LLM_MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
DEFAULT_BASE_URL = "https://api.deepinfra.com/v1/openai"
URL_RE = re.compile(r'^(https?://|www\.)[^\s]+$', re.I)


def _load_key() -> str:
    k = os.environ.get("DEEPINFRA_API_KEY", "").strip()
    if k:
        return k
    p = Path.home() / ".deepinfra-key"
    if p.exists():
        return p.read_text().strip()
    raise RuntimeError("DeepInfra API key not found")


def _data_url(img_bgr: np.ndarray, max_side: int = 1024, quality: int = 82) -> str:
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# QR pixel side
# ---------------------------------------------------------------------------
def _payload_bit_probs(probs: np.ndarray, version: int, ec: str, mask: int) -> np.ndarray:
    """Return array of shape (total_data_bits,) with P(payload bit = 1) in payload bitstream order
    (concatenated data codewords across blocks, MSB first per byte)."""
    blocks = qrspec.blocks_spec(version, ec)
    total_data_cw = sum(d for t, d in blocks)
    total_cw = sum(t for t, d in blocks)
    pos = qrspec.data_positions(version, ec, mask)[:total_cw * 8]
    # codeword bit probabilities in interleaved order
    cw_bit_probs = np.zeros((total_cw, 8), dtype=np.float32)
    for ci in range(total_cw):
        for j in range(8):
            r, c = pos[ci * 8 + j]
            p = float(probs[r, c])  # P(module dark=1)
            if qrspec.mask_bit(mask, r, c):
                p = 1.0 - p
            cw_bit_probs[ci, j] = p
    # map interleaved data codewords to payload order (block0 bytes, block1 bytes, ...)
    offsets = []
    off = 0
    for t, d in blocks:
        offsets.append(off); off += d
    out = np.zeros((total_data_cw, 8), dtype=np.float32)
    idx = 0
    for i in range(max(d for t, d in blocks)):
        for bi, (t, d) in enumerate(blocks):
            if i < d:
                out[offsets[bi] + i] = cw_bit_probs[idx]
                idx += 1
    return out.reshape(-1)


def _bits_to_text_bits(bit_probs: np.ndarray, nbits: int = 12):
    """Extract mode/length and per-character bit probabilities for byte mode."""
    if len(bit_probs) < 12:
        return None
    hard = (bit_probs > 0.5).astype(int)
    mode = int(''.join(str(x) for x in hard[:4]), 2)
    cnt = int(''.join(str(x) for x in hard[4:12]), 2)
    max_chars = (len(bit_probs) - 12) // 8
    if mode != 4 or cnt <= 0 or cnt > max_chars:
        return {"mode": mode, "count": cnt, "max_chars": max_chars, "chars": []}
    chars = []
    for i in range(cnt):
        chars.append(bit_probs[12 + 8 * i:12 + 8 * i + 8])
    return {"mode": mode, "count": cnt, "max_chars": max_chars, "chars": chars}


def _raw_payload_from_probs(probs: np.ndarray, version: int, ec: str, mask: int):
    """Hard raw payload extraction ignoring RS (for fragments)."""
    bits = probs > 0.5
    blocks = qrspec.blocks_spec(version, ec)
    try:
        cw, _ = read_codewords(bits, version, ec, mask)
        bl = deinterleave(cw, blocks)
        data = b"".join(bytes(b[:d]) for b, (t, d) in zip(bl, blocks))
    except Exception:
        return []
    bitstr = ''.join(f'{b:08b}' for b in data)
    out = []
    if len(bitstr) >= 12 and bitstr[:4] == '0100':
        cnt = int(bitstr[4:12], 2)
        if 0 < cnt <= (len(bitstr) - 12) // 8:
            bs = bytes(int(bitstr[12 + 8 * i:20 + 8 * i], 2) for i in range(cnt))
            txt = ''.join(chr(c) if 32 <= c < 127 else '.' for c in bs)
            out.append(txt)
    # also raw printable runs from bytes
    runs = re.findall(rb'[\x20-\x7e]{6,}', data)
    for run in runs[:3]:
        out.append(run.decode('ascii', 'ignore'))
    return out


ASCII_CHARS = [chr(c) for c in range(32, 127)]
ASCII_BITS = np.array([[(ord(c) >> (7 - j)) & 1 for j in range(8)] for c in ASCII_CHARS], dtype=np.float32)  # (95,8)


def _beam_search_url(char_bit_probs: List[np.ndarray], beam_width: int = 40, top_k: int = 12):
    """Beam search over printable ASCII strings using per-character bit probabilities + URL prior."""
    eps = 1e-4
    # precompute per-position log-prob matrix (n_chars, 95)
    n = len(char_bit_probs)
    if n == 0:
        return []
    logp = []
    for bp in char_bit_probs:
        p = np.clip(bp.astype(np.float32), eps, 1 - eps)
        # log P(char) = sum over 8 bits
        ll = (ASCII_BITS * np.log(p)[None, :] + (1 - ASCII_BITS) * np.log(1 - p)[None, :]).sum(axis=1)  # (95,)
        logp.append(ll)
    # URL prefix bonus
    prefixes = ["http://", "https://"]
    beam = [("", 0.0)]
    for i in range(n):
        cand = {}
        for s, sc in beam:
            for ci, ch in enumerate(ASCII_CHARS):
                ns = s + ch
                nsc = sc + float(logp[i][ci])
                # prefix shaping: encourage http:// or https:// at start
                if i < 8:
                    # check if ns is a prefix of either http:// or https://
                    if any(pref.startswith(ns) for pref in prefixes):
                        nsc += 2.5
                    elif len(ns) >= 7 and not any(ns.startswith(pref) for pref in prefixes):
                        # allow non-http URLs but slight penalty
                        nsc -= 3.0
                if ch == ' ':
                    nsc -= 4.0
                if ns in cand:
                    if nsc > cand[ns]: cand[ns] = nsc
                else:
                    cand[ns] = nsc
        beam = sorted(cand.items(), key=lambda kv: -kv[1])[:beam_width]
    # final URL shape bonus
    out = []
    for s, sc in beam:
        bonus = 0.0
        if URL_RE.match(s): bonus += 4.0
        if '.' in s[7:] if s.startswith(('http://', 'https://')) else '.' in s: bonus += 1.0
        out.append((s, sc + bonus))
    out.sort(key=lambda kv: -kv[1])
    return out[:top_k]


def _normalize_candidate_text(s: str) -> str:
    s = s.strip().strip('"').strip("'").strip()
    s = s.replace(' ', '')
    if s.startswith('www.'):
        s = 'http://' + s
    return s


def extract_pixel_evidence(image_bgr: np.ndarray, ai_model=None, max_grids: int = 3, S: int = 20,
                           beam_width: int = 32) -> Dict[str, Any]:
    """Collect grid candidates, module probabilities, format info and pixel-side URL candidates."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    h, w = gray.shape
    sc = 1.0
    if max(h, w) > 1000:
        sc = 1000.0 / max(h, w)
        gray = cv2.resize(gray, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
    grids = detect_grids(gray, max_candidates=max_grids)
    out_grids = []
    raw_candidates = []
    beam_candidates = []
    for g in grids:
        rect = rectified(gray, g.H, g.N, S=S)
        feats = module_feature_maps(rect, g.N, S=S)
        if ai_model is not None:
            probs = predict_module_probs(rect, g.N, S=S, model=ai_model)
        else:
            # fallback probability from mean feature using Otsu threshold
            f = feats["mean"]
            lo, hi = np.percentile(f, 2), np.percentile(f, 98)
            thr = 0.5 * (lo + hi)
            z = np.clip((thr - f) / max(hi - lo, 1e-3) * 6.0, -20, 20)
            probs = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
        init_bits = probs > 0.5
        fmt = qrspec.read_format_info(init_bits, g.N)
        fmt_cands = []
        for d, ec, m, copy in fmt:
            if not any(c[1] == ec and c[2] == m for c in fmt_cands):
                fmt_cands.append((d, ec, m))
        fmt_cands = fmt_cands[:2]
        grid_rec = {"version": g.version, "N": g.N, "H": g.H, "fixed_score": float(g.fixed_score),
                    "probs": probs, "fmt_cands": fmt_cands, "raw": []}
        for (fd, ec, mask) in fmt_cands:
            raws = _raw_payload_from_probs(probs, g.version, ec, mask)
            grid_rec["raw"].extend(raws)
            for rtxt in raws:
                nt = _normalize_candidate_text(rtxt)
                if len(nt) >= 6:
                    raw_candidates.append({"text": nt, "source": "raw_pixel", "grid": grid_rec, "ec": ec, "mask": mask})
            # beam search over byte-mode payload
            try:
                bitp = _payload_bit_probs(probs, g.version, ec, mask)
                info = _bits_to_text_bits(bitp)
                if info and info["mode"] == 4 and info["count"] >= 6:
                    beam = _beam_search_url(info["chars"], beam_width=beam_width, top_k=8)
                    for txt, score in beam:
                        nt = _normalize_candidate_text(txt)
                        if len(nt) >= 6:
                            beam_candidates.append({"text": nt, "source": "pixel_beam", "beam_score": float(score),
                                                    "grid": grid_rec, "ec": ec, "mask": mask})
            except Exception:
                pass
        out_grids.append(grid_rec)
    # dedupe raw/beam candidates by text, keep best grid fixed_score / beam score
    def dedupe(lst, key_score):
        d = {}
        for c in lst:
            t = c["text"]
            if t not in d or key_score(c) > key_score(d[t]):
                d[t] = c
        return list(d.values())
    raw_candidates = dedupe(raw_candidates, lambda c: c["grid"]["fixed_score"])
    beam_candidates = dedupe(beam_candidates, lambda c: c.get("beam_score", 0) + 10 * c["grid"]["fixed_score"])
    return {"grids": out_grids, "raw_candidates": raw_candidates, "beam_candidates": beam_candidates,
            "scale": sc, "image_shape": (h, w)}


# ---------------------------------------------------------------------------
# Pixel likelihood scoring
# ---------------------------------------------------------------------------
def score_candidate_pixels(text: str, evidence: Dict[str, Any], temperature: float = 1.0,
                           eps: float = 0.01, max_grids: int = 2) -> Dict[str, Any]:
    """Encode text into QR matrices matching detected version/EC/mask and compute pixel log-likelihood."""
    best = None
    for grid in evidence["grids"][:max_grids]:
        N = grid["N"]; version = grid["version"]
        probs = grid["probs"]
        # calibrated/tempered probabilities
        p = np.clip(probs.astype(np.float32), eps, 1 - eps)
        if temperature != 1.0:
            logit = np.log(p / (1 - p)) / temperature
            p = 1.0 / (1.0 + np.exp(-logit))
        total_cw = None
        for (fd, ec, mask) in grid["fmt_cands"]:
            try:
                mat = qrspec.matrix_from_text(text, version, ec, mask, optimize=0)
            except Exception:
                continue
            if mat.shape != p.shape:
                continue
            # score data+EC modules (all codeword bits), which depend on the payload
            blocks = qrspec.blocks_spec(version, ec)
            total_cw = sum(t for t, d in blocks)
            pos = qrspec.data_positions(version, ec, mask)[:total_cw * 8]
            ll = 0.0
            for (r, c) in pos:
                bit = bool(mat[r, c])
                pr = float(p[r, c])
                ll += math.log(pr if bit else (1.0 - pr))
            ll_norm = ll / max(1, len(pos))
            rec = {"ll": ll, "ll_norm": ll_norm, "version": version, "ec": ec, "mask": mask,
                   "grid_fixed": grid["fixed_score"], "N": N}
            if best is None or ll_norm > best["ll_norm"]:
                best = rec
    return best or {"ll": -1e9, "ll_norm": -1e9}


# ---------------------------------------------------------------------------
# LLM URL proposer
# ---------------------------------------------------------------------------
def propose_llm_urls(image_bgr: np.ndarray, evidence: Dict[str, Any], max_candidates: int = 8,
                     model: str = DEFAULT_LLM_MODEL, api_key: Optional[str] = None,
                     base_url: str = DEFAULT_BASE_URL) -> List[Dict[str, Any]]:
    """Ask DeepSeek (vision) to propose candidate URLs from visual context + raw pixel fragments."""
    key = api_key or _load_key()
    grids_txt = [{"version": g["version"], "fixed_score": round(g["fixed_score"], 2),
                  "fmt": [{"ec": ec, "mask": m, "dist": fd} for fd, ec, m in g["fmt_cands"]],
                  "raw_fragments": g["raw"][:3]} for g in evidence["grids"][:2]]
    beam_txt = [c["text"] for c in sorted(evidence.get("beam_candidates", []), key=lambda c: -c.get("beam_score", 0))[:4]]
    prompt = (
        "You are a URL-recovery assistant for damaged QR codes. The deterministic decoder failed. "
        "Look carefully at the image (signs, plaques, labels, product names, printed URLs, context) and at the "
        "noisy raw QR payload fragments below. Propose up to " + str(min(max_candidates, 4)) + " plausible full URLs/text payloads "
        "that this QR code could encode. Rank them by your subjective probability. Do NOT invent unrelated URLs; "
        "use visible text and fragments when available. Known QR conventions: QRpedia plaques often encode "
        "http://<lang>.qrwp.org/<Article_Title> (e.g., http://en.qrwp.org/Title_With_Underscores); preserve case/underscores; "
        "URLs may be http or https. Keep each reason under 6 words and output compact JSON: "
        '{"candidates":[{"payload":"...","prior":0.5,"reason":"..."}]}.\n'
        f"QR grid candidates: {json.dumps(grids_txt, ensure_ascii=False)[:1200]}\n"
        f"Pixel beam URL candidates (noisy): {json.dumps(beam_txt, ensure_ascii=False)[:800]}"
    )
    payload = {"model": model, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": _data_url(image_bgr)}}]}],
        "max_tokens": 1600, "temperature": 0.1}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read())
            content = d["choices"][0]["message"].get("content") or ""
            cands = None
            m = re.search(r'\{.*\}', content, re.S)
            if m:
                try:
                    cands = json.loads(m.group(0)).get("candidates", [])
                except Exception:
                    cands = None
            if cands is None and content:
                # tolerant parse for truncated JSON: extract complete {"payload":..., "prior":...} objects
                cands = []
                for pm in re.finditer(r'\{[^{}]*?"payload"\s*:\s*"((?:[^"\\]|\\.)*)"[^{}]*?\}', content, re.S):
                    try:
                        payload = json.loads('"' + pm.group(1) + '"')
                    except Exception:
                        payload = pm.group(1)
                    prm = re.search(r'"prior"\s*:\s*([0-9.]+)', pm.group(0))
                    cands.append({"payload": payload, "prior": float(prm.group(1)) if prm else 0.3, "reason": ""})
            out = []
            for c in (cands or [])[:max_candidates]:
                txt = str(c.get("payload") or c.get("url") or "").strip()
                if txt:
                    out.append({"text": _normalize_candidate_text(txt), "prior": float(c.get("prior", 1.0 / max(1, len(cands)))),
                                "reason": str(c.get("reason", ""))[:200], "source": "llm"})
            return out
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    return []


# ---------------------------------------------------------------------------
# Main guessing pipeline
# ---------------------------------------------------------------------------
def guess_url(image_bgr: np.ndarray, ai_model=None, use_llm: bool = True, llm_model: str = DEFAULT_LLM_MODEL,
              lam: float = 1.0, temperature: float = 1.0, max_candidates: int = 8,
              pixel_ll_threshold: Optional[float] = None, margin_threshold: float = 0.0,
              allow_text: bool = False, skip_deterministic: bool = False) -> Dict[str, Any]:
    """Run URL guessing. Returns dict with ok, text, score, candidates, evidence summary."""
    t0 = time.time()
    # If deterministic pipeline already succeeds, return exact decode
    if not skip_deterministic:
        det = decode_image(image_bgr, ai_model=ai_model, use_zxing=True, time_budget=8.0)
        if det.ok:
            return {"ok": True, "exact": True, "text": det.text, "method": det.method, "elapsed": time.time() - t0}
    evidence = extract_pixel_evidence(image_bgr, ai_model=ai_model)
    llm_cands = []
    if use_llm:
        try:
            llm_cands = propose_llm_urls(image_bgr, evidence, max_candidates=max_candidates, model=llm_model)
        except Exception as e:
            llm_cands = []
    # Build candidate pool: text -> {prior_llm, sources, beam_score}
    pool: Dict[str, Dict[str, Any]] = {}
    for c in llm_cands:
        t = c["text"]
        if t not in pool: pool[t] = {"text": t, "prior_llm": 0.0, "sources": [], "beam_score": None}
        pool[t]["prior_llm"] = max(pool[t]["prior_llm"], float(c.get("prior", 0.0)))
        pool[t]["sources"].append("llm")
    for c in evidence.get("beam_candidates", []):
        t = c["text"]
        if t not in pool: pool[t] = {"text": t, "prior_llm": 0.0, "sources": [], "beam_score": c.get("beam_score")}
        pool[t]["beam_score"] = max(pool[t].get("beam_score") or -1e9, c.get("beam_score", 0))
        pool[t]["sources"].append("pixel_beam")
    for c in evidence.get("raw_candidates", []):
        t = c["text"]
        if t not in pool: pool[t] = {"text": t, "prior_llm": 0.0, "sources": [], "beam_score": None}
        pool[t]["sources"].append("raw_pixel")
    if not pool:
        return {"ok": False, "error": "no_candidates", "elapsed": time.time() - t0, "grids": len(evidence["grids"])}
    # LLM priors: normalize provided priors; give non-LLM candidates a small floor
    llm_sum = sum(max(0.0, p["prior_llm"]) for p in pool.values())
    floor = 0.02 if llm_sum > 0 else 0.5
    cands_scored = []
    for t, p in pool.items():
        prior = max(0.0, p["prior_llm"])
        if llm_sum > 0:
            prior = 0.9 * (prior / llm_sum) + 0.1 * floor
        else:
            prior = 1.0 / max(1, len(pool))
        if not URL_RE.match(t) and not allow_text:
            # allow non-URL payloads only if explicitly requested; still score but flag
            url_valid = False
        else:
            url_valid = True
        pix = score_candidate_pixels(t, evidence, temperature=temperature)
        log_prior = math.log(max(prior, 1e-6))
        combined = log_prior + lam * pix["ll_norm"] * 100.0  # ll_norm ~ log prob per bit (negative ~ -0.02..-0.7)
        cands_scored.append({"text": t, "prior_llm": p["prior_llm"], "sources": p["sources"],
                             "beam_score": p.get("beam_score"), "pixel_ll_norm": pix["ll_norm"],
                             "pixel_ll": pix["ll"], "pixel_fmt": {k: pix.get(k) for k in ("version", "ec", "mask", "grid_fixed")},
                             "combined_score": combined, "url_valid": url_valid})
    # rank by combined; also compute rankings for ablations
    cands_scored.sort(key=lambda c: -c["combined_score"])
    by_pixel = sorted(cands_scored, key=lambda c: -c["pixel_ll_norm"])
    llm_only = sorted([c for c in cands_scored if "llm" in c["sources"]], key=lambda c: -c["prior_llm"])
    best = cands_scored[0]
    runner = cands_scored[1] if len(cands_scored) > 1 else None
    margin = best["combined_score"] - (runner["combined_score"] if runner else -1e9)
    accept = True
    reasons = []
    if pixel_ll_threshold is not None and best["pixel_ll_norm"] < pixel_ll_threshold:
        accept = False; reasons.append("pixel_ll_below_threshold")
    if margin < margin_threshold:
        accept = False; reasons.append("low_margin")
    return {"ok": bool(accept), "exact": False, "text": best["text"] if accept else None,
            "best_candidate": best, "margin": margin, "accept_reasons": reasons,
            "candidates": cands_scored[:12], "pixel_ranking_top": by_pixel[:3],
            "llm_only_top": llm_only[0] if llm_only else None,
            "elapsed": time.time() - t0, "grids": [{"version": g["version"], "fixed_score": g["fixed_score"],
                                                    "fmt": [(fd, ec, m) for fd, ec, m in g["fmt_cands"]]} for g in evidence["grids"]]}
