"""Agentic QR recovery fallback: DeepSeek (vision-capable) + tool use + script execution sandbox.

Used when the deterministic pipeline fails. The agent can:
  - inspect the image and view derived images (vision input)
  - detect QR grids / candidate versions
  - run arbitrary Python scripts in a sandbox (cv2/numpy/qrfix available)
  - call deterministic decoding on preprocessed images or with custom corners/format
  - submit a recovered payload (must be backed by tool output) or give up.
"""
from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
DEFAULT_BASE_URL = "https://api.deepinfra.com/v1/openai"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AI_MODEL = PROJECT_ROOT / "models" / "module_classifier.joblib"
PYLIBS = os.environ.get("QR_LIBS", "/tmp/opencode/qrlibs")


def _load_api_key() -> str:
    key = os.environ.get("DEEPINFRA_API_KEY", "").strip()
    if key:
        return key
    for p in [Path.home() / ".deepinfra-key", PROJECT_ROOT / ".deepinfra-key"]:
        if p.exists():
            return p.read_text().strip()
    raise RuntimeError("DeepInfra API key not found (set DEEPINFRA_API_KEY or ~/.deepinfra-key)")


def _img_to_data_url(path: Path, max_side: int = 1024, quality: int = 82) -> str:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _arr_to_data_url(img_bgr: np.ndarray, max_side: int = 1024, quality: int = 82) -> str:
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


TOOLS = [
    {"type": "function", "function": {
        "name": "inspect_image",
        "description": "Return metadata/statistics for an image file in the sandbox (dimensions, channels, brightness, contrast).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path relative to sandbox, e.g. input.jpg"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "view_image",
        "description": "Attach an image file from the sandbox to the conversation so you can see it with your vision.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "note": {"type": "string", "description": "What to look for / what this image is"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_python",
        "description": "Execute a Python script in the sandbox directory. cv2, numpy, PIL, scipy, skimage, qrcode, reedsolo, and qrfix (qrspec, geometry, decoder, rs, ai, repair) are importable. Use it to crop, rotate, rectify, enhance, threshold, denoise, inpaint, sample modules, implement custom RS decoding, or write images for view_image. Save outputs with relative paths in the sandbox. Print concise diagnostics to stdout.",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "Complete Python code to run"},
            "timeout": {"type": "integer", "description": "Timeout seconds (default 30, max 60)"}}, "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "detect_grids",
        "description": "Run QR grid detection (finder/alignment patterns, candidate versions, homography) and return candidate grids; also writes an annotated preview image.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "max_candidates": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "try_decode",
        "description": "Attempt QR decoding with explicit options: custom symbol corners (4 points TL,TR,BR,BL of symbol outer boundary in image pixels), version, EC level, mask, module feature, threshold, and erasure limit. Use after rectifying/cropping or when you know the grid.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "corners": {"type": "array", "description": "Optional 4 [x,y] points: TL,TR,BR,BL of QR symbol outer boundary", "items": {"type": "array", "items": {"type": "number"}}},
            "version": {"type": "integer"}, "ec": {"type": "string", "enum": ["L", "M", "Q", "H"]}, "mask": {"type": "integer"},
            "feature": {"type": "string", "description": "mean, median, cen_mean, p10, p20, p30, darkhalf, rel_mean, ai_classifier"},
            "threshold": {"type": "number"}, "max_erasures": {"type": "integer"}, "invert": {"type": "boolean"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "decode_image_file",
        "description": "Run the full deterministic qrfix decoder (with AI classifier) on an image file in the sandbox (e.g., a preprocessed/cropped/rotated version you created).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "submit_result",
        "description": "Finish with the recovered QR payload. Only submit text that was actually produced by a decode tool/script and verified. Wrong guesses are worse than giving up.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "evidence": {"type": "string", "description": "How you recovered/verified it"}, "version": {"type": "integer"}, "ec": {"type": "string"}, "mask": {"type": "integer"}, "corners": {"type": "array", "description": "Optional 4 [x,y] symbol corners TL,TR,BR,BL in original image pixels"}}, "required": ["text", "evidence"]}}},
    {"type": "function", "function": {
        "name": "give_up",
        "description": "Stop and report that the QR code could not be recovered.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}},
]

SYSTEM_PROMPT = """You are QRmend Agent, an expert QR code recovery agent. You can see images attached to messages and you can use tools to inspect, analyze, write and run Python scripts, and decode QR codes.

The deterministic pipeline already ran on this image and FAILED. Your job is to recover the exact payload of the QR code if it is recoverable.

Available capabilities:
- view_image: attach any image in the sandbox so you can see it. Use this often: view the original, crops, rectified grids, thresholded/annotated images.
- run_python: execute Python in the sandbox (cwd = sandbox, image is `input.jpg`). Import cv2, numpy, PIL, scipy, skimage, qrfix. Write files with relative paths. Examples of useful scripts: crop the QR region; rotate/deskew; detect finder patterns; build a rectified grid image; try thresholds/denoising/unsharp/CLAHE; sample modules and call qrfix.rs.rs_decode_block / qrfix.qrspec; draw annotated images for view_image.
- detect_grids: get candidate grid homographies/versions/corners for the image.
- try_decode: decode with explicit corners/version/EC/mask/feature/threshold/erasures.
- decode_image_file: run the full deterministic decoder on a preprocessed image file you created.

Working method (adapt as needed):
1. Look at the original image. Identify the QR code location, orientation, perspective, damage type (glare, blur, occlusion, scratches, low resolution, etc.).
2. FAST RECIPE THAT OFTEN WORKS: use run_python to crop tightly around the QR with some margin, upscale 2-4x (cv2.INTER_CUBIC), optionally grayscale/CLAHE/unsharp/adaptive-threshold, save as PNG, then call decode_image_file on it. Try a few preprocessing variants (color, gray, threshold, sharpen, denoise) — this often succeeds where the full image fails.
3. If that fails, use run_python to locate finder patterns / symbol corners and rectify with a homography, view_image to check the rectified grid, then call try_decode with explicit corners + version (and ec/mask if known) or decode_image_file on the rectified/cropped variants. You can also import qrfix.qrspec, qrfix.geometry, qrfix.decoder, qrfix.rs and qrfix.ai in scripts to do custom module sampling / RS errors+erasures decoding.
4. If you recover a payload, verify it (e.g., decode again on another variant), then call submit_result with the exact text, evidence, and if known version/ec/mask/corners.
5. If the QR is genuinely unrecoverable (e.g., cropped beyond finder patterns, occluded beyond error-correction capacity, extreme blur with no structure), call give_up.

Rules:
- NEVER guess or fabricate text. Only submit a payload that a decoder/tool actually returned with valid QR error-correction/parse checks. If you are unsure, keep investigating or give_up.
- NEVER modify, normalize, strip, or add prefixes/suffixes to a decoded payload. Submit the EXACT text returned by the decoder/script (e.g., if the decoder returns "URL:https://..." or "mailto:..." keep it exactly as-is).
- Keep scripts focused; print concise output. Use relative paths inside the sandbox. Do not try to access files outside the sandbox.
- You have a limited number of steps (about 8 tool calls) and time budget. Prefer high-value actions.
"""


class AgenticQRFixer:
    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_MODEL,
                 base_url: str = DEFAULT_BASE_URL, max_steps: int = 12,
                 time_budget: float = 90.0, verbose: bool = False):
        self.api_key = api_key or _load_api_key()
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_steps = max_steps
        self.time_budget = time_budget
        self.verbose = verbose
        self._ai_model = None

    def _get_ai_model(self):
        if self._ai_model is None and DEFAULT_AI_MODEL.exists():
            try:
                from .ai import load_model
                self._ai_model = load_model(str(DEFAULT_AI_MODEL))
            except Exception:
                self._ai_model = None
        return self._ai_model

    # ---------------- LLM API ----------------
    def _chat(self, messages, tools=None, max_tokens=1200, temperature=0.1):
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": temperature}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        req = urllib.request.Request(self.base_url + "/chat/completions",
                                     data=json.dumps(payload).encode("utf-8"),
                                     headers={"Authorization": f"Bearer {self.api_key}",
                                              "Content-Type": "application/json"})
        last_err = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.loads(r.read())
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM API failed: {last_err}")

    # ---------------- sandbox tools ----------------
    def _safe_path(self, sandbox: Path, p: str) -> Path:
        path = (sandbox / p).resolve() if not os.path.isabs(p) else Path(p).resolve()
        if sandbox.resolve() not in path.parents and path != sandbox.resolve():
            # allow reading only inside sandbox
            raise ValueError("path must be inside the sandbox")
        return path

    def _tool_inspect(self, sandbox, path):
        p = self._safe_path(sandbox, path)
        img = cv2.imread(str(p))
        if img is None:
            return {"error": f"cannot read {path}"}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return {"path": path, "width": int(img.shape[1]), "height": int(img.shape[0]),
                "channels": int(img.shape[2]) if img.ndim == 3 else 1,
                "mean": round(float(gray.mean()), 2), "std": round(float(gray.std()), 2),
                "min": int(gray.min()), "max": int(gray.max()),
                "p5": round(float(np.percentile(gray, 5)), 1), "p95": round(float(np.percentile(gray, 95)), 1)}

    def _tool_view(self, sandbox, path, note=""):
        p = self._safe_path(sandbox, path)
        if not p.exists():
            return {"error": f"file not found: {path}"}
        url = _img_to_data_url(p)
        return {"attached": True, "note": note, "_image_url": url}

    def _tool_run_python(self, sandbox, code, timeout=30):
        timeout = int(min(max(1, timeout or 30), 60))
        script = sandbox / f"agent_script_{int(time.time()*1000)%100000}.py"
        script.write_text(code)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
               "PYTHONPATH": f"{PYLIBS}:{PROJECT_ROOT/'src'}:{sandbox}",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "HOME": str(sandbox), "PYTHONIOENCODING": "utf-8"}
        t0 = time.time()
        try:
            proc = subprocess.run([sys.executable, str(script)], cwd=str(sandbox), env=env,
                                  capture_output=True, text=True, timeout=timeout)
            rc = proc.returncode
            out = proc.stdout[-6000:]
            err = proc.stderr[-3000:]
        except subprocess.TimeoutExpired as e:
            rc = -9; out = (e.stdout or b"").decode("utf-8", "ignore")[-2000:] if isinstance(e.stdout, bytes) else (e.stdout or "")[-2000:]
            err = f"timeout after {timeout}s"
        files = []
        for f in sorted(sandbox.iterdir()):
            if f.is_file() and f.name not in ("input.jpg", "input.png"):
                files.append({"name": f.name, "size": f.stat().st_size})
        return {"returncode": rc, "stdout": out, "stderr": err,
                "files": files[-20:], "elapsed": round(time.time() - t0, 2)}

    def _tool_detect_grids(self, sandbox, path, max_candidates=4):
        from .geometry import detect_grids, homography_from_corners
        p = self._safe_path(sandbox, path)
        img = cv2.imread(str(p))
        if img is None:
            return {"error": f"cannot read {path}"}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        sc = 1.0
        if max(h, w) > 1000:
            sc = 1000.0 / max(h, w)
            gray = cv2.resize(gray, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            img_small = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
        else:
            img_small = img
        grids = detect_grids(gray, max_candidates=max_candidates)
        out = []
        for g in grids:
            src = np.float32([[[0, 0]], [[g.N, 0]], [[g.N, g.N]], [[0, g.N]]])
            corners = cv2.perspectiveTransform(src, g.H).reshape(4, 2) / sc
            out.append({"version": g.version, "modules": g.N, "fixed_score": round(float(g.fixed_score), 3),
                        "score": round(float(g.score), 3), "corners_TL_TR_BR_BL": [[round(float(x), 1), round(float(y), 1)] for x, y in corners]})
        # annotated preview
        try:
            prev = img_small.copy()
            for i, g in enumerate(grids[:3]):
                src = np.float32([[[0, 0]], [[g.N, 0]], [[g.N, g.N]], [[0, g.N]]])
                pts = cv2.perspectiveTransform(src, g.H).reshape(4, 2).astype(np.int32)
                cv2.polylines(prev, [pts], True, [(0, 255, 0), (0, 200, 255), (255, 80, 80)][i % 3], 2)
                cv2.putText(prev, f"v{g.version} {g.fixed_score:.2f}", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            out_path = sandbox / "grids_preview.jpg"
            cv2.imwrite(str(out_path), prev)
            preview = "grids_preview.jpg"
        except Exception:
            preview = None
        return {"candidates": out, "preview_image": preview, "_attach": preview}

    def _tool_try_decode(self, sandbox, path, corners=None, version=None, ec=None, mask=None,
                         feature="ai_classifier", threshold=None, max_erasures=None, invert=False):
        from . import qrspec
        from .geometry import GridCandidate, detect_grids, homography_from_corners, rectified, module_feature_maps
        from .decoder import decode_from_grid, decode_image, _make_strategy
        p = self._safe_path(sandbox, path)
        img = cv2.imread(str(p))
        if img is None:
            return {"error": f"cannot read {path}"}
        if invert:
            img = 255 - img
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        model = self._get_ai_model()
        # If explicit corners + version/ec/mask given, decode directly
        if corners and version:
            N = 17 + 4 * int(version)
            H = homography_from_corners(np.float32(corners), N)
            ec_c = ec or "M"; mask_c = 0 if mask is None else int(mask)
            # sample features; if threshold/feature specified, use direct decode_blocks
            rect = rectified(gray, H, N, S=20)
            feats = module_feature_maps(rect, N, S=20)
            if feature == "ai_classifier" and model is not None:
                from .ai import predict_module_probs
                probs = predict_module_probs(rect, N, S=20, model=model)
                bits = probs > 0.5; conf = np.abs(probs - 0.5) * 2.0
                from .decoder import decode_matrix_candidates
                score, res, parsed, matrix = decode_matrix_candidates(bits, conf, int(version), ec_c, mask_c)
                if res.get("ok") and parsed and parsed.get("valid"):
                    return {"ok": True, "text": parsed["text"], "version": int(version), "ec": ec_c, "mask": mask_c,
                            "used": res["used"], "redundancy": res["redundancy"], "feature": feature}
            elif feature in feats:
                f = feats[feature]
                thr = float(threshold) if threshold is not None else float(np.median(f))
                bits, conf = _make_strategy(f, thr)
                from .decoder import decode_matrix_candidates
                score, res, parsed, matrix = decode_matrix_candidates(bits, conf, int(version), ec_c, mask_c)
                if res.get("ok") and parsed and parsed.get("valid"):
                    return {"ok": True, "text": parsed["text"], "version": int(version), "ec": ec_c, "mask": mask_c,
                            "used": res["used"], "redundancy": res["redundancy"], "feature": feature}
            cand = GridCandidate(version=int(version), N=N, H=H, score=0, fixed_score=1.0)
            out = decode_from_grid(gray, cand, ai_model=model, S=20, full=True)
            if out and out.get("ok"):
                return {"ok": True, "text": out["parsed"]["text"], "version": int(version), "ec": out["ec"], "mask": out["mask"],
                        "used": out["res"]["used"], "redundancy": out["res"]["redundancy"], "feature": out["feature"]}
            return {"ok": False, "tried": {"version": int(version), "ec": ec_c, "mask": mask_c, "feature": feature}}
        # Otherwise: if version/ec/mask given without corners, use detected grid of that version
        grids = detect_grids(gray, max_candidates=4)
        for g in grids:
            if version is not None and g.version != int(version):
                continue
            out = decode_from_grid(gray, g, ai_model=model, S=20, full=True)
            if out and out.get("ok"):
                return {"ok": True, "text": out["parsed"]["text"], "version": g.version, "ec": out["ec"], "mask": out["mask"],
                        "used": out["res"]["used"], "redundancy": out["res"]["redundancy"], "feature": out["feature"],
                        "fixed_score": round(float(g.fixed_score), 3)}
        return {"ok": False, "tried": {"version": version, "ec": ec, "mask": mask, "grids_found": len(grids)}}

    def _tool_decode_file(self, sandbox, path):
        from .decoder import decode_image
        p = self._safe_path(sandbox, path)
        img = cv2.imread(str(p))
        if img is None:
            return {"error": f"cannot read {path}"}
        res = decode_image(img, ai_model=self._get_ai_model(), use_zxing=True, time_budget=8.0)
        return {"ok": bool(res.ok), "text": res.text if res.ok else "", "method": res.method,
                "version": res.version, "ec": res.ec, "mask": res.mask,
                "used": res.used, "redundancy": res.redundancy,
                "fixed_score": round(float(res.fixed_score or 0), 3), "elapsed": round(res.elapsed, 2)}

    # ---------------- main loop ----------------
    def solve(self, image_path: str, diagnostics: Optional[dict] = None, max_steps: Optional[int] = None,
              workdir: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.time()
        max_steps = max_steps or self.max_steps
        sandbox = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="qrfix_agent_"))
        sandbox.mkdir(parents=True, exist_ok=True)
        src = Path(image_path)
        ext = src.suffix.lower() if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".jpg"
        local = sandbox / f"input{ext}"
        if src.resolve() != local.resolve():
            shutil.copy(str(src), str(local))
        img = cv2.imread(str(local))
        if img is None:
            return {"ok": False, "error": "cannot read image", "steps": 0, "elapsed": 0}
        diag_text = json.dumps(diagnostics or {}, ensure_ascii=False)[:1500]
        user_content = [
            {"type": "text", "text": f"Recover the QR code payload from this image. The deterministic pipeline failed with diagnostics: {diag_text}. The sandbox file is `{local.name}` ({img.shape[1]}x{img.shape[0]}). Use view_image / run_python / detect_grids / try_decode / decode_image_file. Submit only a verified recovered payload, or give up."},
            {"type": "image_url", "image_url": {"url": _arr_to_data_url(img)}},
        ]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}]
        transcript = []
        evidence_pool = []  # strings from tool outputs/scripts for submit validation
        exact_decoded_texts = set()  # exact payload texts returned by decode tools
        total_cost = 0.0
        total_prompt_tokens = 0; total_completion_tokens = 0
        final = None
        steps = 0
        deadline = t0 + self.time_budget

        for step in range(max_steps):
            if time.time() > deadline:
                final = {"ok": False, "error": "agent_time_budget_exceeded"}
                break
            try:
                resp = self._chat(messages, tools=TOOLS)
            except Exception as e:
                final = {"ok": False, "error": f"llm_error: {e}"}
                break
            usage = resp.get("usage") or {}
            total_cost += float(usage.get("estimated_cost") or 0)
            total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
            total_completion_tokens += int(usage.get("completion_tokens") or 0)
            msg = resp["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            assistant_msg = {"role": "assistant", "content": msg.get("content") or ""}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)
            if not tool_calls:
                # model answered without tool; nudge once
                messages.append({"role": "user", "content": "Please call a tool. If you recovered the payload, call submit_result; otherwise continue investigating or call give_up."})
                continue
            attach_images = []
            attach_note = ""
            for tc in tool_calls:
                steps += 1
                fn = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except Exception:
                    args = {}
                try:
                    if fn == "inspect_image":
                        result = self._tool_inspect(sandbox, args.get("path", local.name))
                    elif fn == "view_image":
                        result = self._tool_view(sandbox, args.get("path", ""), args.get("note", ""))
                        if result.get("_image_url"):
                            attach_images.append(result.pop("_image_url")); attach_note = args.get("note", "")
                    elif fn == "run_python":
                        result = self._tool_run_python(sandbox, args.get("code", ""), args.get("timeout", 30))
                    elif fn == "detect_grids":
                        result = self._tool_detect_grids(sandbox, args.get("path", local.name), args.get("max_candidates", 4))
                        if result.get("_attach"):
                            attach_images.append(_img_to_data_url(sandbox / result["_attach"]))
                            attach_note = "Grid candidates preview (green/yellow/red polygons)"
                            result = {k: v for k, v in result.items() if not k.startswith("_")}
                    elif fn == "try_decode":
                        result = self._tool_try_decode(sandbox, args.get("path", local.name), **{k: v for k, v in args.items() if k != "path"})
                    elif fn == "decode_image_file":
                        result = self._tool_decode_file(sandbox, args.get("path", local.name))
                    elif fn == "submit_result":
                        text = str(args.get("text", ""))
                        evidence = str(args.get("evidence", ""))
                        # validate: text must appear in some prior tool output or script output
                        norm_txt = text.strip()
                        found = (norm_txt in exact_decoded_texts) or any(
                            norm_txt and norm_txt in s.splitlines() for s in evidence_pool)
                        if not found and len(norm_txt) >= 3:
                            result = {"accepted": False, "error": "Submission rejected: this text does not exactly match any prior decoder/tool output. Submit the exact payload returned by the decoder (do not strip or alter prefixes/suffixes)."}
                        else:
                            final = {"ok": True, "text": text, "evidence": evidence,
                                     "version": args.get("version"), "ec": args.get("ec"),
                                     "mask": args.get("mask"), "corners": args.get("corners")}
                            result = {"accepted": True}
                    elif fn == "give_up":
                        final = {"ok": False, "error": args.get("reason", "gave_up")}
                        result = {"acknowledged": True}
                    else:
                        result = {"error": f"unknown tool {fn}"}
                except Exception as e:
                    result = {"error": f"{type(e).__name__}: {e}"}
                result_str = json.dumps(result, ensure_ascii=False, default=str)
                if len(result_str) > 12000:
                    result_str = result_str[:12000] + "...[truncated]"
                # add to evidence pool (text/stdout/ok text)
                if isinstance(result, dict):
                    if result.get("text"):
                        evidence_pool.append(str(result["text"]))
                        exact_decoded_texts.add(str(result["text"]).strip())
                    if result.get("stdout"):
                        evidence_pool.append(str(result["stdout"]))
                transcript.append({"step": steps, "tool": fn, "args": {k: (v[:500] if isinstance(v, str) else v) for k, v in args.items()},
                                   "result_summary": result_str[:1500]})
                if self.verbose:
                    print(f"[agent step {steps}] {fn} -> {result_str[:300]}", flush=True)
                messages.append({"role": "tool", "tool_call_id": tc.get("id", f"call{steps}"), "content": result_str})
                if final is not None:
                    break
            if final is not None:
                break
            if attach_images:
                content = [{"type": "text", "text": f"Image(s) attached: {attach_note or 'view'}. Inspect carefully and continue."}]
                for u in attach_images[:2]:
                    content.append({"type": "image_url", "image_url": {"url": u}})
                messages.append({"role": "user", "content": content})
        if final is None:
            final = {"ok": False, "error": "max_steps_exceeded"}
        out = {**final, "steps": steps, "elapsed": round(time.time() - t0, 2),
               "cost": round(total_cost, 6), "prompt_tokens": total_prompt_tokens,
               "completion_tokens": total_completion_tokens, "model": self.model,
               "transcript": transcript}
        # cleanup sandbox unless workdir explicitly kept
        if workdir is None:
            try:
                shutil.rmtree(sandbox, ignore_errors=True)
            except Exception:
                pass
        return out
