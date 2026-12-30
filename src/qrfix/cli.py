"""Command-line interface for qrfix."""
from __future__ import annotations

import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import base64
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from .decoder import decode_image
from .repair import repair_image, make_clean_crop, fresh_qr_image, fresh_qr_svg


def _load_ai_model(path):
    if path and os.path.exists(path):
        try:
            from .ai import load_model
            return load_model(path)
        except Exception as e:
            print(f"warning: could not load AI model: {e}", file=sys.stderr)
    return None


def cmd_decode(args):
    img = cv2.imread(args.image)
    if img is None:
        print("error: cannot read image", file=sys.stderr)
        return 2
    model = _load_ai_model(args.ai_model)
    res = decode_image(img, ai_model=model, use_zxing=not args.no_zxing)
    out = {
        "ok": res.ok, "text": res.text, "version": res.version, "ec": res.ec, "mask": res.mask,
        "method": res.method, "used": res.used, "redundancy": res.redundancy,
        "fixed_score": res.fixed_score, "elapsed": res.elapsed,
        "block_info": res.block_info,
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        if res.ok:
            print(f"Decoded: {res.text}")
            print(f"Format : Version {res.version}, EC {res.ec}, mask {res.mask} | method {res.method} | {res.elapsed:.2f}s")
        else:
            print("Decode failed")
    if res.ok and args.out:
        cv2.imwrite(args.out, make_clean_crop(img, res))
        print(f"clean crop saved to {args.out}", file=sys.stderr)
    return 0 if res.ok else 1


def cmd_repair(args):
    img = cv2.imread(args.image)
    if img is None:
        print("error: cannot read image", file=sys.stderr)
        return 2
    model = _load_ai_model(args.ai_model)
    res = decode_image(img, ai_model=model, use_zxing=not args.no_zxing)
    if not res.ok:
        print("Decode failed; cannot repair", file=sys.stderr)
        return 1
    repaired = repair_image(img, res)
    cv2.imwrite(args.out, repaired)
    print(f"repaired image saved to {args.out}")
    print(f"decoded: {res.text}")
    print(f"format : Version {res.version}, EC {res.ec}, mask {res.mask}")
    if args.crop:
        cv2.imwrite(args.crop, make_clean_crop(img, res))
        print(f"clean crop saved to {args.crop}")
    if args.fresh:
        pil, meta = fresh_qr_image(res.text, version=res.version, ec=res.ec, mask=res.mask,
                                   box_size=args.box_size)
        pil.save(args.fresh)
        print(f"fresh QR saved to {args.fresh} ({meta})")
    return 0


def cmd_regen(args):
    text = args.text
    if args.file:
        text = Path(args.file).read_text().strip()
    if args.svg:
        svg = fresh_qr_svg(text, version=args.version, ec=args.ec, mask=args.mask, border=args.border)
        Path(args.out).write_text(svg)
        print(f"SVG saved to {args.out}")
    else:
        pil, meta = fresh_qr_image(text, version=args.version, ec=args.ec, mask=args.mask,
                                   box_size=args.box_size, border=args.border)
        pil.save(args.out)
        print(f"PNG saved to {args.out} ({meta})")
    return 0


def cmd_agent(args):
    from .agent import AgenticQRFixer
    img = cv2.imread(args.image)
    if img is None:
        print("error: cannot read image", file=sys.stderr)
        return 2
    diag = {"deterministic_ok": False}
    if not args.force_agent:
        model = _load_ai_model(args.ai_model)
        res = decode_image(img, ai_model=model, use_zxing=True)
        if res.ok:
            print(f"Deterministic pipeline succeeded: {res.text}")
            return 0
        diag = {"deterministic_ok": False, "det_method": res.method, "det_version": res.version,
                "det_ec": res.ec, "det_mask": res.mask, "det_fixed_score": res.fixed_score}
    agent = AgenticQRFixer(max_steps=args.max_steps, time_budget=args.time_budget, verbose=args.verbose)
    out = agent.solve(args.image, diagnostics=diag, max_steps=args.max_steps)
    if args.json:
        print(json.dumps({k: v for k, v in out.items() if k != "transcript"}, indent=2))
    else:
        if out.get("ok"):
            print(f"Agent recovered: {out['text']}")
            print(f"Steps: {out.get('steps')} | time: {out.get('elapsed')}s | cost: ${out.get('cost', 0):.5f}")
            print(f"Evidence: {out.get('evidence')}")
        else:
            print(f"Agent failed: {out.get('error')} (steps={out.get('steps')}, time={out.get('elapsed')}s)")
    return 0 if out.get("ok") else 1


def cmd_guess(args):
    from .url_guess import guess_url
    img = cv2.imread(args.image)
    if img is None:
        print("error: cannot read image", file=sys.stderr)
        return 2
    model = _load_ai_model(args.ai_model)
    out = guess_url(img, ai_model=model, use_llm=not args.no_llm, llm_model=args.llm_model,
                    max_candidates=args.max_candidates, allow_text=args.allow_text)
    if args.json:
        print(json.dumps({k: v for k, v in out.items() if k != "candidates"}, indent=2, default=str))
        print("candidates:")
        for c in out.get("candidates", [])[:args.max_candidates]:
            print(json.dumps({k: c.get(k) for k in ("text", "sources", "prior_llm", "pixel_ll_norm", "combined_score", "url_valid")}, ensure_ascii=False))
    else:
        if out.get("exact"):
            print(f"Exact decode: {out['text']}")
        else:
            print("Suggestions (URL guess module; verify before use):")
            for c in out.get("candidates", [])[:args.max_candidates]:
                print(f"  {c['combined_score']:8.2f}  ll={c['pixel_ll_norm']:.3f}  prior={c['prior_llm']:.2f}  {','.join(c['sources']):18s} {c['text']}")
    return 0


def cmd_serve(args):
    import uvicorn
    uvicorn.run("web.app:app", host=args.host, port=args.port, reload=args.reload)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qrfix", description="AI-assisted QR code recovery, repair and regeneration")
    ap.add_argument("--ai-model", default=str(Path(__file__).resolve().parents[2] / "models" / "module_classifier.joblib"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("decode", help="decode a damaged QR image")
    p.add_argument("image"); p.add_argument("--json", action="store_true")
    p.add_argument("--no-zxing", action="store_true"); p.add_argument("--out", help="save clean crop PNG")
    p.set_defaults(func=cmd_decode)

    p = sub.add_parser("repair", help="pixel-wise repair of a damaged QR image + optional clean/fresh outputs")
    p.add_argument("image"); p.add_argument("-o", "--out", required=True)
    p.add_argument("--crop", help="save clean rectified QR crop PNG")
    p.add_argument("--fresh", help="save fresh QR PNG with same version/ec/mask")
    p.add_argument("--box-size", type=int, default=12); p.add_argument("--no-zxing", action="store_true")
    p.set_defaults(func=cmd_repair)

    p = sub.add_parser("regen", help="generate a fresh QR code")
    p.add_argument("text", nargs="?", default=""); p.add_argument("--file")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--version", type=int, default=None)
    p.add_argument("--ec", choices=["L", "M", "Q", "H"], default="Q")
    p.add_argument("--mask", type=int, default=None)
    p.add_argument("--box-size", type=int, default=12); p.add_argument("--border", type=int, default=4)
    p.add_argument("--svg", action="store_true")
    p.set_defaults(func=cmd_regen)

    p = sub.add_parser("agent", help="run the DeepSeek agentic fallback on a damaged QR image")
    p.add_argument("image"); p.add_argument("--json", action="store_true")
    p.add_argument("--force-agent", action="store_true", help="skip deterministic pre-check")
    p.add_argument("--max-steps", type=int, default=12); p.add_argument("--time-budget", type=float, default=90.0)
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_agent)

    p = sub.add_parser("guess", help="URL guessing module: QR pixel probabilities + LLM URL prior")
    p.add_argument("image"); p.add_argument("--json", action="store_true"); p.add_argument("--no-llm", action="store_true")
    p.add_argument("--llm-model", default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    p.add_argument("--max-candidates", type=int, default=5); p.add_argument("--allow-text", action="store_true")
    p.set_defaults(func=cmd_guess)

    p = sub.add_parser("serve", help="run the web app")
    p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
