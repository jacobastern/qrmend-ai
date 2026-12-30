"""FastAPI web app + JSON API for QR Angel (qrfix)."""
from __future__ import annotations

import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")

import base64
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
cv2.setNumThreads(1)
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qrfix import decode_image  # noqa: E402
from qrfix.repair import repair_image, make_clean_crop, fresh_qr_image, fresh_qr_svg  # noqa: E402

BRAND = os.environ.get("QR_BRAND", "QR Angel")
SITE_URL = os.environ.get("SITE_URL", "http://localhost:8000")
STATIC_DIR = ROOT / "web" / "static"
TEMPLATES_DIR = ROOT / "web" / "templates"
MODEL_PATH = Path(os.environ.get("QR_AI_MODEL", str(ROOT / "models" / "module_classifier.joblib")))
MAX_UPLOAD_BYTES = 12 * 1024 * 1024


def _load_web_json(name: str, default):
    try:
        return json.loads((ROOT / "web" / name).read_text())
    except Exception:
        return default


BENCH = _load_web_json("benchmark_stats.json", {
    "n": 553, "det_correct": 266, "det_rate": "48.1%", "det_latency": "5.52",
    "det_note": "AI module classifier + Reed–Solomon errors/erasures",
    "comb_correct": 359, "comb_rate": "64.9%", "comb_latency": "26.4",
    "comb_note": "+16.8 pts over deterministic",
    "ean_correct": 471, "ean_rate": "85.2%", "ean_mismatch": 18, "ean_latency": "5.46",
    "ean_note": "client-side ZXing WASM + jsQR + custom RS erasure decoder, 18s worker budget",
    "dyn_correct": 316, "dyn_rate": "57.1%", "dyn_mismatch": 21, "dyn_latency": "0.37",
    "dyn_note": "local commercial SDK, default preset, trial license",
    "qrf_correct": 187, "qrf_rate": "33.8%", "qrf_mismatch": 10, "qrf_latency": "29.36", "qrf_timeouts": 264,
    "qrf_note": "automatic mode, 30s cap, no manual grid placement",
    "fuzana_claimed": 20, "fuzana_note": "20/40 claimed decodes; 12/12 verifiable URLs matched; 8 masked hashes unverifiable",
    "independent_note": "222/416 (53.4%) combined, 0 false",
    "overlap_text": "We publish overlap analysis in docs/eancheck_reverse_engineering.md.",
})
EXAMPLES = _load_web_json("examples.json", [])

AGENT_MODEL = os.environ.get("QR_AGENT_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1214")
AGENT_MAX_STEPS = int(os.environ.get("QR_AGENT_MAX_STEPS", "10"))
AGENT_TIME_BUDGET = float(os.environ.get("QR_AGENT_TIME_BUDGET", "60"))
AGENT_FALLBACK = os.environ.get("QR_AGENT_FALLBACK", "auto")

app = FastAPI(title=f"{BRAND} API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

_AI_MODEL = None
_AI_TRIED = False


def get_ai_model():
    global _AI_MODEL, _AI_TRIED
    if not _AI_TRIED:
        _AI_TRIED = True
        if MODEL_PATH.exists():
            try:
                from qrfix.ai import load_model
                _AI_MODEL = load_model(str(MODEL_PATH))
            except Exception as e:
                print("AI model load failed:", e)
    return _AI_MODEL


DAMAGE_TYPES = [
    "Scratched", "Torn corner", "Faded / worn", "Stained", "Blurry / out of focus", "Motion blur",
    "Glare / reflection", "Low contrast", "Creased / folded", "Covered / occluded", "Ink spread / specks",
    "Wet / smudged", "Printed on curved labels", "Low-resolution photos",
]

FAQS = [
    {"q": "Can a damaged QR code be repaired?",
     "a": "Yes. QR codes store redundant Reed–Solomon error-correction data. Standard scanners can correct up to roughly 7–30% damage depending on the EC level. Our AI QR fixer goes further: it classifies each damaged module, marks unreliable codewords as erasures, and can recover codes where ordinary scanners fail."},
    {"q": "Is this really free to try?",
     "a": "Yes. Upload a damaged QR code and see the recovered content plus previews for free, with no sign-up. Paid plans add higher-resolution downloads, batch processing, API access and commercial use."},
    {"q": "What is the difference between QR code repair and fresh regeneration?",
     "a": "Pixel-wise repair edits your original photo in place: only the QR modules are repainted using the decoded matrix and the sticker's local ink/paper colours, preserving lighting, background and label. Fresh regeneration builds a brand-new clean QR code using the exact same version, error-correction level and mask pattern as the original."},
    {"q": "Do you store my QR code images?",
     "a": "No. Images are processed in memory to decode, repair and regenerate the QR code, and are not saved to disk or associated with your identity. If the local engine cannot recover a code and the optional agentic fallback is enabled, the image may be sent to DeepInfra (DeepSeek model) solely for that analysis; we disclose when that happens."},
    {"q": "How is QR Angel different from other QR recovery tools?",
     "a": "Three things: (1) we publish a 553-image real-world benchmark and third-party comparisons, including where competitors beat us; (2) every accepted result is strictly validated — zero corrupt/guessed decodes on the benchmark (the three non-matching multi-QR/binary payloads are reported openly); and (3) we repair your original photo pixel-by-pixel and rebuild a fresh QR with the same version, EC level and mask, not just a new generic code."},
    {"q": "What does “Never a guess” mean?",
     "a": "It means we never return an unverified payload. Every candidate must pass QR bitstream parsing, padding checks, format consistency and matrix validation. If the code is damaged beyond what error correction can recover, we tell you honestly instead of hallucinating text."},
    {"q": "What kinds of damage can you fix?",
     "a": "Scratches, scuffs, tears, missing corners, stains, fading, glare, blur, low contrast, creases, ink specks, partial occlusion and heavy wear — as long as enough of the QR structure and error-correction capacity remains."},
    {"q": "Which QR formats are supported?",
     "a": "Standard QR Code Model 2 symbols across versions 1–40, all four error-correction levels (L, M, Q, H) and all eight mask patterns, including colour-inverted codes."},
]

BASE_FAQS = FAQS


def base_jsonld(page_url, faqs=None):
    data = [
        {"@context": "https://schema.org", "@type": "SoftwareApplication",
         "name": BRAND, "applicationCategory": "UtilitiesApplication",
         "operatingSystem": "Web, iOS, Android",
         "description": "AI QR code fixer that decodes damaged, scratched, torn, faded and blurry QR codes, repairs the original photo pixel-by-pixel, and regenerates a fresh QR in the same format.",
         "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
         "url": page_url},
        {"@context": "https://schema.org", "@type": "FAQPage",
         "mainEntity": [{"@type": "Question", "name": f["q"],
                         "acceptedAnswer": {"@type": "Answer", "text": f["a"]}} for f in (faqs or FAQS)]},
    ]
    return json.dumps(data)


PAGES = {
    "/": {
        "slug": "home", "show_tool": True,
        "title": "QR Angel — Rescue Damaged QR Codes | Benchmark-Proven QR Repair",
        "meta_description": "Rescue damaged, scratched, torn, faded or blurry QR codes. Benchmark-proven recovery, zero corrupt decodes, pixel-wise photo repair and a fresh QR in the same format. Free to try.",
        "h1": "Rescue the QR others give up on.",
        "eyebrow": "Benchmark-proven QR rescue · 0 corrupt decodes",
        "subhead": "Scratched, torn, faded, glared or blurry? QR Angel recovers the exact payload, repairs your original photo pixel-by-pixel, and rebuilds a fresh QR in the same format — and it never guesses.",
        "points": [
            f"Benchmark-proven: {BENCH['comb_rate']} of {BENCH['n']} real damaged QR codes rescued — 0 corrupt decodes",
            "AI module classifier + multi-variant ZXing sweep + Reed–Solomon errors & erasures",
            "Pixel-wise repair of your original photo — not a generic filter",
            "Fresh QR with the same version, EC level and mask — PNG + SVG",
        ],
        "content_blocks": [
            {"type": "h2", "text": "Fix a damaged QR code in three steps"},
            {"type": "steps", "items": [
                "Upload a photo of the damaged QR code — scratched sticker, torn label, faded receipt, glare or blur.",
                "Our multi-variant sweep, AI module classifier and Reed–Solomon erasure decoder recover the exact payload and QR format.",
                "Download the pixel-wise repaired photo, a clean QR crop, or a fresh same-format QR as PNG or SVG.",
            ]},
            {"type": "h2", "text": "Why QR Angel is different"},
            {"type": "p", "text": "Most QR recovery tools run a contrast filter or a single decoder and give up. QR Angel combines an EAN-inspired restoration sweep, a trained module-level classifier, progressive Reed–Solomon erasure decoding, flatten-and-redraw recovery and a DeepSeek agent fallback — then validates every payload strictly. We publish our 553-image benchmark and third-party comparisons, including where competitors win, because proof is the brand."},
        ],
    },
    "/fix-qr-code": {
        "slug": "fix-qr-code", "show_tool": True,
        "title": "Fix QR Code Online — Free AI QR Code Repair Tool | QR Angel",
        "meta_description": "Fix a QR code online free. Upload a damaged, scratched, torn, blurry or faded QR code and recover the link, repair the image, and download a clean replacement QR in seconds.",
        "h1": "Fix a QR Code Online",
        "eyebrow": "Fix QR Code · Free Tool",
        "subhead": "Got a QR code that won’t scan? Upload it and let our AI QR fixer recover the content, touch up the damaged pixels, and generate a clean QR code you can print or share.",
        "points": ["Works on photos and screenshots", "No app or sign-up needed", "PNG, clean crop and SVG downloads"],
        "content_blocks": [
            {"type": "h2", "text": "How to fix a QR code that won’t scan"},
            {"type": "steps", "items": [
                "Crop close to the QR code if it’s small in the photo.",
                "Avoid heavy glare if you can — though our recovery handles glare too.",
                "Upload the image, check the recovered text, then download the repaired photo or a fresh QR.",
            ]},
            {"type": "h2", "text": "Why QR codes stop scanning"},
            {"type": "p", "text": "QR codes rely on Reed–Solomon error correction. Scratches, fading, tears, stains, blur and low contrast consume that redundancy. When damage exceeds the correction capacity, ordinary phone scanners fail — but the original data can still be recovered by locating damaged codewords and treating them as erasures."},
            {"type": "h2", "text": "Fix QR code from any surface"},
            {"type": "p", "text": "Stickers, product packaging, restaurant tables, event tickets, shipping labels, receipts, business cards, equipment tags and printed signs — if the QR code is visible in a photo, we can usually recover it."},
        ],
        "faqs": [
            {"q": "How do I fix a QR code that won’t scan?", "a": "Upload a clear, close-up photo of the damaged QR code to our AI QR fixer. We recover the encoded content, repair the modules pixel-by-pixel and generate a fresh QR code in the same format."},
            {"q": "Is it free to fix a QR code?", "a": "Yes — you can decode and preview repaired QR codes free. Paid plans unlock higher-resolution downloads, batch processing and API access."},
        ] + FAQS[2:],
    },
    "/qr-code-repair": {
        "slug": "qr-code-repair", "show_tool": True,
        "title": "QR Code Repair — Repair Damaged QR Codes Online | QR Angel",
        "meta_description": "QR code repair powered by AI. Repair scratched, torn, stained, faded or blurry QR codes, edit the original image pixel-wise, and regenerate a scannable QR code in the same format.",
        "h1": "QR Code Repair",
        "eyebrow": "QR Code Repair · Pixel-Wise Touch-Up",
        "subhead": "Repair damaged QR codes without destroying the original image. We identify the QR modules, restore them using local ink and paper colours, and keep the sticker, lighting and background intact.",
        "points": ["Pixel-wise repair, not a contrast filter", "Preserves lighting, paper and background", "Exports repaired photo + clean QR + SVG"],
        "content_blocks": [
            {"type": "h2", "text": "What QR code repair actually means"},
            {"type": "p", "text": "There are two ways to repair a QR code. The first is to recover the payload and generate a brand-new code. The second — what we call pixel-wise repair — is to edit the original photo so every module matches the recovered matrix while preserving the real-world lighting, paper tint and surrounding label. QR Angel does both."},
            {"type": "h2", "text": "Repair scratches, tears and wear"},
            {"type": "ul", "items": [
                "Scratched or scuffed QR stickers: light and dark scratch lines are repaired module by module.",
                "Worn or faded corners: faded modules are restored using local paper/ink colour estimation.",
                "Stains, specks and smudges: cleaned using the decoded matrix as ground truth.",
                "Blur and low contrast: recovered via multi-feature module sampling and AI classification.",
            ]},
            {"type": "h2", "text": "Repair vs regenerate"},
            {"type": "p", "text": "Choose pixel-wise repair when you want the original label or photo to remain authentic. Choose fresh regeneration when you need a clean, print-ready QR code. We generate the fresh code with the exact same version, error-correction level and mask pattern as the damaged original."},
        ],
        "faqs": FAQS,
    },
    "/qr-code-recovery": {
        "slug": "qr-code-recovery", "show_tool": True,
        "title": "QR Code Recovery — Recover Data from Damaged QR Codes | QR Angel",
        "meta_description": "QR code recovery for damaged, blurry, faded or partially destroyed codes. Recover the hidden link or text with AI-assisted module classification and Reed–Solomon erasure decoding.",
        "h1": "QR Code Recovery",
        "eyebrow": "QR Code Recovery · Recover Hidden Data",
        "subhead": "Recover the data inside a damaged QR code even when normal scanners fail. Our recovery engine uses AI module probabilities, error/erasure decoding and strict validation to return the exact original text.",
        "points": ["Recovers links, Wi-Fi passwords, vCards and text", "Handles heavy wear and partial occlusion", "Shows version, EC level and mask used"],
        "content_blocks": [
            {"type": "h2", "text": "Recover data from a broken QR code"},
            {"type": "p", "text": "QR codes use Reed–Solomon codewords spread across blocks. When a scanner sees a damaged module it may flip the wrong bit; enough flipped codewords and the block fails. Recovery works differently: we estimate how confident we are in each module, try multiple sampling methods, and progressively erase the least reliable codewords so Reed–Solomon decoding can solve for the missing values."},
            {"type": "h2", "text": "Built-in verification against false recoveries"},
            {"type": "p", "text": "A wrong recovery is worse than no recovery. Every candidate must pass strict bitstream parsing, QR padding checks, text validity and format/version consistency. That’s why our recovery either returns the true payload or tells you it couldn’t recover the code."},
            {"type": "h2", "text": "Common recovery scenarios"},
            {"type": "ul", "items": [
                "Recover the URL from a worn-out product QR sticker.",
                "Recover Wi-Fi credentials from a faded label.",
                "Recover a ticket or invoice link from a torn printout.",
                "Recover a vCard or serial number from a scuffed equipment tag.",
            ]},
        ],
        "faqs": FAQS,
    },
    "/ai-qr-fixer": {
        "slug": "ai-qr-fixer", "show_tool": True,
        "title": "AI QR Fixer — AI-Powered QR Code Repair & Recovery | QR Angel",
        "meta_description": "AI QR fixer that combines a trained module classifier, Reed–Solomon erasure decoding, pixel-wise image repair and format-preserving QR regeneration. Fix QR codes other tools can’t.",
        "h1": "AI QR Fixer",
        "eyebrow": "AI-Powered QR Recovery",
        "subhead": "Not another contrast slider. Our AI QR fixer learns what damaged QR modules look like, combines that with QR error-correction math, and repairs your image at the pixel level.",
        "points": ["Trained module-level AI classifier", "Multi-feature sampling + erasure decoding", "Pixel-wise repair + format-preserving regeneration"],
        "content_blocks": [
            {"type": "h2", "text": "What makes it AI?"},
            {"type": "p", "text": "A gradient-boosted module classifier is trained on a large synthetic dataset of damaged QR codes covering scratches, tears, stains, wear, blur, glare, print defects and more. For every QR square it looks at intensity percentiles, texture and gradient cues, local illumination and scratch indicators to estimate the probability that the module is dark — and how uncertain that estimate is."},
            {"type": "h2", "text": "AI + QR error-correction math"},
            {"type": "p", "text": "AI predictions are fed into a QR-spec-aware decoder that identifies version, EC level and mask, then decodes each Reed–Solomon block using both errors and erasures. Uncertain modules are erased first, doubling the correction budget compared with naive scanning."},
            {"type": "h2", "text": "Three outputs, one upload"},
            {"type": "ul", "items": [
                "Recovered content: the exact text, URL, Wi-Fi config or vCard.",
                "Pixel-wise repaired image: the original photo edited in place with the QR modules restored.",
                "Fresh QR code: a clean PNG and SVG using the same version, EC level and mask as the original.",
            ]},
        ],
        "faqs": FAQS,
    },
    "/benchmarks": {
        "slug": "benchmarks", "show_tool": False,
        "title": "Benchmarks — QR Angel vs EAN Check, Dynamsoft, qrfixer & Fuzana",
        "meta_description": "QR Angel benchmark on 553 real damaged QR codes: deterministic recovery, agentic fallback, zero corrupt decodes, and head-to-head comparison with EAN Check, Dynamsoft, qrfixer and Fuzana.",
        "h1": "Benchmarks first. Every number published.",
        "eyebrow": "553 real damaged QR photos · Reproducible · Zero corrupt decodes",
        "subhead": "We tested QR Angel against EAN Check, Dynamsoft, qrfixer and Fuzana on the same 553 real photos that fail ZXing-C++ and OpenCV. We publish where we win, where we lose, and exactly how every tool works.",
        "points": [
            f"{BENCH['n']} real photos where ZXing-C++ and OpenCV both fail",
            f"{BENCH['comb_rate']} rescued by QR Angel combined — 0 corrupt decodes",
            f"{BENCH['det_rate']} rescued by the deterministic engine alone ({BENCH['det_latency']}s median)",
            f"Head-to-head vs EAN Check ({BENCH['ean_rate']}), Dynamsoft ({BENCH['dyn_rate']}), qrfixer ({BENCH['qrf_rate']}) and Fuzana",
        ],
        "content_blocks": [
            {"type": "h2", "text": "What the numbers show"},
            {"type": "ul", "items": [
                f"QR Angel deterministic engine (ZXing sweep with EAN variants + EAN custom finder/flatten/redraw + AI classifier + RS erasures + tiny-QR fine regions): {BENCH['det_correct']}/{BENCH['n']} ({BENCH['det_rate']}), 0 corrupt decodes, {BENCH['det_latency']}s median; {BENCH.get('det_mismatch', 0)} non-matching multi-QR/binary payloads.",
                f"QR Angel combined with agentic DeepSeek fallback: {BENCH['comb_correct']}/{BENCH['n']} ({BENCH['comb_rate']}), 0 corrupt decodes — {BENCH['comb_note']}.",
                f"EAN Check: {BENCH['ean_correct']}/{BENCH['n']} ({BENCH['ean_rate']}) with {BENCH['ean_mismatch']} non-matching payloads — after reverse engineering we clean-room ported its pipeline (preprocessing, custom finder, flatten/redraw, RS erasures) and now recover 83/83 of the EAN-only cases deterministically.",
                f"Dynamsoft Barcode Reader (trial SDK): {BENCH['dyn_correct']}/{BENCH['n']} ({BENCH['dyn_rate']}) with {BENCH['dyn_mismatch']} non-matching payloads; qrfixer.com: {BENCH['qrf_correct']}/{BENCH['n']} ({BENCH['qrf_rate']}) with {BENCH['qrf_timeouts']} 30s timeouts.",
                "Fuzana free tool: 20/40 claimed decodes on a stratified sample; 12/12 verifiable URL truths matched, 8 hashed payloads masked and unverifiable.",
                "Vanilla single-call vision LLMs: Qwen3-VL-30B 3 correct / 158 false; Qwen3-VL-235B 2 correct / 66 false — confident hallucinations without validation.",
            ]},
            {"type": "h2", "text": "Why benchmarks are our differentiator"},
            {"type": "p", "text": "Most QR repair tools show no data and cannot tell you when they guessed. We publish the dataset, third-party comparisons, overlap analysis, failure cases and validation rules: a result is only accepted when QR bitstream parsing, padding checks, format consistency and matrix verification pass. That is why our pipeline returns either the true payload or an honest failure — never gobbledygook."},
            {"type": "h2", "text": "EAN Check reverse engineering & overlap"},
            {"type": "p", "text": "We reverse engineered EAN Check’s public client-side pipeline: ZXing-C++ 3.1.5 WASM with rotate/invert/downscale/denoise, a 13-variant restoration sweep (unsharp, illumination flattening, Richardson–Lucy deblur, 2× upscale, thresholds), jsQR as a second reader, flatten-and-redraw of fixed patterns, and a custom QR reader with Reed–Solomon errors+erasures under an 18s worker budget. We then clean-room ported the pipeline into QR Angel: exact preprocessing helpers, finder detection and edge-fitted homography with all-origin triples, the grid solver with RS errors+erasures and bitstream validation, the flatten/redraw sampler/classifier, the er finder-square/quad detector, and tiny-QR fine-region fallbacks. " + BENCH.get('overlap_text', '')},
            {"type": "h2", "text": "When recovery isn’t possible"},
            {"type": "p", "text": "If too many codewords are destroyed, the code is cropped below the structure, or blur is wider than a module, no tool can recover the payload. We say so honestly rather than guessing. For best results: fill the frame, keep the code straight with its white border, tap to focus, avoid flash glare, and send the original file rather than a compressed chat thumbnail."},
        ],
        "faqs": FAQS,
    },
    "/pricing": {
        "slug": "pricing", "show_tool": False,
        "title": "Pricing — QR Angel | Free QR Rescue During Launch",
        "meta_description": "QR Angel is free during launch: recover damaged QR codes, repair the original photo pixel-by-pixel and download a fresh same-format QR. Pro and API plans coming soon.",
        "h1": "Free during launch. Pro when you need more.",
        "eyebrow": "Pricing",
        "subhead": "The full rescue engine is free while we launch: verified payload recovery, pixel-wise repair, clean QR crop and fresh same-format QR. Pro and API plans are coming soon.",
        "points": ["No sign-up to try", "Failed repairs are never charged", "Never a guessed payload"],
        "content_blocks": [],
        "faqs": [
            {"q": "Do failed repairs cost credits?", "a": "No. The tool is free during launch, and failed rescues are never charged."},
            {"q": "Can I use the repaired QR code commercially?", "a": "Yes — Pro and Business plans will include commercial use of repaired images and regenerated QR codes."},
            {"q": "Do you offer an API?", "a": "API access is coming soon. Contact hello@qr-angel.net for early access, batch needs or white-label licensing."},
        ],
    },
    "/blog/how-to-fix-damaged-qr-code": {
        "slug": "guide", "show_tool": True,
        "title": "How to Fix a Damaged QR Code (2026 Guide) | QR Angel",
        "meta_description": "A practical 2026 guide to fixing damaged QR codes: why scanners fail, what error correction can and can’t do, and the best ways to repair or recover scratched, torn, faded and blurry QR codes.",
        "h1": "How to Fix a Damaged QR Code",
        "eyebrow": "Guide · Updated 2026",
        "subhead": "Everything you need to know about QR code repair and recovery — and how to recover the data when a code won’t scan.",
        "points": ["Why normal scanners fail", "When repair works (and when it doesn’t)", "Step-by-step recovery with AI QR fixing"],
        "content_blocks": [
            {"type": "h2", "text": "Why a damaged QR code stops scanning"},
            {"type": "p", "text": "A QR code is a grid of black and white modules that encode data plus Reed–Solomon error-correction codewords. The error-correction level (L, M, Q or H) determines how much damage the code can tolerate: roughly 7%, 15%, 25% or 30% of codewords. Damage is counted per codeword, not per module, so a few scratches crossing many modules can exceed the limit quickly."},
            {"type": "h2", "text": "Why contrast tools don’t work"},
            {"type": "p", "text": "Contrast and threshold filters can help with simple fading, but they treat the image globally. Scratches, stains and glare change pixels locally; a global threshold either erases faint black modules or turns stained paper into false black modules. Real repair needs to know the QR structure, sample each module intelligently, and use error-correction math to fix the remaining mistakes."},
            {"type": "h2", "text": "Step-by-step: fix a damaged QR code"},
            {"type": "steps", "items": [
                "Take the clearest photo you can: fill the frame with the QR code, keep it reasonably straight, and avoid extreme blur.",
                "Upload the image to the AI QR fixer above.",
                "Check the recovered content. If it’s a URL, open it to verify.",
                "Download the pixel-wise repaired photo, a clean QR crop, or a fresh QR code (PNG/SVG) in the same format.",
            ]},
            {"type": "h2", "text": "Repair vs regenerate: which should you use?"},
            {"type": "p", "text": "Use pixel-wise repair if you want to keep the original photo, sticker or label looking authentic while making it scannable. Use fresh regeneration if you are reprinting the QR code or need a clean, high-contrast image. The fresh code keeps the original version, error-correction level and mask pattern."},
            {"type": "h2", "text": "When recovery isn’t possible"},
            {"type": "p", "text": "If too many codewords are destroyed or the QR code is cropped so heavily that the finder patterns and structure are gone, no tool can guarantee recovery. In those cases, contact the issuer or use the original link if you have it. Our tool tells you honestly when it cannot decode a code rather than returning a false result."},
        ],
        "faqs": FAQS,
    },
}


def render_page(request: Request, path: str, extra=None):
    page = dict(PAGES[path])
    if extra:
        page.update(extra)
    canonical = SITE_URL.rstrip("/") + ("/" if path == "/" else path)
    faqs = page.get("faqs", FAQS)
    html = templates.get_template("base.html").render(
        request=request, brand=BRAND, canonical=canonical, jsonld=base_jsonld(canonical, faqs),
        damage_types=DAMAGE_TYPES, faqs=faqs, show_tool=page.get("show_tool", False),
        slug=page.get("slug", ""), site_url=SITE_URL.rstrip("/"),
        title=page["title"], meta_description=page["meta_description"], h1=page["h1"],
        eyebrow=page["eyebrow"], subhead=page["subhead"], points=page["points"],
        content_blocks=page.get("content_blocks", []),
        stats=BENCH, examples=EXAMPLES,
    )
    return HTMLResponse(html)


for _path in list(PAGES.keys()):
    def _make_route(p):
        async def _route(request: Request):
            return render_page(request, p)
        return _route
    app.add_api_route(_path, _make_route(_path), methods=["GET"], name=f"page_{PAGES[_path]['slug']}")


@app.get("/privacy", response_class=HTMLResponse)
async def privacy():
    body = f"""<html><head><title>Privacy — {BRAND}</title><link rel='stylesheet' href='/static/style.css'></head>
    <body><main class='container narrow prose' style='padding:60px 0'><h1>Privacy Policy</h1>
    <p>{BRAND} processes uploaded QR images in memory solely to decode, repair and regenerate the QR code. Uploaded images are not stored, sold or shared. We do not require an account for the free tool.</p>
    <p>If the local deterministic engine cannot recover a code and the optional agentic fallback is enabled, the image may be sent to DeepInfra for analysis by the DeepSeek model. That processing is used only to attempt recovery; we do not store the image or use it for training. When the fallback runs, the result indicates it.</p>
    <p>If you create an account or purchase a plan, billing is handled by our payment processor and we store only the minimum account information needed to provide the service.</p>
    <p><a href='/'>← Back to {BRAND}</a></p></main></body></html>"""
    return HTMLResponse(body)


@app.get("/terms", response_class=HTMLResponse)
async def terms():
    body = f"""<html><head><title>Terms — {BRAND}</title><link rel='stylesheet' href='/static/style.css'></head>
    <body><main class='container narrow prose' style='padding:60px 0'><h1>Terms of Service</h1>
    <p>{BRAND} is provided as-is. QR recovery succeeds only when sufficient QR structure and error-correction capacity remain; we do not guarantee recovery of every damaged code. You are responsible for having the right to access the data encoded in images you upload.</p>
    <p>QR Code is a registered trademark of DENSO WAVE INCORPORATED. {BRAND} is not affiliated with or endorsed by DENSO WAVE.</p>
    <p><a href='/'>← Back to {BRAND}</a></p></main></body></html>"""
    return HTMLResponse(body)


@app.get("/api-docs", response_class=HTMLResponse)
async def api_docs():
    body = f"""<html><head><title>API — {BRAND}</title><link rel='stylesheet' href='/static/style.css'></head>
    <body><main class='container narrow prose' style='padding:60px 0'><h1>{BRAND} API</h1>
    <p>POST <code>/api/fix</code> (multipart form field <code>file</code>) returns JSON with recovered text, QR format and base64 PNG/SVG outputs.</p>
    <p>POST <code>/api/decode</code> returns decoded metadata only. POST <code>/api/regenerate</code> with JSON <code>{{"text": "...", "version": 7, "ec": "M", "mask": 6}}</code> returns a fresh QR.</p>
    <p>Example: <code>curl -F file=@qr.jpg {SITE_URL.rstrip('/')}/api/fix</code></p>
    <p><a href='/'>← Back to {BRAND}</a></p></main></body></html>"""
    return HTMLResponse(body)


@app.get("/robots.txt", response_class=PlainTextResponse)
async def robots():
    return f"User-agent: *\nAllow: /\nSitemap: {SITE_URL.rstrip('/')}/sitemap.xml\n"


@app.get("/sitemap.xml")
async def sitemap():
    urls = []
    for p in PAGES:
        urls.append(f"<url><loc>{SITE_URL.rstrip('/')}{p}</loc><changefreq>weekly</changefreq><priority>{'1.0' if p == '/' else '0.8'}</priority></url>")
    xml = '<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' + "".join(urls) + "</urlset>"
    return Response(content=xml, media_type="application/xml")


@app.get("/llms.txt", response_class=PlainTextResponse)
async def llms():
    lines = [f"# {BRAND}", "", "> AI QR fixer: decode, pixel-wise repair and format-preserving regeneration of damaged QR codes.", ""]
    for p, page in PAGES.items():
        lines.append(f"- [{page['h1']}]({SITE_URL.rstrip('/')}{p}): {page['meta_description']}")
    return "\n".join(lines) + "\n"


@app.get("/api/health")
async def health():
    model = get_ai_model()
    return {"ok": True, "brand": BRAND, "ai_model": model is not None,
            "model_path": str(MODEL_PATH) if MODEL_PATH.exists() else None,
            "agent_fallback": _agent_enabled(), "agent_model": AGENT_MODEL, "version": "0.2.0"}


def _decode_upload(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not read image. Please upload PNG, JPG or WEBP.")
    return img


def _b64_png(img) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("png encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")



def _agent_enabled():
    if AGENT_FALLBACK.lower() in ("0", "false", "no", "off"):
        return False
    if AGENT_FALLBACK.lower() in ("1", "true", "yes", "on"):
        return True
    try:
        from qrfix.agent import _load_api_key
        _load_api_key()
        return True
    except Exception:
        return False


def _agent_fallback_fix(img, data: bytes, det_res):
    """Run the DeepSeek agentic fallback on uploaded image bytes; return API dict or None."""
    import tempfile, shutil
    from qrfix.agent import AgenticQRFixer
    from qrfix.geometry import homography_from_corners
    from qrfix import qrspec
    tmpdir = tempfile.mkdtemp(prefix="qrfix_upload_")
    tmp_path = os.path.join(tmpdir, "upload.jpg")
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
        diag = {"deterministic_ok": False, "det_method": det_res.method,
                "det_version": det_res.version, "det_ec": det_res.ec, "det_mask": det_res.mask,
                "det_fixed_score": round(float(det_res.fixed_score or 0), 3),
                "det_elapsed": round(float(det_res.elapsed or 0), 2)}
        agent = AgenticQRFixer(model=AGENT_MODEL, max_steps=AGENT_MAX_STEPS, time_budget=AGENT_TIME_BUDGET)
        out = agent.solve(tmp_path, diagnostics=diag, max_steps=AGENT_MAX_STEPS)
        if not out.get("ok") or not out.get("text"):
            return None
        text = out["text"]
        version = out.get("version"); ec = out.get("ec"); mask = out.get("mask"); corners = out.get("corners")
        # Fresh QR: use recovered format if valid, else auto
        try:
            if version and ec and mask is not None:
                fresh_img, fresh_meta = fresh_qr_image(text, version=int(version), ec=str(ec), mask=int(mask), box_size=12, border=4)
                fresh_svg = fresh_qr_svg(text, version=int(version), ec=str(ec), mask=int(mask), border=4)
            else:
                fresh_img, fresh_meta = fresh_qr_image(text, version=None, ec="Q", mask=None, box_size=12, border=4)
                fresh_svg = fresh_qr_svg(text, version=None, ec="Q", mask=None, border=4)
        except Exception:
            fresh_img, fresh_meta = fresh_qr_image(text, version=None, ec="Q", mask=None, box_size=12, border=4)
            fresh_svg = fresh_qr_svg(text, version=None, ec="Q", mask=None, border=4)
        fresh_bgr = cv2.cvtColor(np.array(fresh_img), cv2.COLOR_RGB2BGR)
        repaired_b64 = None; clean_b64 = None
        # If the agent provided geometry + format, also produce pixel-wise repair and clean crop
        if corners and version and ec and mask is not None:
            try:
                from qrfix.decoder import DecodeResult
                N = 17 + 4 * int(version)
                H = homography_from_corners(np.float32(corners), N)
                mat = qrspec.matrix_from_text(text, int(version), str(ec), int(mask), optimize=0)
                fake = DecodeResult(ok=True, text=text, version=int(version), N=N, ec=str(ec), mask=int(mask),
                                    matrix=mat, H=H, corners=np.float32(corners), method="agentic")
                repaired_b64 = _b64_png(repair_image(img, fake))
                clean_b64 = _b64_png(make_clean_crop(img, fake))
            except Exception:
                repaired_b64 = None; clean_b64 = None
        return {"ok": True, "text": text, "version": fresh_meta["version"], "ec": fresh_meta["ec"],
                "mask": fresh_meta["mask"], "method": "agentic(deepseek)", "agent_steps": out.get("steps"),
                "agent_cost": out.get("cost"), "agent_evidence": out.get("evidence", ""),
                "agent_recovered_format": bool(version and ec and mask is not None),
                "elapsed": out.get("elapsed"), "ai_used": True, "fresh_meta": fresh_meta,
                "repaired_png": repaired_b64, "clean_qr_png": clean_b64,
                "fresh_png": _b64_png(fresh_bgr), "fresh_svg": fresh_svg}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@app.post("/api/fix")
async def api_fix(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse({"ok": False, "error": "Image too large (max 12 MB)."}, status_code=413)
    img = _decode_upload(data)
    t0 = time.time()
    model = get_ai_model()
    res = decode_image(img, ai_model=model, use_zxing=True, time_budget=20.0)
    elapsed = time.time() - t0
    if not res.ok:
        # Agentic AI fallback: DeepSeek + tools + script sandbox
        if _agent_enabled():
            try:
                agent_res = _agent_fallback_fix(img, data, res)
                if agent_res is not None:
                    return agent_res
            except Exception as e:
                print("agent fallback error:", e)
        return JSONResponse({"ok": False, "error": "Could not decode this QR code. Try cropping closer, reducing glare, or uploading a sharper image.", "elapsed": elapsed, "agent_tried": _agent_enabled()}, status_code=422)
    repaired = repair_image(img, res)
    clean = make_clean_crop(img, res)
    fresh_img, fresh_meta = fresh_qr_image(res.text, version=res.version, ec=res.ec, mask=res.mask, box_size=12, border=4)
    fresh_bgr = cv2.cvtColor(np.array(fresh_img), cv2.COLOR_RGB2BGR)
    fresh_svg = fresh_qr_svg(res.text, version=res.version, ec=res.ec, mask=res.mask, border=4)
    return {
        "ok": True,
        "text": res.text,
        "version": res.version,
        "ec": res.ec,
        "mask": res.mask,
        "method": res.method,
        "used": res.used,
        "redundancy": res.redundancy,
        "elapsed": elapsed,
        "ai_used": model is not None,
        "fresh_meta": fresh_meta,
        "repaired_png": _b64_png(repaired),
        "clean_qr_png": _b64_png(clean),
        "fresh_png": _b64_png(fresh_bgr),
        "fresh_svg": fresh_svg,
    }


@app.post("/api/decode")
async def api_decode(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse({"ok": False, "error": "Image too large (max 12 MB)."}, status_code=413)
    img = _decode_upload(data)
    res = decode_image(img, ai_model=get_ai_model(), use_zxing=True, time_budget=20.0)
    return {"ok": res.ok, "text": res.text, "version": res.version, "ec": res.ec, "mask": res.mask,
            "method": res.method, "elapsed": res.elapsed, "fixed_score": res.fixed_score}


@app.post("/api/repair")
async def api_repair(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse({"ok": False, "error": "Image too large (max 12 MB)."}, status_code=413)
    img = _decode_upload(data)
    res = decode_image(img, ai_model=get_ai_model(), use_zxing=True, time_budget=20.0)
    if not res.ok:
        return JSONResponse({"ok": False, "error": "Could not decode this QR code."}, status_code=422)
    repaired = repair_image(img, res)
    return {"ok": True, "text": res.text, "version": res.version, "ec": res.ec, "mask": res.mask,
            "repaired_png": _b64_png(repaired)}


@app.post("/api/regenerate")
async def api_regenerate(payload: dict):
    text = payload.get("text", "")
    if not text:
        raise HTTPException(status_code=400, detail="text required")
    version = payload.get("version")
    ec = payload.get("ec", "Q")
    mask = payload.get("mask")
    box_size = int(payload.get("box_size", 12))
    fmt = payload.get("format", "png")
    try:
        if fmt == "svg":
            svg = fresh_qr_svg(text, version=version, ec=ec, mask=mask)
            return Response(content=svg, media_type="image/svg+xml")
        pil, meta = fresh_qr_image(text, version=version, ec=ec, mask=mask, box_size=box_size)
        buf = io.BytesIO(); pil.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png", headers={"X-QR-Meta": json.dumps(meta)})
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
