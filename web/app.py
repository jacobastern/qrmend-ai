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
    "det_note": "module classifier + multi-variant ZXing sweep + flatten/redraw + RS erasures",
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
                print("module classifier load failed:", e)
    return _AI_MODEL


DAMAGE_TYPES = [
    "Scratched", "Torn corner", "Faded / worn", "Stained", "Blurry / out of focus", "Motion blur",
    "Glare / reflection", "Low contrast", "Creased / folded", "Covered / occluded", "Ink spread / specks",
    "Wet / smudged", "Printed on curved labels", "Low-resolution photos",
]

FAQS = [
    {"q": "Can a damaged QR code be recovered?",
     "a": "QR codes contain Reed–Solomon error-correction codewords. Standard scanners can correct roughly 7–30% of codewords depending on the error-correction level. QR Angel samples each module, marks unreliable codewords as erasures, decodes with Reed–Solomon errors and erasures, and validates the resulting bitstream, padding and format."},
    {"q": "Is the tool free to use?",
     "a": "Yes. Decoding, previews and downloads are free during launch, and no account is required. Pro and API plans are listed on the pricing page."},
    {"q": "What is the difference between QR code repair and fresh regeneration?",
     "a": "Pixel-wise repair edits the original photo in place: only the QR modules are repainted using the decoded matrix and local ink and paper colours, preserving lighting, background and label. Fresh regeneration builds a new clean QR code using the same version, error-correction level and mask pattern as the original."},
    {"q": "Do you store uploaded images?",
     "a": "No. Images are processed in memory for decoding, repair and regeneration and are not stored. If local decoding fails and the optional server-side fallback is enabled, the image is sent to DeepInfra for processing with DeepSeek V4.1 Flash; responses indicate when the fallback ran."},
    {"q": "How does QR Angel compare with other QR recovery tools?",
     "a": "QR Angel runs a local deterministic pipeline: a multi-variant ZXing sweep, EAN-style preprocessing and flatten/redraw, a trained module classifier, Reed–Solomon errors and erasures, and tiny-QR fine-region crops. The 553-image benchmark and third-party comparisons are published on the benchmarks page, including 3 non-matching payloads on multi-QR and binary-text images."},
    {"q": "How are results validated?",
     "a": "Every candidate must pass QR bitstream parsing, padding checks, format consistency and matrix validation. If a code cannot be recovered within its error-correction capacity, the tool returns an error instead of an unverified payload."},
    {"q": "What kinds of damage are supported?",
     "a": "Scratches, scuffs, tears, missing corners, stains, fading, glare, blur, low contrast, creases, ink specks, partial occlusion and wear, provided enough QR structure and error-correction capacity remains."},
    {"q": "Which QR formats are supported?",
     "a": "Standard QR Code Model 2 symbols across versions 1–40, all four error-correction levels (L, M, Q, H) and all eight mask patterns, including colour-inverted codes."},
]

BASE_FAQS = FAQS


def base_jsonld(page_url, faqs=None):
    data = [
        {"@context": "https://schema.org", "@type": "SoftwareApplication",
         "name": BRAND, "applicationCategory": "UtilitiesApplication",
         "operatingSystem": "Web, iOS, Android",
         "description": "Web tool that decodes damaged QR codes, repairs the original photo pixel by pixel, and regenerates a fresh QR in the same format.",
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
        "title": "QR Angel — Damaged QR Code Recovery and Repair",
        "meta_description": "Decode damaged QR codes, repair the original photo pixel by pixel, and generate a fresh QR with the same version, error-correction level and mask. Free to try; no account required.",
        "h1": "Damaged QR code recovery",
        "eyebrow": "Web tool · 553-image benchmark",
        "subhead": "Decodes damaged, scratched, faded, glared or blurry QR codes, repairs the original photo pixel by pixel, and generates a fresh QR in the same format.",
        "points": [
            f"{BENCH['det_correct']}/{BENCH['n']} ({BENCH['det_rate']}) deterministic recovery on the 553-image benchmark; {BENCH['comb_correct']}/{BENCH['n']} ({BENCH['comb_rate']}) with optional fallback",
            "Local pipeline: ZXing variants, EAN-style flatten/redraw, trained module classifier, Reed–Solomon errors and erasures",
            "Outputs: recovered payload, pixel-wise repaired photo, clean QR crop, fresh same-format QR (PNG and SVG)",
            f"Validation: bitstream, padding, format and matrix checks; 0 corrupt decodes; {BENCH.get('det_mismatch', 0)} non-matching multi-QR/binary payloads",
        ],
        "content_blocks": [
            {"type": "h2", "text": "How to use the tool"},
            {"type": "steps", "items": [
                "Upload a photo of the damaged QR code: scratched sticker, torn label, faded receipt, glare or blur.",
                "The decoder runs a multi-variant ZXing sweep, EAN-style preprocessing, grid sampling and Reed–Solomon errors/erasures decoding, with a trained module classifier for damaged modules.",
                "Download the pixel-wise repaired photo, a clean QR crop, or a fresh same-format QR as PNG or SVG.",
            ]},
            {"type": "h2", "text": "How the decoder works"},
            {"type": "p", "text": "The local pipeline combines ZXing variants (legacy, EAN-style cleaned and full-size variants, Richardson–Lucy deblur), an EAN-style custom finder and flatten/redraw grid solver, a gradient-boosted module classifier, Reed–Solomon errors and erasures decoding, and fine-region crops for small QR codes. Every accepted payload passes bitstream parsing, padding checks, format consistency and matrix validation. An optional server-side fallback (DeepSeek V4.1 Flash via DeepInfra) runs only when local decoding fails and is enabled."},
        ],
    },
    "/fix-qr-code": {
        "slug": "fix-qr-code", "show_tool": True,
        "title": "Fix a QR Code Online — QR Angel",
        "meta_description": "Fix a damaged, scratched, torn, blurry or faded QR code online. Recover the payload, repair the photo pixel by pixel, and download a fresh same-format QR.",
        "h1": "Fix a QR code online",
        "eyebrow": "QR code repair tool",
        "subhead": "Upload a QR code photo that will not scan to recover the content, repair the damaged pixels, and generate a clean QR code in the same format.",
        "points": ["Works on photos and screenshots", "No account required", "PNG, clean crop and SVG downloads"],
        "content_blocks": [
            {"type": "h2", "text": "How to fix a QR code that will not scan"},
            {"type": "steps", "items": [
                "Crop close to the QR code if it is small in the photo.",
                "Reduce glare if possible; the decoder also handles moderate glare.",
                "Upload the image, check the recovered text, then download the repaired photo or a fresh QR.",
            ]},
            {"type": "h2", "text": "Why QR codes stop scanning"},
            {"type": "p", "text": "QR codes rely on Reed–Solomon error correction. Scratches, fading, tears, stains, blur and low contrast consume that redundancy. When damage exceeds the correction capacity, standard phone scanners fail; the data can still be recovered by sampling the grid, identifying unreliable codewords and treating them as erasures."},
            {"type": "h2", "text": "Supported surfaces"},
            {"type": "p", "text": "Stickers, product packaging, restaurant tables, event tickets, shipping labels, receipts, business cards, equipment tags and printed signs are supported when the QR code is visible in the photo."},
        ],
        "faqs": [
            {"q": "How do I fix a QR code that will not scan?", "a": "Upload a clear, close-up photo of the damaged QR code. The tool recovers the encoded content, repairs the modules pixel by pixel and generates a fresh QR code in the same format."},
            {"q": "Is it free to fix a QR code?", "a": "Yes. Decoding, previews and downloads are free during launch. Pro and API plans are listed on the pricing page."},
        ] + FAQS[2:],
    },
    "/qr-code-repair": {
        "slug": "qr-code-repair", "show_tool": True,
        "title": "QR Code Repair — Pixel-Wise Repair | QR Angel",
        "meta_description": "Repair scratched, torn, stained, faded or blurry QR codes by editing the original photo module by module and regenerating a fresh QR in the same format.",
        "h1": "QR code repair",
        "eyebrow": "Pixel-wise repair",
        "subhead": "Repairs damaged QR codes in the original image. QR modules are identified and repainted using local ink and paper colours, keeping the sticker, lighting and background intact.",
        "points": ["Pixel-wise repair, not a global contrast filter", "Preserves lighting, paper and background", "Exports repaired photo, clean QR and SVG"],
        "content_blocks": [
            {"type": "h2", "text": "What QR code repair means"},
            {"type": "p", "text": "There are two repair paths. The first recovers the payload and generates a new code. The second, pixel-wise repair, edits the original photo so every module matches the recovered matrix while preserving the lighting, paper tint and surrounding label. QR Angel provides both."},
            {"type": "h2", "text": "Repair of scratches, tears and wear"},
            {"type": "ul", "items": [
                "Scratched or scuffed QR stickers: light and dark scratch lines are repaired module by module.",
                "Worn or faded corners: faded modules are restored using local paper and ink colour estimates.",
                "Stains, specks and smudges: cleaned using the decoded matrix.",
                "Blur and low contrast: recovered using multi-feature module sampling and a trained module classifier.",
            ]},
            {"type": "h2", "text": "Repair vs regeneration"},
            {"type": "p", "text": "Pixel-wise repair preserves the original label or photo. Fresh regeneration produces a clean, print-ready QR code using the same version, error-correction level and mask pattern as the damaged original."},
        ],
        "faqs": FAQS,
    },
    "/qr-code-recovery": {
        "slug": "qr-code-recovery", "show_tool": True,
        "title": "QR Code Recovery — Recover Data from Damaged QR Codes | QR Angel",
        "meta_description": "Recover data from damaged, blurry, faded or partially destroyed QR codes using module classification and Reed–Solomon erasure decoding.",
        "h1": "QR code recovery",
        "eyebrow": "Recover data from damaged codes",
        "subhead": "Recovers the data in a damaged QR code when standard scanners fail, using module probabilities, error/erasure decoding and bitstream validation.",
        "points": ["Recovers links, Wi-Fi credentials, vCards and text", "Handles wear and partial occlusion", "Reports version, EC level and mask used"],
        "content_blocks": [
            {"type": "h2", "text": "Recovering data from a damaged QR code"},
            {"type": "p", "text": "QR codes use Reed–Solomon codewords spread across blocks. A damaged module can flip a bit; enough flipped codewords cause the block to fail. Recovery estimates confidence for each module, tries multiple sampling methods, and erases the least reliable codewords so Reed–Solomon decoding can solve for the missing values."},
            {"type": "h2", "text": "Verification against false recoveries"},
            {"type": "p", "text": "Every candidate must pass bitstream parsing, QR padding checks, text validity and format/version consistency. A result is accepted only when these checks pass."},
            {"type": "h2", "text": "Common recovery cases"},
            {"type": "ul", "items": [
                "Recover the URL from a worn product QR sticker.",
                "Recover Wi-Fi credentials from a faded label.",
                "Recover a ticket or invoice link from a torn printout.",
                "Recover a vCard or serial number from a scuffed equipment tag.",
            ]},
        ],
        "faqs": FAQS,
    },
    "/ai-qr-fixer": {
        "slug": "ai-qr-fixer", "show_tool": True,
        "title": "QR Code Fixer — Module Classifier and Reed–Solomon Recovery | QR Angel",
        "meta_description": "QR code fixer combining a trained module classifier, Reed–Solomon erasure decoding, pixel-wise image repair and format-preserving QR regeneration.",
        "h1": "QR code fixer",
        "eyebrow": "Technical overview",
        "subhead": "The decoder combines a trained module classifier with QR error-correction decoding and pixel-level image repair.",
        "points": ["Gradient-boosted module classifier", "Multi-feature sampling and erasure decoding", "Pixel-wise repair and format-preserving regeneration"],
        "content_blocks": [
            {"type": "h2", "text": "Module classifier"},
            {"type": "p", "text": "A gradient-boosted classifier is trained on synthetic damaged QR codes covering scratches, tears, stains, wear, blur, glare and print defects. For each module it uses intensity percentiles, texture and gradient cues, local illumination and scratch indicators to estimate the probability that the module is dark and the uncertainty of that estimate."},
            {"type": "h2", "text": "Decoder"},
            {"type": "p", "text": "Classifier outputs feed a QR-spec decoder that identifies version, EC level and mask, then decodes each Reed–Solomon block using errors and erasures. Uncertain modules are erased first, increasing the correction capacity compared with hard-decision scanning."},
            {"type": "h2", "text": "Outputs"},
            {"type": "ul", "items": [
                "Recovered content: text, URL, Wi-Fi configuration or vCard.",
                "Pixel-wise repaired image: the original photo edited in place with the QR modules restored.",
                "Fresh QR code: PNG and SVG using the same version, EC level and mask as the original.",
            ]},
        ],
        "faqs": FAQS,
    },
    "/benchmarks": {
        "slug": "benchmarks", "show_tool": False,
        "title": "Benchmark Results — QR Angel, EAN Check, Dynamsoft, qrfixer & Fuzana",
        "meta_description": "Results for QR Angel on 553 real damaged QR codes: deterministic and fallback recovery, 0 corrupt decodes, and comparison with EAN Check, Dynamsoft, qrfixer and Fuzana.",
        "h1": "Benchmark results",
        "eyebrow": "553 real QR photos · 18s budget · reproducible",
        "subhead": "Results on the same 553 real photos that fail ZXing-C++ and OpenCV, with methodology, overlap analysis and third-party comparisons.",
        "points": [
            f"{BENCH['n']} photos that fail ZXing-C++ and OpenCV",
            f"{BENCH['det_correct']}/{BENCH['n']} ({BENCH['det_rate']}) deterministic; {BENCH['comb_correct']}/{BENCH['n']} ({BENCH['comb_rate']}) with optional fallback",
            f"0 corrupt decodes; {BENCH.get('det_mismatch', 0)} non-matching multi-QR/binary payloads",
            "Comparisons: EAN Check, Dynamsoft, qrfixer.com and Fuzana",
        ],
        "content_blocks": [
            {"type": "h2", "text": "Results"},
            {"type": "ul", "items": [
                f"QR Angel deterministic engine (ZXing sweep with EAN variants + EAN custom finder/flatten/redraw + module classifier + RS erasures + tiny-QR fine regions): {BENCH['det_correct']}/{BENCH['n']} ({BENCH['det_rate']}), 0 corrupt decodes, {BENCH['det_latency']}s median; {BENCH.get('det_mismatch', 0)} non-matching multi-QR/binary payloads.",
                f"QR Angel with optional DeepSeek fallback: {BENCH['comb_correct']}/{BENCH['n']} ({BENCH['comb_rate']}), 0 corrupt decodes; {BENCH['comb_note']}.",
                f"EAN Check: {BENCH['ean_correct']}/{BENCH['n']} ({BENCH['ean_rate']}) with {BENCH['ean_mismatch']} non-matching payloads. After reverse engineering, the pipeline was clean-room ported (preprocessing, custom finder, flatten/redraw, RS erasures); 83/83 EAN-only cases are now recovered deterministically.",
                f"Dynamsoft Barcode Reader (trial SDK): {BENCH['dyn_correct']}/{BENCH['n']} ({BENCH['dyn_rate']}) with {BENCH['dyn_mismatch']} non-matching payloads; qrfixer.com: {BENCH['qrf_correct']}/{BENCH['n']} ({BENCH['qrf_rate']}) with {BENCH['qrf_timeouts']} 30s timeouts.",
                "Fuzana free tool: 20/40 claimed decodes on a stratified sample; 12/12 verifiable URL truths matched; 8 hashed payloads masked and unverifiable.",
                "Single-call vision models: Qwen3-VL-30B 3 correct / 158 false; Qwen3-VL-235B 2 correct / 66 false.",
            ]},
            {"type": "h2", "text": "Validation rules"},
            {"type": "p", "text": "A result is accepted only when QR bitstream parsing, padding checks, format consistency and matrix verification pass. The dataset, third-party comparisons, overlap analysis and failure cases are published."},
            {"type": "h2", "text": "EAN Check reverse engineering and overlap"},
            {"type": "p", "text": "EAN Check’s public client pipeline uses ZXing-C++ 3.1.5 WASM with rotate/invert/downscale/denoise, a 13-variant restoration sweep (unsharp, illumination flattening, Richardson–Lucy deblur, 2× upscale, thresholds), jsQR as a second reader, flatten-and-redraw of fixed patterns, and a custom QR reader with Reed–Solomon errors and erasures under an 18s worker budget. The pipeline was clean-room ported into QR Angel: preprocessing helpers, finder detection and edge-fitted homography with all-origin triples, the grid solver with RS errors and erasures and bitstream validation, the flatten/redraw sampler and classifier, the er finder-square/quad detector, and tiny-QR fine-region fallbacks. " + BENCH.get('overlap_text', '')},
            {"type": "h2", "text": "Limits"},
            {"type": "p", "text": "If too many codewords are destroyed, the code is cropped below the structure, or blur is wider than a module, no tool can recover the payload. For best results: fill the frame, keep the code straight with its white border, tap to focus, avoid flash glare, and send the original file rather than a compressed thumbnail."},
        ],
        "faqs": FAQS,
    },
    "/pricing": {
        "slug": "pricing", "show_tool": False,
        "title": "Pricing — QR Angel",
        "meta_description": "QR Angel is free during launch: recover damaged QR codes, repair the original photo pixel by pixel and download a fresh same-format QR. Pro and API plans are planned.",
        "h1": "Pricing",
        "eyebrow": "Plans",
        "subhead": "The tool is free during launch: payload recovery, pixel-wise repair, clean QR crop and fresh same-format QR. Pro and API plans are planned.",
        "points": ["No account required", "Free during launch", "Validated payloads only"],
        "content_blocks": [],
        "faqs": [
            {"q": "Do failed decodes cost credits?", "a": "No. The tool is free during launch, and failed decodes are not charged."},
            {"q": "Can I use the repaired QR code commercially?", "a": "Pro and Business plans will include commercial use of repaired images and regenerated QR codes."},
            {"q": "Do you offer an API?", "a": "API access is planned. Contact hello@qr-angel.net for early access, batch needs or white-label licensing."},
        ],
    },
    "/blog/how-to-fix-damaged-qr-code": {
        "slug": "guide", "show_tool": True,
        "title": "How to Fix a Damaged QR Code (2026 Guide) | QR Angel",
        "meta_description": "A 2026 guide to fixing damaged QR codes: why scanners fail, what error correction can and cannot do, and how to repair or recover scratched, torn, faded and blurry QR codes.",
        "h1": "How to fix a damaged QR code",
        "eyebrow": "Guide · Updated 2026",
        "subhead": "How QR code repair and recovery work, and how to recover data when a code will not scan.",
        "points": ["Why standard scanners fail", "When repair works and when it does not", "Step-by-step recovery"],
        "content_blocks": [
            {"type": "h2", "text": "Why a damaged QR code stops scanning"},
            {"type": "p", "text": "A QR code is a grid of black and white modules that encode data plus Reed–Solomon error-correction codewords. The error-correction level (L, M, Q or H) determines how much damage the code can tolerate: roughly 7%, 15%, 25% or 30% of codewords. Damage is counted per codeword, not per module, so a few scratches crossing many modules can exceed the limit quickly."},
            {"type": "h2", "text": "Why contrast tools do not work"},
            {"type": "p", "text": "Contrast and threshold filters can help with simple fading, but they treat the image globally. Scratches, stains and glare change pixels locally; a global threshold either erases faint black modules or turns stained paper into false black modules. Repair requires the QR structure, per-module sampling and error-correction decoding."},
            {"type": "h2", "text": "Step-by-step: fix a damaged QR code"},
            {"type": "steps", "items": [
                "Take the clearest photo available: fill the frame with the QR code, keep it reasonably straight, and avoid extreme blur.",
                "Upload the image to the QR Angel tool above.",
                "Check the recovered content. If it is a URL, open it to verify.",
                "Download the pixel-wise repaired photo, a clean QR crop, or a fresh QR code (PNG/SVG) in the same format.",
            ]},
            {"type": "h2", "text": "Repair vs regenerate"},
            {"type": "p", "text": "Use pixel-wise repair to keep the original photo, sticker or label while making it scannable. Use fresh regeneration when reprinting the QR code or when a clean, high-contrast image is needed. The fresh code keeps the original version, error-correction level and mask pattern."},
            {"type": "h2", "text": "When recovery is not possible"},
            {"type": "p", "text": "If too many codewords are destroyed or the QR code is cropped so heavily that the finder patterns and structure are gone, recovery cannot be guaranteed. In those cases, contact the issuer or use the original link if available. The tool returns an error when it cannot decode a code rather than returning an unverified result."},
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
    <p>If the local deterministic engine cannot recover a code and the optional server-side fallback is enabled, the image may be sent to DeepInfra for processing with DeepSeek V4.1 Flash. That processing is used only to attempt recovery; we do not store the image or use it for training. When the fallback runs, the result indicates it.</p>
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
    lines = [f"# {BRAND}", "", "> Decode, pixel-wise repair and format-preserving regeneration of damaged QR codes.", ""]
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
    """Run the optional DeepSeek fallback on uploaded image bytes; return API dict or None."""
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
                                    matrix=mat, H=H, corners=np.float32(corners), method="fallback")
                repaired_b64 = _b64_png(repair_image(img, fake))
                clean_b64 = _b64_png(make_clean_crop(img, fake))
            except Exception:
                repaired_b64 = None; clean_b64 = None
        return {"ok": True, "text": text, "version": fresh_meta["version"], "ec": fresh_meta["ec"],
                "mask": fresh_meta["mask"], "method": "fallback(deepseek)", "agent_steps": out.get("steps"),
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
        # Optional server-side fallback: DeepSeek + tools + script sandbox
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
