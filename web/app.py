"""FastAPI web app + JSON API for QR Angel (qrfix)."""
from __future__ import annotations

import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")

import base64
import hashlib
import io
import json
import os
import sys
import time
import uuid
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
OPTIN_DIR = Path(os.environ.get("QR_OPTIN_DIR", str(ROOT / "data" / "optin")))
MAX_UPLOAD_BYTES = 12 * 1024 * 1024


def _load_web_json(name: str, default):
    try:
        return json.loads((ROOT / "web" / name).read_text())
    except Exception:
        return default


BENCH = _load_web_json("benchmark_stats.json", {
    "n": 553,
    "best_correct": 529, "best_rate": "95.7%", "best_latency": "5.0", "best_mismatch": 3,
    "best_note": "AI module classifier + multi-variant ZXing sweep + EAN-style flatten/redraw + RS errors/erasures + AI fallback agent; 3 non-matching multi-QR/binary-text payloads",
    "ean_correct": 471, "ean_rate": "85.2%", "ean_mismatch": 18, "ean_latency": "5.46",
    "ean_note": "client-side ZXing WASM + jsQR + custom RS erasure decoder, 18s worker budget",
    "dyn_correct": 316, "dyn_rate": "57.1%", "dyn_mismatch": 21, "dyn_latency": "0.37",
    "dyn_note": "local commercial SDK, default preset, trial license",
    "qrf_correct": 250, "qrf_rate": "45.2%", "qrf_mismatch": 23, "qrf_latency": "30.00", "qrf_timeouts": 276,
    "qrf_note": "automatic mode, 30s cap, no manual grid placement",
    "fuzana_claimed": 20, "fuzana_note": "20/40 claimed decodes; 12/12 verifiable URLs matched; 8 masked hashes unverifiable",
    "independent_note": "393/416 (94.5%) on independent labeled sources (excluding Roboflow self-labeled)",
    "overlap_text": "EAN Check misses 82 of 553 images; QR Angel catches 58 of them. EAN Check catches 0 of QR Angel's 24 misses. Union EAN + QR Angel = 529/553 (95.7%); both miss 24; adding Dynamsoft lifts the union to 532/553 (96.2%).",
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
    {"q": "How is QR Angel different from a traditional QR scanner?",
     "a": "Traditional scanners apply a filter or threshold to the whole image and make a hard decision for every module, so they fail once damage exceeds Reed–Solomon correction capacity. QR Angel uses an AI module classifier to score damaged modules, passes uncertain codewords to Reed–Solomon as erasures, and uses an AI fallback agent when local recovery fails. It also repairs the original photo and regenerates a fresh QR in the same format."},
    {"q": "What does the AI do?",
     "a": "The AI module classifier is trained on synthetic damaged QR codes covering scratches, tears, stains, wear, blur, glare and print defects. It scores each module from intensity, texture, gradient, scratch and illumination cues and flags unreliable codewords for erasure decoding. When local recovery fails, the AI fallback agent works in a sandbox with crop, rotate, upscale and threshold tools under the same payload validation."},
    {"q": "Can a damaged QR code be recovered?",
     "a": "Yes, when enough QR structure and Reed–Solomon error-correction capacity remain. QR Angel recovered 529 of 553 real damaged QR photos that fail ZXing-C++ and OpenCV, with 0 corrupt decodes and 3 non-matching payloads on multi-QR or binary-text images."},
    {"q": "Is the tool free to use?",
     "a": "Yes. Decoding, previews and downloads are free during launch, and no account is required. Pro and API plans are listed on the pricing page."},
    {"q": "What is the difference between QR code repair and fresh regeneration?",
     "a": "Pixel-wise repair edits the original photo in place: only the QR modules are repainted using the decoded matrix and local ink and paper colours, preserving lighting, background and label. Fresh regeneration builds a clean QR code using the same version, error-correction level and mask pattern as the original."},
    {"q": "Do you store uploaded images?",
     "a": "No, unless you tick the optional “Allow QR Angel to use this image to improve the service” checkbox. By default images are processed in memory for decoding, repair and regeneration and are not stored. If local decoding fails and the AI fallback is enabled, the image is sent to DeepInfra for processing with DeepSeek V4.1 Flash; responses indicate when the fallback ran."},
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
         "operatingSystem": "Web, Android",
         "description": "AI-powered QR code recovery service that decodes damaged QR codes, repairs the original photo pixel by pixel, and regenerates a fresh QR in the same format.",
         "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
         "url": page_url},
    ]
    if faqs:
        data.append({"@context": "https://schema.org", "@type": "FAQPage",
                     "mainEntity": [{"@type": "Question", "name": f["q"],
                                     "acceptedAnswer": {"@type": "Answer", "text": f["a"]}} for f in faqs]})
    return json.dumps(data)


PAGES = {
    "/": {
        "slug": "home", "show_tool": True,
        "title": "QR Angel — The Best QR Code Recovery Service Online | AI QR Repair",
        "meta_description": f"The best QR code recovery service on the internet. QR Angel recovered {BENCH['best_correct']} of {BENCH['n']} damaged QR photos that fail ZXing-C++ and OpenCV, with AI module classification, Reed–Solomon erasures and an AI fallback agent.",
        "h1": "The best QR code recovery on the internet.",
        "eyebrow": "AI QR recovery",
        "subhead": f"{BENCH['best_correct']} of {BENCH['n']} damaged QR photos recovered — images ZXing-C++ and OpenCV reject. AI module classification, Reed–Solomon erasures and a sandboxed AI fallback agent recover the payload, then repair the photo and regenerate the QR in its original format.",
        "points": [
            f"QR Angel recovered {BENCH['best_correct']}/{BENCH['n']} ({BENCH['best_rate']}) damaged QR photos that fail ZXing-C++ and OpenCV, with 0 corrupt decodes",
            "AI module classifier and AI fallback agent for codes traditional tools cannot read",
            "Outputs: validated payload, pixel-wise repaired photo, clean QR crop, fresh same-format QR (PNG and SVG)",
        ],
        "content_blocks": [],
    },
    "/fix-qr-code": {
        "slug": "fix-qr-code", "show_tool": True,
        "title": "Fix a Damaged QR Code Online — AI Recovery | QR Angel",
        "meta_description": "Fix a damaged, scratched, torn, blurry or faded QR code online with AI-assisted recovery. Recover the payload, repair the photo pixel by pixel, and download a fresh same-format QR.",
        "h1": "Fix a QR code online",
        "eyebrow": "AI QR recovery",
        "subhead": "Upload a QR code photo that will not scan. QR Angel uses an AI module classifier, Reed–Solomon erasures and an AI fallback agent to recover the payload, repair the photo and generate a clean QR in the same format.",
        "points": [
            f"Recovered {BENCH['best_correct']}/{BENCH['n']} damaged QR photos in the 553-image benchmark",
            "AI module classifier + AI fallback agent for codes traditional scanners reject",
            "Validated payload, repaired photo, clean crop and fresh same-format QR",
        ],
        "content_blocks": [
            {"type": "h2", "text": "How to fix a QR code that will not scan"},
            {"type": "steps", "items": [
                "Crop close to the QR code if it is small in the photo.",
                "Reduce glare if possible; the AI module classifier also handles moderate glare and blur.",
                "Upload the image, check the recovered text, then download the repaired photo or a fresh QR.",
            ]},
            {"type": "h2", "text": "Why traditional QR tools fail"},
            {"type": "p", "text": "QR codes rely on Reed–Solomon error correction. Scratches, fading, tears, stains, blur and low contrast consume that redundancy. Traditional scanners apply one threshold or filter and make a hard decision for every module, so they fail once damage exceeds the correction capacity. QR Angel reads damaged modules with an AI module classifier, marks unreliable codewords as erasures, and calls an AI fallback agent when local recovery fails."},
            {"type": "h2", "text": "Supported surfaces"},
            {"type": "p", "text": "Stickers, product packaging, restaurant tables, event tickets, shipping labels, receipts, business cards, equipment tags and printed signs are supported when the QR code is visible in the photo."},
        ],
    },
    "/qr-code-repair": {
        "slug": "qr-code-repair", "show_tool": True,
        "title": "QR Code Repair — AI-Assisted Pixel-Wise Repair | QR Angel",
        "meta_description": "Repair scratched, torn, stained, faded or blurry QR codes with AI-assisted module recovery. Pixel-wise photo repair preserves the original label and lighting, plus fresh same-format QR export.",
        "h1": "QR code repair",
        "eyebrow": "Pixel-wise repair",
        "subhead": "Repair damaged QR codes in the original photo. QR Angel recovers the matrix with AI-assisted decoding, then repaints only the damaged QR modules using local ink and paper colours so the sticker, lighting and background stay intact.",
        "points": [
            "AI module classifier reads damaged modules instead of a global contrast filter",
            "Pixel-wise repair preserves lighting, paper tint and label",
            "Exports repaired photo, clean QR crop and fresh same-format SVG/PNG",
        ],
        "content_blocks": [
            {"type": "h2", "text": "What QR code repair means"},
            {"type": "p", "text": "There are two repair paths. The first recovers the payload and generates a new code. The second, pixel-wise repair, edits the original photo so every module matches the recovered matrix while preserving the lighting, paper tint and surrounding label. QR Angel provides both."},
            {"type": "h2", "text": "Repair of scratches, tears and wear"},
            {"type": "ul", "items": [
                "Scratched or scuffed QR stickers: light and dark scratch lines are repaired module by module.",
                "Worn or faded corners: faded modules are restored using local paper and ink colour estimates.",
                "Stains, specks and smudges: cleaned using the recovered matrix.",
                "Blur and low contrast: recovered using the AI module classifier and multi-feature sampling.",
            ]},
            {"type": "h2", "text": "Repair vs regeneration"},
            {"type": "p", "text": "Pixel-wise repair preserves the original label or photo. Fresh regeneration produces a clean, print-ready QR code using the same version, error-correction level and mask pattern as the damaged original."},
        ],
    },
    "/qr-code-recovery": {
        "slug": "qr-code-recovery", "show_tool": True,
        "title": "QR Code Recovery — AI Recovery for Damaged QR Codes | QR Angel",
        "meta_description": "Recover data from damaged, blurry, faded or partially destroyed QR codes with AI module classification, Reed–Solomon erasure decoding and an AI fallback agent.",
        "h1": "QR code recovery",
        "eyebrow": "AI recovery",
        "subhead": "Recover the data in a damaged QR code when standard scanners fail. QR Angel combines an AI module classifier, Reed–Solomon errors and erasures, and an AI fallback agent, then validates every payload before returning it.",
        "points": [
            f"{BENCH['best_correct']}/{BENCH['n']} real damaged QR photos recovered in the benchmark; 0 corrupt decodes",
            "AI module classifier + AI fallback agent for failures beyond traditional decoding",
            "Recovers URLs, Wi-Fi credentials, vCards, tickets, labels and plain text",
        ],
        "content_blocks": [
            {"type": "h2", "text": "Recovering data from a damaged QR code"},
            {"type": "p", "text": "QR codes use Reed–Solomon codewords spread across blocks. A damaged module can flip a bit; enough flipped codewords cause the block to fail. Traditional decoders guess each module from a threshold and fail when too many bits are wrong. QR Angel uses an AI module classifier to estimate confidence for every module and erases the least reliable codewords so Reed–Solomon decoding can solve for the missing values."},
            {"type": "h2", "text": "AI recovery beyond traditional decoders"},
            {"type": "p", "text": "When local recovery fails, the AI fallback agent works in a sandbox with crop, rotate, upscale, threshold and validation tools to recover codes that are too small, low-contrast or badly damaged for conventional pipelines."},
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
    },
    "/ai-qr-fixer": {
        "slug": "ai-qr-fixer", "show_tool": True,
        "title": "AI QR Code Fixer — Module Classifier & AI Fallback | QR Angel",
        "meta_description": "AI QR code fixer combining a trained module classifier, Reed–Solomon erasure decoding, an AI fallback agent, pixel-wise image repair and format-preserving QR regeneration.",
        "h1": "AI QR code fixer",
        "eyebrow": "AI technology",
        "subhead": "QR Angel is built around AI where traditional decoders break: a trained module classifier reads damaged modules, Reed–Solomon erasures recover uncertain codewords, and an AI fallback agent handles codes beyond local recovery.",
        "points": [
            "AI module classifier trained on scratches, tears, stains, blur, glare and print defects",
            "AI fallback agent with crop, rotate, upscale and threshold tools",
            "Strict QR validation, pixel-wise repair and same-format regeneration",
        ],
        "content_blocks": [
            {"type": "h2", "text": "AI module classifier"},
            {"type": "p", "text": "A gradient-boosted AI module classifier is trained on synthetic damaged QR codes covering scratches, tears, stains, wear, blur, glare and print defects. For each module it uses intensity percentiles, texture and gradient cues, local illumination and scratch indicators to estimate the probability that the module is dark and the uncertainty of that estimate. Unlike a traditional threshold, it reads through local damage instead of guessing every bit equally."},
            {"type": "h2", "text": "Reed–Solomon errors and erasures"},
            {"type": "p", "text": "Classifier outputs feed a QR-spec decoder that identifies version, EC level and mask, then decodes each Reed–Solomon block using errors and erasures. Uncertain modules are erased first, increasing the correction capacity compared with hard-decision scanning."},
            {"type": "h2", "text": "AI fallback agent"},
            {"type": "p", "text": "When the local AI pipeline cannot recover a code, the AI fallback agent works in a sandbox with crop, rotate, upscale, threshold and validation tools. Every candidate it returns passes the same bitstream, padding, format and matrix validation as local results."},
            {"type": "h2", "text": "Outputs"},
            {"type": "ul", "items": [
                "Recovered content: text, URL, Wi-Fi configuration or vCard.",
                "Pixel-wise repaired image: the original photo edited in place with the QR modules restored.",
                "Fresh QR code: PNG and SVG using the same version, EC level and mask as the original.",
            ]},
        ],
    },
    "/benchmarks": {
        "slug": "benchmarks", "show_tool": False,
        "title": "Benchmark — The Best QR Code Recovery Service | QR Angel",
        "meta_description": "QR Angel recovered 529 of 553 real damaged QR photos that fail ZXing-C++ and OpenCV, with 0 corrupt decodes. Compare QR Angel with EAN Check, Dynamsoft, qrfixer.com and Fuzana.",
        "h1": "Benchmark results",
        "eyebrow": "553 real damaged QR photos",
        "subhead": f"QR Angel recovered {BENCH['best_correct']} of {BENCH['n']} real photos that fail ZXing-C++ and OpenCV ({BENCH['best_rate']}), with 0 corrupt decodes and {BENCH['best_mismatch']} non-matching multi-QR/binary-text payloads.",
        "points": [],
        "content_blocks": [
            {"type": "h2", "text": "Methodology and validation"},
            {"type": "p", "text": "All 553 photos fail ZXing-C++ (QR-only) and OpenCV QRCodeDetector on their ground-truth payload. Sources: Wikimedia Commons (320), BoofCV v4 (84), Dynamsoft challenging/video (11), Roboflow (137), and the original scratched Roborock sticker (1). A result is accepted only when QR bitstream parsing, padding checks, format consistency and matrix verification pass. Third-party tools were tested on the same images with the same ground truth; non-matching payloads are reported for every system."},
            {"type": "h2", "text": "Limits"},
            {"type": "p", "text": "If too many codewords are destroyed, the code is cropped below the structure, or blur is wider than a module, no tool can recover the payload. For best results: fill the frame, keep the code straight with its white border, tap to focus, avoid flash glare, and send the original file rather than a compressed thumbnail."},
        ],
    },
    "/pricing": {
        "slug": "pricing", "show_tool": False, "show_faq": True,
        "title": "Pricing — QR Angel | Premium AI QR Code Recovery",
        "meta_description": "QR Angel is free during launch: AI-assisted QR recovery, pixel-wise photo repair and fresh same-format QR generation. Pro and API plans are planned.",
        "h1": "Pricing",
        "eyebrow": "Plans",
        "subhead": "The full AI recovery pipeline is free during launch: validated payload recovery, pixel-wise repair, clean QR crop and fresh same-format QR. Pro and API plans are planned.",
        "points": ["Free during launch", "No account required", "Validated payloads only"],
        "content_blocks": [],
        "faqs": [
            {"q": "Do failed decodes cost credits?", "a": "No. The tool is free during launch, and failed decodes are not charged."},
            {"q": "Can I use the repaired QR code commercially?", "a": "Pro and Business plans will include commercial use of repaired images and regenerated QR codes."},
            {"q": "Do you offer an API?", "a": "API access is planned. Contact hello@qr-angel.net for early access, batch needs or white-label licensing."},
        ],
    },
    "/blog/how-to-fix-damaged-qr-code": {
        "slug": "guide", "show_tool": True, "show_faq": True,
        "title": "How to Fix a Damaged QR Code (2026 Guide) | QR Angel",
        "meta_description": "A 2026 guide to fixing damaged QR codes: why scanners fail, how AI-assisted recovery differs from traditional filters, and how to repair or recover scratched, torn, faded and blurry QR codes.",
        "h1": "How to fix a damaged QR code",
        "eyebrow": "Guide",
        "subhead": "How QR code recovery works, why traditional contrast filters fail, and how AI-assisted decoding recovers codes that will not scan.",
        "points": ["Why standard scanners fail", "How AI recovery differs from traditional tools", "Step-by-step recovery and repair"],
        "content_blocks": [
            {"type": "h2", "text": "Why a damaged QR code stops scanning"},
            {"type": "p", "text": "A QR code is a grid of black and white modules that encode data plus Reed–Solomon error-correction codewords. The error-correction level (L, M, Q or H) determines how much damage the code can tolerate: roughly 7%, 15%, 25% or 30% of codewords. Damage is counted per codeword, not per module, so a few scratches crossing many modules can exceed the limit quickly."},
            {"type": "h2", "text": "Why traditional contrast tools fail"},
            {"type": "p", "text": "Contrast and threshold filters can help with simple fading, but they treat the image globally. Scratches, stains and glare change pixels locally; a global threshold either erases faint black modules or turns stained paper into false black modules. QR Angel uses an AI module classifier to score damaged modules individually, marks unreliable codewords as erasures for Reed–Solomon decoding, and calls an AI fallback agent when local recovery fails."},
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
    "/privacy": {
        "slug": "privacy", "show_tool": False, "show_faq": False,
        "title": "Privacy Policy — QR Angel",
        "meta_description": "How QR Angel handles uploaded QR images: processed in memory by default, optional opt-in for service improvement, and when the AI fallback sends an image to DeepInfra.",
        "h1": "Privacy Policy",
        "eyebrow": "Legal",
        "subhead": "How QR Angel handles uploaded images and account data.",
        "points": [],
        "content_blocks": [
            {"type": "h2", "text": "Images and QR data"},
            {"type": "p", "text": f"{BRAND} processes uploaded QR images in memory solely to decode, repair and regenerate the QR code. By default, uploaded images are not stored, sold or shared. We do not require an account for the free tool."},
            {"type": "p", "text": "If you tick the optional “Allow QR Angel to use this image to improve the service” checkbox before recovering a code, the uploaded image and basic recovery metadata may be retained for service improvement. The checkbox is unchecked by default and resets after each submission."},
            {"type": "p", "text": "If the local AI pipeline cannot recover a code and the AI fallback is enabled, the image may be sent to DeepInfra for processing with DeepSeek V4.1 Flash. That processing is used only to attempt recovery; we do not store the image or use it for training. When the fallback runs, the result indicates it."},
            {"type": "h2", "text": "Accounts and billing"},
            {"type": "p", "text": "If you create an account or purchase a plan, billing is handled by our payment processor and we store only the minimum account information needed to provide the service."},
            {"type": "h2", "text": "Contact"},
            {"type": "p", "text": "Questions about this policy can be sent to hello@qr-angel.net."},
        ],
    },
    "/terms": {
        "slug": "terms", "show_tool": False, "show_faq": False,
        "title": "Terms of Service — QR Angel",
        "meta_description": "Terms of service for QR Angel: recovery succeeds when enough QR structure and error-correction capacity remain, and you must have the right to access uploaded data.",
        "h1": "Terms of Service",
        "eyebrow": "Legal",
        "subhead": "The terms that apply when you use QR Angel.",
        "points": [],
        "content_blocks": [
            {"type": "h2", "text": "Service"},
            {"type": "p", "text": f"{BRAND} is provided as-is. QR recovery succeeds only when sufficient QR structure and error-correction capacity remain; we do not guarantee recovery of every damaged code. You are responsible for having the right to access the data encoded in images you upload."},
            {"type": "h2", "text": "Trademarks"},
            {"type": "p", "text": f"QR Code is a registered trademark of DENSO WAVE INCORPORATED. {BRAND} is not affiliated with or endorsed by DENSO WAVE."},
        ],
    },
    "/api-docs": {
        "slug": "api-docs", "show_tool": False, "show_faq": False,
        "title": "API — QR Angel",
        "meta_description": "QR Angel API: POST /api/fix for validated payload recovery, pixel-wise repair and same-format QR regeneration; /api/decode for metadata only.",
        "h1": "QR Angel API",
        "eyebrow": "Developer API",
        "subhead": "Programmatic access to the same AI recovery pipeline used by the web decoder.",
        "points": [],
        "content_blocks": [
            {"type": "h2", "text": "Endpoints"},
            {"type": "p", "text": "POST /api/fix (multipart form field file; optional allow_improve=1) returns JSON with recovered text, QR format and base64 PNG/SVG outputs. POST /api/decode returns decoded metadata only. POST /api/regenerate with JSON {\"text\": \"...\", \"version\": 7, \"ec\": \"M\", \"mask\": 6} returns a fresh QR."},
            {"type": "html", "html": f"<pre><code>curl -F file=@qr.jpg {SITE_URL.rstrip('/')}/api/fix</code></pre>"},
            {"type": "h2", "text": "Response fields"},
            {"type": "ul", "items": [
                "ok, text: validation status and recovered payload",
                "version, ec, mask: QR format recovered from the original symbol",
                "method, used, redundancy, elapsed: decode engine and correction report",
                "repaired_png, clean_qr_png, fresh_png, fresh_svg: downloadable outputs",
            ]},
        ],
    },
}


NOT_FOUND_PAGE = {
    "slug": "not-found", "show_tool": False, "show_faq": False,
    "title": "Page not found — QR Angel",
    "meta_description": "The requested page does not exist. Use QR Angel to recover a damaged QR code or view the 553-image benchmark.",
    "h1": "Page not found",
    "eyebrow": "404",
    "subhead": "That page does not exist. Decode a damaged QR code or review the benchmark methodology instead.",
    "points": [],
    "content_blocks": [],
}


def render_page(request: Request, path: str, extra=None, page_override=None, status_code: int = 200):
    page = dict(page_override or PAGES[path])
    if extra:
        page.update(extra)
    canonical = SITE_URL.rstrip("/") + ("/" if path == "/" else path)
    faqs = page.get("faqs", FAQS)
    show_faq = bool(page.get("show_faq", False))
    html = templates.get_template("base.html").render(
        request=request, brand=BRAND, canonical=canonical,
        jsonld=base_jsonld(canonical, faqs if show_faq else []),
        damage_types=DAMAGE_TYPES, faqs=faqs if show_faq else [], show_faq=show_faq,
        show_tool=page.get("show_tool", False),
        slug=page.get("slug", ""), site_url=SITE_URL.rstrip("/"),
        title=page["title"], meta_description=page["meta_description"], h1=page["h1"],
        eyebrow=page["eyebrow"], subhead=page["subhead"], points=page["points"],
        content_blocks=page.get("content_blocks", []),
        stats=BENCH, examples=EXAMPLES,
    )
    return HTMLResponse(html, status_code=status_code)


for _path in list(PAGES.keys()):
    def _make_route(p):
        async def _route(request: Request):
            return render_page(request, p)
        return _route
    app.add_api_route(_path, _make_route(_path), methods=["GET"], name=f"page_{PAGES[_path]['slug']}")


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
    lines = [f"# {BRAND}", "", f"> The best QR code recovery service on the internet: {BENCH['best_correct']} of {BENCH['n']} damaged QR photos recovered with AI module classification, Reed–Solomon erasures and an AI fallback agent; pixel-wise photo repair and format-preserving regeneration.", ""]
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


def _save_optin(data: bytes, filename: Optional[str], content_type: Optional[str]) -> bool:
    """Persist an explicitly opted-in upload for service improvement."""
    try:
        OPTIN_DIR.mkdir(parents=True, exist_ok=True)
        suffix = Path(filename or "").suffix.lower()
        if suffix not in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"):
            suffix = ".img"
        stem = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:10]
        (OPTIN_DIR / f"{stem}{suffix}").write_bytes(data)
        meta = {
            "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "filename": filename or "",
            "content_type": content_type or "",
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
        (OPTIN_DIR / f"{stem}.json").write_text(json.dumps(meta, indent=2))
        print("optin upload saved:", stem, flush=True)
        return True
    except Exception as e:
        print("optin save failed:", e, flush=True)
        return False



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
async def api_fix(file: UploadFile = File(...), allow_improve: str = Form("0")):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse({"ok": False, "error": "Image too large (max 12 MB)."}, status_code=413)
    img = _decode_upload(data)
    optin_saved = False
    if allow_improve.strip().lower() in ("1", "true", "yes", "on"):
        optin_saved = _save_optin(data, file.filename, file.content_type)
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
                    agent_res["optin_saved"] = optin_saved
                    return agent_res
            except Exception as e:
                print("agent fallback error:", e)
        return JSONResponse({"ok": False, "error": "Could not decode this QR code. Try cropping closer, reducing glare, or uploading a sharper image.", "elapsed": elapsed, "agent_tried": _agent_enabled(), "optin_saved": optin_saved}, status_code=422)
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
        "optin_saved": optin_saved,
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


@app.get("/favicon.ico", include_in_schema=False)
async def favicon_ico():
    return FileResponse(STATIC_DIR / "favicon.png", media_type="image/png")


@app.get("/{full_path:path}", response_class=HTMLResponse, include_in_schema=False)
async def catch_all(request: Request, full_path: str):
    if full_path.startswith("api/"):
        return JSONResponse({"detail": "Not Found"}, status_code=404)
    return render_page(request, "/404", page_override=NOT_FOUND_PAGE, status_code=404)
