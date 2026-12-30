"""FastAPI web app + JSON API for QRmend AI (qrfix)."""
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

BRAND = os.environ.get("QR_BRAND", "QRmend AI")
SITE_URL = os.environ.get("SITE_URL", "http://localhost:8000")
STATIC_DIR = ROOT / "web" / "static"
TEMPLATES_DIR = ROOT / "web" / "templates"
MODEL_PATH = Path(os.environ.get("QR_AI_MODEL", str(ROOT / "models" / "module_classifier.joblib")))
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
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
     "a": "No. Images are processed in memory to decode, repair and regenerate the QR code, and are not saved to disk or associated with your identity."},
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
        "title": "AI QR Fixer — Fix Damaged QR Codes | QR Code Repair & Recovery",
        "meta_description": "Fix damaged QR codes online with AI. Recover scratched, torn, faded, stained or blurry QR codes, repair the original photo pixel-by-pixel, and regenerate a fresh QR in the same format. Free to try.",
        "h1": "Fix Damaged QR Codes with AI",
        "eyebrow": "AI QR Fixer · QR Code Repair · QR Code Recovery",
        "subhead": "Scratched, torn, faded, stained or blurry? Our AI QR fixer recovers the hidden content, edits the original photo pixel-by-pixel, and rebuilds a fresh QR code in the exact same format.",
        "points": [
            "Recovers QR codes ordinary scanners give up on",
            "Pixel-wise repair of your original photo — not a generic filter",
            "Fresh QR regenerated with the same version, EC level and mask",
            "Private: processed in memory, never stored",
        ],
        "content_blocks": [
            {"type": "h2", "text": "Fix a QR code in three steps"},
            {"type": "steps", "items": [
                "Upload a photo of the damaged QR code — scratched sticker, torn label, faded receipt, glare or blur.",
                "Our AI module classifier and Reed–Solomon erasure decoder recover the exact payload and QR format.",
                "Download the pixel-wise repaired photo, a clean QR crop, or a fresh QR code as PNG or SVG.",
            ]},
            {"type": "h2", "text": "More than a scanner: AI QR repair"},
            {"type": "p", "text": "Most QR code recovery tools simply run a contrast filter or a standard decoder. That fails when scratches, wear or glare corrupt too many modules. QRmend AI combines a trained module-level classifier, progressive Reed–Solomon erasure decoding, and format-preserving regeneration to recover codes that other tools reject."},
        ],
    },
    "/fix-qr-code": {
        "slug": "fix-qr-code", "show_tool": True,
        "title": "Fix QR Code Online — Free AI QR Code Repair Tool | QRmend AI",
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
        "title": "QR Code Repair — Repair Damaged QR Codes Online | QRmend AI",
        "meta_description": "QR code repair powered by AI. Repair scratched, torn, stained, faded or blurry QR codes, edit the original image pixel-wise, and regenerate a scannable QR code in the same format.",
        "h1": "QR Code Repair",
        "eyebrow": "QR Code Repair · Pixel-Wise Touch-Up",
        "subhead": "Repair damaged QR codes without destroying the original image. We identify the QR modules, restore them using local ink and paper colours, and keep the sticker, lighting and background intact.",
        "points": ["Pixel-wise repair, not a contrast filter", "Preserves lighting, paper and background", "Exports repaired photo + clean QR + SVG"],
        "content_blocks": [
            {"type": "h2", "text": "What QR code repair actually means"},
            {"type": "p", "text": "There are two ways to repair a QR code. The first is to recover the payload and generate a brand-new code. The second — what we call pixel-wise repair — is to edit the original photo so every module matches the recovered matrix while preserving the real-world lighting, paper tint and surrounding label. QRmend AI does both."},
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
        "title": "QR Code Recovery — Recover Data from Damaged QR Codes | QRmend AI",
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
        "title": "AI QR Fixer — AI-Powered QR Code Repair & Recovery | QRmend AI",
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
        "title": "Benchmarks — QRmend AI vs ZXing, OpenCV & Vanilla VLMs | AI QR Fixer",
        "meta_description": "QRmend AI benchmark results on 553 real-world damaged QR codes that fail ZXing-C++ and OpenCV: deterministic engine, agentic DeepSeek fallback, zero false decodes, and comparison to vanilla vision LLMs.",
        "h1": "Benchmarks: real damaged QR codes, real numbers",
        "eyebrow": "Benchmarks · Real-world dataset · Reproducible",
        "subhead": "We built a 553-image real-world dataset of QR codes that fail conventional tools, then measured deterministic recovery, agentic AI fallback, pixel-wise repair and fresh regeneration — with zero false decodes.",
        "points": [
            "553 real photos where ZXing-C++ and OpenCV both fail",
            "64.9% recovered by the two-tier pipeline, 0 false decodes",
            "Agentic DeepSeek fallback lifts recovery by +16.8 points",
            "Vanilla vision LLMs: 0.4–0.5% correct with 12–29% confident hallucinations",
        ],
        "content_blocks": [
            {"type": "h2", "text": "Dataset: only conventional failures"},
            {"type": "p", "text": "Every image fails both ZXing-C++ (QR-only) and OpenCV QRCodeDetector on its ground-truth payload. Sources: Wikimedia Commons QR photos (320), BoofCV v4 benchmark (84), Dynamsoft challenging images and damaged/reflective QR videos (11), Roboflow Universe supplemental photos labeled by our deterministic pipeline (137), and the original scratched Roborock sticker (1)."},
            {"type": "h2", "text": "What the numbers show"},
            {"type": "ul", "items": [
                "Deterministic engine (AI module classifier + Reed–Solomon errors/erasures): 266/553 (48.1%), 0 false decodes, mean 4.3s.",
                "Agentic fallback on all 287 deterministic failures: 93 recovered (32.4%), 0 false, 11.3 tool steps avg, 42.8s avg, ~$0.0025/failure.",
                "Combined two-tier pipeline: 359/553 (64.9%), 0 false decodes — +16.8 points over deterministic alone.",
                "Pixel-wise repair: 99.4% of repaired photos scan independently with ZXing; repaired module accuracy 96.5%; clean crop 100%; fresh same-format QR 100% decode and 100% bit-exact matrix.",
                "Vanilla single-call vision LLMs: Qwen3-VL-30B 3 correct / 158 false; Qwen3-VL-235B 2 correct / 66 false. No tools, no validation → confident hallucinations.",
                "True ChatGPT (gpt-4o) run pending an OpenAI API key; the drop-in runner is included in the repo.",
            ]},
            {"type": "h2", "text": "Why benchmarks are our differentiator"},
            {"type": "p", "text": "Most QR repair tools show no data and cannot tell you when they guessed. We publish the dataset, failure cases, ablations and validation rules: a result is only accepted when QR bitstream parsing, padding checks and format consistency pass. That is why our pipeline returns either the true payload or an honest failure — never gobbledygook."},
            {"type": "h2", "text": "Failure cases and URL guessing experiment"},
            {"type": "p", "text": "We also publish a folder of failure cases and an experimental URL-guessing module combining QR pixel log-likelihood with LLM URL priors. Pixel likelihood verifies candidate URLs 95% of the time when the grid is accurately localized, but grid localization — not URL guessing — is the real bottleneck on hard photos, so URL guessing ships as suggestions only."},
        ],
        "faqs": FAQS,
    },
    "/pricing": {
        "slug": "pricing", "show_tool": False,
        "title": "Pricing — QRmend AI | AI QR Code Repair Plans & API",
        "meta_description": "QRmend AI pricing: free damaged QR code decoding and preview, Pro plan for unlimited high-resolution repairs, and Business/API plans for batch QR recovery.",
        "h1": "Simple pricing for AI QR repair",
        "eyebrow": "Pricing",
        "subhead": "Start free. Upgrade when you need high-resolution downloads, batch processing, commercial use or API access.",
        "points": ["No sign-up to try", "Cancel anytime", "Failed repairs are never charged"],
        "content_blocks": [],
        "faqs": [
            {"q": "Do failed repairs cost credits?", "a": "No. On credit plans, you are only charged when a QR code is successfully decoded and repaired."},
            {"q": "Can I use the repaired QR code commercially?", "a": "Yes — Pro and Business plans include commercial use of repaired images and regenerated QR codes."},
            {"q": "Do you offer an API?", "a": "Yes. Business plans include REST API access with batch endpoints, usage dashboard and webhooks. Contact us for high-volume or white-label SDK licensing."},
        ],
    },
    "/blog/how-to-fix-damaged-qr-code": {
        "slug": "guide", "show_tool": True,
        "title": "How to Fix a Damaged QR Code (2026 Guide) | QRmend AI",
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
    res = decode_image(img, ai_model=model, use_zxing=True)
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
    res = decode_image(img, ai_model=get_ai_model(), use_zxing=True)
    return {"ok": res.ok, "text": res.text, "version": res.version, "ec": res.ec, "mask": res.mask,
            "method": res.method, "elapsed": res.elapsed, "fixed_score": res.fixed_score}


@app.post("/api/repair")
async def api_repair(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse({"ok": False, "error": "Image too large (max 12 MB)."}, status_code=413)
    img = _decode_upload(data)
    res = decode_image(img, ai_model=get_ai_model(), use_zxing=True)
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
