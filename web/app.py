"""FastAPI web app + JSON API for QR Angel (qrfix)."""
from __future__ import annotations

import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")

import asyncio
import atexit
import base64
import hashlib
import html as html_mod
import io
import json
import os
import secrets
import sys
import time
import uuid
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional
from urllib.request import Request as UrlRequest, urlopen

import cv2
cv2.setNumThreads(1)
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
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
OPTIN_TOKEN = os.environ.get("QR_OPTIN_TOKEN", "")
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
OPTIN_EMAIL = os.environ.get("QR_OPTIN_EMAIL", "qrangel7777@gmail.com")
OPTIN_FROM = os.environ.get("QR_OPTIN_FROM", "QR Angel <onboarding@resend.dev>")
RESEND_API_KEY = os.environ.get("RESEND_API_KEY", "")
RECOVERY_WORKERS = max(1, int(os.environ.get("QR_RECOVERY_WORKERS", "1")))
RECOVERY_CONCURRENCY = max(1, int(os.environ.get("QR_RECOVERY_CONCURRENCY", "2")))
DET_TIME_BUDGET = float(os.environ.get("QR_DET_TIME_BUDGET", "20"))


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


@app.middleware("http")
async def revalidate_web_assets(request, call_next):
    response = await call_next(request)
    if request.url.path.endswith((".js", ".css")):
        response.headers["Cache-Control"] = "no-cache"
    return response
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


_FIX_EXECUTOR = None
_FIX_SEM = None


def _init_fix_worker():
    get_ai_model()


def _get_fix_executor():
    global _FIX_EXECUTOR
    if _FIX_EXECUTOR is None:
        _FIX_EXECUTOR = ProcessPoolExecutor(max_workers=RECOVERY_WORKERS, initializer=_init_fix_worker)
    return _FIX_EXECUTOR


def _get_fix_sem():
    global _FIX_SEM
    if _FIX_SEM is None:
        _FIX_SEM = asyncio.Semaphore(RECOVERY_CONCURRENCY)
    return _FIX_SEM


def _shutdown_fix_pool():
    global _FIX_EXECUTOR
    if _FIX_EXECUTOR is not None:
        _FIX_EXECUTOR.shutdown(wait=False, cancel_futures=True)
        _FIX_EXECUTOR = None


atexit.register(_shutdown_fix_pool)


async def _run_recovery(fn, *args):
    loop = asyncio.get_running_loop()
    sem = _get_fix_sem()
    async with sem:
        return await loop.run_in_executor(_get_fix_executor(), fn, *args)


def _fix_worker(data: bytes, agent_enabled: bool, time_budget: float):
    try:
        img = _decode_upload(data)
        model = get_ai_model()
        t0 = time.time()
        res = decode_image(img, ai_model=model, use_zxing=True, time_budget=time_budget)
        elapsed = time.time() - t0
        if not res.ok:
            if agent_enabled:
                try:
                    agent_res = _agent_fallback_fix(img, data, res)
                    if agent_res is not None:
                        return {"status": 200, "payload": agent_res}
                except Exception as e:
                    print("agent fallback error:", e, flush=True)
            return {"status": 422, "payload": {
                "ok": False,
                "error": "Could not decode this QR code. Try cropping closer, reducing glare, or uploading a sharper image.",
                "elapsed": elapsed, "agent_tried": agent_enabled}}
        repaired = repair_image(img, res)
        clean = make_clean_crop(img, res)
        fresh_img, fresh_meta = fresh_qr_image(res.text, version=res.version, ec=res.ec, mask=res.mask, box_size=12, border=4)
        fresh_bgr = cv2.cvtColor(np.array(fresh_img), cv2.COLOR_RGB2BGR)
        fresh_svg = fresh_qr_svg(res.text, version=res.version, ec=res.ec, mask=res.mask, border=4)
        return {"status": 200, "payload": {
            "ok": True, "text": res.text, "version": res.version, "ec": res.ec, "mask": res.mask,
            "method": res.method, "used": res.used, "redundancy": res.redundancy,
            "elapsed": elapsed, "ai_used": model is not None, "fresh_meta": fresh_meta,
            "repaired_png": _b64_png(repaired), "clean_qr_png": _b64_png(clean),
            "fresh_png": _b64_png(fresh_bgr), "fresh_svg": fresh_svg}}
    except HTTPException as e:
        return {"status": e.status_code, "payload": {"ok": False, "error": e.detail}}
    except Exception as e:
        print("fix worker error:", e, flush=True)
        return {"status": 500, "payload": {"ok": False, "error": "Recovery worker failed."}}


def _decode_worker(data: bytes, time_budget: float):
    try:
        img = _decode_upload(data)
        res = decode_image(img, ai_model=get_ai_model(), use_zxing=True, time_budget=time_budget)
        return {"status": 200, "payload": {
            "ok": res.ok, "text": res.text, "version": res.version, "ec": res.ec, "mask": res.mask,
            "method": res.method, "elapsed": res.elapsed, "fixed_score": res.fixed_score}}
    except HTTPException as e:
        return {"status": e.status_code, "payload": {"ok": False, "error": e.detail}}
    except Exception as e:
        print("decode worker error:", e, flush=True)
        return {"status": 500, "payload": {"ok": False, "error": "Decode worker failed."}}


def _repair_worker(data: bytes, time_budget: float):
    try:
        img = _decode_upload(data)
        res = decode_image(img, ai_model=get_ai_model(), use_zxing=True, time_budget=time_budget)
        if not res.ok:
            return {"status": 422, "payload": {"ok": False, "error": "Could not decode this QR code."}}
        repaired = repair_image(img, res)
        return {"status": 200, "payload": {
            "ok": True, "text": res.text, "version": res.version, "ec": res.ec, "mask": res.mask,
            "repaired_png": _b64_png(repaired)}}
    except HTTPException as e:
        return {"status": e.status_code, "payload": {"ok": False, "error": e.detail}}
    except Exception as e:
        print("repair worker error:", e, flush=True)
        return {"status": 500, "payload": {"ok": False, "error": "Repair worker failed."}}


FAQS = []


def base_jsonld(page_url, faqs=None):
    data = [
        {"@context": "https://schema.org", "@type": "SoftwareApplication",
         "name": BRAND, "applicationCategory": "UtilitiesApplication",
         "operatingSystem": "Web, Android",
         "description": "QR code recovery service that recovers the content from a damaged QR code, repairs the original photo, and generates a fresh QR code in the same format.",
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
        "title": "QR Angel — Free, benchmark-validated QR repair",
        "meta_description": "Free, benchmark-validated QR repair. Agentic AI and computer vision for QR repair — recover the content, repair the photo, and get a fresh QR code.",
        "h1": "Free, benchmark-validated QR repair",
        "eyebrow": "AI QR recovery",
        "subhead": "Agentic AI and computer vision for QR repair.",
        "hero_diff": "Unlike existing QR tools, QR Angel recovers codes they reject, repairs the photo, and generates a fresh QR code.",
        "points": [],
        "content_blocks": [],
    },
    "/fix-qr-code": {
        "slug": "fix-qr-code", "show_tool": True,
        "title": "Fix a Damaged QR Code Online | QR Angel",
        "meta_description": "Fix a damaged, scratched, torn, blurry or faded QR code online. Recover the content, repair the photo, and download a fresh QR code.",
        "h1": "Fix a QR code online",
        "eyebrow": "QR recovery",
        "subhead": "Upload a damaged QR photo. QR Angel recovers the content, repairs your photo, and creates a fresh QR code.",
        "points": [],
        "content_blocks": [],
    },
    "/qr-code-repair": {
        "slug": "qr-code-repair", "show_tool": True,
        "title": "QR Code Repair Online | QR Angel",
        "meta_description": "Repair a damaged QR code in the original photo while keeping the label, lighting, and background intact — and get a fresh QR code too.",
        "h1": "QR code repair",
        "eyebrow": "Photo repair",
        "subhead": "Repair a damaged QR code in the original photo while keeping the label, lighting, and background intact — and get a fresh QR code too.",
        "points": [],
        "content_blocks": [],
    },
    "/qr-code-recovery": {
        "slug": "qr-code-recovery", "show_tool": True,
        "title": "QR Code Recovery Online | QR Angel",
        "meta_description": "Recover the content from a scratched, faded, blurry, glared, or stained QR code. Download the repaired photo and a fresh QR code.",
        "h1": "QR code recovery",
        "eyebrow": "QR recovery",
        "subhead": "Recover the content from a scratched, faded, blurry, glared, or stained QR code, then download the repaired photo and a fresh QR code.",
        "points": [],
        "content_blocks": [],
    },
    "/ai-qr-fixer": {
        "slug": "ai-qr-fixer", "show_tool": True,
        "title": "AI QR Code Fixer | QR Angel",
        "meta_description": "Upload a damaged QR code. QR Angel uses AI to recover the content, repair the photo, and generate a fresh QR code.",
        "h1": "AI QR code fixer",
        "eyebrow": "AI recovery",
        "subhead": "Upload a damaged QR code. QR Angel uses AI to recover the content, repair the photo, and generate a fresh QR code.",
        "points": [],
        "content_blocks": [],
    },
    "/pricing": {
        "slug": "pricing", "show_tool": False, "show_faq": True,
        "title": "Pricing — QR Angel",
        "meta_description": "QR Angel is free during launch. Recover damaged QR codes, repair the photo, and download a fresh QR code. Pro and API plans are coming soon.",
        "h1": "Pricing",
        "eyebrow": "Plans",
        "subhead": "QR Angel is free during launch. Pro and API plans are coming soon.",
        "points": [],
        "content_blocks": [],
        "faqs": [
            {"q": "Is QR Angel free?", "a": "Yes. Recovery, previews, and downloads are free during launch, and no account is required."},
            {"q": "Can I use the repaired photo commercially?", "a": "Commercial use is included with the planned Pro plan."},
            {"q": "Is there an API?", "a": "API access is coming soon. Contact hello@qr-angel.net for early access or batch needs."},
        ],
    },
    "/blog/how-to-fix-damaged-qr-code": {
        "slug": "guide", "show_tool": True, "show_faq": False,
        "title": "How to Fix a Damaged QR Code (2026 Guide) | QR Angel",
        "meta_description": "A practical guide to recovering damaged QR codes: use the sharpest photo, upload it to QR Angel, and get the recovered content, repaired photo, and fresh QR code.",
        "h1": "How to fix a damaged QR code",
        "eyebrow": "Guide",
        "subhead": "Use the sharpest photo you have, upload it, and let QR Angel recover the content, repair the photo, and create a fresh QR code.",
        "points": [],
        "content_blocks": [
            {"type": "h2", "text": "Get the best result"},
            {"type": "steps", "items": [
                "Use the original photo if you have it, with the QR code filling most of the frame.",
                "Upload it above and press “Recover QR code”.",
                "Copy the recovered content, download the repaired photo, or download a fresh QR code.",
            ]},
            {"type": "h2", "text": "What you get"},
            {"type": "p", "text": "QR Angel gives you three outputs: the recovered content, a repaired version of your photo, and a fresh QR code in the same format."},
            {"type": "h2", "text": "When recovery is not possible"},
            {"type": "p", "text": "If too much of the code is missing or out of focus, recovery may not be possible. QR Angel returns an error rather than guessing."},
        ],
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
            {"type": "p", "text": f"{BRAND} processes uploaded QR images in memory to recover the content, repair the photo, and generate a fresh QR code. By default, uploaded images are not stored, sold or shared. No account is required for the free tool."},
            {"type": "p", "text": "If you tick the optional “Use this image to improve QR Angel” checkbox before recovering a code, the uploaded image and basic recovery metadata may be retained for service improvement. The checkbox is unchecked by default and resets after each submission."},
            {"type": "p", "text": "If the local AI pipeline cannot recover a code and the AI fallback is enabled, the image may be sent to DeepInfra for processing with DeepSeek V4.1 Flash. That processing is used only to attempt recovery; we do not store the image or use it for training."},
            {"type": "h2", "text": "Accounts and billing"},
            {"type": "p", "text": "If you create an account or purchase a plan, billing is handled by our payment processor and we store only the minimum account information needed to provide the service."},
            {"type": "h2", "text": "Contact"},
            {"type": "p", "text": "Questions about this policy can be sent to hello@qr-angel.net."},
        ],
    },
    "/terms": {
        "slug": "terms", "show_tool": False, "show_faq": False,
        "title": "Terms of Service — QR Angel",
        "meta_description": "Terms of service for QR Angel.",
        "h1": "Terms of Service",
        "eyebrow": "Legal",
        "subhead": "The terms that apply when you use QR Angel.",
        "points": [],
        "content_blocks": [
            {"type": "h2", "text": "Service"},
            {"type": "p", "text": f"{BRAND} is provided as-is. Recovery depends on how much of the QR code is visible and intact, so we do not guarantee recovery of every damaged code. You are responsible for having the right to access the data encoded in images you upload."},
        ],
    },
    "/api-docs": {
        "slug": "api-docs", "show_tool": False, "show_faq": False,
        "title": "API — QR Angel",
        "meta_description": "QR Angel API for recovering damaged QR codes.",
        "h1": "QR Angel API",
        "eyebrow": "Developer API",
        "subhead": "Programmatic access to QR Angel recovery: recover the content, repair the photo, and generate a fresh QR code.",
        "points": [],
        "content_blocks": [
            {"type": "h2", "text": "Base URL"},
            {"type": "p", "text": f"{SITE_URL.rstrip('/')} · JSON responses · no API key required during launch"},
            {"type": "h2", "text": "POST /api/fix"},
            {"type": "p", "text": "Upload a QR image as multipart form field file. Optional allow_improve=1 opts the image into service improvement. Returns the recovered content and base64 PNG/SVG outputs."},
            {"type": "html", "html": f"<pre><code>curl -F file=@qr.jpg {SITE_URL.rstrip('/')}/api/fix</code></pre>"},
            {"type": "p", "text": "Response fields: ok, text, version, ec, mask, method, elapsed, repaired_png, fresh_png, fresh_svg."},
            {"type": "h2", "text": "POST /api/decode"},
            {"type": "p", "text": "Upload a QR image as multipart form field file. Returns the recovered text and QR format metadata without image outputs."},
            {"type": "h2", "text": "POST /api/regenerate"},
            {"type": "p", "text": "Send JSON with text, optional version, ec, mask, box_size and format (png or svg). Returns a fresh QR code."},
            {"type": "html", "html": f"<pre><code>curl -X POST {SITE_URL.rstrip('/')}/api/regenerate -H 'Content-Type: application/json' -d '{{\"text\":\"https://example.com\",\"format\":\"svg\"}}'</code></pre>"},
            {"type": "h2", "text": "GET /api/health"},
            {"type": "p", "text": "Returns service status and AI availability."},
            {"type": "p", "text": "Interactive OpenAPI docs: /docs · OpenAPI schema: /openapi.json"},
        ],
    },
}

NOT_FOUND_PAGE = {
    "slug": "not-found", "show_tool": False, "show_faq": False,
    "title": "Page not found — QR Angel",
    "meta_description": "The requested page does not exist. Use QR Angel to recover a damaged QR code or view the 553-image benchmark.",
    "h1": "Page not found",
    "eyebrow": "404",
    "subhead": "That page does not exist. Use the decoder or view the benchmark instead.",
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
        faqs=faqs if show_faq else [], show_faq=show_faq,
        show_tool=page.get("show_tool", False),
        slug=page.get("slug", ""), site_url=SITE_URL.rstrip("/"),
        title=page["title"], meta_description=page["meta_description"], h1=page["h1"],
        eyebrow=page["eyebrow"], subhead=page["subhead"], hero_diff=page.get("hero_diff", ""), points=page["points"],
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
    lines = [f"# {BRAND}", "", f"> The best QR code recovery service on the internet: recover the content from a damaged QR code, repair the photo, and generate a fresh QR code. {BENCH['best_correct']} of {BENCH['n']} damaged QR photos recovered.", ""]
    for p, page in PAGES.items():
        lines.append(f"- [{page['h1']}]({SITE_URL.rstrip('/')}{p}): {page['meta_description']}")
    return "\n".join(lines) + "\n"


@app.get("/api/examples")
async def api_examples():
    return JSONResponse(EXAMPLES)


@app.get("/api/health")
async def health():
    model = get_ai_model()
    return {"ok": True, "brand": BRAND, "ai_model": model is not None,
            "model_path": str(MODEL_PATH) if MODEL_PATH.exists() else None,
            "agent_fallback": _agent_enabled(), "agent_model": AGENT_MODEL, "version": "0.2.0",
            "recovery_workers": RECOVERY_WORKERS, "recovery_concurrency": RECOVERY_CONCURRENCY,
            "optin_email": OPTIN_EMAIL, "optin_email_configured": bool(RESEND_API_KEY)}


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




def _send_optin_email(data: bytes, filename: Optional[str], content_type: Optional[str]):
    """Send an explicitly opted-in image by email without storing it on the server."""
    if not RESEND_API_KEY:
        print("optin email skipped: RESEND_API_KEY not configured", flush=True)
        return False
    try:
        safe_name = Path(filename or "qr-photo.jpg").name
        if not safe_name or safe_name in (".", ".."):
            safe_name = "qr-photo.jpg"
        payload = {
            "from": OPTIN_FROM,
            "to": [OPTIN_EMAIL],
            "subject": f"QR Angel opt-in photo: {safe_name}",
            "text": "A visitor opted in to share this QR photo to help improve QR Angel.",
            "attachments": [{"filename": safe_name, "content": base64.b64encode(data).decode("ascii")}],
        }
        req = UrlRequest(
            "https://api.resend.com/emails",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {RESEND_API_KEY}", "Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=20) as resp:
            print("optin email sent:", resp.status, safe_name, flush=True)
            return 200 <= resp.status < 300
    except Exception as e:
        print("optin email failed:", e, flush=True)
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
async def api_fix(background_tasks: BackgroundTasks, file: UploadFile = File(...), allow_improve: str = Form("0")):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse({"ok": False, "error": "Image too large (max 12 MB)."}, status_code=413)
    _decode_upload(data)
    optin_email = allow_improve.strip().lower() in ("1", "true", "yes", "on")
    if optin_email:
        # Fire-and-forget after the response; never part of the recovery time budget.
        background_tasks.add_task(_send_optin_email, data, file.filename, file.content_type)
    result = await _run_recovery(_fix_worker, data, _agent_enabled(), DET_TIME_BUDGET)
    payload = dict(result.get("payload") or {})
    if payload.get("ok"):
        payload["optin_email_queued"] = optin_email
    return JSONResponse(payload, status_code=int(result.get("status", 200)))


@app.post("/api/decode")
async def api_decode(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse({"ok": False, "error": "Image too large (max 12 MB)."}, status_code=413)
    result = await _run_recovery(_decode_worker, data, DET_TIME_BUDGET)
    return JSONResponse(result.get("payload") or {}, status_code=int(result.get("status", 200)))


@app.post("/api/repair")
async def api_repair(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse({"ok": False, "error": "Image too large (max 12 MB)."}, status_code=413)
    result = await _run_recovery(_repair_worker, data, DET_TIME_BUDGET)
    return JSONResponse(result.get("payload") or {}, status_code=int(result.get("status", 200)))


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


def _optin_authed(token: str) -> bool:
    return bool(OPTIN_TOKEN) and bool(token) and secrets.compare_digest(token, OPTIN_TOKEN)


@app.get("/admin/optin", response_class=HTMLResponse, include_in_schema=False)
async def admin_optin(token: str = ""):
    if not _optin_authed(token):
        raise HTTPException(status_code=404)
    files = []
    if OPTIN_DIR.exists():
        files = sorted(
            [p for p in OPTIN_DIR.iterdir() if p.is_file() and p.suffix.lower() != ".json"],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    cards = []
    for p in files:
        meta = {}
        meta_path = p.with_suffix(".json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
            except Exception:
                meta = {}
        url = f"/admin/optin/file/{html_mod.escape(p.name)}?token={html_mod.escape(token)}"
        size_kb = p.stat().st_size / 1024.0
        uploaded = html_mod.escape(str(meta.get("uploaded_at", "")))
        original = html_mod.escape(str(meta.get("filename", "")))
        cards.append(
            f'<figure class="card"><a href="{url}" target="_blank" rel="noopener">'
            f'<img src="{url}" alt="" loading="lazy"></a>'
            f'<figcaption><a href="{url}" target="_blank" rel="noopener">{html_mod.escape(p.name)}</a>'
            f'<span>{uploaded} · {size_kb:.1f} KB</span><span>{original}</span></figcaption></figure>'
        )
    zip_link = f'<a class="zip" href="/admin/optin.zip?token={html_mod.escape(token)}">Download all as ZIP</a>' if files else ""
    body = "".join(cards) if cards else '<p class="empty">No opted-in images yet.</p>'
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>QR Angel — Opt-in images</title>
<style>
body{{margin:0;background:#fff;color:#101820;font-family:ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif;}}
header{{padding:20px 28px;border-bottom:1px solid #dfe4e6;display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;}}
h1{{margin:0;font-size:18px;font-weight:600;}} header span{{color:#5f6c76;font-size:12px;}}
a{{color:#0a6f86;text-decoration:none;}} a:hover{{text-decoration:underline;}}
main{{padding:24px 28px;}}
.zip{{display:inline-block;margin-bottom:18px;border:1px solid #c2cbd0;padding:8px 12px;font-size:12px;color:#101820;}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:18px;}}
.card{{margin:0;border:1px solid #dfe4e6;padding:10px;display:flex;flex-direction:column;gap:8px;}}
.card img{{width:100%;height:170px;object-fit:contain;background:#f3f5f5;}}
figcaption{{display:flex;flex-direction:column;gap:2px;font-size:11px;color:#5f6c76;word-break:break-word;}}
figcaption a{{color:#101820;font-weight:500;}}
.empty{{color:#5f6c76;font-size:14px;}}
</style></head><body>
<header><h1>QR Angel — Opt-in images</h1><span>{len(files)} image{'s' if len(files) != 1 else ''} · stored at {html_mod.escape(str(OPTIN_DIR))}</span></header>
<main>{zip_link}<div class="grid">{body}</div></main>
</body></html>"""
    return HTMLResponse(page)


@app.get("/admin/optin/file/{name}", include_in_schema=False)
async def admin_optin_file(name: str, token: str = ""):
    if not _optin_authed(token):
        raise HTTPException(status_code=404)
    safe = Path(name).name
    if safe != name or safe.endswith(".json"):
        raise HTTPException(status_code=404)
    path = OPTIN_DIR / safe
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path)


@app.get("/admin/optin.zip", include_in_schema=False)
async def admin_optin_zip(token: str = ""):
    if not _optin_authed(token):
        raise HTTPException(status_code=404)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if OPTIN_DIR.exists():
            for p in sorted(OPTIN_DIR.iterdir()):
                if p.is_file():
                    zf.write(p, arcname=p.name)
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="qr-angel-optin.zip"'},
    )


@app.get("/benchmarks", include_in_schema=False)
async def benchmarks_redirect():
    return RedirectResponse(url="/#benchmark", status_code=301)


@app.get("/api", include_in_schema=False)
async def api_redirect():
    return RedirectResponse(url="/api-docs", status_code=301)


@app.get("/{full_path:path}", response_class=HTMLResponse, include_in_schema=False)
async def catch_all(request: Request, full_path: str):
    if full_path.startswith("api/"):
        return JSONResponse({"detail": "Not Found"}, status_code=404)
    return render_page(request, "/404", page_override=NOT_FOUND_PAGE, status_code=404)
