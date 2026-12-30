# QRmend AI — AI QR Fixer (Decode · Repair · Regenerate)

AI-assisted QR code recovery platform for **scratched, torn, faded, stained, blurry, glared and occluded QR codes**. Given a damaged QR photo, QRmend AI:

1. **Decodes** the exact payload using a trained module-level AI classifier + QR-spec-aware Reed–Solomon errors+erasures decoding + strict validation (zero false decodes).
2. **Repairs pixel-wise** — edits the original photo in place: repaints QR modules using the decoded matrix and local ink/paper illumination, preserving sticker, lighting, brand strip and background.
3. **Regenerates fresh** — clean PNG + SVG using the **exact same QR version, error-correction level and mask pattern** as the damaged original.

Built for the highest-intent search terms: **fix QR code**, **QR code repair**, **qr code recovery**, with the differentiation **AI QR fixer**.

---

## What is in this repo

| Path | What it is |
|---|---|
| `src/qrfix/` | Python engine: `qrspec.py`, `geometry.py`, `decoder.py`, `rs.py`, `ai.py`, `repair.py`, `cli.py` |
| `data/` | 1,200-image synthetic damaged QR dataset (`generate_dataset.py`, `labels.jsonl`, `DATASET_CARD.md`) |
| `scripts/train_ai.py` | Trains the AI module classifier (HistGradientBoosting, 98.5% val module accuracy) |
| `models/module_classifier.joblib` | Trained AI model artifact + metrics JSON |
| `bench/benchmark.py` | Benchmark harness: decode rate, false decodes, format match, repair, fresh regen, latency |
| `bench/results/` | Run outputs + `history.jsonl` iteration log |
| `docs/market_research.md` | Competitors, academic/OSS approaches, market signals, sources |
| `docs/benchmark_results.md` | Full benchmark tables + benchmaxx iteration log + failure analysis |
| `docs/branding.md` | Name/domain evaluation, chosen brand **QRmend AI**, messaging |
| `docs/strategy.md` | Product/tech roadmap, revenue model, pricing, SEO/ASO, GTM, unit economics, owner action items |
| `web/` | FastAPI backend + SEO landing pages + working upload demo (HTML/CSS/JS) |
| `mobile/` | Expo React Native app for iOS + Android (camera/gallery → API → save/share) |
| `skills/qr-fixer/SKILL.md` | OpenCode skill with decode workflow + sandboxed benchmaxx protocol |
| `scripts/benchmaxx_session.sh` | Creates a sandbox copy for improvement sessions |
| `Dockerfile`, `Makefile`, `requirements.txt` | Run/deploy tooling |

---

## Benchmark results (test split, 180 held-out images)

| System | Decode rate | False decodes | Format match | Mean latency |
|---|---:|---:|---:|---:|
| OpenCV `QRCodeDetector` | 47.2% | 0 | — | 0.03s |
| ZXing-C++ baseline | 70.0% | 0 | — | 0.01s |
| QRmend AI (no AI model) | 85.6% | 1 | 100% | 1.96s |
| **QRmend AI + AI classifier (final)** | **86.1–86.7%** | **0** | **100%** | **1.6–1.7s** (median 0.16s) |

**Repair & regeneration (155–156 correct decodes):** repaired photo decodes independently with ZXing **99.4%**; repaired module accuracy **96.5%**; SSIM **0.72**; clean crop decodes **100%**; fresh QR decodes **100%**; fresh format match **100%**; fresh matrix bit-exact **100%**.

**Real-world check:** the original `Downloads/unnamed.jpg` (1920×1440 scratched Roborock sticker) decodes to `https://cn.roborock.com/downloadApp?isWx=1&mac=vacuum-a72_miapDFB1` in ~3.7s, repairs in 0.12s, and the repaired photo scans with ZXing.

See `docs/benchmark_results.md` for all iterations (v1 → v7) and failure analysis.

---


## Real-world benchmark & agentic fallback (Dec 2026)

- **Real dataset:** `real_data/dataset/` — **553 real photos** where both ZXing-C++ (QR-only) and OpenCV `QRCodeDetector` fail on the ground-truth payload (Wikimedia Commons 320, BoofCV v4 84, Roboflow supplemental 137, Dynamsoft challenging 4 + damaged/reflective video frames 7, Roborock sample 1). 232 payloads stored as SHA-256 per upstream privacy convention. See `real_data/README.md`.
- **Deterministic pipeline on real data:** 266/553 (48.1%), **0 false decodes**, mean 4.26s; on independent labeled sources (416, excluding Roboflow self-labeled) 129/416 (31.0%).
- **Agentic AI fallback:** `src/qrfix/agent.py` — DeepSeek `deepseek-ai/DeepSeek-V4.1-Flash-1214` (vision + native tool calling) with tools `view_image`, `run_python` (writes/runs its own Python scripts in a sandbox), `detect_grids`, `try_decode`, `decode_image_file`, `submit_result` (evidence-checked), `give_up`. Automatically invoked by `/api/fix` when deterministic fails (`QR_AGENT_FALLBACK=auto`).
- **Full 553 results (all 287 deterministic failures run):** deterministic 266/553 (48.1%, 0 false) → agentic fallback recovers **93/287 failures (32.4%)** with **0 false** (avg 11.3 steps, 42.8s, $0.0025/failure) → **combined 359/553 (64.9%), 0 false** (+16.8 pts); independent sources 222/416 (53.4%, 0 false). Vanilla single-call VLMs on all 553: Qwen3-VL-30B 3 correct / 158 false (28.6% false), Qwen3-VL-235B 2 correct / 66 false (11.9% false).
- **ChatGPT (vanilla):** not run — no OpenAI/ChatGPT API key in this environment (`OPENAI_BASE_URL` points to unreachable localhost ollama). Drop-in runner is ready: `python real_data/run_vanilla.py --provider openai --model gpt-4o --items real_data/agent_results.jsonl --out real_data/vanilla_chatgpt_gpt4o.jsonl` once `OPENAI_API_KEY` is provided.
- **URL guessing experiment:** `src/qrfix/url_guess.py` combines QR pixel log-likelihood (encoding candidate URLs into the detected QR format) with LLM URL priors and pixel-side beam search. On all 287 failures: truth appeared in candidate pool 7/287; LLM top-1 6/279 false; pixel weighting helps only when grid fixed_score is high (calibration: true URL rank-1 38/40 when grid ≥ 0.85, 48/131 overall). Kept as suggestion tool (`qrfix guess`), not auto-accepted. Details: `docs/url_guessing.md`. Full real benchmark: `docs/real_world_benchmark.md`.

## Quick start

```bash
cd /home/jastern33/qr-fixer
bash scripts/setup_env.sh          # installs deps into /tmp/opencode/qrlibs (or $QR_LIBS)
export PYTHONPATH=/tmp/opencode/qrlibs:$PWD/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Decode a damaged QR
python -m qrfix decode /home/jastern33/Downloads/unnamed.jpg --json

# Repair photo + clean crop + fresh same-format QR
python -m qrfix repair /home/jastern33/Downloads/unnamed.jpg -o repaired.png --crop clean.png --fresh fresh.png

# Agentic fallback directly on a hard image (DeepSeek + tools + script sandbox)
python -m qrfix agent real_data/sources/qr_benchmark/commons_images/commons_00041.jpg --json

# Fresh QR with exact format
python -m qrfix regen "https://cn.roborock.com/downloadApp?isWx=1&mac=vacuum-a72_miapDFB1" \
  -o qr.png --version 7 --ec M --mask 6

# Web app + API at http://127.0.0.1:8000
python -m qrfix serve --port 8000
```

Or with Docker:

```bash
docker build -t qrmend-ai .
docker run -p 8000:8000 qrmend-ai
```

API endpoints: `POST /api/fix` (multipart `file` → JSON with text, format, repaired/clean/fresh base64 PNG + SVG), `POST /api/decode`, `POST /api/repair`, `POST /api/regenerate`, `GET /api/health`.

---

## Website SEO pages
`/` · `/fix-qr-code` · `/qr-code-repair` · `/qr-code-recovery` · `/ai-qr-fixer` · `/pricing` · `/blog/how-to-fix-damaged-qr-code` · `/api-docs` · `/sitemap.xml` · `/robots.txt` · `/llms.txt`. Each has unique title/meta/H1, FAQ + SoftwareApplication JSON-LD, internal links.

## Mobile app
`mobile/` is a complete Expo React Native app (iOS + Android): camera/gallery, `/api/fix` upload, recovered text, three tabs (Repaired photo / Clean QR / Fresh QR), save/share/copy/open, free counter + Pro paywall placeholder. See `mobile/README.md` for EAS build steps.

---

## What we need from you to go live
1. Approve brand **QRmend AI** and buy domain(s) (`qrmend.ai` / `.com`) + support email.
2. Cloud hosting account (Fly.io/Render/Railway/AWS/GCP) + DNS access (Dockerfile ready).
3. Stripe account (web payments) + RevenueCat (app subscriptions).
4. Apple Developer Program ($99/yr) + Google Play Console ($25 one-time) + Expo/EAS account.
5. Legal entity + privacy/terms review + refund policy.
6. Optional: analytics (Plausible/GA4), Sentry, and any real damaged QR photos (with permission) to fine-tune the AI model.

Full details in `docs/strategy.md` §9.

## Limitations
- Recovery is impossible when too much structure/EC capacity is destroyed (e.g., large occlusion on EC L/M codes, cropped finder patterns, extreme blur). We return honest failure rather than false text.
- Synthetic benchmark numbers are on our own dataset; real-world performance should be tracked after launch (the Roborock photo is a real-world validation case).
- `mobile/` scaffold has not been compiled to store binaries in this sandbox (needs EAS + Apple/Google accounts).
- QR Code is a registered trademark of DENSO WAVE INCORPORATED; QRmend AI is not affiliated with DENSO WAVE.
