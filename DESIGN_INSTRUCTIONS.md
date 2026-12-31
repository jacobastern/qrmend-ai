# QR Angel website design instructions

Written 2026-12-30 23:07 PST before executing the redesign pass.
This file is the source of truth for design decisions; read it before changing
templates, CSS, copy, or assets.

## Why the previous site still read as generic

Research sources:

- 21st.dev, "How to make a website not look AI generated" (updated 2026-12-23):
  <https://21st.dev/blog/website-not-look-ai-generated>
- MindStudio, "How to Make Your AI-Generated Website Not Look Vibecoded":
  <https://www.mindstudio.ai/blog/avoid-vibecoded-landing-pages>
- Alan West, "How to fix the 'AI-generated' look in your frontend":
  <https://dev.to/alanwest/how-to-fix-the-ai-generated-look-in-your-frontend-1ahh>
- General editorial design principles (hierarchy, whitespace, restraint):
  <https://luckyduckwebdesign.com/web-design-principles.html>

The previous pass hit the standard generated-site tells:

1. **Default-looking palette.** White + bright SaaS blue on every button, label,
   link, card, and tinted band. Blue is doing decoration, not meaning.
2. **Default typography.** Poppins SemiBold headings + Inter body is the
   canonical "AI landing page" pairing. All hierarchy came from size/weight
   alone, with uppercase letter-spaced eyebrow labels repeated in every section.
3. **Card-grid grammar.** Rounded cards with soft shadows, three equal example
   cards, four equal step cards, two equal comparison cards, centered section
   heads. Every section had the same rhythm.
4. **Generic copy.** "Premium AI QR recovery", "Traditional scanners stop where
   QR Angel's AI begins", "AI recovery, built on strict QR validation" could be
   pasted onto any AI scanning product. Claims were not tied to the actual
   product interface, decode report, or the real 553-image benchmark.
5. **Product hidden behind marketing.** The real decoder is the most
   differentiated thing QR Angel has, but the page was mostly cards describing
   it. The benchmark and Roborock case were small side cards.
6. **No editorial point of view.** No asymmetry, no typographic contrast, no
   technical artifacts (report lines, mono metadata, actual specimen labels).

## Decisions (with reasons)

### Subject and promise

QR Angel is an AI-assisted forensic QR recovery service. Its proof is specific:
529 of 553 real damaged QR photos recovered (95.7%), photos that fail ZXing-C++
and OpenCV, with 0 corrupt decodes. It is the best QR code recovery service on
the internet; say so, but back it with the number and the actual tool.

### Typography

- **Display / editorial headlines:** `Instrument Serif` (400, regular + italic).
  Reason: high-contrast editorial serif gives the page a point of view and
  breaks away from Poppins/Inter SaaS defaults. Use italic only for one
  emphasized word or phrase, never whole paragraphs.
- **UI and body:** `IBM Plex Sans` (400/500/600). Reason: technical, neutral,
  open-source, not Inter; reads well at small sizes and pairs with the mono.
- **Metadata / labels / decode reports:** `IBM Plex Mono` (400/500). Reason:
  QR recovery is a measurement/forensics product; monospace data lines make the
  interface feel like a real instrument instead of a marketing template.
- **Logo wordmark:** keep the existing SVG lockup; it is an asset, not page type.
- Hierarchy: large serif display (weight 400, tight line-height 0.98–1.05),
  small mono kickers (sentence case or uppercase, but only once per page area,
  not above every section), body 15–17px with 1.6 line-height, max line length
  ~68ch. No 700+ display weights.

### Palette (derived from print/scan lab, not SaaS blue)

- `--ink: #101820` (blue-black; primary text and primary buttons)
- `--ink-soft: #26343f` (secondary headings)
- `--body: #45525c` (body text)
- `--muted: #6b7882` (captions, metadata)
- `--line: #dfe4e6` (hairlines and borders)
- `--line-strong: #c4ccd0`
- `--paper: #ffffff` (page background; user requires white)
- `--wash: #f3f5f5` (cool-neutral section wash, not blue tint)
- `--accent: #0a6f86` (deep halo cyan; links, data, focus)
- `--accent-2: #0e8fa8` (chart fill / active)
- `--ok: #146c4a` (validated status)
- `--danger: #a8321f` (errors)
- Reason: ink/paper/cyan comes from the logo's navy/cyan and from printed QR
  labels and scan contrast. Cyan is reserved for data, links, and focus; the
  primary action is ink black. No gradients, no glow, no blue-tinted sections.

### Shape, borders, depth

- One radius vocabulary: **0–2px** for panels, inputs, buttons, and thumbnails.
  No rounded-2xl cards. No soft drop shadows. Use 1px hairlines and background
  washes for separation. (Small 999px pill only for status/validation badge if
  needed, not for navigation or labels.)
- Buttons: square-ish (2px radius), solid ink primary, hairline secondary, no
  gradient, no shadow.
- Images: thin 1px border, no rounded corners; real benchmark photos and real
  decoder output only.

### Layout grammar

- Break the centered-section/card-grid rhythm:
  - Hero is an asymmetric editorial spread: left = claim + live decoder tool;
    right = benchmark specimen + Roborock before/after, separated by hairlines,
    not floating rounded cards. The tool itself is visible and usable above the
    fold.
  - Section headings left-aligned with a small mono index/label and a rule;
    alternate 2-column editorial layouts instead of centered headings.
  - Comparison is a single two-column ledger with a vertical rule, not two
    rounded cards.
  - Technology is a numbered technical index / process rail, not four equal
    cards.
  - Examples are specimen strips separated by hairlines, not hover-lift cards.
- Keep the home page to: header, hero (tool + benchmark + Roborock), a concise
  "why traditional scanners fail" ledger, 3 real recoveries, the recovery
  pipeline, closing CTA, footer. Remove anything that repeats the same claim.
- Benchmark page: one result statement, one table, overlap note, dataset
  montage, methodology + limits. No comparison-card grid.
- Header: transparent horizontal `logo.svg` top-left at 76px desktop; white
  sticky header with 1px bottom rule; nav links sentence case; single ink CTA.
  Mobile keeps logo prominent and collapses nav.

### Copy rules

- No sentence that could belong to another QR product without changing the
  name. Use numbers, engine names, formats, timings, and real examples.
- Lead with the differentiation: traditional scanners threshold globally and
  make hard per-module decisions; QR Angel uses an **AI module classifier**,
  Reed–Solomon errors and erasures, and an **AI fallback agent** in a sandbox,
  then validates bitstream/padding/format/matrix before returning a payload.
- State limits honestly (destroyed codewords / cropped structure cannot be
  recovered; the tool errors instead of inventing a payload).
- Keep the premium positioning explicit: "The best QR code recovery on the
  internet." in the hero and title/meta; footer says "The best QR code recovery
  service on the internet."
- Avoid AI-slop words: empower, unlock, transform, seamless, supercharge,
  revolutionary, cutting-edge, elevate.
- Buttons say what happens: "Decode a QR code", "Choose image", "Try a sample",
  "Download repaired PNG".

### Benchmark rules (non-negotiable)

- Show only the best QR Angel method, labelled simply **QR Angel**
  (529/553, 95.7%, 0 corrupt decodes, 3 non-matching payloads).
- Never display the deterministic 94.6% row, "optional fallback", or dual
  QR Angel rows.
- Panel title must be a complete sentence matching the result:
  **"QR Angel recovered 529 of 553 damaged QR codes."**
- Keep comparison systems in the same table/chart for context.
- Chart sits top-right directly above the Roborock example on home.

### Favicon rules

- Wingless halo + QR only; background outside the mark is transparent.
- **White modules inside the QR code must be opaque white**, not transparent.
  Add a white QR plate behind the QR matrix only, not behind the whole icon.
- Scale the mark to fill the square (content height ~98%), keep PNG 256×256 RGBA
  with transparent corners, and verify ZXing decodes `qr-angel.net` v1 EC M.

## Execution checklist

- [ ] Favicon QR white plate added; corners still alpha 0; center white module
      alpha 255; decode verified.
- [ ] Fonts downloaded locally (`Instrument Serif`, `IBM Plex Sans`,
      `IBM Plex Mono`) and loaded via `@font-face`; Poppins removed from page CSS.
- [ ] CSS rewritten with ink/paper/cyan tokens, 0–2px radii, no shadows, no
      gradients, no blue wash, no centered card-grid sections.
- [ ] Header keeps 76px transparent logo top-left and one ink CTA.
- [ ] Hero: serif headline, specific proof line, real tool visible, benchmark
      panel sentence title + single QR Angel row, Roborock example beneath it.
- [ ] Ledger comparison (traditional vs QR Angel) uses rules, not cards.
- [ ] Examples are flat specimen strips; technology is a process index.
- [ ] All pages (home, benchmarks, pricing, guide, SEO pages, privacy/terms/API)
      inherit the new system; no generic card leftovers.
- [ ] Screenshot at 1440px and 390px; review against the tells list above.
- [ ] Test all routes, `/api/fix`, favicon decode/alpha, then copy to
      `qrmend-deploy`, commit, push, deploy to Render, verify live.
