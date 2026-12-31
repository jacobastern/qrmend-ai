# QR Angel iteration log

- 2026-12-31 07:07 UTC — Started design research and redesign pass; wrote DESIGN_INSTRUCTIONS.md; fixed favicon QR white plate.
- 2026-12-31 07:09 UTC — Favicon verified: white modules opaque (QR plate alpha 255), outer background transparent (corners alpha 0), content height 98%, decodes qr-angel.net v1 EC M.
- 2026-12-31 07:10 UTC — Downloaded local Instrument Serif + IBM Plex Sans/Mono woff2 fonts; rewrote base.html and style.css to editorial ink/paper/cyan system; updated home copy and OG image generator.
- 2026-12-31 07:12 UTC — Local screenshot review desktop/mobile; fixed dropzone wrapping, mobile nav strip, report column widths; verified sample upload and Try this example end-to-end.
- 2026-12-31 07:13 UTC — Integrated privacy/terms/api-docs into shared layout; removed unused Poppins fonts; regenerated editorial OG image; verified no horizontal overflow at 1280/1024/768/390 across routes.
- 2026-12-31 07:15 UTC — Deployed commit 4d92d0c (Render dep-dcr01vuc6qcc73fvikeg live); verified live fonts/CSS/panel/single row/favicon opaque QR plate + transparent corners + decode.
- 2026-12-31 07:17 UTC — Merged hero benchmark + Roborock into one specimen sheet, made mobile header non-sticky, added reduced-motion + apple-touch-icon; audited all internal links 200 and mobile result overflow 0.
