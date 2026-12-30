"""Pixel-wise repair of damaged QR images and fresh QR regeneration."""
from __future__ import annotations

import io
from typing import Optional, Tuple

import cv2
import numpy as np
import qrcode
import qrcode.image.svg

from .decoder import DecodeResult
from .geometry import rectified
from . import qrspec


def _fill_nan_smooth(grid: np.ndarray, valid: np.ndarray, sigma: float = 1.2):
    """Fill invalid entries of an (N,N,C) or (N,N) array with nearest valid values, then smooth."""
    g = grid.astype(np.float32).copy()
    if g.ndim == 2:
        g = g[:, :, None]
    out = g.copy()
    h, w, ch = g.shape
    for c in range(ch):
        plane = g[:, :, c].copy()
        mask = valid.astype(np.uint8)
        if mask.sum() == 0:
            plane[:] = 200.0
        elif mask.sum() == mask.size:
            pass
        else:
            # nearest valid fill via distance transform
            dist, labels = cv2.distanceTransformWithLabels(1 - mask, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
            # labels index pixels in the zero-mask; build lookup
            ys, xs = np.where(mask > 0)
            # map label -> value
            lut = np.zeros((labels.max() + 1,), np.float32)
            for y, x in zip(ys, xs):
                lut[labels[y, x]] = plane[y, x]
            filled = lut[labels]
            plane = np.where(mask > 0, plane, filled)
        plane = cv2.GaussianBlur(plane, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
        out[:, :, c] = plane
    return out if grid.ndim == 3 else out[:, :, 0]


def estimate_module_colors(rect_bgr: np.ndarray, matrix: np.ndarray, S: int = 24):
    """Estimate per-module paper and ink RGB colors from a rectified image + clean matrix."""
    N = matrix.shape[0]
    b = rect_bgr.reshape(N, S, N, S, 3).transpose(0, 2, 1, 3, 4)  # (N,N,S,S,3)
    c0, c1 = int(S * 0.25), int(S * 0.75)
    cen = b[:, :, c0:c1, c0:c1, :].reshape(N, N, -1, 3)
    mod_med = np.median(cen, axis=2).astype(np.float32)  # (N,N,3)
    light_mask = ~matrix
    dark_mask = matrix
    paper = _fill_nan_smooth(mod_med, light_mask, sigma=1.5)
    ink = _fill_nan_smooth(mod_med, dark_mask, sigma=1.5)
    # Sanity: paper should be brighter than ink. If not (e.g., inverted/odd lighting), fall back to global percentiles
    if float(np.median(paper)) < float(np.median(ink)):
        flat = mod_med.reshape(-1, 3)
        lum = flat.mean(axis=1)
        hi = flat[lum >= np.percentile(lum, 75)].mean(axis=0)
        lo = flat[lum <= np.percentile(lum, 25)].mean(axis=0)
        paper[:] = hi
        ink[:] = lo
    return paper, ink


def repair_image(image_bgr: np.ndarray, result: DecodeResult, S: int = 24,
                 clean_quiet_zone: bool = True) -> np.ndarray:
    """Pixel-wise repair: repaint QR modules in place using the decoded clean matrix while
    preserving the original photo's lighting, paper/ink color and everything outside the symbol."""
    if not result.ok or result.matrix is None or result.H is None:
        raise ValueError("Cannot repair: no valid decode result with matrix/geometry")
    N = result.N
    matrix = result.matrix
    # Rectify the original image around the symbol with 1 module margin
    rect = rectified(image_bgr, result.H, N, S=S, border=1)
    # Inner symbol region
    inner = rect[S:S + N * S, S:S + N * S]
    paper, ink = estimate_module_colors(inner, matrix, S=S)
    # Build target rectified inner image: fill each module cell with local ink/paper color
    target = np.zeros_like(inner, dtype=np.float32)
    for r in range(N):
        y0, y1 = r * S, (r + 1) * S
        for c in range(N):
            x0, x1 = c * S, (c + 1) * S
            col = ink[r, c] if matrix[r, c] else paper[r, c]
            target[y0:y1, x0:x1] = col
    # Add subtle texture/noise matching original paper to avoid a flat plastic look
    rng = np.random.default_rng(12345)
    noise = rng.normal(0, 2.5, target.shape[:2]).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (3, 3), 0)
    target += noise[:, :, None]
    # Soften module boundaries slightly (anti-aliasing) while keeping module centers exact
    target = cv2.GaussianBlur(target, (3, 3), 0.6)
    target = np.clip(target, 0, 255).astype(np.uint8)
    # Feather mask: full replacement inside symbol, slight margin 0.35 module at outer boundary
    full_rect = rect.copy()
    full_rect[S:S + N * S, S:S + N * S] = target
    if clean_quiet_zone:
        # clean 1-module margin around symbol using paper color estimate
        edge_paper = np.median(paper.reshape(-1, 3), axis=0)
        m = S
        # top/bottom/left/right margin strips
        full_rect[:m, :, :] = edge_paper.astype(np.uint8)
        full_rect[-m:, :, :] = edge_paper.astype(np.uint8)
        full_rect[:, :m, :] = edge_paper.astype(np.uint8)
        full_rect[:, -m:, :] = edge_paper.astype(np.uint8)
    # Warp repaired rectified patch back to original image coordinates and composite inside symbol+margin polygon
    H = result.H
    # Map original image pixel -> rectified pixel: (x,y) = S * (H^-1 (X,Y) + 1)
    Hinv = np.linalg.inv(H)
    M = np.array([[S, 0, S], [0, S, S], [0, 0, 1]], dtype=np.float64) @ Hinv
    warped = cv2.warpPerspective(full_rect, M, (image_bgr.shape[1], image_bgr.shape[0]),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    # Mask polygon covering symbol + 0.8 module margin
    poly_src = np.float32([[[-0.8, -0.8]], [[N + 0.8, -0.8]], [[N + 0.8, N + 0.8]], [[-0.8, N + 0.8]]])
    poly = cv2.perspectiveTransform(poly_src, H).reshape(4, 2)
    mask = np.zeros(image_bgr.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 255)
    mask_soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (5, 5), 0)[:, :, None]
    repaired = warped.astype(np.float32) * mask_soft + image_bgr.astype(np.float32) * (1 - mask_soft)
    return np.clip(repaired, 0, 255).astype(np.uint8)


def make_clean_crop(image_bgr: np.ndarray, result: DecodeResult, S: int = 24, border: int = 4) -> np.ndarray:
    """Return a rectified, clean QR crop with quiet zone (for download)."""
    if not result.ok or result.matrix is None or result.H is None:
        raise ValueError("Cannot make clean crop without a valid decode result")
    N = result.N
    rect = rectified(image_bgr, result.H, N, S=S, border=1)
    inner = rect[S:S + N * S, S:S + N * S]
    paper, ink = estimate_module_colors(inner, result.matrix, S=S)
    canvas = np.zeros(((N + 2 * border) * S, (N + 2 * border) * S, 3), np.float32)
    paper_global = np.median(paper.reshape(-1, 3), axis=0)
    ink_global = np.median(ink.reshape(-1, 3), axis=0)
    # For the clean crop, normalize to a bright paper and dark ink for maximum contrast
    paper_c = np.clip(paper_global * 1.04, 0, 255)
    ink_c = np.clip(ink_global * 0.75, 0, 255)
    # If paper isn't bright enough, use white; if ink isn't dark enough, use black
    if paper_c.mean() < 190:
        paper_c = np.array([255, 255, 255], np.float32)
    if ink_c.mean() > 80:
        ink_c = np.array([15, 15, 15], np.float32)
    canvas[:, :] = paper_c
    for r in range(N):
        for c in range(N):
            if result.matrix[r, c]:
                y0, y1 = (border + r) * S, (border + r + 1) * S
                x0, x1 = (border + c) * S, (border + c + 1) * S
                canvas[y0:y1, x0:x1] = ink_c
    return np.clip(canvas, 0, 255).astype(np.uint8)


def fresh_qr_image(text: str, version: Optional[int] = None, ec: str = "Q", mask: Optional[int] = None,
                   box_size: int = 12, border: int = 4):
    """Generate a fresh clean QR code (PIL RGB image) with optional exact version/ec/mask."""
    ec_const = qrspec.EC_CONST[ec]
    qr = qrcode.QRCode(version=version, error_correction=ec_const, mask_pattern=mask,
                       box_size=box_size, border=border)
    qr.add_data(text)
    qr.make(fit=(version is None))
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    meta = {"version": qr.version, "ec": ec, "mask": qr.mask_pattern, "modules": len(qr.modules)}
    return img, meta


def fresh_qr_svg(text: str, version: Optional[int] = None, ec: str = "Q", mask: Optional[int] = None,
                 border: int = 4) -> str:
    ec_const = qrspec.EC_CONST[ec]
    qr = qrcode.QRCode(version=version, error_correction=ec_const, mask_pattern=mask, border=border,
                       image_factory=qrcode.image.svg.SvgPathImage)
    qr.add_data(text)
    qr.make(fit=(version is None))
    buf = io.BytesIO()
    qr.make_image().save(buf)
    return buf.getvalue().decode("utf-8")
