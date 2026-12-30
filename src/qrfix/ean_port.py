"""Exact Python ports of EAN Check's public client-side preprocessing helpers.

Reverse engineered from the public JS chunks served by eancheck.com/qr-code-recovery:
  - gaussian_blur_js: module 32177 internal `a(t,w,h,r)` (box-blur approximation for r>=2.5, else Gaussian)
  - backproject_js:   export `a` (iterative unsharp/back-projection, 8 iterations by default)
  - unsharp_js:       export `N` (single-pass unsharp mask)
  - adaptive_threshold_js: export `B` (integral-image local mean threshold)
  - upscale2_js:      export `S` (2x bilinear, center-aligned)
  - threshold_js:     export `p` (<= threshold -> 0 else 255)
  - otsu_js:          export `u` (Otsu threshold value)
  - resize_box_js:    export `Q` (area/box resize to max side)
  - to_gray_js:       export `C` (0.299/0.587/0.114)
All functions operate on numpy arrays and preserve JS Uint8ClampedArray rounding/clamping.
"""
from __future__ import annotations

import math
import cv2
import numpy as np


def _clamp_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def to_gray_js(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    # input BGR -> RGB coefficients 0.299 R + 0.587 G + 0.114 B
    b = image[..., 0].astype(np.float32)
    g = image[..., 1].astype(np.float32)
    r = image[..., 2].astype(np.float32)
    return _clamp_u8(0.299 * r + 0.587 * g + 0.114 * b)


def resize_box_js(image: np.ndarray, max_side: int) -> np.ndarray:
    """Area/box resize so max side <= max_side (EAN's Q(t,e), fast INTER_AREA equivalent)."""
    h, w = image.shape[:2]
    scale = max(w, h) / float(max_side)
    if scale <= 1.0:
        return image.copy()
    nw = max(1, int(math.floor(w / scale + 0.5)))
    nh = max(1, int(math.floor(h / scale + 0.5)))
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)


def _box_blur_axis(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    # box mean with clamped edges, matching EAN's sliding window
    k = 2 * r + 1
    return cv2.blur(a.astype(np.float32, copy=False), (k, 1) if axis == 0 else (1, k),
                    borderType=cv2.BORDER_REPLICATE)


def gaussian_blur_js(img: np.ndarray, sigma: float) -> np.ndarray:
    """Port of EAN's internal separable Gaussian `a(t,w,h,r)` returning Float32Array."""
    a = img.astype(np.float32, copy=False)
    if sigma >= 2.5:
        r = int(math.floor((math.sqrt(4.0 * sigma * sigma + 1.0) - 1.0) / 2.0 + 0.5))
        for _ in range(3):
            a = _box_blur_axis(a, r, axis=0)
            a = _box_blur_axis(a, r, axis=1)
        return a.astype(np.float32)
    r = max(1, int(math.ceil(2.5 * sigma)))
    t = np.arange(-r, r + 1, dtype=np.float32)
    w = np.exp(-(t * t) / (2.0 * sigma * sigma)).astype(np.float32)
    w /= w.sum()
    # separable convolution with clamped edges (same as JS loops)
    out = cv2.sepFilter2D(a, cv2.CV_32F, w, w, borderType=cv2.BORDER_REPLICATE)
    return out.astype(np.float32)


def unsharp_js(gray: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    g = gray.astype(np.float32, copy=False)
    blur = gaussian_blur_js(g, sigma)
    return _clamp_u8(g + amount * (g - blur))


def backproject_js(gray: np.ndarray, sigma: float, iterations: int = 8) -> np.ndarray:
    """Port of EAN's `a(t,e,n=8)`: iterative blur back-projection."""
    orig = gray.astype(np.float32, copy=False)
    r = orig.copy()
    for _ in range(iterations):
        n = gaussian_blur_js(r, sigma)
        r = np.clip(r + orig - n, 0.0, 255.0)
    return _clamp_u8(r)


def adaptive_threshold_js(gray: np.ndarray, window_frac: float, offset: float) -> np.ndarray:
    """Port of EAN's B(t,e,a): integral-image local mean threshold (fast boxFilter equivalent)."""
    h, w = gray.shape[:2]
    g = gray.astype(np.float32)
    rad = max(4, int(math.floor(min(w, h) * window_frac / 2.0 + 0.5)))
    k = (2 * rad, 2 * rad)
    s = cv2.boxFilter(g, -1, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    area = cv2.boxFilter(np.ones_like(g), -1, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    mean = s / np.maximum(area, 1.0)
    return np.where(g < mean - offset, 0, 255).astype(np.uint8)


def upscale2_js(gray: np.ndarray) -> np.ndarray:
    """Port of EAN's S(t): 2x bilinear, center-aligned (OpenCV half-pixel mapping matches)."""
    h, w = gray.shape[:2]
    return cv2.resize(gray, (2 * w, 2 * h), interpolation=cv2.INTER_LINEAR)


def threshold_js(gray: np.ndarray, thr: float) -> np.ndarray:
    return np.where(gray <= thr, 0, 255).astype(np.uint8)


def otsu_js(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.int64)
    total = int(gray.size)
    total_sum = int(np.dot(np.arange(256), hist))
    r = 0
    i = 0
    best = 0
    thresh = 127
    for t in range(256):
        r += int(hist[t])
        i += t * int(hist[t])
        if r == 0:
            continue
        if r == total:
            break
        h = i / r - (total_sum - i) / (total - r)
        f = r * (total - r) * h * h
        if f > best:
            best = f
            thresh = t
    return thresh
