"""AI module-level classifier for damaged QR codes.

Extracts handcrafted patch statistics from each rectified module cell (intensity
percentiles, texture/gradient, local illumination, scratch cues) and predicts
P(module is dark) plus a confidence. Trained on the synthetic damaged QR dataset.
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

FEATURE_NAMES: List[str] = []


def extract_module_features(rect_gray: np.ndarray, N: int, S: int = 20) -> np.ndarray:
    """Return (N, N, F) float32 feature tensor from a rectified grayscale QR image."""
    rect = rect_gray.astype(np.float32)
    b = rect.reshape(N, S, N, S).transpose(0, 2, 1, 3)  # (N,N,S,S)
    c0, c1 = int(S * 0.18), int(S * 0.82)
    cen = b[:, :, c0:c1, c0:c1].reshape(N, N, -1)
    feats = []
    for p in (5, 10, 20, 30, 40, 50, 60, 70, 80, 90):
        feats.append(np.percentile(cen, p, axis=2))
    feats.append(cen.mean(axis=2))
    feats.append(cen.std(axis=2))
    feats.append(cen.min(axis=2))
    feats.append(cen.max(axis=2))
    srt = np.sort(cen, axis=2)
    k = srt.shape[2]
    feats.append(srt[:, :, :max(1, k // 4)].mean(axis=2))
    feats.append(srt[:, :, -max(1, k // 4):].mean(axis=2))
    for t in (70, 90, 110, 130, 150, 170, 190, 210):
        feats.append((cen < t).mean(axis=2))
    # gradients / texture
    gx = cv2.Sobel(rect, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(rect, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    lap = cv2.Laplacian(rect, cv2.CV_32F, ksize=3)
    for arr in (np.abs(gx), np.abs(gy), mag, np.abs(lap)):
        cell = arr.reshape(N, S, N, S).transpose(0, 2, 1, 3)[:, :, c0:c1, c0:c1].reshape(N, N, -1)
        feats.append(cell.mean(axis=2))
        feats.append(cell.std(axis=2))
    # local illumination / neighborhood contrast
    mean_map = feats[10]
    blur5 = cv2.blur(mean_map, (5, 5), borderType=cv2.BORDER_REPLICATE)
    blur11 = cv2.blur(mean_map, (11, 11), borderType=cv2.BORDER_REPLICATE)
    feats.append(mean_map - blur5)
    feats.append(mean_map - blur11)
    feats.append(blur5 - blur11)
    # center vs border contrast (alignment / edge bleed)
    border = b.reshape(N, N, -1)
    feats.append(border.mean(axis=2) - cen.mean(axis=2))
    # within-image normalized features (handles global lighting/contrast variation)
    for idx in (2, 4, 5, 10, 11):
        f = feats[idx]
        med = float(np.median(f))
        iqr = float(np.percentile(f, 75) - np.percentile(f, 25)) + 1e-3
        feats.append((f - med) / iqr)
    # rank feature for mean
    flat = mean_map.ravel()
    order = np.argsort(np.argsort(flat)).astype(np.float32) / max(1, flat.size - 1)
    feats.append(order.reshape(N, N))
    out = np.stack(feats, axis=-1).astype(np.float32)
    return out


def predict_module_probs(rect_gray: np.ndarray, N: int, S: int = 20, model=None) -> np.ndarray:
    if model is None:
        raise ValueError("model required")
    feats = extract_module_features(rect_gray, N, S=S)
    flat = feats.reshape(-1, feats.shape[-1])
    flat = np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(flat)[:, 1]
    else:
        probs = model.predict(flat).astype(np.float32)
    return probs.reshape(N, N).astype(np.float32)


def load_model(path: str):
    import joblib
    return joblib.load(path)


def save_model(model, path: str):
    import joblib
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path, compress=3)
