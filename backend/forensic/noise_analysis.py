"""Intensity- and texture-stratified local residual statistics."""

import cv2
import numpy as np

from .localization import cells, evidence, peer_deviation, raster, tail_score


def analyze(gray, block_size=32):
    if not 8 <= block_size <= 128:
        raise ValueError("Noise block size must be between 8 and 128.")
    parameters = {"block_size": block_size, "filter": "Gaussian 5x5", "sigma": 1.0,
                  "maximum_clipped_fraction": 0.25, "maximum_mean_gradient": 30}
    if min(gray.shape) < block_size:
        features = {"compared_blocks": 0, "total_blocks": 0,
                    "median_block_mad_sigma": None, "mean_block_variance": None}
        return (evidence(None, "Image has no complete noise-analysis block.", features, parameters),
                np.zeros(gray.shape, dtype=np.uint8))
    gray_float = gray.astype(np.float32)
    smooth = cv2.GaussianBlur(gray_float, (5, 5), 1.0)
    residual = cells(gray_float - smooth, block_size)
    original = cells(gray, block_size)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    texture = cells(cv2.magnitude(dx, dy), block_size).mean(axis=(2, 3))
    brightness = original.mean(axis=(2, 3))
    centered = residual - np.median(residual, axis=(2, 3), keepdims=True)
    sigma = 1.4826 * np.median(np.abs(centered), axis=(2, 3))
    clipped = ((original <= 5) | (original >= 250)).mean(axis=(2, 3))
    eligible = (clipped < 0.25) & (texture <= 30)
    grid, compared = peer_deviation(sigma, brightness, texture, eligible, floor=0.75)
    score = tail_score(grid[compared])
    explanation = ("The map compares local residual spread across similarly exposed and textured "
                   "blocks. Optical blur, denoising and scene detail can produce similar differences.")
    if score is None:
        explanation = "Insufficient comparable blocks after exposure and texture filtering."
    features = {"compared_blocks": int(compared.sum()), "total_blocks": int(grid.size),
                "median_block_mad_sigma": float(np.median(sigma[compared])) if compared.any() else None,
                "mean_block_variance": float(residual.var(axis=(2, 3))[compared].mean()) if compared.any() else None}
    return evidence(score, explanation, features, parameters), raster(grid, gray.shape, block_size)
