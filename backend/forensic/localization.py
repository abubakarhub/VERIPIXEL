"""Utilities for block-aligned evidence. All scores use encoded image coordinates."""

import numpy as np


def cells(a, size):
    """A (rows, columns, size, size) view of complete, top-left-aligned blocks."""
    h, w = a.shape
    rows, cols = h // size, w // size
    return a[:rows * size, :cols * size].reshape(rows, size, cols, size).transpose(0, 2, 1, 3)


def raster(grid, shape, size):
    """Paint complete blocks only. Partial blocks at the boundary have no evidence."""
    result = np.zeros(shape, dtype=np.uint8)
    pixels = np.rint(255 * np.clip(grid, 0, 1)).astype(np.uint8)
    rows, cols = pixels.shape
    result[:rows * size, :cols * size] = pixels.repeat(size, axis=0).repeat(size, axis=1)
    return result


def peer_deviation(values, brightness, texture, eligible, floor, two_sided=True):
    """Compare each cell with peers of similar brightness and edge activity."""
    intensity_band = np.digitize(brightness, [64, 128, 192])
    texture_band = np.digitize(texture, [4, 12, 30])
    eligible = np.asarray(eligible, dtype=bool)
    scores = np.zeros(values.shape, dtype=np.float32)
    compared = np.zeros(values.shape, dtype=bool)
    for light in range(4):
        for detail in range(4):
            target = eligible & (intensity_band == light) & (texture_band == detail)
            if not target.any():
                continue
            peers = target
            if np.count_nonzero(peers) < 5:
                peers = eligible & (np.abs(intensity_band - light) <= 1) & (texture_band == detail)
            if np.count_nonzero(peers) < 5:
                continue
            center = np.median(values[peers])
            scale = max(float(floor), 1.4826 * np.median(np.abs(values[peers] - center)))
            z = (values[target] - center) / scale
            if two_sided:
                z = np.abs(z)
            scores[target] = np.clip((z - 1.5) / 4.5, 0, 1)
            compared[target] = True
    return scores, compared


def tail_score(scores):
    """Mean of the most unusual 5% of eligible blocks (at least two when possible)."""
    if not scores.size:
        return None
    count = min(scores.size, max(2, int(np.ceil(scores.size * 0.05))))
    return float(np.mean(np.partition(scores.ravel(), -count)[-count:]))


def evidence(score, explanation, features, parameters, **extra):
    return {
        "applicable": score is not None,
        "score": None if score is None else float(np.clip(score, 0, 1)),
        "explanation": explanation,
        "features": features,
        "parameters": parameters,
        **extra,
    }
