"""Local statistics from aligned 8x8 orthonormal DCTs of luminance."""

import numpy as np
from scipy.fft import dctn

from .localization import cells, evidence, peer_deviation, raster, tail_score


def analyze(gray):
    blocks = cells(gray, 8)
    rows, cols = blocks.shape[:2]
    params = {"block_size": 8, "comparison_cell_size": 32, "dct": "orthonormal type II"}
    empty = np.zeros(gray.shape, dtype=np.uint8)
    if rows == 0 or cols == 0:
        return evidence(None, "Image has no complete 8x8 block.", {"blocks": 0}, params), empty
    coeff = dctn(blocks.astype(np.float32) - 128, axes=(2, 3), norm="ortho")
    coeff[:, :, 0, 0] = 0
    freq = np.add.outer(np.arange(8), np.arange(8))
    energy = np.sum(np.square(coeff), axis=(2, 3))
    high = np.sum(np.square(coeff[:, :, freq >= 6]), axis=2)
    # Exclude DC when describing the AC histogram, retaining raw coefficient units.
    bins = [0, 1, 2, 4, 8, 16, 32, 64, 128, np.inf]
    counts, _ = np.histogram(np.abs(coeff[:, :, freq > 0]), bins=bins)
    # Compare smoothed high-frequency energy fractions in 4x4 groups of DCT blocks.
    grouped = cells(energy, 4)
    group_energy = grouped.sum(axis=(2, 3))
    fraction = cells(high, 4).sum(axis=(2, 3)) / np.maximum(group_energy, 1e-5)
    gray_cells = cells(gray, 32)
    light = gray_cells.mean(axis=(2, 3))
    texture = np.sqrt(grouped.mean(axis=(2, 3)) / 64)
    grid, compared = peer_deviation(fraction, light, texture, group_energy >= 128, floor=0.025)
    score = tail_score(grid[compared])
    # Compare mean step across aligned grid lines with steps inside the same blocks.
    aligned = gray[:rows * 8, :cols * 8].astype(np.int16)
    steps_x = np.abs(np.diff(aligned, axis=1))
    steps_y = np.abs(np.diff(aligned, axis=0))
    x_boundary = np.arange(1, aligned.shape[1]) % 8 == 0
    y_boundary = np.arange(1, aligned.shape[0]) % 8 == 0
    boundary_n = aligned.shape[0] * x_boundary.sum() + aligned.shape[1] * y_boundary.sum()
    boundary_sum = steps_x[:, x_boundary].sum() + steps_y[y_boundary].sum()
    internal_n = steps_x.size + steps_y.size - boundary_n
    internal_mean = (steps_x.sum() + steps_y.sum() - boundary_sum) / max(1, internal_n)
    features = {"blocks": int(rows * cols), "mean_ac_energy": float(energy.mean()),
                "compared_cells": int(compared.sum()), "ac_histogram_counts": counts.tolist(),
                "ac_histogram_lower_bounds": bins[:-1],
                "boundary_to_interior_step": float(boundary_sum / boundary_n / max(1.0, internal_mean))
                if boundary_n else None}
    explanation = ("Local high-frequency AC energy fractions differ with texture, edges and processing. "
                   "The 8x8 grid is aligned to the decoded top-left pixel. Double JPEG compression is untested.")
    if score is None:
        explanation = "Too few textured, comparable 32-pixel cells to score local DCT variation."
    return evidence(score, explanation, features, params), raster(grid, gray.shape, 32)
