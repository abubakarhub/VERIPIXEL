"""Provisional weighted evidence, with explicit signal availability and coverage."""

import math

import numpy as np


DEFAULT_WEIGHTS = {"copy_move": 0.35, "ela": 0.25, "noise": 0.25, "dct": 0.15}
WEIGHT_ALIASES = {"C": "copy_move", "E": "ela", "N": "noise", "D": "dct"}


def fuse(detectors, maps, shape, weights=None):
    configured = DEFAULT_WEIGHTS.copy()
    if weights is not None:
        for name, value in weights.items():
            name = WEIGHT_ALIASES.get(name, name)
            if name not in configured or not math.isfinite(value) or value < 0:
                raise ValueError("Fusion weights must be finite nonnegative weights for C, E, N and D.")
            configured[name] = float(value)
    total = sum(configured.values())
    if total == 0:
        raise ValueError("At least one fusion weight must be positive.")
    available = {name: detector["score"] for name, detector in detectors.items()
                 if detector["applicable"] and detector["score"] is not None}
    copy_methods = [name for name in ("sift", "orb") if name in available]
    signals = {name: available[name] for name in ("ela", "noise", "dct") if name in available}
    if copy_methods:
        signals["copy_move"] = max(available[name] for name in copy_methods)
    retained = sum(configured[name] for name in signals)
    effective = {name: (configured[name] / retained if retained and name in signals else 0.0)
                 for name in configured}
    coverage = retained / total
    score = sum(effective[name] * value for name, value in signals.items()) if retained else None
    if score is None or coverage < 0.60:
        status = "inconclusive"
    elif score < 0.40:
        status = "low"
    elif score < 0.70:
        status = "moderate"
    else:
        status = "high"
    heat = np.zeros(shape, dtype=np.float32)
    if copy_methods:
        copy_support = np.zeros(shape, np.float32)
        for name in copy_methods:
            copy_support = np.maximum(copy_support, maps[name] * available[name])
        heat += effective["copy_move"] * copy_support
    inconsistencies = {}
    for name in ("ela", "noise", "dct"):
        if name in signals:
            heat += effective[name] * maps["ela_anomaly" if name == "ela" else name]
            inconsistencies[name] = signals[name]
    result = {
        "score": score, "status": status, "coverage": coverage, "weights": effective,
        "configured_weights": configured, "copy_move_score": signals.get("copy_move"),
        "inconsistency_scores": inconsistencies,
        "explanation": ("Provisional weighted evidence from available signals. Copy-move uses the "
                        "stronger available descriptor. Residual, noise and frequency differences "
                        "provide indirect splicing indicators. Metadata is excluded. Scores and "
                        "spatial intensities are uncalibrated."),
        "map_kind": "weighted block anomalies and approximate supports on both sides of a match",
    }
    return result, np.rint(heat).clip(0, 255).astype(np.uint8)
