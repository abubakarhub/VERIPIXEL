"""Public entry points. Use untouched decoded RGB at the encoded image dimensions."""

from time import perf_counter

import cv2
import numpy as np

from . import copy_move, dct_analysis, ela, noise_analysis
from .fusion import DEFAULT_WEIGHTS, fuse


DETECTORS = ("sift", "orb", "ela", "noise", "dct")
VERSIONS = {name: "1.0.0" for name in (*DETECTORS, "fusion", "metadata")}
VERSIONS.update(sift="1.1.0", orb="1.1.0")


def _check(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or
            rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError("Expected a nonempty uint8 RGB array.")


def _detect(rgb, gray, image_format, name, quality, block_size):
    start = perf_counter()
    maps = {}
    if name == "ela":
        result, maps[name], maps["ela_anomaly"] = ela.analyze(rgb, image_format, quality)
        result["map_kind"] = "contrast-amplified absolute residual"
    elif name in {"sift", "orb"}:
        result, maps[name] = copy_move.analyze(gray, name)
        if result["matched_pairs"]:
            maps[name + "_lines"] = copy_move.draw_matches(rgb, result["matched_pairs"])
    elif name == "noise":
        result, maps[name] = noise_analysis.analyze(gray, block_size)
        result["map_kind"] = "block-level residual anomaly"
    elif name == "dct":
        result, maps[name] = dct_analysis.analyze(gray)
        result["map_kind"] = "block-level frequency anomaly"
    else:
        raise ValueError("Unknown detector.")
    result["elapsed_ms"] = round((perf_counter() - start) * 1000, 3)
    result["version"] = VERSIONS[name]
    return result, maps


def run_detector(rgb, image_format, name, *, quality=90, block_size=32):
    _check(rgb)
    return _detect(rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), image_format, name, quality, block_size)


def detector_stack(rgb, image_format, quality=90, block_size=32):
    _check(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detectors, maps = {}, {}
    for name in DETECTORS:
        detectors[name], detector_maps = _detect(rgb, gray, image_format, name, quality, block_size)
        maps.update(detector_maps)
    return gray, detectors, maps


def run(rgb, image_format, *, quality=90, block_size=32, weights=None):
    from . import highlights, local_edits
    started = perf_counter()
    gray, detectors, maps = detector_stack(rgb, image_format, quality, block_size)
    fusion_start = perf_counter()
    fusion, maps["fusion_raw"] = fuse(detectors, maps, gray.shape, weights)
    model = highlights.load_model()
    maps["feature_regions"] = highlights.localize(gray, detectors, maps, fusion["configured_weights"])
    maps["fusion"] = maps["feature_regions"]
    # Custom weights belong to the original signal model. The additional model
    # has its own validation cutoff and only contributes in the default analysis.
    use_local_edits = fusion["configured_weights"] == DEFAULT_WEIGHTS and min(gray.shape)>=32
    if use_local_edits:
        trace, seam, settings = local_edits.models()
        signals = local_edits.signals(rgb, trace, seam)
        maps["local_edits"] = local_edits.paint(gray.shape, signals, settings["trace"], settings["seam"],
                                                settings["trace_fraction"])
        maps["fusion"] = np.maximum(maps["feature_regions"], maps["local_edits"])
    fusion["map_kind"] = "trained region highlights"
    fusion["highlight_pixels"] = int(np.count_nonzero(maps["fusion"]))
    fusion["highlight_model"] = model["version"] + "/" + highlights.load_confirmation()["version"]
    if use_local_edits:
        fusion["highlight_model"] += "/" + local_edits.VERSION
    fusion["explanation"] += (" The overlay uses a separately trained region model. A photo can "
                              "have an elevated overall score and no region strong enough to highlight.")
    fusion["elapsed_ms"] = round((perf_counter() - fusion_start) * 1000, 3)
    return {"detectors": detectors, "fusion": fusion, "versions": dict(VERSIONS),
            "histogram": np.bincount(gray.ravel(), minlength=256).tolist(),
            "elapsed_ms": round((perf_counter() - started) * 1000, 3)}, maps
