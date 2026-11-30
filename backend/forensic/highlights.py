"""Local evidence features and compact, numeric-only region model inference."""

from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit

from .fusion import DEFAULT_WEIGHTS


MODEL_PATH = Path(__file__).with_name("highlight-model.json")
FEATURES = ("sift", "orb", "aligned_texture", "ela", "noise", "dct",
            "ela_nearby", "noise_nearby", "dct_nearby", "grid_shift")
STEP = 4


def _aligned_texture(gray, detectors, fine=False):
    """Check brightness-independent patch agreement near geometrically matched points."""
    h, w = gray.shape
    output = np.zeros((h, w), np.uint8)
    for name in ("sift", "orb"):
        detector = detectors[name]
        if not detector["regions"]:
            continue
        ww, wh = detector["parameters"]["working_dimensions"]
        image = cv2.resize(gray, (ww, wh), interpolation=cv2.INTER_AREA).astype(np.float32)
        layer = np.zeros((wh, ww), np.uint8)
        for region in detector["regions"]:
            matrix = np.asarray(region["transform_working_a_to_b"])
            x, y, bw, bh = region["box_b"]
            margin = max(12, min(64, round(max(bw * ww / w, bh * wh / h) * .40)))
            x0, y0 = max(0, int(x*ww/w)-margin), max(0, int(y*wh/h)-margin)
            x1, y1 = min(ww, int((x+bw)*ww/w)+margin+1), min(wh, int((y+bh)*wh/h)+margin+1)
            local = matrix.copy()
            local[:, 2] -= [x0, y0]
            a = cv2.warpAffine(image, local, (x1-x0, y1-y0), borderValue=-1024)
            b = image[y0:y1, x0:x1]
            def mean(v):
                return cv2.blur(v, (9, 9))
            ma, mb = mean(a), mean(b)
            va, vb = np.maximum(0, mean(a*a)-ma*ma), np.maximum(0, mean(b*b)-mb*mb)
            corr = (mean(a*b)-ma*mb) / np.sqrt(np.maximum(1, va*vb))
            valid = (mean((a >= 0).astype(np.float32)) > .999) & (np.minimum(va, vb) >= 12)
            similarity = np.clip((corr-.65)/.32, 0, 1) * valid
            if fine:
                # Repeated objects can share outlines. Compare the small-scale detail
                # after removing local brightness, and require agreement across a patch.
                da = a - cv2.GaussianBlur(a, (5, 5), 1)
                db = b - cv2.GaussianBlur(b, (5, 5), 1)
                ea, eb = mean(da*da), mean(db*db)
                fine_corr = mean(da*db) / np.sqrt(np.maximum(.01, ea*eb))
                error = np.sqrt(np.maximum(0, mean((a-b)**2)-(ma-mb)**2))
                similarity *= np.clip((fine_corr-.25)/.70, 0, 1) * np.exp(-error/12)
                similarity *= np.minimum(ea, eb) >= .5
                similarity = cv2.blur(similarity, (25, 25))
            # A weak cluster must not borrow confidence from a stronger cluster elsewhere.
            support = min(1, (region["inliers"]-4)/10)
            patch = np.rint(255 * similarity * support).astype(np.uint8)
            np.maximum(layer[y0:y1, x0:x1], patch, out=layer[y0:y1, x0:x1])
            source = cv2.warpAffine(patch, cv2.invertAffineTransform(local), (ww, wh))
            np.maximum(layer, source, out=layer)
        np.maximum(output, cv2.resize(layer, (w, h)), out=output)
    return output


def confirmation(gray, detectors, grid):
    detail = _aligned_texture(gray, detectors, fine=True)
    quality = cv2.resize(detail, grid.shape[1::-1], interpolation=cv2.INTER_AREA)
    # Nearby verified detail can support a smoother part of the same region.
    quality = cv2.dilate(quality, np.ones((7, 7), np.uint8))
    copy_candidate = np.max(grid[:, :, :3], axis=2) > 0
    return np.where(copy_candidate, quality, 255).astype(np.uint8)


def _grid_shift(gray):
    """Measure local changes in the phase of the 8-pixel compression grid."""
    h, w = gray.shape
    rows, cols = h//32, w//32
    out = np.zeros(gray.shape, np.uint8)
    if rows*cols < 8 or not min(rows, cols):
        return out
    values = gray[:rows*32, :cols*32].astype(np.float32)
    signals = []
    for axis in (0, 1):
        work = values if axis else values.T
        differences = np.minimum(20, np.abs(np.diff(work, axis=1, prepend=work[:, :1])))
        differences[:, 0] = differences[:, 8]
        r, c = work.shape[0]//32, work.shape[1]//32
        profiles = differences.reshape(r, 32, c, 4, 8).mean(axis=(1, 3))
        profiles /= 1 + profiles.mean(axis=-1, keepdims=True)
        profiles -= np.median(profiles, axis=-1, keepdims=True)
        reference = np.median(profiles, axis=(0, 1))
        # Dominant shifted grid lines in a patch are more informative than texture alone.
        delta = np.max(profiles-reference, axis=-1)
        signals.append(delta if axis else delta.T)
    strength = np.clip(np.minimum(*signals)*2.5, 0, 1)
    out[:rows*32, :cols*32] = np.rint(255*strength).repeat(32, 0).repeat(32, 1)
    return out


def features(gray, detectors, maps, configured):
    """Evaluate on a four-pixel lattice to bound memory at full upload resolution."""
    h, w = gray.shape
    size = ((w+STEP-1)//STEP, (h+STEP-1)//STEP)
    def reduce(image):
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)/255
    factors = {k: configured[k]/v for k, v in DEFAULT_WEIGHTS.items()}
    largest = max(factors.values())
    factors = {k: v/largest for k, v in factors.items()}
    layers = []
    for name in ("sift", "orb"):
        layers.append(reduce(maps[name]) * (detectors[name]["score"] or 0) * factors["copy_move"])
    layers.append(reduce(_aligned_texture(gray, detectors))*factors["copy_move"])
    for name in ("ela", "noise", "dct"):
        layer = reduce(maps["ela_anomaly" if name == "ela" else name])
        layers.append(layer * factors[name] if detectors[name]["applicable"] else np.zeros_like(layer))
    layers.extend(cv2.blur(v, (9, 9)) for v in layers[3:6])
    layers.append(reduce(_grid_shift(gray))*factors["dct"] if detectors["dct"]["applicable"]
                  else np.zeros_like(layers[0]))
    return np.stack(layers, axis=-1)


@lru_cache(maxsize=1)
def load_model():
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    if tuple(model["features"]) != FEATURES:
        raise ValueError("Incompatible region model features.")
    return model


@lru_cache(maxsize=1)
def load_confirmation():
    return json.loads(MODEL_PATH.with_name("highlight-confirmation.json").read_text(encoding="utf-8"))


def localize(gray, detectors, maps, configured):
    model = load_model()
    grid = features(gray, detectors, maps, configured)
    scores = predict(grid, model)
    cutoff = model["threshold"]
    if np.any(scores >= cutoff):
        quality = confirmation(gray, detectors, grid)
        scores[quality < load_confirmation()["threshold"]] = 0
    return highlight(scores, gray.shape, cutoff)


def predict(grid, model):
    flat = grid.reshape(-1, len(FEATURES))
    score = np.full(len(flat), model["intercept"], np.float32)
    for tree in model["trees"]:
        left, right, feature, threshold = (np.asarray(tree[k]) for k in ("left","right","feature","threshold"))
        node = np.zeros(len(flat), np.intp)
        for _ in range(tree["depth"]):
            branch = flat[np.arange(len(flat)), feature[node].clip(min=0)] <= threshold[node]
            node = np.where(left[node] < 0, node, np.where(branch, left[node], right[node]))
        score += np.asarray(tree["value"], np.float32)[node]
    return np.rint(255 * expit(score)).astype(np.uint8).reshape(grid.shape[:2])


def highlight(scores, shape, threshold):
    """Keep regions with contiguous support. All rejected pixels are fully transparent."""
    active = (scores >= threshold).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(active, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(4, round(scores.size*.0002))
    keep[0] = False
    # Retained signals use the visible half of the palette and pass the simulator cutoff.
    strength = 128 + np.rint(127*(scores.astype(np.float32)-threshold)/max(1, 255-threshold))
    result = np.where(keep[labels], strength, 0).clip(0,255).astype(np.uint8)
    return cv2.resize(result, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
