"""Error-level analysis in the original decoded RGB pixel grid."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from .localization import cells, evidence, peer_deviation, raster, tail_score


def analyze(rgb, image_format, quality=90):
    if not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be between 1 and 100.")
    stream = BytesIO()
    Image.fromarray(rgb).save(stream, format="JPEG", quality=quality, subsampling=2)
    stream.seek(0)
    with Image.open(stream) as compressed:
        difference = cv2.absdiff(rgb, np.asarray(compressed.convert("RGB")))
    residual = difference.mean(axis=2, dtype=np.float32)
    p95, p99 = np.percentile(residual, [95, 99])
    display = np.clip(residual * (255 / max(1, p99)), 0, 255).astype(np.uint8)
    size = 16
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness = cells(gray, size).mean(axis=(2, 3))
    detail = cells(gray, size).std(axis=(2, 3))
    block_residual = cells(residual, size).mean(axis=(2, 3))
    grid, compared = peer_deviation(block_residual, brightness, detail,
                                    np.ones(brightness.shape, bool), floor=1.0)
    score = tail_score(grid[compared])
    explanation = ("Blocks with unusual recompression residuals among similar textures can warrant "
                   "inspection. Edges, chroma subsampling and prior processing also affect the residual.")
    if image_format.upper() not in {"JPEG", "JPG"}:
        score = None
        explanation = ("Exploratory recompression residual for a lossless input. Original JPEG "
                       "compression history cannot be inferred from this experiment.")
    elif score is None:
        explanation = "Too few comparable 16-pixel blocks to score the JPEG residual."
    features = {"mean_residual": float(residual.mean()), "p95_residual": float(p95),
                "p99_residual": float(p99), "maximum_residual": float(residual.max()),
                "compared_blocks": int(compared.sum())}
    parameters = {"quality": quality, "block_size": size, "subsampling": "4:2:0",
                  "display_clip_percentile": 99, "display_clip_value": float(max(1, p99))}
    return evidence(score, explanation, features, parameters), display, raster(grid, gray.shape, size)
