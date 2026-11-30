"""Create controlled edits and preserve a binary region mask in original coordinates."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

import cv2
import numpy as np
from PIL import Image


@dataclass
class Simulation:
    rgb: np.ndarray
    mask: np.ndarray
    encoded: bytes
    format: str
    parameters: dict


def encode(rgb, quality=None):
    fmt = "JPEG" if quality is not None else "PNG"
    if quality is not None and not 1 <= int(quality) <= 100:
        raise ValueError("JPEG quality must be between 1 and 100.")
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format=fmt, **({"quality": int(quality)} if quality is not None else {}))
    data = buf.getvalue()
    with Image.open(BytesIO(data)) as decoded:
        return np.asarray(decoded.convert("RGB")).copy(), data, fmt


def simulate(rgb, *, kind="copy-move", roi=None, destination=None, rotation=0, scale=1,
             brightness=0, jpeg_quality=None, seed=42, family_id=None, donor=None):
    if kind not in ("copy-move", "splice", "brightness"):
        raise ValueError("Choose copy-move, splice, or brightness.")
    if kind == "splice" and donor is None:
        raise ValueError("A donor image is required for a splice.")
    source = donor if kind == "splice" else rgb
    height, width = rgb.shape[:2]
    sh, sw = source.shape[:2]
    if roi is None:
        roi = (sw // 9, sh // 3, max(1, sw // 4), max(1, sh // 4))
    x, y, w, h = map(int, roi)
    if min(x, y) < 0 or min(w, h) < 1 or x + w > sw or y + h > sh:
        raise ValueError("The source rectangle must fit inside its image.")
    if not (0.1 <= scale <= 4 and -360 <= rotation <= 360 and -255 <= brightness <= 255):
        raise ValueError("Scale must be 0.1–4, rotation ±360°, and brightness ±255.")
    if kind == "brightness" and brightness == 0:
        raise ValueError("Choose a nonzero offset for a brightness edit.")
    if kind == "brightness" and (rotation != 0 or scale != 1):
        raise ValueError("Scale and rotation apply to a pasted region.")
    if kind == "brightness":
        dx, dy = x, y
    else:
        dx, dy = map(int, destination if destination is not None else (width // 2, height // 2))
    if not (0 <= dx < width and 0 <= dy < height):
        raise ValueError("Place the destination inside the base image.")
    if kind == "copy-move" and (dx, dy) == (x, y) and rotation == 0 and scale == 1 and brightness == 0:
        raise ValueError("Move the copy or change its transform.")
    patch = np.clip(source[y:y+h, x:x+w].astype(np.int16) + int(brightness), 0, 255).astype(np.uint8)
    # Rotate around pixel centers and translate the transformed box to its requested top-left.
    matrix = cv2.getRotationMatrix2D((0, 0), rotation, scale)
    corners = np.array([[0,0], [w-1,0], [0,h-1], [w-1,h-1]]) @ matrix[:, :2].T
    matrix[:, 2] = [dx, dy] - corners.min(axis=0)
    bw, bh = np.ceil(corners.max(axis=0) - corners.min(axis=0) - 1e-8).astype(int) + 1
    size = (min(int(bw), width-dx), min(int(bh), height-dy))
    local_matrix = matrix.copy()
    local_matrix[:, 2] -= [dx, dy]
    warped = cv2.warpAffine(patch, local_matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    footprint = cv2.warpAffine(np.full((h,w), 255, np.uint8), local_matrix, size,
                               flags=cv2.INTER_NEAREST) != 0
    if not footprint.any():
        raise ValueError("The transformed region falls outside the base image.")
    result = rgb.copy()
    target = np.s_[dy:dy+size[1], dx:dx+size[0]]
    result[target][footprint] = warped[footprint]
    mask = np.zeros((height,width), dtype=np.uint8)
    mask[target][footprint] = 255
    if kind == "copy-move":
        mask[y:y+h,x:x+w] = 255
    decoded, data, fmt = encode(result, jpeg_quality)
    params = {
        "kind": kind, "roi": [x,y,w,h], "destination": [dx,dy], "rotation": float(rotation),
        "scale": float(scale), "brightness": int(brightness), "jpeg_quality": jpeg_quality,
        "seed": int(seed), "family_id": family_id or sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()[:20],
        "mask_convention": "source-and-destination" if kind == "copy-move" else "destination",
        "destination_pixels": int(footprint.sum()), "masked_pixels": int(np.count_nonzero(mask)),
        "simulation": True,
    }
    if kind == "splice":
        params["donor_sha256_rgb"] = sha256(np.ascontiguousarray(donor).tobytes()).hexdigest()
    return Simulation(decoded, mask, data, fmt, params)
