import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import PureWindowsPath

import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .config import Settings
from .forensic.metadata import extract


@dataclass
class InputImage:
    name: str
    content: bytes
    rgb: np.ndarray
    format: str
    metadata: dict
    sha256: str


def decode(content: bytes, name: str, settings: Settings) -> InputImage:
    if len(content) > settings.max_bytes:
        raise HTTPException(413, "Image exceeds the configured byte limit.")
    # Names are for display only. No supplied path is ever opened.
    display = PureWindowsPath(name or "image").name
    display = re.sub(r"[\x00-\x1f\x7f]", "", display)[:160] or "image"
    try:
        with Image.open(io.BytesIO(content)) as probe:
            fmt = probe.format
            if fmt not in {"JPEG", "PNG"}:
                raise HTTPException(415, "Choose a JPEG or PNG image.")
            w, h = probe.size
            if max(w, h) > settings.max_side or w * h > settings.max_pixels:
                raise HTTPException(413, "Image dimensions exceed the configured limit.")
            if getattr(probe, "n_frames", 1) > 1:
                raise HTTPException(415, "Choose a single-frame image.")
            probe.verify()
        with Image.open(io.BytesIO(content)) as im:
            im.load()
            metadata = extract(im)
            rgb = np.array(im.convert("RGB"))
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image dimensions exceed the configured limit.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
        raise HTTPException(422, "The file is unreadable or incomplete. Choose an intact JPEG or PNG.") from exc
    return InputImage(display, content, rgb, fmt, metadata, hashlib.sha256(content).hexdigest())


def read_upload(file: UploadFile, settings: Settings) -> InputImage:
    return decode(file.file.read(settings.max_bytes + 1), file.filename or "image", settings)


def encoded(array, fmt="PNG", *, thumbnail=None):
    image = Image.fromarray(array)
    if thumbnail:
        image.thumbnail(thumbnail, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **({"quality": 88} if fmt == "JPEG" else {"compress_level": 3}))
    return buffer.getvalue()


def render_map(key, array):
    data = np.asarray(array, dtype=np.uint8)
    if data.ndim == 2 and key in {"fusion", "fusion_raw", "feature_regions", "local_edits", "sift", "orb", "noise", "dct"}:
        # A transparent low end preserves the photograph below an overlay.
        ramp = np.array([[24, 143, 148], [21, 205, 181], [250, 202, 91], [247, 82, 61]], dtype=np.uint8)
        palette = np.stack([np.interp(np.arange(256), [0, 80, 155, 255], c) for c in ramp.T], axis=1)
        data = np.dstack([palette[data].astype(np.uint8), data])
    return encoded(data)
