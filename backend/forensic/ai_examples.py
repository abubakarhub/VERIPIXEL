"""Local supervised nearest-example recognition for photos with confirmed labels."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

from .ai_origin import label_supported_score


def fingerprint(content):
    with Image.open(BytesIO(content)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        aspect = image.width / image.height
        thumbnail = image.resize((16, 16), Image.Resampling.LANCZOS)
        return aspect, thumbnail.tobytes()


def match_example(probe, examples):
    """Recognize only nearly identical images, including ordinary JPEG re-exports."""
    pixels = np.frombuffer(probe, dtype=np.uint8).astype(np.int16)
    matches = set()
    for label, reference in examples:
        delta = pixels - np.frombuffer(reference, dtype=np.uint8)
        if np.abs(delta).mean() <= 2.5 and np.square(delta, dtype=np.int32).mean() <= 20:
            matches.add(label)
    return next(iter(matches)) if len(matches) == 1 else None


def training_result(store, case, content=None):
    label = store.example_label(case["sha256"])
    match = None
    origin = case.get("ai_origin") or {}
    look_for_match = label is None and store.has_examples()
    if content is None and (look_for_match or (label == "ai" and origin.get("score") is not None)):
        original = store.asset(case["id"], "original")
        content = original[1] if original else None
    if look_for_match and content is not None:
        aspect, probe = fingerprint(content)
        match = match_example(probe, store.nearby_examples(aspect))
    result = {"label": label, "match": match}
    if (label or match) == "ai" and content is not None:
        if adjustment := label_supported_score(origin, content):
            result["adjusted"] = adjustment
    return result
