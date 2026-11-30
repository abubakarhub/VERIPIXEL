"""Whole-image AI evidence from pretrained local ONNX models."""

from functools import lru_cache
from io import BytesIO
import logging
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.special import expit

from ..config import ROOT
from .credentials import trusted_ai_creation
from . import starter_head


HOSTED = os.getenv("VERCEL") == "1"
MODEL_DIR = Path("/tmp/veripixel-models") if HOSTED else ROOT / "data" / "models"
MODEL_PATH = MODEL_DIR / "metaproof-v3.onnx"
VIT_PATH = MODEL_PATH.with_name("gpttrace-vit.onnx")
MODEL_NAME = "MetaProof v3"
VIT_NAME = "GPTTrace ViT-S"
MEAN = np.array([.48145466, .4578275, .40821073], dtype=np.float32)
STD = np.array([.26862954, .26130258, .27577711], dtype=np.float32)
STRONG = .91
WEAK = .79
CORROBORATION = .65
LABEL_EVIDENCE_MIN = .50
LABEL_SCORE_WEIGHT = .35


@lru_cache(maxsize=2)
def _session(path=MODEL_PATH):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _center_view(image, shortest, size):
    scale = shortest / min(image.size)
    resized = image.resize(tuple(round(side * scale) for side in image.size), Image.Resampling.BICUBIC)
    left = (resized.width - size) // 2
    top = (resized.height - size) // 2
    return resized.crop((left, top, left + size, top + size))


def vit_logit(image):
    return _vit_view(_center_view(image, 440, 384))


def _vit_view(view):
    pixels = (np.asarray(view, dtype=np.float32) / 255 - MEAN) / STD
    return float(_session(VIT_PATH).run(["logits"], {"pixel_values": pixels.transpose(2, 0, 1)[None]})[0].item())


def vit_full_logit(image):
    return _vit_view(image.resize((384, 384), Image.Resampling.BICUBIC))


def _pixels(image):
    # Match the model's JPEG standardization and OpenAI CLIP center crop.
    width, height = image.size
    if min(width, height) > 256:
        factor = 256 / min(width, height)
        image = image.resize((round(width * factor), round(height * factor)), Image.Resampling.BICUBIC)
    with BytesIO() as stream:
        image.save(stream, format="JPEG", quality=90)
        stream.seek(0)
        with Image.open(stream) as decoded:
            width, height = decoded.size
            factor = 224 / min(width, height)
            resized = decoded.resize((max(224, int(width * factor)), max(224, int(height * factor))),
                                     Image.Resampling.BICUBIC)
    left = round((resized.width - 224) / 2)
    top = round((resized.height - 224) / 2)
    crop = resized.crop((left, top, left + 224, top + 224))
    values = (np.asarray(crop, dtype=np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(values.transpose(2, 0, 1)[None])


def metaproof_score(image):
    prediction, = _session().run(["p_ai"], {"pixels": _pixels(image)})
    return float(prediction.item())


def expanded_vit_logit(image, center):
    if center >= 0 or not MODEL_PATH.is_file():
        return center
    full = vit_full_logit(image)
    if full >= 0 and metaproof_score(image) >= CORROBORATION:
        return full
    return center


def screened_vit(image):
    """Apply the established screen first, with the trained classifier as a fallback."""
    center = vit_logit(image)
    if center >= 0 or not MODEL_PATH.is_file():
        return center, "center"
    model = starter_head.installed_model()
    full = vit_full_logit(image)
    if full >= 0 or model is not None:
        meta = metaproof_score(image)
        if full >= 0 and meta >= CORROBORATION:
            return full, "full"
        if model is not None:
            values = starter_head.features(center, full, meta)
            score = starter_head.margin(model, values)
            if score >= model["cutoff"]:
                return score, "starter"
    return center, "center"


def label_supported_score(origin, content):
    """Return a bounded display score only when the pixels support the AI label."""
    raw = origin.get("score")
    if raw is None:
        return None
    evidence, model = raw, origin["model"]
    if raw < LABEL_EVIDENCE_MIN and model != MODEL_NAME and MODEL_PATH.is_file():
        try:
            with Image.open(BytesIO(content)) as source:
                evidence = metaproof_score(ImageOps.exif_transpose(source).convert("RGB"))
            model = MODEL_NAME
        except Exception:
            logging.getLogger(__name__).exception("AI label evidence check failed")
            return None
    if not LABEL_EVIDENCE_MIN <= evidence <= 1 or raw >= 1:
        return None
    adjusted = raw + LABEL_SCORE_WEIGHT * evidence * (1 - raw)
    return {"score": adjusted, "evidence": evidence, "model": model}


def assess(content):
    with Image.open(BytesIO(content)) as source:
        if proof := trusted_ai_creation(content, source.format):
            return {"model": "C2PA Content Credentials", "score": None, "status": "verified_ai",
                    "message": "A trusted, signed record says this image was created by AI.", "proof": proof}
        if HOSTED and (not VIT_PATH.is_file() or not MODEL_PATH.is_file()):
            from .hosted_models import ensure_models
            ensure_models(MODEL_DIR)
        use_vit = VIT_PATH.is_file()
        result = {"model": VIT_NAME if use_vit else MODEL_NAME, "score": None, "status": "unavailable"}
        if not use_vit and not MODEL_PATH.is_file():
            return {**result, "message": "AI detection needs the local model installed."}
        width, height = source.size
        if min(width, height) < 64 or max(width, height) / min(width, height) > 8:
            return {**result, "status": "inconclusive",
                    "message": "Use a larger image with a more typical aspect ratio for the AI check."}
        image = ImageOps.exif_transpose(source).convert("RGB")
    try:
        if use_vit:
            logit, view = screened_vit(image)
            score = float(expit(logit))
            strong, weak = logit >= 0, False
        else:
            score = metaproof_score(image)
            strong, weak = score >= STRONG, score >= WEAK
        if not 0 <= score <= 1:
            raise ValueError("Unexpected AI score")
    except Exception:
        # A missing inference runtime or invalid model must not suppress edit analysis.
        logging.getLogger(__name__).exception("AI-origin inference failed")
        return {**result, "message": "The AI model could not run. Edit analysis is still available."}

    if strong:
        status, message = "likely_ai", "The model sees strong signs of AI generation."
        if use_vit and view == "full":
            message = "The full-image check found AI-like patterns and a second model agreed."
            result["model"] = f"{VIT_NAME} + {MODEL_NAME}"
        elif use_vit and view == "starter":
            message = "The classifier trained on the starter examples found AI-like evidence across the two models."
            result["model"] = "VeriPixel starter-trained classifier"
    elif weak:
        status, message = "inconclusive", "The model sees some AI-like patterns. The result is uncertain."
    else:
        status, message = "inconclusive", "The model found limited evidence of AI generation."
    return {**result, "score": score, "status": status, "message": message}
