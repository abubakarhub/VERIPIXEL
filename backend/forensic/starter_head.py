"""A small classifier trained on labeled outputs from the two frozen AI models."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import logit


FEATURES = ("gpttrace_center", "gpttrace_full", "metaproof_logit")
MODEL_PATH = Path(__file__).with_name("models") / "ai-starter-v1.json"


@lru_cache(maxsize=1)
def installed_model():
    if not MODEL_PATH.is_file():
        return None
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    if tuple(model["features"]) != FEATURES:
        raise ValueError("Starter AI classifier has incompatible features.")
    return model


def features(center, full, meta):
    return np.array([center, full, logit(np.clip(meta, .001, .999))], dtype=float)


def margin(model, values):
    return float(np.dot(model["weights"], values) + model["bias"])
