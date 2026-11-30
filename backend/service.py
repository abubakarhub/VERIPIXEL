import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from fastapi import HTTPException

from .experiments.metrics import mask_metrics
from .forensic.ai_origin import assess
from .forensic.pipeline import run
from .imaging import encoded, render_map
from .jobs import now
from .schemas import Analysis


def parse_weights(raw):
    if raw is None:
        return None
    try:
        values = json.loads(raw)
        if not isinstance(values, dict) or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                   for v in values.values()):
            raise ValueError
        return values
    except ValueError as exc:
        raise HTTPException(422, "Use a JSON object with numerical fusion weights.") from exc


def measure(image, quality, block_size, weights):
    try:
        summary, maps = run(image.rgb, image.format, quality=quality, block_size=block_size, weights=weights)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    model_path = os.getenv("VERIPIXEL_MODEL")
    if model_path:
        from .experiments.train import predict_saved
        try:
            model = json.loads(Path(model_path).read_text(encoding="utf-8"))
            trained = predict_saved(model, summary) if isinstance(model, dict) else None
        except (OSError, ValueError):
            trained = None
        if trained is not None:
            summary["trained_fusion"] = trained
    return summary, maps


def save_case(store, image, quality=90, block_size=32, weights=None, simulation=None, *, known_edit=None):
    summary, maps = measure(image, quality, block_size, weights)
    summary["ai_origin"] = assess(image.content)
    case_id = uuid4().hex
    prefix = f"/api/analysis/{case_id}/assets"
    assets = {key: ("image/png", render_map(key, data)) for key, data in maps.items()}
    assets.update(original=(f"image/{image.format.lower()}", image.content),
                  preview=("image/png", encoded(image.rgb)),
                  thumbnail=("image/jpeg", encoded(image.rgb, "JPEG", thumbnail=(300, 200))))
    summary.update(id=case_id, filename=image.name, sha256=image.sha256, created_at=now(),
                   image_format=image.format, height=image.rgb.shape[0], width=image.rgb.shape[1],
                   metadata=image.metadata, original_url=f"{prefix}/original", preview_url=f"{prefix}/preview",
                   maps={name: f"{prefix}/{name}" for name in maps})
    if known_edit is not None:
        summary["known_edit"] = known_edit
    if simulation is not None:
        before, edit = simulation
        prediction = maps["fusion"] >= 128
        truth = edit.mask > 0
        has_score = summary["fusion"]["score"] is not None
        metrics = mask_metrics(prediction if has_score else None, truth)
        # Red: missed edit. Blue: predicted only. Green: overlap.
        comparison = image.rgb.copy()
        for pixels, color in ((truth & ~prediction, [237, 96, 74]), (~truth & prediction, [74, 144, 238]),
                              (truth & prediction, [42, 210, 142])):
            comparison[pixels] = .38 * comparison[pixels] + .62 * np.asarray(color)
        assets.update(before=("image/png", encoded(before.rgb)), truth=("image/png", encoded(edit.mask)),
                      comparison=("image/png", encoded(comparison)))
        summary["simulation"] = {
            "before_url": f"{prefix}/before", "truth_url": f"{prefix}/truth",
            "comparison_url": f"{prefix}/comparison", "metrics": metrics,
            "parameters": {**edit.parameters, "base_sha256": before.sha256, "prediction_threshold_u8": 128},
            "family_id": edit.parameters["family_id"],
        }
    case = Analysis.model_validate(summary).model_dump()
    store.save(case, assets)
    return case
