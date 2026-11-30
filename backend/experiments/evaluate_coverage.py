"""Reproduce the first, Berkeley-only model's independent COVERAGE evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.forensic import highlights as hl
from backend.forensic.fusion import DEFAULT_WEIGHTS, fuse
from backend.forensic.pipeline import detector_stack
from .train_highlights import counts, metrics


def measure(row):
    with Image.open(BytesIO(row["image"]["bytes"])) as image:
        rgb, fmt = np.array(image.convert("RGB")), image.format
    truth = None
    if row["label"]:
        with Image.open(BytesIO(row["mask"]["bytes"])) as mask:
            truth = np.array(mask.convert("L")) >= 128
        if truth.shape != rgb.shape[:2] or not truth.any():
            raise ValueError(f"Missing aligned reference for {row['sample_id']}")
    gray, detectors, maps = detector_stack(rgb, fmt)
    _, raw = fuse(detectors, maps, gray.shape)
    model = hl.load_model()
    scores = hl.predict(hl.features(gray, detectors, maps, DEFAULT_WEIGHTS), model)
    layers = {"previous_visible": raw > 0, "previous_at_128": raw >= 128,
              "trained": hl.highlight(scores, gray.shape, model["threshold"]) > 0}
    return dict(id=row["sample_id"], label=row["label"], version=model["version"],
                counts={name:counts(layer, truth) for name,layer in layers.items()})


def main():
    import pyarrow.parquet as pq  # Optional benchmark input reader.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    with args.parquet.open("rb") as f:
        checksum = file_digest(f, "sha256").hexdigest()
    if checksum != "8079bd790c028c20e733028c70d74ec12bee58718770118454ae6c2672bf0cdd":
        raise ValueError("Unexpected COVERAGE parquet release.")
    cv2.setNumThreads(1)
    results = []
    with ThreadPoolExecutor(3) as pool:
        for batch in pq.ParquetFile(args.parquet).iter_batches(batch_size=6):
            results.extend(pool.map(measure, batch.to_pylist()))
    report = dict(source="ThaneJoss/COVERAGE, ForgeryVCR 832x832 PNG release", sha256=checksum,
                  mask="destination only", model=results[0]["version"], metrics={})
    for key in results[0]["counts"]:
        report["metrics"][key] = {label:metrics([r["counts"][key] for r in results if r["label"]==i])
                                  for i,label in enumerate(("clean","edited"))}
    report["images"] = results
    args.report.parent.mkdir(exist_ok=True, parents=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"]["trained"], indent=2))


if __name__ == "__main__":
    main()
