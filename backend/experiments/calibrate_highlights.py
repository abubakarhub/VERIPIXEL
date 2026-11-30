"""Fit the fine-detail cutoff on repeated-object controls, keeping photo pairs together."""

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


def prepare(row):
    with Image.open(BytesIO(row["image"]["bytes"])) as im:
        rgb, fmt = np.array(im.convert("RGB")), im.format
    truth = None
    if row["label"]:
        with Image.open(BytesIO(row["mask"]["bytes"])) as im:
            truth = np.array(im.convert("L")) >= 128
        if truth.shape != rgb.shape[:2] or not truth.any():
            raise ValueError("Invalid reference mask")
    gray, detectors, maps = detector_stack(rgb, fmt)
    _, raw = fuse(detectors, maps, gray.shape)
    grid = hl.features(gray, detectors, maps, DEFAULT_WEIGHTS)
    scores = hl.predict(grid, hl.load_model())
    return dict(id=row["sample_id"], family=int(row["filename_source_id"]), label=row["label"],
                quality=hl.confirmation(gray, detectors, grid), scores=scores, shape=gray.shape,
                truth=truth, raw=counts(raw>0, truth), previous_mask=counts(raw>=128, truth))


def output(item, cut):
    scores = np.where(item["quality"] >= cut, item["scores"], 0)
    return hl.highlight(scores, item["shape"], hl.load_model()["threshold"]) > 0


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    with args.parquet.open("rb") as stream:
        if file_digest(stream,"sha256").hexdigest() != "8079bd790c028c20e733028c70d74ec12bee58718770118454ae6c2672bf0cdd":
            raise ValueError("Unexpected COVERAGE release.")
    cv2.setNumThreads(1)
    items = []
    with ThreadPoolExecutor(3) as pool:
        for batch in pq.ParquetFile(args.parquet).iter_batches(batch_size=6):
            items.extend(pool.map(prepare, batch.to_pylist()))
    families = sorted({i["family"] for i in items})
    control_families = set(np.random.default_rng(42).permutation(families)[:40].tolist())
    controls = [i for i in items if i["family"] in control_families and not i["label"]]
    if len(controls) != 40 or len(families) != 100:
        raise ValueError("Unexpected repeated-object family counts.")
    # Smallest cutoff meeting the 5% budget retains the most original pixels.
    for cut in range(0,256,5):
        alarms = sum(output(i,cut).any() for i in controls)
        if alarms <= 2:
            break
    else:
        raise ValueError("No viable cutoff.")
    settings = dict(version="texture-confirmation-v1", threshold=cut,
                    calibration_families=sorted(control_families), calibration_alarms=int(alarms))
    report = dict(settings=settings, evaluation_masks="destination only", groups={})
    for group, subset in (("reserved_pairs",[i for i in items if i["family"] not in control_families]),
                          ("all_including_calibration",items)):
        totals = {}
        for label, label_name in enumerate(("clean","edited")):
            rows = [i for i in subset if i["label"]==label]
            totals[label_name] = {
                "previous_visible":metrics([i["raw"] for i in rows]),
                "previous_at_128":metrics([i["previous_mask"] for i in rows]),
                "first_model": metrics([counts(output(i,0),i["truth"]) for i in rows]),
                "confirmed": metrics([counts(output(i,cut),i["truth"]) for i in rows]),
            }
        report["groups"][group] = totals
    if not report["groups"]["reserved_pairs"]["edited"]["confirmed"]["localized_iou_10"]:
        raise ValueError("No edited regions survived verification on the reserved pairs.")
    for path, obj in ((args.settings,settings),(args.report,report)):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(obj,indent=2),encoding="utf-8")
    print(json.dumps(report["groups"]["reserved_pairs"], indent=2))


if __name__ == "__main__":
    main()
