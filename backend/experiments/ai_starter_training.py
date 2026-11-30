"""Fit a classifier from labels.csv and test it on separate AI and camera photos."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from backend.forensic import ai_origin as detector
from backend.forensic.ai_examples import fingerprint, match_example
from backend.forensic.starter_head import FEATURES, features, margin
from .ai_origin import cases, summarize
from .ai_origin_holdout import holdout


def manifest(path):
    folder = path.parent.resolve()
    seen = set()
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            source = (folder / row["file"]).resolve()
            if not source.is_relative_to(folder) or row["label"] not in {"ai", "real"}:
                raise ValueError("Each manifest row needs a local file and an ai or real label.")
            digest = sha256(source.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError("Manifest contains duplicate image bytes.")
            seen.add(digest)
            rows.append((source, row["label"] == "ai", digest))
    if len({label for _, label, _ in rows}) != 2:
        raise ValueError("Training needs both AI and real examples.")
    return rows


def extract(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    center = detector.vit_logit(image)
    full = detector.vit_full_logit(image)
    meta = detector.metaproof_score(image)
    return features(center, full, meta), center >= 0 or (full >= 0 and meta >= detector.CORROBORATION)


def train(rows, datasets):
    values = np.stack([extract(path)[0] for path, _, _ in rows])
    labels = [label for _, label, _ in rows]
    scale = StandardScaler().fit(values)
    classifier = LogisticRegression(C=.5, class_weight="balanced", max_iter=1000)
    classifier.fit(scale.transform(values), labels)
    weights = classifier.coef_[0] / scale.scale_
    model = {"features": FEATURES, "weights": weights.tolist(),
             "bias": float(classifier.intercept_[0] - weights @ scale.mean_),
             "training_counts": {"ai": sum(labels), "real": len(labels) - sum(labels)},
             "training_sha256": sorted(digest for _, _, digest in rows)}
    print(f"Fitted on {len(rows)} labeled images. Selecting a cutoff on separate photos.", flush=True)
    calibration = []
    for group, label, paths in cases(datasets):
        for path in paths:
            if sha256(path.read_bytes()).hexdigest() in model["training_sha256"]:
                continue
            values, baseline = extract(path)
            calibration.append((label, baseline, margin(model, values)))
        print(f"Finished calibration scores for {group}.", flush=True)
    negatives = [score for ai, baseline, score in calibration if not ai and not baseline]
    if not negatives:
        raise ValueError("Cutoff selection needs real photos that passed the baseline screen.")
    # Preserve every existing flag and accept new ones only above the calibration real maximum.
    model["cutoff"] = float(max(0., np.nextafter(max(negatives), np.inf)))
    model["calibration"] = {"images": len(calibration), "real": sum(not ai for ai, _, _ in calibration),
                            "additional_ai": sum(ai and not base and score >= model["cutoff"]
                                                 for ai, base, score in calibration)}
    return model


def fresh_cases(root, training):
    excluded = {digest for _, _, digest in training}
    for selector in (cases, holdout):
        excluded.update(sha256(path.read_bytes()).hexdigest() for _, _, paths in selector(root) for path in paths)
    probes = [(fingerprint(path.read_bytes()), "ai" if label else "real") for path, label, _ in training]
    real = sorted((root / "BSR/BSDS500/data/images/test").glob("*.jpg"))
    micc = root / "MICC-F220"
    clean = sorted(micc / filename for row in (micc / "groundtruthDB_220.txt").read_text().splitlines()
                   if row.strip() for filename, label in [row.split()] if label == "0")
    rng = random.Random(127)
    for group, label, paths in (
        ("Berkeley camera photos", False, real), ("MICC camera photos", False, clean),
        ("nano-pro", True, sorted((root / "ai-origin-starter-test/nano-pro").glob("*.img"))),
        ("gpt-image", True, sorted((root / "ai-origin-starter-test/gpt-image").glob("*.img"))),
    ):
        eligible = []
        for path in paths:
            data = path.read_bytes()
            digest = sha256(data).hexdigest()
            if digest in excluded:
                continue
            aspect, probe = fingerprint(data)
            if any(match_example(probe, [(kind, reference)]) for (ratio, reference), kind in probes
                   if .98 <= aspect / ratio <= 1.02):
                continue
            excluded.add(digest)
            eligible.append(path)
        if len(eligible) < 24:
            raise ValueError(f"Need 24 fresh test files for {group}; found {len(eligible)}.")
        yield group, label, rng.sample(eligible, 24)


def evaluate(model, datasets, training):
    if model["training_sha256"] != sorted(digest for _, _, digest in training):
        raise ValueError("The training manifest has changed since this classifier was fitted.")
    rows = []
    for group, label, paths in fresh_cases(datasets, training):
        for path in paths:
            values, baseline = extract(path)
            score = margin(model, values)
            rows.append({"group": group, "image": path.name, "ai": label, "before": int(baseline),
                         "after": int(baseline or score >= model["cutoff"]), "head_margin": score})
        print(f"Evaluated {len(paths)} fresh images from {group}.", flush=True)
    return {"training": model["training_counts"], "calibration": model["calibration"],
            "before": summarize(rows, "before", 1), "after": summarize(rows, "after", 1),
            "additional_ai": sum(row["ai"] and row["after"] > row["before"] for row in rows),
            "additional_false_flags": sum(not row["ai"] and row["after"] > row["before"] for row in rows),
            "images": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "test"))
    parser.add_argument("--manifest", type=Path, default=Path("datasets/ai-training-starter/labels.csv"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    rows = manifest(args.manifest)
    if args.action == "fit":
        output = args.model
        result = train(rows, args.datasets)
    else:
        if args.report is None:
            parser.error("--report is required for test")
        output = args.report
        result = evaluate(json.loads(args.model.read_text(encoding="utf-8")), args.datasets, rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in {"images", "training_sha256"}}, indent=2))


if __name__ == "__main__":
    main()
