"""Test the expanded AI screen on images outside threshold selection."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random

from PIL import Image, ImageOps

from backend.config import Settings
from backend.forensic import ai_origin as detector
from backend.forensic.ai_examples import fingerprint, match_example
from backend.storage import Store
from .ai_origin import cases, summarize


def holdout(root):
    calibration = {path for _, _, paths in cases(root) for path in paths}
    calibration_digests = {sha256(path.read_bytes()).digest() for path in calibration}
    rng = random.Random(84)
    berkeley = (root / "BSR/BSDS500/data/images/test").glob("*.jpg")
    micc = root / "MICC-F220"
    clean = [micc / filename for row in (micc / "groundtruthDB_220.txt").read_text().splitlines()
             if row.strip() for filename, label in [row.split()] if label == "0"]
    seen = set(calibration_digests)
    for group, files in (("Berkeley camera photos", berkeley), ("MICC camera photos", clean),
                         ("nano-pro", (root / "ai-origin-holdout/nano-pro").glob("*.img")),
                         ("gpt-image", (root / "ai-origin-holdout/gpt-image").glob("*.img"))):
        is_ai = group in {"nano-pro", "gpt-image"}
        eligible = []
        for path in sorted(files):
            digest = sha256(path.read_bytes()).digest()
            if digest not in seen:
                eligible.append(path)
                seen.add(digest)
        if len(eligible) < 24:
            raise ValueError(f"Expected 24 distinct test images from {group}, found {len(eligible)}.")
        yield group, is_ai, rng.sample(eligible, 24)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--labeled-case")
    args = parser.parse_args()
    rows = []
    known = None
    if args.labeled_case:
        store = Store(Settings().data_dir)
        case = store.get(args.labeled_case)
        original = store.asset(args.labeled_case, "original")
        if not case or not original or store.example_label(case["sha256"]) != "ai":
            parser.error("Use the case ID of a saved AI-labeled image.")
        known = original[1]
    reference = fingerprint(known)[1] if known else None
    for group, is_ai, paths in holdout(args.datasets):
        for path in paths:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                center = detector.vit_logit(image)
                expanded = detector.expanded_vit_logit(image, center)
            probe = fingerprint(path.read_bytes())[1]
            matched = match_example(probe, [("ai", reference)]) if reference else None
            rows.append({"group": group, "image": path.name, "ai": is_ai,
                         "center": center, "expanded": expanded, "labeled_example_match": matched})
        print(f"Scored {len(paths)} distinct images from {group}.", flush=True)
    result = {"previous": summarize(rows, "center", 0), "updated": summarize(rows, "expanded", 0),
              "false_example_matches": sum(r["labeled_example_match"] == "ai" for r in rows), "images": rows}
    if reference:
        with Image.open(BytesIO(known)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            export = BytesIO()
            image.resize((image.width // 2, image.height // 2), Image.Resampling.LANCZOS).save(export, "JPEG", quality=80)
        result["labeled_image_reexport_matched"] = match_example(fingerprint(export.getvalue())[1],
                                                               [("ai", reference)]) == "ai"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "images"}, indent=2))


if __name__ == "__main__":
    main()
