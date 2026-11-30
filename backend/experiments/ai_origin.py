"""Compare AI-origin models at fixed thresholds on labeled photographs."""

import argparse
from collections import defaultdict
from pathlib import Path
import json
import random

from PIL import Image, ImageOps

from backend.forensic import ai_origin as detector


def cases(root):
    rng = random.Random(42)
    berkeley = sorted((root / "BSR/BSDS500/data/images/test").glob("*.jpg"))
    micc = root / "MICC-F220"
    clean = [micc / name for line in (micc / "groundtruthDB_220.txt").read_text().splitlines()
             if line.strip() for name, label in [line.split()] if label == "0"]
    yield "Berkeley camera photos", False, rng.sample(berkeley, 30)
    yield "MICC camera photos", False, rng.sample(sorted(clean), 30)
    for name in ("nano-pro", "gpt-image"):
        paths = sorted((root / "ai-origin" / name).glob("*.img"))
        if len(paths) != 36:
            raise ValueError(f"Expected 36 labeled images from {name}, found {len(paths)}.")
        yield name, True, paths


def summarize(rows, key, cutoff):
    groups = defaultdict(lambda: {"images": 0, "flagged": 0, "correct_at_cutoff": 0})
    for row in rows:
        result = groups[row["group"]]
        flagged = row[key] >= cutoff
        result["images"] += 1
        result["flagged"] += int(flagged)
        result["correct_at_cutoff"] += int(flagged == row["ai"])
    return dict(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for group, is_ai, paths in cases(args.datasets):
        for path in paths:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                baseline = detector.metaproof_score(image)
                compact = detector.vit_logit(image)
            rows.append({"group": group, "image": path.name, "ai": is_ai,
                         "baseline": baseline, "compact": compact})
        print(f"Scored {len(paths)} images from {group}.", flush=True)
    summary = {"metaproof_v3": summarize(rows, "baseline", detector.STRONG),
               "gpttrace_vit": summarize(rows, "compact", 0)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"summary": summary, "images": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
