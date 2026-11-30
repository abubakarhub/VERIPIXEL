"""Evaluate the shipped upload pipeline on held-out Berkeley variants or MICC-F220."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from backend.forensic.pipeline import run
from backend.forensic.highlights import load_confirmation
from .train_highlights import counts, metrics, variants


def berkeley(pair):
    results = []
    for kind, rgb, fmt, truth in variants(*pair):
        _, maps = run(rgb,fmt)
        results.append((kind,counts(maps["fusion"]>0,truth)))
    return results


def micc(item):
    path, label = item
    with Image.open(path) as im:
        summary, maps = run(np.array(im.convert("RGB")),im.format)
    return dict(id=path.name, label=label, highlight_pixels=summary["fusion"]["highlight_pixels"],
                previous_visible_pixels=int(np.count_nonzero(maps["fusion_raw"])),
                previous_mask_pixels=int(np.count_nonzero(maps["fusion_raw"]>=128)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["bsds500","micc","coverage"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        if args.dataset == "coverage":
            import pyarrow.parquet as pq
            reserved = set(load_confirmation()["calibration_families"])
            groups = {"clean":[],"edited":[]}
            def measure(row):
                with Image.open(BytesIO(row["image"]["bytes"])) as im:
                    _, maps = run(np.array(im.convert("RGB")), im.format)
                truth = None
                if row["label"]:
                    with Image.open(BytesIO(row["mask"]["bytes"])) as ref:
                        truth = np.array(ref.convert("L"))>=128
                return "edited" if row["label"] else "clean", counts(maps["fusion"]>0,truth)
            for batch in pq.ParquetFile(args.root).iter_batches(batch_size=8):
                rows = [r for r in batch.to_pylist() if int(r["filename_source_id"]) not in reserved]
                for label,row in pool.map(measure,rows):
                    groups[label].append(row)
            if any(len(rows)!=60 for rows in groups.values()):
                raise ValueError("Expected 60 reserved pairs.")
            totals = {label:metrics(rows) for label,rows in groups.items()}
            report = dict(dataset="COVERAGE reserved pairs",mask="destination only",metrics=totals)
        elif args.dataset == "micc":
            labels = (args.root/"groundtruthDB_220.txt").read_text().splitlines()
            cases = [(args.root/name, int(label)) for name,label in (s.split() for s in labels if s.strip())]
            if sorted(label for _,label in cases) != [0]*110 + [1]*110:
                raise ValueError("Incomplete MICC-F220 labels.")
            rows = list(pool.map(micc,cases))
            totals = {key:{kind:sum(r[key]>0 for r in rows if r["label"]==label)
                           for label,kind in enumerate(("clean","edited"))}
                      for key in ("highlight_pixels","previous_visible_pixels","previous_mask_pixels")}
            report = dict(dataset="MICC-F220", labels="image-level only", counts=totals, images=rows)
        else:
            files = sorted((args.root/"test").glob("*.jpg"))
            if len(files) != 200:
                raise ValueError("Expected 200 test photographs.")
            rows = [r for batch in pool.map(berkeley,zip(files,files[1:]+files[:1])) for r in batch]
            totals = {k:metrics([v for kind,v in rows if kind==k]) for k in sorted({k for k,_ in rows})}
            totals["all"] = metrics([v for _,v in rows])
            report = dict(dataset="BSDS500 controlled edits on test photos", metrics=totals)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
