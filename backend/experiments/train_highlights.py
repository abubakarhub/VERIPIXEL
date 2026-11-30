"""Fit and evaluate a pixel localizer using BSDS500's disjoint photographic splits."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import GradientBoostingClassifier

from backend.forensic import highlights as hl
from backend.forensic.fusion import fuse
from backend.forensic.pipeline import detector_stack
from .simulator import encode, simulate


KINDS = ("original", "reexport", "copy", "transformed_copy", "splice", "brightness")


def variants(path, donor_path):
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"))
    with Image.open(donor_path) as image:
        donor = np.array(image.convert("RGB"))
    rng = np.random.default_rng(int(path.stem))
    h, w = rgb.shape[:2]
    yield "original", rgb, "JPEG", None
    for kind in KINDS[1:]:
        quality = rng.choice([None, 58, 75, 88, 96])
        if kind == "reexport":
            rendered, _, fmt = encode(rgb, quality)
            yield kind, rendered, fmt, None
            continue
        sh, sw = donor.shape[:2] if kind == "splice" else (h, w)
        pw, ph = (int(rng.uniform(.15, .37)*min(sw, w)), int(rng.uniform(.15, .37)*min(sh, h)))
        # Randomize which side is copied and vary donor/target position within each split.
        left = bool(rng.integers(2))
        x = int(rng.integers(0, sw//2-pw+1)) if left else int(rng.integers(sw//2, sw-pw+1))
        dx = int(rng.integers(w//2, w-pw+1)) if left else int(rng.integers(0, w//2-pw+1))
        y, dy = int(rng.integers(sh-ph+1)), int(rng.integers(h-ph+1))
        transformed = kind == "transformed_copy"
        brightness = int(rng.choice([-32, -18, 18, 32])) if transformed or kind == "brightness" else 0
        edit = simulate(rgb, kind="copy-move" if "copy" in kind else kind, donor=donor,
                        roi=(x,y,pw,ph), destination=(dx,dy), jpeg_quality=quality,
                        rotation=int(rng.choice([-18, 0, 15, 35])) if transformed else 0,
                        scale=float(rng.choice([.82, 1., 1.12])) if transformed else 1.,
                        brightness=brightness)
        yield kind, edit.rgb, edit.format, edit.mask


def export_model(estimator):
    trees = []
    for tree in estimator.estimators_.ravel():
        t = tree.tree_
        trees.append(dict(left=t.children_left.tolist(), right=t.children_right.tolist(),
                          feature=t.feature.tolist(), threshold=t.threshold.tolist(), depth=t.max_depth,
                          value=(t.value.ravel()*estimator.learning_rate).tolist()))
    p = estimator.init_.class_prior_[1]
    return dict(version="bsds500-regions-v1", features=hl.FEATURES, trees=trees,
                intercept=float(np.log(p/(1-p))))


def counts(pred, truth):
    marked = int(np.count_nonzero(pred))
    if truth is None:
        return (marked, 0, 0)
    return marked, int(np.count_nonzero(pred & (truth != 0))), int(np.count_nonzero(truth))


def metrics(rows):
    a = np.asarray(rows, dtype=np.int64)
    marked, overlap, truth = a.T
    p, t, g = map(int, a.sum(axis=0))
    return dict(images=len(rows), any_highlight=int(np.count_nonzero(marked)),
                localized_iou_10=int(np.count_nonzero((overlap>0) & (overlap >= .1*(marked+truth-overlap)))),
                outside_pixels=p-t, marked_pixels=p, reference_pixels=g,
                precision=t/p if p else None, recall=t/g if g else None,
                pixel_f_half=1.25*t/(p+.25*g) if p+.25*g else 0)


def extract(path, donor, stage, model):
    rng = np.random.default_rng(int(path.stem)+42)
    samples = []
    for kind, rgb, fmt, truth in variants(path, donor):
        gray, detectors, maps = detector_stack(rgb, fmt)
        fusion, raw = fuse(detectors, maps, gray.shape)
        grid = hl.features(gray, detectors, maps, fusion["configured_weights"])
        if stage == "train":
            target = np.zeros(grid.shape[:2], bool) if truth is None else (
                cv2.resize(truth, grid.shape[1::-1], interpolation=cv2.INTER_AREA) >= 128)
            indices = rng.choice(target.size, 320, replace=False)
            samples.append((grid.reshape(-1,len(hl.FEATURES))[indices], target.ravel()[indices]))
        else:
            scores = hl.predict(grid, model)
            thresholds = range(20, 256, 5) if stage == "val" else [model["threshold"]]
            row = {cut:counts(hl.highlight(scores, gray.shape, cut)>0, truth) for cut in thresholds}
            row["previous_visible"] = counts(raw>0, truth)
            row["previous_at_128"] = counts(raw>=128, truth)
            samples.append((kind, row))
    return samples


def run_split(pool, root, stage, model=None):
    files = sorted((root/stage).glob("*.jpg"))
    if len(files) != {"train":200, "val":100, "test":200}[stage]:
        raise ValueError(f"Incomplete BSDS500 {stage} split.")
    donors = files[1:]+files[:1]
    results = pool.map(lambda pair: extract(*pair, stage, model), zip(files, donors))
    return [row for group in results for row in group]


def summary(rows, key):
    by_kind = defaultdict(list)
    for kind, measures in rows:
        by_kind[kind].append(measures[key])
    return {"all":metrics([m[key] for k,m in rows]), **{k:metrics(v) for k,v in by_kind.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(args.workers) as pool:
        train = run_split(pool, args.images, "train")
        x, y = (np.concatenate(v) for v in zip(*train))
        estimator = GradientBoostingClassifier(n_estimators=36, learning_rate=.16, max_depth=3,
                                               min_samples_leaf=120, subsample=.6, random_state=42)
        estimator.fit(x,y)
        model = export_model(estimator)
        check = hl.predict(x[:1000,None,:], model).ravel()
        expected = np.rint(255*estimator.predict_proba(x[:1000])[:,1])
        assert np.max(np.abs(expected-check)) <= 1
        print(f"Fitted on {len(train)} images, {len(y)} sampled pixels.", flush=True)
        val = run_split(pool, args.images, "val", model)
        # Select highest pooled precision-weighted overlap with at most 2% marked controls.
        choices = []
        for cut in range(20,256,5):
            m = summary(val, cut)
            clean = m["original"]["any_highlight"] + m["reexport"]["any_highlight"]
            if clean <= .02*(m["original"]["images"] + m["reexport"]["images"]):
                choices.append((m["all"]["pixel_f_half"], -clean, cut))
        if not choices or max(choices)[0] <= 0:
            raise ValueError("No useful region threshold met the clean-control budget.")
        model["threshold"] = max(choices)[2]
        print(f"Locked validation threshold {model['threshold']}. Evaluating test split.", flush=True)
        test = run_split(pool, args.images, "test", model)
    report = dict(source="Berkeley BSDS500 + controlled edits", source_counts=dict(train=200,val=100,test=200),
                  variants_per_photo=list(KINDS), training_images=len(train), training_pixels=len(y),
                  threshold=model["threshold"], validation=summary(val,model["threshold"]),
                  test={str(k):summary(test,k) for k in ("previous_visible","previous_at_128",model["threshold"])})
    for path, content in [(args.model, model), (args.report, report)]:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(content, indent=2, allow_nan=False), encoding="utf-8")
    print("Saved model and held-out results.", flush=True)


if __name__ == "__main__":
    main()
