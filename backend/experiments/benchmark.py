"""Run a local family-grouped evaluation. All reported metrics use held-out images."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from backend.forensic.pipeline import run
from .datasets import load_case, real_cases, split_families, synthetic_cases
from .metrics import MAX_VALIDATION_FPR, classification, mask_metrics, tune_threshold
from .train import ALGORITHMS, train_models as fit_models, vector

MAP_THRESHOLD = 128


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def _average(values):
    usable = [float(v) for v in values if v is not None]
    return float(np.mean(usable)) if usable else None


def write_conditions(path, rows, metrics):
    """Compare held-out operating points under each documented robustness condition."""
    import pandas as pd

    records = []
    for row in rows:
        if row["split"] != "test":
            continue
        condition = row["condition"]
        factors = {"resolution": f"{row['width']}x{row['height']}", "edit_kind": row["kind"]}
        for factor in ("jpeg_quality", "rotation", "area"):
            if condition.get(factor) is not None:
                factors[factor] = str(condition[factor])
        for factor, level in factors.items():
            records.append({"dataset": row["dataset"], "algorithm": row["algorithm"], "factor": factor,
                            "level": level, "family": row["family"], "label": row["label"],
                            "applicable": row["applicable"], "score": row["score"], "iou": row["iou"]})

    table = pd.DataFrame.from_records(records)
    summaries = []
    groups = ["dataset", "algorithm", "factor", "level"]
    for keys, group in table.groupby(groups, sort=True):
        usable = group[group["applicable"]]
        threshold = metrics[keys[1]]["threshold"]
        decisions = classification(usable["label"].tolist(), usable["score"].tolist(), threshold)
        counts = {name: decisions[name] for name in ("accuracy", "precision", "recall", "f1", "fpr", "roc_auc")}
        summaries.append({**dict(zip(groups, keys)), "families": group["family"].nunique(),
                          "images": len(group), "applicable": len(usable), "clean": int((usable["label"] == 0).sum()),
                          "manipulated": int((usable["label"] == 1).sum()), "threshold": threshold, **counts,
                          "aligned_masks": int(usable["iou"].count()), "mean_iou": usable["iou"].mean()})
    pd.DataFrame.from_records(summaries).to_csv(path, index=False)


def _score_rows(rows, name):
    observed = [r for r in rows if r["algorithm"] == name]
    test = [r for r in observed if r["split"] == "test"]
    usable = [r for r in test if r["applicable"]]
    validation = [r for r in observed if r["split"] == "validation" and r["applicable"]]
    threshold, source = tune_threshold([r["label"] for r in validation], [r["score"] for r in validation])
    validation_matrix = classification([r["label"] for r in validation], [r["score"] for r in validation],
                                       threshold)["confusion_matrix"]
    scores = classification([r["label"] for r in usable], [r["score"] for r in usable], threshold)
    return {**scores, "threshold": threshold, "threshold_source": source,
            "validation_confusion_matrix": validation_matrix,
            "n": len(usable), "n_total": len(test), "coverage": len(usable)/len(test),
            "n_masks": sum(r["iou"] is not None for r in usable),
            "iou": _average(r["iou"] for r in usable), "pixel_f1": _average(r["pixel_f1"] for r in usable),
            "latency_ms": _average(r["latency_ms"] for r in test)}


def _charts(output, metrics, dataset):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    names = list(metrics)
    fig = Figure(figsize=(11, 2.8 * ((len(names)+3)//4)), constrained_layout=True)
    FigureCanvasAgg(fig)
    for i, (name, m) in enumerate(metrics.items()):
        ax = fig.add_subplot((len(names)+3)//4, 4, i+1)
        matrix = np.asarray(m["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
        for (y,x), number in np.ndenumerate(matrix):
            ax.text(x,y,str(number),ha="center",va="center",
                    color="white" if number > matrix.max()*.55 else "#123444")
        ax.set(xticks=[0,1], yticks=[0,1], xlabel="Predicted", ylabel="Actual", title=name.upper())
    fig.suptitle(f"Held-out confusion counts · {dataset}")
    fig.savefig(output/"confusion_matrix.png", dpi=140)
    fig.clear()
    fig = Figure(figsize=(7,5), constrained_layout=True)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot([0,1],[0,1], color="#809099",ls="--",lw=1)
    for name,m in metrics.items():
        if m["roc"]:
            curve = np.array(m["roc"])
            ax.plot(curve[:,0], curve[:,1], label=f"{name} ({m['roc_auc']:.2f})")
    if ax.get_legend_handles_labels()[1]:
        ax.legend(loc="lower right", fontsize=8)
    else:
        ax.text(.5,.2,"ROC unavailable: both classes required",ha="center")
    ax.set(xlim=(0,1),ylim=(0,1.02), xlabel="False positive rate",ylabel="True positive rate",
           title=f"Held-out ROC · {dataset}")
    fig.savefig(output/"roc.png",dpi=140)
    fig.clear()
    fig = Figure(figsize=(10,4.5), constrained_layout=True)
    FigureCanvasAgg(fig)
    left,right = fig.subplots(1,2)
    ticks = np.arange(len(names))
    for ax,key,title,color in [(left,"f1","Held-out F1","#14786f"),
                               (right,"latency_ms","Mean latency (ms)","#39738f")]:
        vals = [metrics[n][key] for n in names]
        ax.barh(ticks,[v if v is not None else 0 for v in vals],color=color)
        ax.set(yticks=ticks,yticklabels=names,title=title)
        if key=="f1":
            ax.set_xlim(0,1.04)
        for y,val in enumerate(vals):
            if val is None:
                ax.text(.01,y,"n/a",va="center")
    fig.suptitle(f"Algorithm performance · {dataset}")
    fig.savefig(output/"performance.png", dpi=140)
    fig.clear()


def run_benchmark(output_dir, *, profile="quick", seed=42, dataset="synthetic",
                  dataset_root=None, progress=None, train_models=False):
    if profile not in ("quick","full"):
        raise ValueError("Unknown benchmark profile.")
    started = perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = synthetic_cases(profile, seed) if dataset == "synthetic" else real_cases(dataset, dataset_root)
    splits = split_families(cases, seed)
    rows, items = [], []
    versions = {}
    if progress:
        progress(0,len(cases))
    for index, case in enumerate(cases):
        rgb, fmt, mask, condition = load_case(case)
        summary, maps = run(rgb, fmt)
        versions = summary["versions"]
        split = splits[case.family]
        base = {"dataset": dataset, "image": case.id, "family": case.family, "split": split,
                "label": case.label, "kind": case.kind, "width": rgb.shape[1], "height": rgb.shape[0],
                "format": fmt, "mask_available": mask is not None, "mask_convention": case.convention,
                "condition": condition}
        items.append({"base":base, "features":vector(summary["detectors"]), "label":case.label,
                      "split":split, "pipeline_ms":summary["elapsed_ms"]})
        for name in (*ALGORITHMS, "fusion"):
            if name == "fusion":
                det = summary["fusion"]
                applicable = det["score"] is not None and det["status"] != "inconclusive"
                params = {"configured_weights": det["configured_weights"], "effective_weights": det["weights"],
                          "highlight_model": det["highlight_model"]}
                features = {"coverage": det["coverage"]}
                elapsed = summary["elapsed_ms"]
            else:
                det = summary["detectors"][name]
                applicable = det["applicable"] and det["score"] is not None
                params, features, elapsed = det["parameters"], det["features"], det["elapsed_ms"]
            heat = maps.get("ela_anomaly" if name == "ela" else name)
            predicted = heat >= MAP_THRESHOLD if applicable and heat is not None and mask is not None else None
            rows.append({**base, "algorithm":name, "score":det["score"], "applicable":applicable,
                         "parameters":params, "features":features, "latency_ms":elapsed,
                         **mask_metrics(predicted,mask)})
        if progress:
            progress(index+1,len(cases))

    artifacts = {}
    training_note = "Not requested"
    if train_models:
        if {i["label"] for i in items if i["split"] == "train" and any(i["features"][1::2])} == {0,1}:
            artifacts = fit_models(items, rows, seed, versions)
            training_note = "Logistic regression and random forest trained on the training families."
        else:
            training_note = "Unavailable: training cases with evidence do not cover both classes."
    names = [*ALGORITHMS, "fusion", *artifacts]
    metrics = {name:_score_rows(rows,name) for name in names}
    split_counts = Counter(splits[c.family] for c in cases)
    files = ["summary.json","records.csv","records.jsonl","conditions.csv","confusion_matrix.png","roc.png","performance.png"]
    write_conditions(out / "conditions.csv", rows, metrics)
    for name, model in artifacts.items():
        model.update(evaluation=metrics[name], dataset=dataset, family_splits=splits,
                     experimental_profile=profile)
        filename = f"model-{name}.json"
        _write_json(out/filename, model)
        files.append(filename)
    _charts(out,metrics,dataset)
    with (out/"records.csv").open("w",encoding="utf-8",newline="") as stream, (
            (out/"records.jsonl").open("w",encoding="utf-8")) as jsonlines:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            jsonlines.write(json.dumps(row,allow_nan=False)+"\n")
            writer.writerow({k:json.dumps(v,allow_nan=False) if isinstance(v,(dict,list)) else v
                             for k,v in row.items()})
    result = {"dataset":dataset, "source":"synthetic" if dataset=="synthetic" else "real",
              "profile":profile if dataset=="synthetic" else "all supplied images", "seed":seed,
              "counts":{"images":len(cases),"families":len(splits),**split_counts}, "family_splits":splits,
              "metrics":metrics, "versions":versions, "training":training_note, "artifacts":files,
              "created_at":datetime.now(timezone.utc).isoformat(), "elapsed_s":round(perf_counter()-started,2),
              "mask_threshold":MAP_THRESHOLD, "metric_split":"held-out test",
              "threshold_policy":{"objective":"maximum validation recall", "max_validation_fpr":MAX_VALIDATION_FPR,
                                  "tie_break":"fewest false alarms, then highest threshold"},
              "limitations":"The false-positive cap applies to scored validation controls. Held-out FPR can differ. "
                            "Metrics exclude inapplicable scores. "
                            "Each available reference mask contributes equally to the mean overlap. "
                            "Procedural scenes and family counts limit generalization."}
    _write_json(out/"summary.json",result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("quick","full"), default="quick")
    parser.add_argument("--dataset", choices=("synthetic","casia","comofod","coverage"), default="synthetic")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/quick"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-models", action="store_true")
    args = parser.parse_args()
    result = run_benchmark(args.out,profile=args.profile,seed=args.seed,dataset=args.dataset,
                           dataset_root=args.dataset_root,train_models=args.train_models)
    print(json.dumps({"dataset":result["dataset"], "counts":result["counts"],
                      "fusion":result["metrics"]["fusion"], "elapsed_s":result["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
