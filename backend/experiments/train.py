"""Train logistic and tree ensembles, with portable numeric JSON model artifacts."""

from time import perf_counter

import numpy as np

ALGORITHMS = ("sift", "orb", "ela", "noise", "dct")
FEATURES = [f"{key}.{field}" for key in ALGORITHMS for field in ("score", "available")]
SCHEMA = "veripixel.detector-scores.v1"


def vector(detectors):
    output = []
    for name in ALGORITHMS:
        detector = detectors[name]
        valid = bool(detector["applicable"] and detector["score"] is not None)
        output.extend([float(detector["score"]) if valid else 0., float(valid)])
    return output


def _export_tree(tree):
    return {
        "left": tree.children_left.tolist(), "right": tree.children_right.tolist(),
        "feature": tree.feature.tolist(), "threshold": tree.threshold.tolist(),
        "positive_fraction": (tree.value[:, 0, 1] / tree.value[:, 0, :].sum(axis=1)).tolist(),
    }


def train_models(items, output_rows, seed, versions):
    from sklearn import __version__ as sklearn_version
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    train = [i for i in items if i["split"] == "train" and any(i["features"][1::2])]
    if {i["label"] for i in train} != {0,1}:
        raise ValueError("Supervised fusion requires both classes in the training split.")
    x = [i["features"] for i in train]
    y = [i["label"] for i in train]
    models = {
        "logistic": LogisticRegression(max_iter=400, random_state=seed, class_weight="balanced"),
        "forest": RandomForestClassifier(n_estimators=64, max_depth=5, min_samples_leaf=2,
                                         class_weight="balanced", random_state=seed, n_jobs=1),
    }
    artifacts = {}
    for name, model in models.items():
        model.fit(x, y)
        data = {"algorithm": name, "schema": SCHEMA, "features": FEATURES, "versions": versions,
                "sklearn": sklearn_version, "seed": seed, "train_count": len(y),
                "fit_parameters": model.get_params(), "score_kind": "uncalibrated classifier output"}
        if name == "logistic":
            data.update(coef=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))
        else:
            data["trees"] = [_export_tree(tree.tree_) for tree in model.estimators_]
        for item in items:
            started = perf_counter()
            available = any(item["features"][1::2])
            value = predict_vector(data, item["features"]) if available else None
            elapsed = (perf_counter()-started)*1000 + item["pipeline_ms"]
            output_rows.append({**item["base"], "algorithm": name, "score": value, "applicable": available,
                                "latency_ms": elapsed, "iou": None, "pixel_f1": None,
                                "parameters": {"feature_schema": SCHEMA}, "features": item["features"]})
        artifacts[name] = data
    return artifacts


def predict_vector(model, x):
    if model["algorithm"] == "logistic":
        logit = np.dot(x, model["coef"]) + model["intercept"]
        return float(1./(1.+np.exp(-np.clip(logit,-50,50))))
    if model["algorithm"] != "forest":
        raise ValueError("Unknown fusion model.")
    estimates = []
    for tree in model["trees"]:
        node = 0
        for _ in range(len(tree["left"])):
            if tree["left"][node] == -1:
                estimates.append(tree["positive_fraction"][node])
                break
            node = (tree["left"] if x[tree["feature"][node]] <= tree["threshold"][node] else tree["right"])[node]
        else:
            raise ValueError("Invalid tree structure.")
    return float(np.mean(estimates))


def predict_saved(model, summary):
    """Return None if an operator-selected JSON model does not match this pipeline."""
    if (model.get("schema") != SCHEMA or model.get("features") != FEATURES
            or model.get("versions") != summary.get("versions") or not model.get("evaluation")):
        return None
    try:
        x = vector(summary["detectors"])
        if not any(x[1::2]):
            return None
        value = predict_vector(model, x)
        if np.isfinite(value) and 0 <= value <= 1:
            return {"algorithm": model["algorithm"], "score": value,
                    "description": "Uncalibrated trained fusion score",
                    "training_dataset": model["dataset"], "held_out": model["evaluation"]}
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        pass
    return None
