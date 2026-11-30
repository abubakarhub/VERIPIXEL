"""Binary decisions and overlap metrics. Undefined denominators are represented by None."""

import numpy as np

MAX_VALIDATION_FPR = 0.10


def mask_metrics(predicted, truth):
    if predicted is None or truth is None:
        return {"iou": None, "pixel_f1": None}
    a, b = np.asarray(predicted) != 0, np.asarray(truth) != 0
    if a.shape != b.shape:
        raise ValueError("Mask dimensions must match.")
    overlap = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    n = np.count_nonzero(a) + np.count_nonzero(b)
    return {"iou": float(overlap/union) if union else None,
            "pixel_f1": float(2*overlap/n) if n else None}


def _operating_points(labels, scores):
    """Cumulative counts at distinct scores. Ties share one operating point."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    ends = np.r_[np.where(np.diff(scores))[0], len(scores)-1]
    tp = np.cumsum(labels)[ends]
    fp = ends+1-tp
    return scores[ends], tp, fp


def tune_threshold(labels, scores):
    """Maximize detected validation edits subject to the clean-control alarm budget."""
    y = np.asarray(labels, dtype=int)
    clean = int(np.count_nonzero(y == 0))
    if not clean:
        return .5, "fixed fallback (no applicable validation controls)"
    budget = int(np.floor(clean * MAX_VALIDATION_FPR))
    if not np.any(y == 1):
        ordered = np.sort(np.asarray(scores, dtype=float))[::-1]
        return max(.5, float(np.nextafter(ordered[budget], np.inf))), "validation clean controls only"

    thresholds, tp, fp = _operating_points(y, scores)
    # The decision uses >=. Include an all-negative option even for tied scores of 1.
    thresholds = np.r_[np.nextafter(thresholds[0], np.inf), thresholds]
    tp, fp = np.r_[0, tp], np.r_[0, fp]
    allowed = fp <= budget
    most_edits = tp[allowed].max()
    best = allowed & (tp == most_edits)
    fewest_alarms = fp[best].min()
    return float(thresholds[best & (fp == fewest_alarms)].max()), "validation recall at capped FPR"


def classification(labels, scores, threshold):
    y, s = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    predicted = s >= threshold
    positives = y == 1
    tn = int(np.count_nonzero(~predicted & ~positives))
    fp = int(np.count_nonzero(predicted & ~positives))
    fn = int(np.count_nonzero(~predicted & positives))
    tp = int(np.count_nonzero(predicted & positives))

    def ratio(numerator, denominator):
        return float(numerator/denominator) if denominator else None

    curve, auc = [], None
    if positives.any() and (~positives).any():
        _, cum_tp, cum_fp = _operating_points(y, s)
        x = np.r_[0, cum_fp/(fp+tn)]
        v = np.r_[0, cum_tp/(tp+fn)]
        auc = float(np.sum(np.diff(x)*(v[:-1]+v[1:])*.5))
        curve = np.stack((x,v), axis=1).tolist()
    return {
        "accuracy": ratio(tp+tn,len(y)), "precision": ratio(tp,tp+fp), "recall": ratio(tp,tp+fn),
        "f1": ratio(2*tp,2*tp+fp+fn), "fpr": ratio(fp,fp+tn), "roc_auc": auc,
        "confusion_matrix": [[tn,fp],[fn,tp]], "roc": curve,
    }
