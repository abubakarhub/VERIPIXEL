"""Within-image feature matching with ambiguity, geometry and periodicity checks."""

from collections import Counter

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .localization import evidence


def _distinct_matches(points, descriptors, norm, min_gap, ratio):
    matcher = cv2.BFMatcher(norm)
    neighbors = matcher.knnMatch(descriptors, descriptors, k=min(12, len(points)))
    choices = {}
    for i, neighbors_i in enumerate(neighbors):
        first = None
        for item in neighbors_i:
            j = item.trainIdx
            if np.linalg.norm(points[j] - points[i]) < min_gap:
                continue
            if first is None:
                first = item
                continue
            # Ignore multiple orientations/scales at the same physical location.
            if np.linalg.norm(points[j] - points[first.trainIdx]) < 5:
                continue
            if first.distance < ratio * item.distance:
                choices[i] = first.trainIdx
            break
    pairs = []
    for i, j in choices.items():
        if i >= j or choices.get(j) != i:
            continue
        a, b = points[i], points[j]
        # A consistent left-to-right orientation retains a common affine hypothesis.
        pairs.append([a, b] if tuple(a) < tuple(b) else [b, a])
    if not pairs:
        return np.empty((0, 2, 2), dtype=np.float32)
    result = np.asarray(pairs, dtype=np.float32)
    _, unique = np.unique(np.round(result / 3).astype(int).reshape(-1, 4),
                          return_index=True, axis=0)
    return result[np.sort(unique)]


def _fit(pairs, tolerance):
    transform, _ = cv2.estimateAffinePartial2D(
        np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1]), method=cv2.RANSAC,
        ransacReprojThreshold=tolerance, maxIters=1400, confidence=0.995,
    )
    return transform


def _best_consensus(pairs, tolerance):
    # Translation buckets propose models even when several pasted regions coexist.
    # The unrestricted RANSAC proposal also admits rotated/scaled duplicates.
    offsets = np.rint((pairs[:, 1] - pairs[:, 0]) / 12).astype(int)
    proposals = [pairs]
    for offset, count in Counter(map(tuple, offsets)).most_common(4):
        if count < 5:
            break
        proposals.append(pairs[(offsets == offset).all(axis=1)])
    best_mask = np.zeros(len(pairs), dtype=bool)
    best_model = None
    for proposal in proposals:
        model = _fit(proposal, tolerance)
        if model is None:
            continue
        scale = np.linalg.norm(model[0, :2])
        if not 0.35 <= scale <= 2.8:
            continue
        projected = pairs[:, 0] @ model[:, :2].T + model[:, 2]
        mask = np.linalg.norm(projected - pairs[:, 1], axis=1) <= tolerance
        if mask.sum() > best_mask.sum():
            best_mask, best_model = mask, model
    return best_mask, best_model


def _components(points, radius):
    """Keep distant copies with the same transform in separate regions."""
    neighbors = cKDTree(points).query_ball_point(points, radius)
    visited = set()
    for start in range(len(points)):
        if start in visited:
            continue
        group, queue = [], [start]
        visited.add(start)
        while queue:
            i = queue.pop()
            group.append(i)
            for j in neighbors[i]:
                if j not in visited:
                    visited.add(j)
                    queue.append(j)
        yield group


def _periodic(gray, matrix, group):
    """Test whether a translation explains almost the whole overlap, as with tiles."""
    if np.max(np.abs(matrix[:, :2] - np.eye(2))) > 0.045:
        return False
    # Estimate the shift at the observed keypoints. A small fitted rotation can
    # bias the fitted translation at (0, 0) by a full pixel across a large image.
    dx, dy = np.rint(np.median(group[:, 1] - group[:, 0], axis=0)).astype(int)
    h, w = gray.shape
    x0, x1 = max(0, -dx), min(w, w - dx)
    y0, y1 = max(0, -dy), min(h, h - dy)
    if (x1 - x0) * (y1 - y0) < 0.22 * h * w:
        return False
    a = gray[y0:y1:2, x0:x1:2]
    b = gray[y0 + dy:y1 + dy:2, x0 + dx:x1 + dx:2]
    # Ignore smooth background agreement common in non-periodic product photographs.
    grad = cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    textured = grad > 30
    if textured.sum() < max(80, a.size * 0.08):
        return False
    return (cv2.absdiff(a, b)[textured] <= 7).mean() > 0.82


def analyze(gray, method):
    if method not in {"sift", "orb"}:
        raise ValueError("Choose SIFT or ORB.")
    h, w = gray.shape
    scale = min(1.0, 1000 / max(h, w))
    wh = (max(1, round(w * scale)), max(1, round(h * scale)))
    working = cv2.resize(gray, wh, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    min_gap = max(16, 0.035 * np.hypot(*working.shape))
    ratio = 0.76 if method == "sift" else 0.80
    params = {"algorithm": method.upper(), "norm": "L2" if method == "sift" else "Hamming",
              "neighbors": 12, "ratio": ratio, "min_separation_working_px": float(min_gap),
              "working_dimensions": list(wh), "keypoint_limit": 2200, "minimum_group": 6,
              "full_support_inliers": 22,
              "ransac_tolerance_working_px": 3.0, "minimum_scale": 0.35, "maximum_scale": 2.8}
    features = {"keypoints": 0, "candidates": 0, "inliers": 0, "verified_groups": 0,
                "periodic_hypotheses_rejected": 0}
    regions, matches = [], []
    mask = np.zeros(gray.shape, dtype=np.uint8)
    # No object is assigned as the source. Both supports use the same mark.
    def result(score, explanation):
        return evidence(score, explanation, features, params, matched_pairs=matches, regions=regions,
                        map_kind="matched-point convex hulls on both sides"), mask

    if min(working.shape) < 24:
        return result(None, "Insufficient image dimensions for reliable local descriptors.")
    if method == "sift":
        algorithm = cv2.SIFT_create(nfeatures=2200, contrastThreshold=0.025)
        norm = cv2.NORM_L2
    else:
        algorithm = cv2.ORB_create(nfeatures=2200, edgeThreshold=14, fastThreshold=9)
        norm = cv2.NORM_HAMMING
    keypoints, descriptors = algorithm.detectAndCompute(working, None)
    features["keypoints"] = len(keypoints)
    if descriptors is None or len(keypoints) < 12:
        return result(None, "Too few stable keypoints to compare distinct regions.")
    points = np.float32([k.pt for k in keypoints])
    pairs = _distinct_matches(points, descriptors, norm, min_gap, ratio)
    features["candidates"] = len(pairs)
    to_native = np.float32([w / wh[0], h / wh[1]])
    for _ in range(5):
        if len(pairs) < params["minimum_group"]:
            break
        keep, matrix = _best_consensus(pairs, 3.0)
        if keep.sum() < params["minimum_group"]:
            break
        group, pairs = pairs[keep], pairs[~keep]
        if _periodic(working, matrix, group):
            features["periodic_hypotheses_rejected"] += 1
            continue
        for indices in _components(group[:, 0], max(36, min(95, min(wh) * 0.16))):
            if len(indices) < params["minimum_group"]:
                continue
            aligned = group[indices]
            hulls = [cv2.convexHull(np.ascontiguousarray(aligned[:, side])) for side in (0, 1)]
            areas = [cv2.contourArea(hull) for hull in hulls]
            if min(areas) < 70 or max(areas) > 0.50 * working.size:
                continue
            overlap, _ = cv2.intersectConvexConvex(*hulls)
            if overlap > 0.35 * min(areas):
                continue
            native = np.rint(aligned * to_native).astype(np.int32)
            boxes = []
            for side in (0, 1):
                hull = cv2.convexHull(np.ascontiguousarray(native[:, side]))
                boxes.append(list(cv2.boundingRect(hull)))
                cv2.fillConvexPoly(mask, hull, 255)
            matches.extend(native.reshape(-1, 4).tolist())
            regions.append({"box_a": boxes[0], "box_b": boxes[1], "inliers": len(indices),
                            "transform_working_a_to_b": matrix.round(5).tolist()})
    features["inliers"] = len(matches)
    features["verified_groups"] = len(regions)
    if not regions:
        message = "No group passed ambiguity, geometry and spatial-support checks."
        if features["periodic_hypotheses_rejected"]:
            message += " A translation consistent with widespread repetition was rejected."
        return result(0.0, message)
    largest = max(region["inliers"] for region in regions)
    # A group just meeting the geometry gate supplies weak evidence. A repeated
    # object can produce six inliers even after ambiguity and periodicity checks.
    start = params["minimum_group"] - 1
    score = min(0.99, (largest - start) / (params["full_support_inliers"] - start))
    return result(score, "Distinct regions share geometrically consistent keypoints. The outlined "
                  "supports approximate both matched areas. Natural repeated objects can also match.")


def draw_matches(rgb, matches):
    diagram = rgb.copy()
    stroke = max(1, round(max(rgb.shape[:2]) / 550))
    for x1, y1, x2, y2 in matches[::max(1, int(np.ceil(len(matches) / 100)))]:
        cv2.line(diagram, (x1, y1), (x2, y2), (251, 184, 69), stroke, cv2.LINE_AA)
        for point in ((x1, y1), (x2, y2)):
            cv2.circle(diagram, point, 2 * stroke, (38, 233, 202), -1, cv2.LINE_AA)
    return diagram
