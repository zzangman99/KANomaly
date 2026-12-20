from itertools import pairwise

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def events(mask):
    edges = np.flatnonzero(np.diff(np.asarray(mask, dtype=np.int8), prepend=0, append=0))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def harmonic(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def range_reward(targets, detections, existence_weight):
    if not targets or not detections:
        return 0.0
    hits = 0
    overlap = 0.0
    first = 0
    for start, end in targets:
        while first < len(detections) and detections[first][1] <= start:
            first += 1
        covered = 0
        index = first
        while index < len(detections) and detections[index][0] < end:
            left, right = detections[index]
            covered += min(end, right) - max(start, left)
            index += 1
        if covered:
            hits += 1
            overlap += (covered / (end - start)) * (1.0 / (index - first))
    return (existence_weight * hits + (1 - existence_weight) * overlap) / len(targets)


def zones(intervals, left, right):
    boundaries = [left]
    boundaries.extend((a[1] + b[0]) / 2 for a, b in pairwise(intervals))
    boundaries.append(right)
    return pairwise(boundaries)


def capped_distance_integral(low, high, cap):
    slope = (min(high, cap) ** 2 - min(low, cap) ** 2) / 2
    return slope + cap * (max(high, cap) - max(low, cap))


def precision_integral(interval, truth, zone):
    left, right = interval
    start, end = truth
    width = zone[1] - zone[0]
    margin = min(start - zone[0], zone[1] - end)
    mass = right - left
    for low, high in ((max(0, start - right), start - left),
                      (max(0, left - end), right - end)):
        if high > low:
            distance = (high ** 2 - low ** 2) / 2
            discount = capped_distance_integral(low, high, margin)
            mass -= (distance + discount + (end - start) * (high - low)) / width
    return mass


def recall_integral(interval, truth, zone):
    left, right = interval
    start, end = truth
    if start >= end:
        return 0.0
    before = capped_distance_integral(
        max(0, left - end), max(0, left - start), (left - zone[0]) / 2
    )
    after = capped_distance_integral(
        max(0, start - right), max(0, end - right), (zone[1] - right) / 2
    )
    return end - start - 2 * (before + after) / (zone[1] - zone[0])


def affiliation(truths, predictions, length):
    precisions = []
    recalls = []
    first = 0
    for truth, zone in zip(truths, zones(truths, 0, length)):
        left, right = zone
        while first < len(predictions) and predictions[first][1] <= left:
            first += 1
        intervals = []
        index = first
        while index < len(predictions) and predictions[index][0] < right:
            a, b = predictions[index]
            intervals.append((max(a, left), min(b, right)))
            index += 1
        if not intervals:
            recalls.append(0.0)
            continue
        mass = sum(precision_integral(part, truth, zone) for part in intervals)
        precisions.append(mass / sum(b - a for a, b in intervals))
        mass = 0.0
        for part, (a, b) in zip(intervals, zones(intervals, left, right)):
            segment = max(a, truth[0]), min(b, truth[1])
            mass += recall_integral(part, segment, zone)
        recalls.append(mass / (truth[1] - truth[0]))
    precision = sum(precisions) / len(precisions) if precisions else 0.0
    return precision, sum(recalls) / len(recalls)


def aligned_arrays(labels, scores):
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(labels) != len(scores) or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Scores must align with binary labels containing both classes.")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite anomaly score.")
    return labels.astype(np.int8), scores


def evaluate_f1(train_score, validation_score, test_score, labels, anomaly_ratio):
    labels, scores = aligned_arrays(labels, test_score)
    calibration = np.concatenate((train_score, validation_score))
    if not np.isfinite(calibration).all() or not 0 < anomaly_ratio < 100:
        raise ValueError("Invalid calibration scores or anomaly ratio.")
    threshold = float(np.percentile(calibration, 100 - anomaly_ratio))
    truth = events(labels)
    predicted = events(scores > threshold)
    aff_p, aff_r = affiliation(truth, predicted, len(labels))
    range_p = range_reward(predicted, truth, 0.0)
    range_r = range_reward(truth, predicted, 0.2)
    return {
        "threshold": threshold,
        "Aff-P": aff_p,
        "Aff-R": aff_r,
        "Aff-F1": harmonic(aff_p, aff_r),
        "Range-P": range_p,
        "Range-R": range_r,
        "Range-F1": harmonic(range_p, range_r),
    }


def extend_events(labels, intervals, window):
    weights = labels.astype(np.float64)
    radius = window // 2
    if radius == 0:
        return weights, intervals
    ramp = np.sqrt(1 - np.arange(1, radius + 1) / window)
    merged = []
    for start, end in intervals:
        left = max(0, start - radius)
        right = min(len(labels), end + radius)
        weights[left:start] += ramp[:start - left][::-1]
        weights[end:right] += ramp[:right - end]
        if merged and left < merged[-1][1]:
            merged[-1] = (merged[-1][0], right)
        else:
            merged.append((left, right))
    return np.minimum(weights, 1.0), merged


def volume_under_surface(labels, scores, buffer, thresholds=250):
    intervals = events(labels)
    ranks = np.linspace(0, len(scores) - 1, thresholds).astype(int)
    cutoffs = np.sort(-scores)[ranks]
    first_hit = np.searchsorted(cutoffs, -scores, side="left")

    def cumulative(indices, weights=None):
        return np.cumsum(np.bincount(indices, weights=weights, minlength=thresholds))

    predicted = cumulative(first_hit)
    exact = cumulative(first_hit, labels)
    positives = labels.sum()
    pr_areas = []
    roc_areas = []
    for window in range(buffer + 1):
        weights, regions = extend_events(labels, intervals, window)
        hits = [first_hit[a:b].min() for a, b in regions]
        existence = cumulative(hits) / len(regions)
        margins = cumulative(first_hit, weights - labels)
        tp = exact + margins
        effective_positives = positives + margins / 2
        tpr = np.minimum(tp / effective_positives, 1.0) * existence
        fpr = (predicted - tp) / (len(labels) - effective_positives)
        precision = tp / predicted
        pr_areas.append(np.dot(np.diff(tpr, prepend=0.0), precision))
        heights = np.r_[0.0, tpr, 1.0]
        widths = np.diff(fpr, prepend=0.0, append=1.0)
        roc_areas.append(np.dot(widths, (heights[:-1] + heights[1:]) / 2))
    return float(np.mean(pr_areas)), float(np.mean(roc_areas))


def evaluate_tsb(labels, scores, buffer):
    labels, scores = aligned_arrays(labels, scores)
    vus_pr, vus_roc = volume_under_surface(labels, scores, buffer)
    return {
        "AUC-PR": float(average_precision_score(labels, scores)),
        "AUC-ROC": float(roc_auc_score(labels, scores)),
        "VUS-PR": vus_pr,
        "VUS-ROC": vus_roc,
    }
