"""Full-frame scoring of ball detections against labelled frames: hit means centres within ``radius`` px at 1920."""
from __future__ import annotations


def centre(box: list[float]) -> tuple[float, float]:
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def near(a: list[float], b: list[float], radius: float) -> bool:
    (ax, ay), (bx, by) = centre(a), centre(b)
    return (ax - bx) ** 2 + (ay - by) ** 2 <= radius**2


def score(frames: list[tuple[list[list[float]], list[tuple[list[float], float]]]], radius: float = 10.0) -> dict:
    """``frames`` is ``[(true boxes, [(box, confidence)])]``. Top-1 per frame at its best F1 threshold, plus
    how often any candidate (confidence >= 0.05) is on a ball, which bounds what a tracker can reach."""
    tops, positives, any_hit = [], 0, 0
    for truth, dets in frames:
        positives += bool(truth)
        any_hit += any(near(d, t, radius) for d, c in dets for t in truth if c >= 0.05)
        if dets:
            box, conf = max(dets, key=lambda d: d[1])
            tops.append((conf, any(near(box, t, radius) for t in truth)))
    best = {"f1": 0.0, "precision": 0.0, "recall": 0.0, "threshold": 1.0}
    hits = 0
    for n, (conf, hit) in enumerate(sorted(tops, reverse=True), 1):
        hits += hit
        precision, recall = hits / n, hits / positives if positives else 0.0
        f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
        if f1 > best["f1"]:
            best = {"f1": f1, "precision": precision, "recall": recall, "threshold": conf}
    return {**best, "candidate_recall": any_hit / positives if positives else 0.0, "frames": len(frames),
            "ball_frames": positives}
