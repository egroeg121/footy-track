"""Person-only tracklets + video -> ``player`` / ``referee`` / ``goalkeeper`` rows from kit colour alone.

The detector's person classes are collapsed to one ``person``; this stage reads the colour of each tracklet's torso,
shorts and socks, fits the kit classes of the clip (:mod:`footy_track.identity.kit_classes`) and gives every
tracklet segment a role. It does **not** name teams: ``inference/teams.py`` does, from the ``player`` rows.
Measured in ``reports/person_only_roles``.
"""

from __future__ import annotations

import numpy as np

from footy_track.identity import kit_classes as C
from footy_track.identity import roles as R

SAMPLE_STRIDE = 5
MIN_DETECTIONS = (
    5  # shorter tracklets are too short to read a kit from; they stay ``player``
)
MIN_GAP = 12  # video frames without a detection that start a new segment (on top of the processing stride)
BANDS = (
    (0.18, 0.48),
    (0.50, 0.66),
    (0.80, 0.95),
)  # torso, shorts, socks: share of the box height


def _band_lab(frame, box: dict, band: tuple[float, float]) -> np.ndarray:
    """Median Lab (OpenCV 8-bit) of the non-grass pixels of a horizontal band of a normalised ``box``."""
    import cv2  # noqa: PLC0415

    H, W = frame.shape[:2]
    x0, y0 = max(int(box["x"] * W), 0), max(int(box["y"] * H), 0)
    x1 = max(min(int(round((box["x"] + box["w"]) * W)), W), x0 + 2)
    y1 = max(min(int(round((box["y"] + box["h"]) * H)), H), y0 + 4)
    w, h = x1 - x0, y1 - y0
    crop = frame[
        y0 + int(band[0] * h) : y0 + max(int(band[1] * h), int(band[0] * h) + 1),
        x0 + int(0.25 * w) : x0 + max(int(0.75 * w), int(0.25 * w) + 1),
    ]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (
        (hsv[:, 0] >= 30) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 50) & (hsv[:, 2] >= 30)
    )
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab[~grass] if (~grass).sum() >= 5 else lab, axis=0)


def frame_offsets(tracklets: list[dict]) -> dict[tuple[int, int], float]:
    """``(track id, frame) -> |box centre x - median centre x of the frame's people| / spread``: 0 in the
    middle of the people, large at the edge of play, where a goalkeeper stands."""
    by_frame: dict[int, list[float]] = {}
    for r in tracklets:
        by_frame.setdefault(r["frame_index"], []).append(
            r["bbox"]["x"] + r["bbox"]["w"] / 2
        )
    stats = {
        f: (float(np.median(v)), float(np.std(v)) + 0.05)
        for f, v in by_frame.items()
        if len(v) >= 5
    }
    return {
        (r["track_id"], r["frame_index"]): abs(
            r["bbox"]["x"] + r["bbox"]["w"] / 2 - stats[r["frame_index"]][0]
        )
        / stats[r["frame_index"]][1]
        for r in tracklets
        if r["frame_index"] in stats
    }


def sample_positions(frames: list[int], stride: int, min_gap: int) -> list[int]:
    """Which of a tracklet's (sorted) detections to read the colour of: every ``stride``-th detection of each
    gap-free run, and its last, so every run has at least one sample."""
    seg = R.segment_ids(frames, R.gap_cuts(frames, min_gap))
    out: list[int] = []
    for s in np.unique(seg):
        run = np.flatnonzero(seg == s)
        out.extend(sorted({*run[::stride].tolist(), int(run[-1])}))
    return out


def sample_track_features(
    video, tracklets: list[dict], *, stride: int = SAMPLE_STRIDE, min_gap: int = MIN_GAP
):
    """``track id -> (frames, features[N, 9], offsets[N])`` of the detections picked by :func:`sample_positions`."""
    import cv2  # noqa: PLC0415

    offsets = frame_offsets(tracklets)
    by_track: dict[int, list[dict]] = {}
    for r in tracklets:
        by_track.setdefault(r["track_id"], []).append(r)
    wanted: dict[int, list[tuple[int, dict]]] = {}
    for tid, rows in by_track.items():
        if len(rows) < MIN_DETECTIONS:
            continue
        rows.sort(key=lambda r: r["frame_index"])
        for i in sample_positions([r["frame_index"] for r in rows], stride, min_gap):
            wanted.setdefault(rows[i]["frame_index"], []).append((tid, rows[i]["bbox"]))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    got: dict[int, tuple[list, list, list]] = {}
    index, last = 0, max(wanted, default=-1)
    while index <= last and cap.grab():
        if index in wanted:
            ok, frame = cap.retrieve()
            if ok:
                for tid, box in wanted[index]:
                    f, c, o = got.setdefault(tid, ([], [], []))
                    f.append(index)
                    c.append([_band_lab(frame, box, b) for b in BANDS])
                    o.append(offsets.get((tid, index), 0.5))
        index += 1
    cap.release()
    return {
        t: (
            np.asarray(f),
            C.kit_features(*np.asarray(c).transpose(1, 0, 2), parts=3),
            np.asarray(o),
        )
        for t, (f, c, o) in got.items()
    }


def assign_kit_roles(
    video, tracklets: list[dict], *, frame_step: int = 1
) -> tuple[list[dict], dict]:
    """Give person-only tracklet rows a role from kit colour: ``player``, ``referee`` or ``goalkeeper``.

    The kit model is fitted on this clip alone. ``frame_step``: the processing stride, so that skipped frames are
    not read as gaps in a tracklet. Rows are modified in place (``tags[0]``); the summary says what was found.
    """
    min_gap = MIN_GAP + frame_step - 1
    samples = sample_track_features(video, tracklets, min_gap=min_gap)
    if not samples or sum(len(v[1]) for v in samples.values()) < 50:
        for (
            r
        ) in tracklets:  # nothing to learn the kits from: every person stays a player
            r["tags"] = ["player", *r["tags"][1:]]
        return tracklets, {"status": "skipped", "reason": "too few people to find kits"}
    model = C.fit_auto(
        np.concatenate([v[1] for v in samples.values()]),
        np.concatenate([v[2] for v in samples.values()]),
    )
    by_track: dict[int, list[dict]] = {}
    for r in tracklets:
        by_track.setdefault(r["track_id"], []).append(r)
    counts = {"player": 0, "referee": 0, "goalkeeper": 0, "unread": 0}
    for tid, rows in by_track.items():
        rows.sort(key=lambda r: r["frame_index"])
        if tid not in samples:
            for r in rows:
                r["tags"] = ["player", *r["tags"][1:]]
            counts["unread"] += 1
            continue
        frames, feat, _ = samples[tid]
        labels, _ = C.segment_labels(
            frames, feat, [r["frame_index"] for r in rows], model, min_gap=min_gap
        )
        for r, v in zip(rows, labels, strict=True):
            r["tags"] = [C.role_of(int(v)), *r["tags"][1:]]
        vals, n = np.unique(labels, return_counts=True)
        counts[C.role_of(int(vals[n.argmax()]))] += 1
    return tracklets, {
        "status": "ok",
        "mode_class": model.mode_class.tolist(),
        "tracks": counts,
    }
