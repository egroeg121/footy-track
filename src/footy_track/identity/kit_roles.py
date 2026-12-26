"""Person-only tracklets + video -> ``player`` / ``referee`` / ``goalkeeper`` rows from kit colour alone.

The detector's person classes are collapsed to one ``person``; this stage reads the colour of each tracklet's torso,
shorts and socks and gives every tracklet segment a role from the kit classes
(:mod:`footy_track.identity.kit_classes`) of the match (:mod:`footy_track.identity.match_kits`) or, without a
match model, of the clip alone. It does **not** name teams: ``inference/teams.py`` does, from the ``player`` rows.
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


EDGE = 0.005  # a box this close to the top or bottom of the frame holds only part of a person


def cut_off(box: dict) -> bool:
    """The person is partly outside the picture, so :data:`BANDS` would not fall on shirt, shorts and socks."""
    return box["y"] <= EDGE or box["y"] + box["h"] >= 1 - EDGE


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
    """``track id -> (frames, features[N, 9], offsets[N])`` of the detections picked by :func:`sample_positions`
    among those wholly in the picture (not :func:`cut_off`)."""
    import cv2  # noqa: PLC0415

    offsets = frame_offsets(tracklets)
    by_track: dict[int, list[dict]] = {}
    for r in tracklets:
        by_track.setdefault(r["track_id"], []).append(r)
    wanted: dict[int, list[tuple[int, dict]]] = {}
    for tid, rows in by_track.items():
        if len(rows) < MIN_DETECTIONS:
            continue
        whole = sorted(
            (r for r in rows if not cut_off(r["bbox"])), key=lambda r: r["frame_index"]
        )
        if not whole:
            continue
        for i in sample_positions([r["frame_index"] for r in whole], stride, min_gap):
            wanted.setdefault(whole[i]["frame_index"], []).append(
                (tid, whole[i]["bbox"])
            )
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


def _det_referee_frames(
    rows: list[dict], det_referees: set[tuple[int, int]], min_gap: int
) -> np.ndarray:
    """Which detections of one (sorted) tracklet are referee by the detector: a majority vote per gap-free run."""
    frames = [r["frame_index"] for r in rows]
    said = np.array([(r["track_id"], r["frame_index"]) in det_referees for r in rows])
    seg = R.segment_ids(frames, R.gap_cuts(frames, min_gap))
    out = np.zeros(len(rows), bool)
    for s in np.unique(seg):
        out[seg == s] = said[seg == s].mean() > 0.5
    return out


def assign_kit_roles(
    video,
    tracklets: list[dict],
    *,
    frame_step: int = 1,
    model=None,
    detector_referees: set[tuple[int, int]] | None = None,
) -> tuple[list[dict], dict]:
    """Give person-only tracklet rows a role from kit colour: ``player``, ``referee`` or ``goalkeeper``.

    ``model``: the match's :class:`~footy_track.identity.match_kits.MatchKitModel`; without one the kits are
    fitted on this clip alone. When the model failed its check (``reliable is False``) and ``detector_referees``
    (``(track id, frame)`` the detector called referee) is given, the referee comes from the detector instead,
    and the summary says so. ``frame_step``: the processing stride, so that skipped frames are not read as gaps in
    a tracklet. Rows are modified in place (``tags[0]``); the summary says what was found.
    """
    min_gap = MIN_GAP + frame_step - 1
    fallback = (
        model is not None and model.reliable is False and detector_referees is not None
    )
    samples = sample_track_features(video, tracklets, min_gap=min_gap)
    if model is None:
        if not samples or sum(len(v[1]) for v in samples.values()) < 50:
            for r in (
                tracklets
            ):  # nothing to learn the kits from: every person stays a player
                r["tags"] = ["player", *r["tags"][1:]]
            return tracklets, {
                "status": "skipped",
                "reason": "too few people to find kits",
            }
        model = C.fit_auto(
            np.concatenate([v[1] for v in samples.values()]),
            np.concatenate([v[2] for v in samples.values()]),
        )
        found = {"kits": "clip", "mode_class": model.mode_class.tolist()}
    else:
        found = {
            "kits": "match",
            "reliable": model.reliable,
            "referee_from": "detector" if fallback else "kit",
            "fit": model.summary,
        }
    by_track: dict[int, list[dict]] = {}
    for r in tracklets:
        by_track.setdefault(r["track_id"], []).append(r)
    counts = {"player": 0, "referee": 0, "goalkeeper": 0, "unread": 0}
    for tid, rows in by_track.items():
        rows.sort(key=lambda r: r["frame_index"])
        if tid in samples:
            frames, feat, _ = samples[tid]
            labels, _ = C.segment_labels(
                frames, feat, [r["frame_index"] for r in rows], model, min_gap=min_gap
            )
        else:
            labels = np.zeros(len(rows), int)
            counts["unread"] += 1
        if fallback:
            det = _det_referee_frames(rows, detector_referees, min_gap)
            labels = np.where(det, C.REF, np.where(labels == C.REF, 0, labels))
        for r, v in zip(rows, labels, strict=True):
            r["tags"] = [C.role_of(int(v)), *r["tags"][1:]]
        if tid in samples or (labels == C.REF).any():
            vals, n = np.unique(labels, return_counts=True)
            counts[C.role_of(int(vals[n.argmax()]))] += 1
    return tracklets, {"status": "ok", **found, "tracks": counts}
