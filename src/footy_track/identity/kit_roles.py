"""Person-only roles from kit colour alone.

The pipeline stage at the bottom (:func:`assign_kit_roles`) uses the v2 model of :mod:`footy_track.identity.kit_classes`
(team, referee, goalkeeper). The first half of this module is the torso-only v1 (kept for ``reports/person_only_roles/``
v1 scripts and its tests).

The detector's person classes are collapsed to one ``person``. The two outfield kits of a match are
found by majority (the two big clusters of torso colours, no class labels); every tracklet *segment*
is then team ``0``/``1`` or ``other``. ``other`` is the referee, the "last person".

Goalkeepers, linesmen and coaches are also colour outliers and also land in ``other``. The helpers
under "Optional" try to split them off; they are off by default and their numbers are in
``reports/person_only_roles/README.md``.

Inputs are plain arrays (Lab as OpenCV 8-bit, ``N x 3``), so nothing here needs a model or a video.
Segmentation reuses :mod:`footy_track.identity.roles`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from footy_track.identity import roles as R

OTHER = -1  # label of a colour that is near neither team kit


#: Lightness counts for little: sun and shade move it far more than they move the hue, and the
#: referee's black kit is told from a shaded player mostly by chroma. Measured in the report.
LAB_WEIGHT = np.array([0.3, 1.0, 1.0])


def weigh(lab: np.ndarray) -> np.ndarray:
    return np.asarray(lab, float) * LAB_WEIGHT


@dataclass(frozen=True)
class TeamKits:
    """The colour modes of a match, each assigned to team ``0``, team ``1`` or :data:`OTHER`.

    A kit seen in sun, shade and floodlight is several colour modes, not one, so the teams are sets
    of modes. ``centres`` are the two majority kits (the cores of the two teams), ``modes`` all the
    colour modes in weighted Lab with their ``mode_team``. A colour farther than ``outlier_radius``
    from every mode is ``other`` as well.
    """

    centres: np.ndarray  # [2, 3] the two majority kits
    modes: np.ndarray  # [K, 3]
    mode_team: np.ndarray  # [K] 0, 1 or OTHER
    outlier_radius: float = 40.0

    def with_radius(self, radius: float) -> TeamKits:
        return TeamKits(self.centres, self.modes, self.mode_team, radius)

    def distance(self, lab: np.ndarray) -> np.ndarray:
        """Distance of each colour to its nearest mode."""
        x = weigh(lab)
        return np.linalg.norm(x[:, None] - self.modes[None], axis=2).min(axis=1)


def _kmeans(x: np.ndarray, k: int, rng, iterations: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Plain k-means with k-means++ seeding; the best of a few restarts. -> (centres, counts)."""
    best = (np.inf, None, None)
    for _ in range(4):
        c = x[[rng.integers(len(x))]]
        while len(c) < k:
            d2 = ((x[:, None] - c[None]) ** 2).sum(2).min(1)
            c = np.vstack([c, x[rng.choice(len(x), p=d2 / d2.sum())]]) if d2.sum() else c
            if d2.sum() == 0:
                break
        for _ in range(iterations):
            near = np.linalg.norm(x[:, None] - c[None], axis=2).argmin(1)
            c = np.stack([x[near == j].mean(0) if (near == j).any() else c[j] for j in range(len(c))])
        near = np.linalg.norm(x[:, None] - c[None], axis=2).argmin(1)
        inertia = float(((x - c[near]) ** 2).sum())
        if inertia < best[0]:
            best = (inertia, c, np.bincount(near, minlength=len(c)))
    return best[1], best[2]


def fit_team_kits(
    lab: np.ndarray,
    *,
    max_samples: int = 4000,
    separation: float = 8.0,
    neighbourhood: float = 12.0,
    trim: float = 0.8,
    iterations: int = 20,
    seed: int = 0,
    n_modes: int = 6,
    min_mode_share: float = 0.05,
    outlier_radius: float = 40.0,
) -> TeamKits:
    """The two kits by majority, and which colour modes are theirs; the "last person" mode is ``other``.

    1. Two kits: seed on the densest colour, then the densest colour ``separation`` (weighted Lab)
       away; 2-means keeping only the nearest ``trim`` of each cluster for its median, so the few
       officials and goalkeepers cannot drag a centre.
    2. ``n_modes`` colour modes by k-means (sun, shade and kit variants of the same shirt).
    3. Modes with at least ``min_mode_share`` of the people are candidates. The candidate farthest
       from both kits is the referee mode (``other``); every other mode joins the nearer kit.
       Rarer modes (a goalkeeper's kit) join the nearer kit unless beyond ``outlier_radius``.
    """
    x = weigh(lab)
    if len(x) < 10:
        raise ValueError("need at least 10 colours to find two kits")
    rng = np.random.default_rng(seed)
    if len(x) > max_samples:
        x = x[rng.choice(len(x), max_samples, replace=False)]
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    density = (d < neighbourhood).sum(axis=1)
    first = int(density.argmax())
    far = d[first] >= separation
    second = int(np.where(far, density, -1).argmax()) if far.any() else int(d[first].argmax())
    centres = x[[first, second]].copy()
    for _ in range(iterations):
        dist = np.linalg.norm(x[:, None] - centres[None], axis=2)
        near = dist.argmin(axis=1)
        for k in (0, 1):
            own = dist[near == k, k]
            if len(own) >= 3:
                centres[k] = np.median(x[near == k][own <= np.quantile(own, trim)], axis=0)
    centres = centres[np.argsort(centres[:, 0])[::-1]]  # team 0 = lighter shirt, a stable arbitrary id
    modes, counts = _kmeans(x, min(n_modes, len(x)), rng)
    to_kit = np.linalg.norm(modes[:, None] - centres[None], axis=2)
    team = to_kit.argmin(axis=1).astype(int)
    big = np.flatnonzero(counts >= min_mode_share * len(x))
    if len(big):
        team[big[to_kit[big].min(axis=1).argmax()]] = OTHER
    return TeamKits(centres, modes, team, outlier_radius)


def label_colours(lab: np.ndarray, kits: TeamKits) -> np.ndarray:
    """Per colour: ``0``/``1`` for its nearest mode's team, :data:`OTHER` for the referee mode or an outlier."""
    dist = np.linalg.norm(weigh(lab)[:, None] - kits.modes[None], axis=2)
    nearest = dist.argmin(axis=1)
    out = kits.mode_team[nearest].astype(int)
    out[dist.min(axis=1) > kits.outlier_radius] = OTHER
    return out


def colour_cuts(frames: Sequence[int], labels: np.ndarray, min_run: int = 3) -> list[int]:
    """Cut where the kit label changes and stays changed (flicker shorter than ``min_run`` samples)."""
    return R.class_cuts(frames, [str(int(v)) for v in labels], min_run=min_run)


def segment_kit_labels(
    sample_frames: Sequence[int],
    sample_labels: np.ndarray,
    det_frames: Sequence[int],
    *,
    sample_lab: np.ndarray | None = None,
    kits: TeamKits | None = None,
    min_gap: int = 12,
    min_run: int = 3,
    min_run_detections: int | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Label every detection of one tracklet by the majority kit label of its segment.

    Segments are cut at detection gaps and at sustained kit-label changes. ``sample_*`` are the
    colour samples (a subset of the detections). With ``sample_lab`` and ``kits`` a segment is decided
    by the median colour of its samples (steadier than a vote of noisy per-sample labels); without,
    by the majority label. Returns ``(label per detection, cuts)``.
    """
    sample_frames = np.asarray(sample_frames)
    sample_labels = np.asarray(sample_labels)
    cuts = R.merge_cuts(
        R.gap_cuts(list(det_frames), min_gap),
        colour_cuts(sample_frames, sample_labels, min_run),
    )
    seg_s = R.segment_ids(sample_frames, cuts)
    seg_d = R.segment_ids(det_frames, cuts)
    out = np.full(len(det_frames), OTHER)
    for s in np.unique(seg_d):
        in_s = sample_labels[seg_s == s]
        if not len(in_s):
            continue
        if sample_lab is not None and kits is not None:
            out[seg_d == s] = label_colours(np.median(sample_lab[seg_s == s], axis=0)[None], kits)[0]
        else:
            vals, counts = np.unique(in_s, return_counts=True)
            out[seg_d == s] = vals[counts.argmax()]
    return out, cuts


def role_of(label: int) -> str:
    """``player`` for either team kit, ``referee`` for the last person."""
    return "referee" if label == OTHER else "player"


# ---------------------------------------------------------------------------
# Optional: split goalkeeper / linesman off ``other``. Off by default; see the report for numbers.
# ---------------------------------------------------------------------------


def split_others(
    other_segments: Sequence[dict],
    *,
    edge: float = 0.2,
    grass_above: float = 0.35,
) -> list[str]:
    """Optional. Name each ``other`` segment ``referee`` / ``linesman`` / ``goalkeeper``.

    Each dict holds ``median_cx`` (box centre x, 0-1, image or pitch), ``grass_above`` (median grass
    share above the head, ``-1`` unknown) and ``concurrent_others`` (other ``other`` segments alive
    in its frames). Rules, in order: no grass above the head -> linesman; centre within ``edge`` of
    either side of the frame or pitch -> goalkeeper; the rest is referee. Image x is a weak proxy
    for pitch x on a panning camera: pass pitch x when calibration is available.
    """
    out = []
    for s in other_segments:
        g = s.get("grass_above", -1.0)
        cx = s.get("median_cx", 0.5)
        if g >= 0 and g < grass_above:
            out.append("linesman")
        elif cx < edge or cx > 1 - edge:
            out.append("goalkeeper")
        else:
            out.append("referee")
    return out


# ---------------------------------------------------------------------------
# Pipeline stage: person-only tracklets + video -> player / referee / goalkeeper rows
# (the v2 model of :mod:`footy_track.identity.kit_classes`; the code above is the first, torso-only try)
# ---------------------------------------------------------------------------

SAMPLE_STRIDE = 5
MIN_DETECTIONS = 5  # shorter tracklets are too short to read a kit from; they stay ``player``
BANDS = ((0.18, 0.48), (0.50, 0.66), (0.80, 0.95))  # torso, shorts, socks: share of the box height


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
    grass = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 90) & (hsv[:, 1] >= 50) & (hsv[:, 2] >= 30)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab[~grass] if (~grass).sum() >= 5 else lab, axis=0)


def frame_offsets(tracklets: list[dict]) -> dict[tuple[int, int], float]:
    """``(track id, frame) -> |box centre x - median centre x of the frame's people| / spread``: 0 in the
    middle of the people, large at the edge of play, where a goalkeeper stands."""
    by_frame: dict[int, list[float]] = {}
    for r in tracklets:
        by_frame.setdefault(r["frame_index"], []).append(r["bbox"]["x"] + r["bbox"]["w"] / 2)
    stats = {f: (float(np.median(v)), float(np.std(v)) + 0.05) for f, v in by_frame.items() if len(v) >= 5}
    return {
        (r["track_id"], r["frame_index"]): abs(r["bbox"]["x"] + r["bbox"]["w"] / 2 - stats[r["frame_index"]][0])
        / stats[r["frame_index"]][1]
        for r in tracklets
        if r["frame_index"] in stats
    }


def sample_track_features(video, tracklets: list[dict], *, stride: int = SAMPLE_STRIDE):
    """``track id -> (frames, features[N, 9], offsets[N])`` for every ``stride``-th detection (and the last)."""
    import cv2  # noqa: PLC0415

    from footy_track.identity import kit_classes as C  # noqa: PLC0415

    offsets = frame_offsets(tracklets)
    by_track: dict[int, list[dict]] = {}
    for r in tracklets:
        by_track.setdefault(r["track_id"], []).append(r)
    wanted: dict[int, list[tuple[int, dict]]] = {}
    for tid, rows in by_track.items():
        if len(rows) < MIN_DETECTIONS:
            continue
        rows.sort(key=lambda r: r["frame_index"])
        for i, r in enumerate(rows):
            if i % stride == 0 or i == len(rows) - 1:
                wanted.setdefault(r["frame_index"], []).append((tid, r["bbox"]))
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
        t: (np.asarray(f), C.kit_features(*np.asarray(c).transpose(1, 0, 2), parts=3), np.asarray(o))
        for t, (f, c, o) in got.items()
    }


def assign_kit_roles(video, tracklets: list[dict], *, model=None, seeds=None) -> tuple[list[dict], dict]:
    """Give person-only tracklet rows a role from kit colour: ``player`` (+ ``kit_team`` 0/1), ``referee`` or ``goalkeeper``.

    ``model``: a :class:`~footy_track.identity.kit_classes.KitModel` fitted on the whole match (the
    kits of one clip are weaker: fewer people, and the goalkeeper's end may be out of shot). Omitted,
    one is fit on this clip: automatically, or seeded when ``seeds`` is given (``{REF|GK0|GK1: [feature
    arrays of example tracklets]}``). Rows are modified in place; the summary says what was found.
    """
    from footy_track.identity import kit_classes as C  # noqa: PLC0415

    samples = sample_track_features(video, tracklets)
    if model is None:
        if not samples or sum(len(v[1]) for v in samples.values()) < 50:
            for r in tracklets:  # nothing to learn the kits from: every person stays a player
                r["tags"] = ["player", *r["tags"][1:]]
            return tracklets, {"status": "skipped", "reason": "too few people to find kits"}
        feat = np.concatenate([v[1] for v in samples.values()])
        off = np.concatenate([v[2] for v in samples.values()])
        model = C.fit_seeded(feat, seeds) if seeds else C.fit_auto(feat, off)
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
        labels, _ = C.segment_labels(frames, feat, [r["frame_index"] for r in rows], model)
        for r, v in zip(rows, labels, strict=True):
            r["tags"] = [C.role_of(int(v)), *r["tags"][1:]]
            r["kit_team"] = int(v) if v in (0, 1) else None
        vals, n = np.unique(labels, return_counts=True)
        counts[C.role_of(int(vals[n.argmax()]))] += 1
    return tracklets, {
        "status": "ok",
        "mode_class": model.mode_class.tolist(),
        "tracks": counts,
    }
