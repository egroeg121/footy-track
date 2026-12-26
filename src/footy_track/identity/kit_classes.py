"""Kit classes from colour: team 0, team 1, referee, goalkeeper kit 0 / 1.

Only the role is used downstream (:func:`role_of`); the two team classes are there so that officials can be told
from players, and team *names* come from ``inference/teams.py``.

A kit seen in sun, shade and floodlight is several colour *modes*, so a class is a set of modes. A
colour is labelled by its nearest mode. Two ways to build the modes:

* :func:`fit_auto`: nothing but the colours of the match. The two big kits are the teams; the big
  mode farthest from both is the referee; small modes far from both teams are goalkeeper kits.
* :func:`fit_seeded`: the teams as above, and a few example tracklets per referee / goalkeeper kit
  (what a person could click once per match) give those classes their modes.

Features are weighted Lab of the torso and, when known, the shorts and socks
(:func:`kit_features`). Everything is a plain array. Measured in ``reports/person_only_roles``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

REF, GK0, GK1 = -1, -2, -3  # team kits are 0 and 1
GK = (GK0, GK1)
LAB_WEIGHT = np.array([0.3, 1.0, 1.0])  # sun and shade move lightness far more than hue
PART_WEIGHT = (1.0, 0.6, 0.4)  # torso, shorts, socks


def kit_features(
    torso: np.ndarray,
    shorts: np.ndarray | None = None,
    socks: np.ndarray | None = None,
    parts: int = 1,
) -> np.ndarray:
    """Weighted Lab of the first ``parts`` of (torso, shorts, socks), concatenated: ``N x 3*parts``."""
    arrs = [torso, shorts, socks][:parts]
    if any(a is None for a in arrs):
        raise ValueError("shorts / socks colours are needed for parts > 1")
    return np.concatenate(
        [
            np.asarray(a, float) * LAB_WEIGHT * w
            for a, w in zip(arrs, PART_WEIGHT, strict=False)
        ],
        axis=1,
    )


def role_of(label: int) -> str:
    return "referee" if label == REF else "goalkeeper" if label in GK else "player"


@dataclass(frozen=True)
class KitModel:
    modes: np.ndarray  # [M, D] weighted features
    mode_class: np.ndarray  # [M] 0, 1, REF, GK0, GK1
    scale: np.ndarray  # [M] distance multiplier: below 1 favours the mode
    centres: np.ndarray  # [2, D] the two majority kits

    def distances(self, feat: np.ndarray) -> np.ndarray:
        return (
            np.linalg.norm(np.asarray(feat, float)[:, None] - self.modes[None], axis=2)
            * self.scale
        )

    def label(self, feat: np.ndarray) -> np.ndarray:
        return self.mode_class[self.distances(feat).argmin(axis=1)].astype(int)


def kmeans(
    x: np.ndarray, k: int, rng, iterations: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    """k-means with k-means++ seeding, best of 4 restarts: ``(centres, counts)``."""
    k = min(k, len(x))
    best = (np.inf, None, None)
    for _ in range(4):
        c = x[[rng.integers(len(x))]]
        while len(c) < k:
            d2 = ((x[:, None] - c[None]) ** 2).sum(2).min(1)
            if d2.sum() == 0:
                break
            c = np.vstack([c, x[rng.choice(len(x), p=d2 / d2.sum())]])
        for _ in range(iterations):
            near = np.linalg.norm(x[:, None] - c[None], axis=2).argmin(1)
            c = np.stack(
                [
                    x[near == j].mean(0) if (near == j).any() else c[j]
                    for j in range(len(c))
                ]
            )
        near = np.linalg.norm(x[:, None] - c[None], axis=2).argmin(1)
        inertia = float(((x - c[near]) ** 2).sum())
        if inertia < best[0]:
            best = (inertia, c, np.bincount(near, minlength=len(c)))
    return best[1], best[2]


def two_kits(
    x: np.ndarray,
    *,
    separation: float = 8.0,
    neighbourhood: float = 12.0,
    trim: float = 0.8,
    iterations: int = 20,
) -> np.ndarray:
    """The two majority kits: densest colour, densest colour far from it, then trimmed 2-means."""
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    density = (d < neighbourhood).sum(axis=1)
    first = int(density.argmax())
    far = d[first] >= separation
    second = (
        int(np.where(far, density, -1).argmax())
        if far.any()
        else int(d[first].argmax())
    )
    centres = x[[first, second]].copy()
    for _ in range(iterations):
        dist = np.linalg.norm(x[:, None] - centres[None], axis=2)
        near = dist.argmin(axis=1)
        for k in (0, 1):
            own = dist[near == k, k]
            if len(own) >= 3:
                centres[k] = np.median(
                    x[near == k][own <= np.quantile(own, trim)], axis=0
                )
    return centres[np.argsort(centres[:, 0])[::-1]]


def _subsample(x, rng, n):
    return x[rng.choice(len(x), n, replace=False)] if len(x) > n else x


def fit_auto(  # noqa: PLR0912
    feat: np.ndarray,
    offset: np.ndarray | None = None,
    *,
    n_modes: int = 8,
    min_share: float = 0.04,
    gk_max_share: float = 0.04,
    gk_min_share: float = 0.002,
    gk_distance: float = 25.0,
    gk_merge: float = 25.0,
    gk_offset: float = 0.9,
    link: float | None = None,
    link_fraction: float = 1 / 3,
    max_samples: int = 4000,
    seed: int = 0,
) -> KitModel:
    """Teams by majority; referee and goalkeeper kits from what is left over, no labels.

    * ``n_modes`` colour modes by k-means. Every mode joins the nearer team kit, then:
    * referee: among modes with at least ``min_share`` of the people, the one farthest from both kits;
    * goalkeeper: modes with between ``gk_min_share`` and ``gk_max_share`` of the people that are at
      least ``gk_distance`` from both kits and, when ``offset`` is given (a person's distance from the
      middle of the people in its frame, in spreads), stand at the edge of play (median offset at least
      ``gk_offset``). Goalkeeper modes within ``gk_merge`` of each other are merged into at most two kits, biggest first.
    * The other modes grow out of those anchors (two team modes, the referee and goalkeeper modes) one
      nearest mode at a time, so splitting a kit into more modes (``n_modes``) does not lose its
      lighting variants. A referee or goalkeeper class only grows over a step of at most ``link``
      (default: ``link_fraction`` of the distance from the referee mode to the nearer kit); teams grow freely.
    """
    rng = np.random.default_rng(seed)
    idx = (
        rng.choice(len(feat), max_samples, replace=False)
        if len(feat) > max_samples
        else np.arange(len(feat))
    )
    x = feat[idx]
    off = None if offset is None else np.asarray(offset)[idx]
    centres = two_kits(x)
    modes, counts = kmeans(x, n_modes, rng)
    share = counts / len(x)
    to_kit = np.linalg.norm(modes[:, None] - centres[None], axis=2)
    near_mode = np.linalg.norm(x[:, None] - modes[None], axis=2).argmin(1)
    big = np.flatnonzero(share >= min_share)
    special: dict[int, int] = {}
    if len(big):
        special[int(big[to_kit[big].min(axis=1).argmax()])] = REF
    cands = [
        j
        for j in np.argsort(-share)
        if gk_min_share <= share[j] <= gk_max_share
        and to_kit[j].min() >= gk_distance
        and j not in special
        and (off is None or np.median(off[near_mode == j]) >= gk_offset)
    ]
    anchors: list[np.ndarray] = []
    for j in cands:
        near = [
            i for i, a in enumerate(anchors) if np.linalg.norm(modes[j] - a) < gk_merge
        ]
        if near:
            special[int(j)] = GK[near[0]]
        elif len(anchors) < 2:
            anchors.append(modes[j])
            special[int(j)] = GK[len(anchors) - 1]
        else:
            special[int(j)] = GK[
                int(np.argmin([np.linalg.norm(modes[j] - a) for a in anchors]))
            ]
    cls = np.full(len(modes), -99)
    for k in (0, 1):
        j = int(to_kit[:, k].argmin())
        if j not in special:
            cls[j] = k
    for j, c in special.items():
        cls[j] = c
    if link is None:
        ref = [j for j, c in special.items() if c == REF]
        link = float(to_kit[ref[0]].min()) * link_fraction if ref else gk_distance
    mm = np.linalg.norm(modes[:, None] - modes[None], axis=2)
    while (cls == -99).any():
        done = np.flatnonzero(cls != -99)
        best = (np.inf, -1, -1)
        for m in np.flatnonzero(cls == -99):
            n = done[mm[m, done].argmin()]
            if mm[m, n] < best[0]:
                best = (mm[m, n], m, n)
        d, m, n = best
        if cls[n] in (REF, *GK) and d > link:
            teams = done[np.isin(cls[done], (0, 1))]
            n = teams[mm[m, teams].argmin()]
        cls[m] = cls[n]
    return KitModel(modes, cls, np.ones(len(modes)), centres)


def fit_seeded(
    feat: np.ndarray,
    seeds: Mapping[int, Sequence[np.ndarray]],
    *,
    n_modes: int = 12,
    modes_per_seed_class: int = 6,
    bias: float = 1.0,
    drop_explained: bool = True,
    max_samples: int = 4000,
    seed: int = 0,
) -> KitModel:
    """Teams by majority; ``seeds[class]`` = feature arrays of example tracklets of ``REF`` / ``GK0`` / ``GK1``.

    The match's own modes (all joined to the nearer team kit) compete with each seeded class's modes;
    ``bias`` above 1 makes seeded classes win ties (distances to them are divided by it). With
    ``drop_explained`` a mode of the match that is nearer to a seeded mode than to either team kit is
    dropped (it is the seeded kit seen in the match, not a lighting variant of a team).
    """
    rng = np.random.default_rng(seed)
    x = _subsample(feat, rng, max_samples)
    centres = two_kits(x)
    modes, _ = kmeans(x, n_modes, rng)
    cls = (
        np.linalg.norm(modes[:, None] - centres[None], axis=2)
        .argmin(axis=1)
        .astype(int)
    )
    seeded, seeded_cls = [], []
    for c, arrays in seeds.items():
        if not len(arrays):
            continue
        pts = np.concatenate([np.atleast_2d(a) for a in arrays])
        m, _ = kmeans(pts, min(modes_per_seed_class, len(pts)), rng)
        seeded.append(m)
        seeded_cls.append(np.full(len(m), c))
    if seeded and drop_explained:
        sm = np.vstack(seeded)
        to_seed = np.linalg.norm(modes[:, None] - sm[None], axis=2).min(axis=1)
        to_kit = np.linalg.norm(modes[:, None] - centres[None], axis=2).min(axis=1)
        keep = to_seed >= to_kit
        modes, cls = modes[keep], cls[keep]
    all_modes, all_cls, scale = [modes], [cls], [np.ones(len(modes))]
    for m, c in zip(seeded, seeded_cls, strict=True):
        all_modes.append(m)
        all_cls.append(c)
        scale.append(np.full(len(m), 1.0 / bias))
    return KitModel(
        np.vstack(all_modes), np.concatenate(all_cls), np.concatenate(scale), centres
    )


def segment_labels(
    sample_frames: Sequence[int],
    feat: np.ndarray,
    det_frames: Sequence[int],
    model: KitModel,
    *,
    min_gap: int = 12,
    min_run: int = 3,
    min_detections: int = 5,
) -> tuple[np.ndarray, list[int]]:
    """Kit class of every detection of one tracklet, decided once per segment.

    Segments are cut at detection gaps (``min_gap`` frames) and where the per-sample class changes
    and stays changed (``min_run`` samples, shorter runs are flicker); a segment takes the class of
    its median feature. A segment with no sample or fewer than ``min_detections`` detections takes the class of
    the nearest (in time) segment that has both, else the class of the whole tracklet's median: never a default.
    Returns ``(class per detection, cuts)``.
    """
    from footy_track.identity import roles as R  # noqa: PLC0415

    sample_frames = np.asarray(sample_frames)
    per_sample = model.label(feat)
    cuts = R.merge_cuts(
        R.gap_cuts(list(det_frames), min_gap),
        R.class_cuts(sample_frames, [str(int(v)) for v in per_sample], min_run=min_run),
    )
    seg_s = R.segment_ids(sample_frames, cuts)
    seg_d = R.segment_ids(det_frames, cuts)
    det_frames = np.asarray(det_frames)
    own: dict[int, int] = {}
    for s in np.unique(seg_d):
        m = seg_s == s
        if m.any() and (seg_d == s).sum() >= min_detections:
            own[int(s)] = int(model.label(np.median(feat[m], axis=0)[None])[0])
    if not own:
        return np.full(
            len(det_frames), model.label(np.median(feat, axis=0)[None])[0]
        ), cuts
    spans = {
        s: (det_frames[seg_d == s].min(), det_frames[seg_d == s].max())
        for s in map(int, np.unique(seg_d))
    }
    out = np.empty(len(det_frames), int)
    for s, (a, b) in spans.items():
        near = (
            s
            if s in own
            else min(own, key=lambda t: max(spans[t][0] - b, a - spans[t][1]))
        )
        out[seg_d == s] = own[near]
    return out, cuts
