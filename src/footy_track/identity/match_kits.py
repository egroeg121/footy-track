"""One kit model per match: learnt once from frames spread over its clips, applied to every clip.

A clip holds too few officials to learn the referee and goalkeeper kits from it, so the fit uses people from the
whole match:

1. :func:`sample_match_frames` picks a few frames of clips spread through the match and reads everybody's kit colour.
2. :func:`fit_match_model` fits :func:`~footy_track.identity.kit_classes.fit_auto` many times on bootstrap samples
   of those frames and lets the fits vote (:class:`MatchKitModel`), so one unlucky fit cannot decide a match.
3. ``MatchKitModel.save`` / ``load``; ``kit_roles.assign_kit_roles(..., model=model)`` applies it to a clip.

The detector's referee class, when the rows carry it, is used only to check the fit: a model that misses most of
the people the detector calls referee is marked unreliable, and ``assign_kit_roles`` then takes the referee from
the detector. A mildly weak fit passes this check, and with few detector referees it is only partly made
(:func:`check_fit`). Measured in ``reports/person_only_roles``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from footy_track.identity import kit_classes as C
from footy_track.identity import kit_roles as K

N_CLIPS = 30
FRAMES_PER_CLIP = 4
MEMBERS = 15
# a mode's distance multiplier: below 1 favours it over the team modes
REF_SCALE = 0.85
GK_SCALE = 0.75
REF_VOTES = 0.5  # share of the fits that must say referee
GK_VOTES = (
    0.6  # keeper kits are small: a stray team or staff colour is one in only some fits
)
MIN_PEOPLE = 50
MIN_DETECTOR_REFEREES = 10  # fewer than this and agreement cannot pass a fit
MIN_REFEREES_TO_FAIL = 3  # but from this many, disagreement fails it
MIN_AGREEMENT = 0.6  # of the detector's referees, the share the kits also call referee
REFEREE_LABEL = "referee"


@dataclass(frozen=True)
class FitSamples:
    """Everybody in the sampled frames: kit features, edge-of-play offset, detector-says-referee, frame number."""

    feat: np.ndarray  # [N, 9]
    offset: np.ndarray  # [N]
    det_referee: np.ndarray  # [N] bool
    frame: np.ndarray  # [N] which sampled frame the person is in


def pick_frames(
    frames_by_clip: Mapping[str, Sequence[int]],
    *,
    n_clips: int = N_CLIPS,
    frames_per_clip: int = FRAMES_PER_CLIP,
    seed: int = 0,
) -> list[tuple[str, int]]:
    """``(clip, frame)``: up to ``n_clips`` clips evenly spaced in name order (random phase), ``frames_per_clip``
    random frames of each."""
    rng = np.random.default_rng(seed)
    names = sorted(c for c, f in frames_by_clip.items() if len(f))
    n_clips = min(n_clips, len(names))
    if not n_clips:
        return []
    step = len(names) / n_clips
    phase = rng.random() * step
    out = []
    for i in range(n_clips):
        clip = names[int(phase + i * step) % len(names)]
        frames = sorted(set(frames_by_clip[clip]))
        for f in rng.choice(frames, min(frames_per_clip, len(frames)), replace=False):
            out.append((clip, int(f)))
    return out


def read_people(video, frame_index: int, rows: Sequence[dict], cap=None):
    """``(features, offsets, det_referee)`` of the people (``rows`` of one frame) of one video frame, or ``None``
    when there are none or the frame cannot be read. ``rows`` need ``bbox`` (normalised) and ``tags`` (detector
    class first).

    People cut off by the frame edge are read too, unlike when a clip is labelled: keepers are few, and without
    the ones at the edge some fits find no keeper kit."""
    import cv2  # noqa: PLC0415

    own = cap is None
    cap = cap or cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, image = cap.read()
    if own:
        cap.release()
    if not ok or not rows:
        return None
    lab = np.asarray(
        [[K._band_lab(image, r["bbox"], b) for b in K.BANDS] for r in rows]
    )
    offsets = K.frame_offsets(
        [{**r, "frame_index": frame_index, "track_id": i} for i, r in enumerate(rows)]
    )
    return (
        C.kit_features(*lab.transpose(1, 0, 2), parts=3),
        np.asarray([offsets.get((i, frame_index), 0.5) for i in range(len(rows))]),
        np.asarray([r["tags"][0] == REFEREE_LABEL for r in rows]),
    )


def stack_samples(people: Sequence[tuple | None]) -> FitSamples:
    """:class:`FitSamples` from the :func:`read_people` results of several frames."""
    got = [p for p in people if p is not None]
    if not got:
        return FitSamples(
            np.empty((0, 9)), np.empty(0), np.empty(0, bool), np.empty(0, int)
        )
    return FitSamples(
        *(np.concatenate([p[i] for p in got]) for i in range(3)),
        np.concatenate([np.full(len(p[0]), n) for n, p in enumerate(got)]),
    )


def sample_match_frames(
    clips: Mapping[str, tuple[Path, Sequence[dict]]],
    *,
    n_clips: int = N_CLIPS,
    frames_per_clip: int = FRAMES_PER_CLIP,
    seed: int = 0,
    tick: Callable[[], None] | None = None,
) -> FitSamples:
    """Read the fit sample of a match. ``tick`` is called before every frame read (it may raise to stop). ``clips``: ``name -> (video, rows)``, names sorting in match order and rows
    holding every person detection with its **detector** class (before any collapse to ``person``)."""
    by_clip: dict[str, dict[int, list[dict]]] = {}
    for name, (_video, rows) in clips.items():
        frames = by_clip.setdefault(name, {})
        for r in rows:
            frames.setdefault(r["frame_index"], []).append(r)
    picks = pick_frames(
        by_clip, n_clips=n_clips, frames_per_clip=frames_per_clip, seed=seed
    )
    people = []
    for c, f in picks:
        if tick:
            tick()
        people.append(read_people(clips[c][0], f, by_clip[c][f]))
    return stack_samples(people)


@dataclass(frozen=True)
class MatchKitModel:
    """Several kit models of one match that vote. ``reliable`` is ``None`` when the fit could not be checked."""

    members: tuple[C.KitModel, ...]
    ref_votes: float = REF_VOTES
    gk_votes: float = GK_VOTES
    reliable: bool | None = None
    summary: dict = field(default_factory=dict)

    def label(self, feat: np.ndarray) -> np.ndarray:
        """Kit class per row, as :meth:`KitModel.label`; which team a player is in means nothing."""
        labels = np.stack([m.label(feat) for m in self.members])
        ref = (labels == C.REF).mean(axis=0)
        gk = np.stack([(labels == c).mean(axis=0) for c in C.GK])
        first = self.members[0].centres
        out = np.linalg.norm(np.asarray(feat)[:, None] - first[None], axis=2).argmin(1)
        out = np.where(
            gk.sum(axis=0) >= self.gk_votes, np.asarray(C.GK)[gk.argmax(axis=0)], out
        )
        return np.where(ref >= self.ref_votes, C.REF, out)

    def save(self, path: Path) -> None:
        data = {
            "version": 1,
            "ref_votes": self.ref_votes,
            "gk_votes": self.gk_votes,
            "reliable": self.reliable,
            "summary": self.summary,
            "members": [
                {
                    k: getattr(m, k).tolist()
                    for k in ("modes", "mode_class", "scale", "centres")
                }
                for m in self.members
            ],
        }
        path.write_text(json.dumps(data) + "\n")

    @classmethod
    def load(cls, path: Path) -> MatchKitModel:
        data = json.loads(path.read_text())
        if data["version"] != 1:
            raise ValueError(f"Unknown kit model version: {data['version']}")
        members = tuple(
            C.KitModel(**{k: np.asarray(v) for k, v in m.items()})
            for m in data["members"]
        )
        return cls(
            members,
            data["ref_votes"],
            data["gk_votes"],
            data["reliable"],
            data["summary"],
        )


def check_fit(model: MatchKitModel, samples: FitSamples) -> MatchKitModel:
    """Fill ``reliable`` and ``summary`` from the fit sample alone.

    ``False``: the kits miss most of at least :data:`MIN_REFEREES_TO_FAIL` detector referees, or (with at least
    :data:`MIN_DETECTOR_REFEREES`) there is no goalkeeper kit. ``None`` (unchecked, the kits are used): fewer than
    :data:`MIN_REFEREES_TO_FAIL` detector referees, so nothing is checked, or fewer than
    :data:`MIN_DETECTOR_REFEREES` that do agree, so a missing goalkeeper kit is not acted on."""
    labels = model.label(samples.feat)
    det = samples.det_referee
    agreement = float((labels[det] == C.REF).mean()) if det.any() else None
    keepers = int(np.isin(labels, C.GK).sum())
    reliable, reason = True, "ok"
    if det.sum() >= MIN_REFEREES_TO_FAIL and agreement < MIN_AGREEMENT:
        reliable, reason = False, "the kits miss most of the detector's referees"
    elif det.sum() < MIN_DETECTOR_REFEREES:
        reliable, reason = None, "too few detector referees to check the fit"
    elif not keepers:
        reliable, reason = False, "no goalkeeper kit found"
    summary = {
        "reason": reason,
        "people": len(labels),
        "referee_share": round(float((labels == C.REF).mean()), 4),
        "goalkeeper_share": round(keepers / len(labels), 4),
        "detector_referees": int(det.sum()),
        "detector_agreement": None if agreement is None else round(agreement, 4),
    }
    return replace(model, reliable=reliable, summary=summary)


def fit_match_model(
    samples: FitSamples, *, seed: int = 0, members: int = MEMBERS
) -> MatchKitModel:
    """Fit ``members`` kit models on bootstrap samples (by frame) of the fit sample and check their vote."""
    if len(samples.feat) < MIN_PEOPLE:
        raise ValueError(f"Too few people to find kits: {len(samples.feat)}")
    rng = np.random.default_rng(seed)
    frames = np.unique(samples.frame)
    rows = {f: np.flatnonzero(samples.frame == f) for f in frames}
    fits = []
    for i in range(members):
        idx = np.concatenate([rows[f] for f in rng.choice(frames, len(frames))])
        m = C.fit_auto(
            samples.feat[idx],
            samples.offset[idx],
            max_samples=2000,
            seed=seed * 100 + i,
        )
        scale = np.select(
            [m.mode_class == C.REF, np.isin(m.mode_class, C.GK)],
            [REF_SCALE, GK_SCALE],
            1.0,
        )
        fits.append(replace(m, scale=scale))
    return check_fit(MatchKitModel(tuple(fits)), samples)
