"""Role rules measured in ``../README.md`` and not shipped: detector vote, PRTReID role head, kit colour of the
officials, linesman rule, appearance cuts and switch scoring. The segment cuts are the shipped ones
(``footy_track.identity.roles``), re-exported here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from footy_track.identity.roles import (  # noqa: F401
    class_cuts,
    gap_cuts,
    merge_cuts,
    segment_ids,
)

ROLES = ("player", "goalkeeper", "referee", "linesman", "coach")

#: Class order of PRTReID's role head: ``role_mapping`` in SoccerNet/sn-gamestate
#: ``sn_gamestate/reid/prtreid_api.py``, the inference wrapper of this checkpoint. On our broadcast
#: the head does not separate referees from players, so do not rely on it (see the report).
PRT_ROLE_ORDER = ("ball", "goalkeeper", "other", "player", "referee")
#: ``other`` (staff, bench) is the nearest thing to ``coach``; ``ball`` is never a person.
PRT_TO_ROLE = {
    "goalkeeper": "goalkeeper",
    "other": "coach",
    "player": "player",
    "referee": "referee",
}


# ---------------------------------------------------------------------------
# Votes
# ---------------------------------------------------------------------------


def detector_vote(
    classes: Sequence[str], confidences: Sequence[float] | None = None
) -> tuple[str, float]:
    """Confidence-weighted majority of the detector's classes: ``(class, share of the weight)``.

    With ``confidences=None`` it is a plain majority. Ties go to ``player``, the common class.
    """
    weights = (
        np.ones(len(classes)) if confidences is None else np.asarray(confidences, float)
    )
    total: dict[str, float] = {}
    for c, w in zip(classes, weights, strict=True):
        total[c] = total.get(c, 0.0) + float(w)
    if not total:
        raise ValueError("an empty tracklet has no role")
    best = max(total, key=lambda c: (total[c], c == "player"))
    return best, total[best] / max(sum(total.values()), 1e-12)


def role_probabilities(logits: np.ndarray) -> np.ndarray:
    """Softmax over the role head with ``ball`` removed, columns in :data:`PRT_ROLE_ORDER`."""
    z = np.array(logits, float)
    z[:, PRT_ROLE_ORDER.index("ball")] = -np.inf
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def prt_vote(logits: np.ndarray) -> tuple[str, float]:
    """Role with the highest mean probability over the sampled crops."""
    mean = role_probabilities(logits).mean(axis=0)
    i = int(mean.argmax())
    return PRT_TO_ROLE[PRT_ROLE_ORDER[i]], float(mean[i])


def embedding_cuts(
    frames: Sequence[int],
    embeddings: np.ndarray,
    *,
    window: int = 8,
    threshold: float = 0.3,
) -> list[int]:
    """Cut where the mean appearance of the ``window`` samples before and after differs sharply.

    The score is the cosine distance between the two window means. Peaks above ``threshold`` are
    taken strongest first, none within ``window`` samples of another. This is the only cue that can
    see a swap between two people of the same role.
    """
    e = np.asarray(embeddings, float)
    e = e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-9)
    half = max(3, window // 2)
    scores = []
    for i in range(half, len(e) - half + 1):
        a, b = e[max(0, i - window) : i].mean(axis=0), e[i : i + window].mean(axis=0)
        cos = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
        scores.append((1.0 - cos, i))
    taken: list[int] = []
    for score, i in sorted(scores, reverse=True):
        if score < threshold:
            break
        if all(abs(i - j) >= window for j in taken):
            taken.append(i)
    return sorted(int(frames[i]) for i in taken)


def per_frame_by_segment(frames: Sequence[int], cuts: Sequence[int], vote) -> list[str]:
    """Apply ``vote(mask) -> role`` to each segment and spread the answer over its frames."""
    seg = segment_ids(frames, cuts)
    out = [""] * len(seg)
    for s in np.unique(seg):
        mask = seg == s
        role = vote(mask)
        for i in np.flatnonzero(mask):
            out[i] = role
    return out


def switch_scores(
    predicted: dict[str, list[int]], truth: dict[str, list[int]], tolerance: int = 15
) -> dict[str, int]:
    """Match predicted cuts to true switch frames, one to one, within ``tolerance``.

    ``truth`` holds every scored tracklet; an empty list means it is known not to switch.
    """
    hit = total = false = n_clean = false_clean = 0
    for key, switches in truth.items():
        free = list(predicted.get(key, []))
        for s in switches:
            total += 1
            near = [c for c in free if abs(c - s) <= tolerance]
            if near:
                free.remove(min(near, key=lambda c: abs(c - s)))
                hit += 1
        false += len(free)
        if not switches:
            n_clean += 1
            false_clean += len(free)
    return {
        "hit": hit,
        "switches": total,
        "false_cuts": false,
        "clean": n_clean,
        "false_on_clean": false_clean,
    }


# ---------------------------------------------------------------------------
# Kit colour
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Kits:
    """Kit colours of one match in weighted Lab: the two outfield kits and the officials'."""

    teams: np.ndarray  # [2, 3]
    referee: np.ndarray  # [3]


def weigh_lab(lab: np.ndarray) -> np.ndarray:
    """Lightness changes with sun and shadow far more than hue does, so it counts for less."""
    return np.asarray(lab, float) * np.array([0.5, 1.0, 1.0])


def fit_kits(
    player_lab: np.ndarray, referee_lab: np.ndarray, iterations: int = 25
) -> Kits:
    """Two-means on the colours of confident players, median of confident referees."""
    x = weigh_lab(player_lab)
    first = x[np.argmax(np.linalg.norm(x - np.median(x, axis=0), axis=1))]
    centres = np.stack([first, x[np.argmax(np.linalg.norm(x - first, axis=1))]])
    for _ in range(iterations):
        near = np.linalg.norm(x[:, None] - centres[None], axis=2).argmin(axis=1)
        centres = np.stack(
            [
                np.median(x[near == k], axis=0) if (near == k).any() else centres[k]
                for k in (0, 1)
            ]
        )
    return Kits(centres, np.median(weigh_lab(referee_lab), axis=0))


def kit_role(lab: np.ndarray, kits: Kits) -> str:
    """``referee`` when the shirt is nearer the officials' colour than either team's."""
    x = weigh_lab(lab)
    nearer_ref = (
        np.linalg.norm(kits.referee - x) < np.linalg.norm(kits.teams - x, axis=1).min()
    )
    return "referee" if nearer_ref else "player"


def combine(
    det_role: str,
    prt_role: str,
    lab: np.ndarray,
    kits: Kits,
    *,
    goalkeeper_distance: float = 25.0,
) -> str:
    """Detector vote + PRTReID role, with kit colour as the referee of their disagreements.

    * ``goalkeeper`` (only PRTReID knows it) stands only in a kit unlike both outfield kits.
    * ``coach`` needs one of the two to say so and the other not to say ``referee``.
    * player / referee: agreement wins; otherwise the nearer kit colour decides.
    """
    if prt_role == "goalkeeper":
        to_team = float(np.linalg.norm(kits.teams - weigh_lab(lab), axis=1).min())
        if to_team >= goalkeeper_distance:
            return "goalkeeper"
        prt_role = "player"
    if det_role == prt_role:
        return det_role
    if "coach" in (det_role, prt_role) and "referee" not in (det_role, prt_role):
        return "coach"
    return kit_role(lab, kits)


def is_linesman(grass_above: np.ndarray, threshold: float = 0.35) -> bool:
    """An official with little grass above the head stands against the boards, i.e. on the far line."""
    g = np.asarray(grass_above, float)
    g = g[g >= 0]
    return bool(g.size) and float(np.median(g)) < threshold
