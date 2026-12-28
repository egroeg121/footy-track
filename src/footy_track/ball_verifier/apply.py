"""Give every candidate of a cached clip a ``p_ball`` with a trained verifier.

``score`` (GPU) keeps the CNN logit and features of each candidate; ``probabilities`` (CPU)
turns them into ``p_ball`` with any fusion, so the fusion can change without a new GPU run.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from footy_track.ball_eval.detection_replay import CandidateCache
from footy_track.ball_trackers.viterbi import confidence_logodds
from footy_track.ball_verifier.features import NAMES, clip_features
from footy_track.ball_verifier.model import Config, Net
from footy_track.ball_verifier.train import clip_logits

COLUMNS = ["cnn_logit", *NAMES]


def trim(cache: CandidateCache, min_conf: float, top_k: int) -> CandidateCache:
    """The ``top_k`` most confident candidates of each frame at ``min_conf`` or more."""
    frames = [
        (
            f,
            sorted(
                (c for c in cs if c.confidence >= min_conf), key=lambda c: -c.confidence
            )[:top_k],
        )
        for f, cs in cache.frames
    ]
    return replace(cache, frames=frames)


class Scorer:
    """The GPU half: CNN logit and trajectory features of every candidate."""

    def __init__(self, model_dir: Path, device: str | None = None):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.cfg = Config.load(model_dir / "config.json")
        self.net = Net(self.cfg).to(self.device)
        state = torch.load(
            model_dir / "full.pt", map_location=self.device, weights_only=True
        )
        self.net.load_state_dict(state)
        self.net.eval()

    def table(self, cache: CandidateCache, video: Path) -> np.ndarray:
        """``(n candidates, len(COLUMNS))`` in the cache's frame and candidate order."""
        raw, steps, size = clip_logits(
            [self.net], self.cfg, cache.frames, video, self.device
        )
        # features are in pixels of the frames the crops and camera motion come from
        feats = clip_features(
            CandidateCache(cache.clip, size, cache.frames, cache.meta), steps
        )
        rows = [np.column_stack([raw[f], feats[f]]) for f, cs in cache.frames if cs]
        return np.concatenate(rows) if rows else np.zeros((0, len(COLUMNS)))


def corrected(cache: CandidateCache, logit: np.ndarray, weight: float) -> np.ndarray:
    """The detector's log-odds plus ``weight`` times the CNN's logit, as a probability.

    Better than either alone: the CNN tells ball from boot, the confidence picks the
    well-placed box among several on the same object."""
    base = np.array(
        [confidence_logodds(c.confidence) for _, cs in cache.frames for c in cs]
    )
    return 1 / (1 + np.exp(-(base + weight * logit)))


def with_probabilities(
    cache: CandidateCache,
    table: np.ndarray,
    fusion: dict | None,
    weight: float | None = None,
) -> CandidateCache:
    """``weight``: correct the detector by the CNN (:func:`corrected`). Else ``fusion``
    (what ``fusion.joblib`` holds), and None takes the CNN's own probability."""
    if not len(table):
        return cache
    if weight is not None:
        p = corrected(cache, table[:, 0], weight)
    elif fusion is None:
        p = 1 / (1 + np.exp(-table[:, 0]))
    else:
        columns = [COLUMNS.index(c) for c in fusion["features"]]
        p = fusion["fusion"].predict_proba(table[:, columns])[:, 1]
    it = iter(p)
    frames = [
        (f, [replace(c, p_ball=float(next(it))) for c in cs]) for f, cs in cache.frames
    ]
    return replace(cache, frames=frames)
