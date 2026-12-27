"""Give every candidate of a cached clip a ``p_ball`` with a trained verifier."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from footy_track.ball_eval.detection_replay import CandidateCache
from footy_track.ball_verifier.features import NAMES, clip_features
from footy_track.ball_verifier.model import Config, Net
from footy_track.ball_verifier.train import clip_logits


class Verifier:
    def __init__(
        self, model_dir: Path, device: str | None = None, variant: str = "fused"
    ):
        import joblib  # noqa: PLC0415

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.variant = variant
        self.cfg = Config.load(model_dir / "config.json")
        self.net = Net(self.cfg).to(self.device)
        state = torch.load(
            model_dir / "full.pt", map_location=self.device, weights_only=True
        )
        self.net.load_state_dict(state)
        self.net.eval()
        fusion = joblib.load(model_dir / "fusion.joblib")
        self.fusion = fusion["fusion"]
        columns = ["cnn_logit", *NAMES]
        self.columns = [columns.index(c) for c in fusion["features"]]

    def score(self, cache: CandidateCache, video: Path) -> CandidateCache:
        """``cache`` with ``p_ball`` set on every candidate. Frame indices are those of ``video``."""
        raw, steps, size = clip_logits(
            [self.net], self.cfg, cache.frames, video, self.device
        )
        w, h = cache.frame_size
        # features are in pixels of the frames the crops and camera motion come from
        scaled = CandidateCache(cache.clip, size, cache.frames, cache.meta)
        feats = clip_features(scaled, steps)
        out = []
        for f, cs in cache.frames:
            if not cs:
                out.append((f, cs))
                continue
            z = raw[f]
            if self.variant == "cnn":
                p = 1 / (1 + np.exp(-z))
            else:
                table = np.column_stack([z, feats[f]])[:, self.columns]
                p = self.fusion.predict_proba(table)[:, 1]
            out.append(
                (f, [replace(c, p_ball=float(q)) for c, q in zip(cs, p, strict=True)])
            )
        return CandidateCache(cache.clip, (w, h), out, cache.meta)
