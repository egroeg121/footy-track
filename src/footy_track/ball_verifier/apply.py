"""Give every candidate of a cached clip a ``p_ball`` with a trained verifier."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from footy_track.ball_eval.detection_replay import CandidateCache
from footy_track.ball_verifier.features import NAMES, clip_features
from footy_track.ball_verifier.model import Config, Net, logits
from footy_track.ball_verifier.video import camera_steps, read_frames, stack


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
        cfg = self.cfg
        pad = max(abs(o) for o in cfg.offsets)
        with_context = {
            g for f, _ in cache.frames for g in range(max(0, f - pad), f + pad + 1)
        }
        frames = read_frames(video, with_context)
        steps = camera_steps(frames)
        w, h = cache.frame_size
        sizes = {f.shape[1::-1] for f in frames.values()}
        if len(sizes) != 1:
            raise ValueError(f"{video}: mixed frame sizes {sizes}")
        fw, fh = sizes.pop()
        # features are in pixels of the frames the crops and camera motion come from
        scaled = CandidateCache(cache.clip, (fw, fh), cache.frames, cache.meta)
        feats = clip_features(scaled, steps)
        out = []
        for f, cs in cache.frames:
            if not cs or f not in frames:
                out.append((f, cs))
                continue
            crops = np.stack(
                [
                    stack(
                        frames,
                        steps,
                        f,
                        c.center[0] * fw,
                        c.center[1] * fh,
                        offsets=cfg.offsets,
                        size=cfg.crop,
                        align=cfg.align,
                    )
                    for c in cs
                ]
            )
            z = logits([self.net], crops, cfg.crop, self.device)
            if self.variant == "cnn":
                p = 1 / (1 + np.exp(-z))
            else:
                table = np.column_stack([z, feats[f]])[:, self.columns]
                p = self.fusion.predict_proba(table)[:, 1]
            out.append(
                (f, [replace(c, p_ball=float(q)) for c, q in zip(cs, p, strict=True)])
            )
        return CandidateCache(cache.clip, (w, h), out, cache.meta)
