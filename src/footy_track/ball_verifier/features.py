"""Trajectory features of a detector candidate, camera-motion compensated."""

from __future__ import annotations

import math

import numpy as np

from footy_track.ball_eval.detection_replay import CandidateCache
from footy_track.ball_verifier.video import transform

NEAR_DT = (-4, -2, -1, 1, 2, 4)
FAR_DT = tuple(range(5, 31))
STATIC_PX = 8.0
NAMES = (
    "conf", "rank", "n", "w", "h", "aspect", "y",
    "static", "static_conf",
    *(f"d{dt:+d}" for dt in NEAR_DT),
    *(f"c{dt:+d}" for dt in NEAR_DT),
    "accel",
)  # fmt: skip


def clip_features(
    cache: CandidateCache, steps: dict[int, np.ndarray]
) -> dict[int, np.ndarray]:
    """``{frame: (n candidates, len(NAMES))}``."""
    w, h = cache.frame_size
    cands = dict(cache.frames)
    pos = {
        f: np.array([[c.center[0] * w, c.center[1] * h] for c in cs]).reshape(-1, 2)
        for f, cs in cands.items()
    }

    def at(t: int, dt: int, p: np.ndarray):
        """(moved point, distances to the candidates of t+dt) or None."""
        m = transform(steps, t, dt)
        if m is None or t + dt not in pos:
            return None
        q = m[:2, :2] @ p + m[:2, 2]
        return q, np.linalg.norm(pos[t + dt] - q, axis=1)

    out = {}
    for t, cs in cands.items():
        order = np.argsort([-c.confidence for c in cs])
        rank = np.empty(len(cs))
        rank[order] = np.arange(len(cs))
        rows = []
        for i, c in enumerate(cs):
            p = pos[t][i]
            seen = hits = 0
            best = 0.0
            for dt in (*FAR_DT, *(-d for d in FAR_DT)):
                r = at(t, dt, p)
                if r is None:
                    continue
                seen += 1
                near = r[1] <= STATIC_PX
                if near.any():
                    hits += 1
                    best = max(
                        [
                            best,
                            *(
                                cands[t + dt][j].confidence
                                for j in np.flatnonzero(near)
                            ),
                        ]
                    )
            dist, conf, vel = [], [], {}
            for dt in NEAR_DT:
                r = at(t, dt, p)
                if r is None or not len(r[1]):
                    dist.append(math.nan)
                    conf.append(0.0)
                    continue
                q, d = r
                j = int(np.argmin(d))
                dist.append(min(float(d[j]) / abs(dt), 200.0))
                conf.append(cands[t + dt][j].confidence)
                if abs(dt) == 1:
                    vel[dt] = pos[t + dt][j] - q
            # in frame t's camera: how far from constant velocity the two neighbours are
            accel = (
                float(np.linalg.norm(vel[1] + vel[-1])) if len(vel) == 2 else math.nan
            )
            rows.append(
                [
                    c.confidence, rank[i], len(cs), c.w * w, c.h * h,
                    c.w * w / max(c.h * h, 1e-6), c.y,
                    hits / seen if seen else math.nan, best,
                    *dist, *conf, min(accel, 400.0),
                ]
            )  # fmt: skip
        out[t] = np.array(rows, np.float32).reshape(-1, len(NAMES))
    return out
