"""Candidates of two detectors as one cache (the rule of T-92, ``docs/ball-bench.md``).

Boxes within ``MERGE_PX`` of each other are one candidate. Its confidence is the mean over
both detectors, a detector with nothing there counting as 0; the box is the surer one's.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from footy_track.ball_eval.detection_replay import CandidateCache

MERGE_PX = 10.0


def union(a: CandidateCache, b: CandidateCache) -> CandidateCache:
    """``a`` and ``b`` are caches of the same clip."""
    if (a.clip, a.frame_size) != (b.clip, b.frame_size):
        msg = f"different clips: {a.clip} {a.frame_size}, {b.clip} {b.frame_size}"
        raise ValueError(msg)
    size = np.array(a.frame_size)
    others = dict(b.frames)
    frames = []
    for f, mine in a.frames:
        theirs = sorted(others.get(f, []), key=lambda c: -c.confidence)
        merged = []
        for c in sorted(mine, key=lambda c: -c.confidence):
            near = [
                (np.linalg.norm((np.array([o.x, o.y]) - [c.x, c.y]) * size), i)
                for i, o in enumerate(theirs)
            ]
            dist, i = min(near, default=(np.inf, -1))
            o = theirs.pop(i) if dist <= MERGE_PX else None
            conf = (c.confidence + (o.confidence if o else 0.0)) / 2
            box = o if o and o.confidence > c.confidence else c
            merged.append(replace(box, confidence=conf))
        merged += [replace(o, confidence=o.confidence / 2) for o in theirs]
        frames.append((f, sorted(merged, key=lambda c: -c.confidence)))
    meta = dict(a.meta, union=[a.meta.get("weights_sha8"), b.meta.get("weights_sha8")])
    return CandidateCache(a.clip, a.frame_size, frames, meta)
