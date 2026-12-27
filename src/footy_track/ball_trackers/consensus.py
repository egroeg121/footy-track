"""Majority vote of the three detection trackers (offline, todo T-83).

``online``, ``bidirectional`` and ``viterbi`` read the same candidates but fail differently: the online tracker holds
on to whatever it locked on to, the best-path one will not commit to a short or weak stretch. A frame where at least
``min_votes`` of them put the ball within ``agree_px`` of each other is kept; anything only one of them believes is
dropped. No model and no extra detector run; the cost is that of the three trackers.

Each member runs with its own defaults. Of the agreeing positions, the one with most support wins, then a detected box
over an interpolated one, then viterbi before bidirectional before online.
"""

from __future__ import annotations

import math

from footy_track.ball_trackers.bidirectional import BidirectionalBallTracker, run_online
from footy_track.ball_trackers.detection_tracker import (
    DETECTED,
    NONE,
    BallCandidate,
    BallPoint,
)
from footy_track.ball_trackers.viterbi import ViterbiBallTracker


def vote(
    passes: list[list[BallPoint]],
    frame_size: tuple[int, int],
    *,
    agree_px: float = 60.0,
    min_votes: int = 2,
) -> list[BallPoint]:
    """One track from several passes over the same frames; ``passes`` in order of preference."""
    w, h = frame_size

    def near(a: BallPoint, b: BallPoint) -> bool:
        return (
            math.hypot((a.x + a.w / 2 - b.x - b.w / 2) * w, (a.y + a.h / 2 - b.y - b.h / 2) * h)
            <= agree_px
        )

    out: list[BallPoint] = []
    track_id, last_key, last = 0, None, None
    for points in zip(*passes, strict=True):
        frame = points[0].frame_index
        found = [(i, p) for i, p in enumerate(points) if p.source != NONE]
        ranked = [
            (sum(near(p, q) for _, q in found), p.source == DETECTED, -i, p) for i, p in found
        ]
        votes, _, order, best = max(ranked, key=lambda r: r[:3], default=(0, False, 0, None))
        if votes < min_votes:
            out.append(BallPoint(frame))
            last_key = None
            continue
        # a new id after a gap, when the winning pass changes its own track, or when another pass takes over
        # somewhere else
        key = (-order, best.track_id)
        same_pass = last_key is not None and key[0] == last_key[0]
        if last_key is None or (key != last_key if same_pass else not near(last, best)):
            track_id += 1
        last_key, last = key, best
        out.append(
            BallPoint(frame, best.source, track_id, best.x, best.y, best.w, best.h, best.confidence)
        )
    return out


class ConsensusBallTracker:
    """Offline drop-in for ``DetectionBallTracker``: ``update`` per frame, ``points`` at the end."""

    def __init__(
        self,
        frame_size: tuple[int, int] = (1920, 1080),
        *,
        agree_px: float = 60.0,
        min_votes: int = 2,
    ) -> None:
        self._frame_size = frame_size
        self._agree_px = agree_px
        self._min_votes = int(min_votes)
        self._frames: list[tuple[int, list[BallCandidate]]] = []

    def update(self, frame_index: int, candidates: list[BallCandidate]) -> BallPoint:
        self._frames.append((frame_index, list(candidates)))
        return BallPoint(frame_index)  # the real answer needs the future: see points()

    def points(self) -> list[BallPoint]:
        if not self._frames:
            return []
        members = (
            ViterbiBallTracker(frame_size=self._frame_size),
            BidirectionalBallTracker(frame_size=self._frame_size),
        )
        for tracker in members:
            for index, cands in self._frames:
                tracker.update(index, cands)
        passes = [t.points() for t in members]
        passes.append(run_online(self._frames, frame_size=self._frame_size))
        return vote(passes, self._frame_size, agree_px=self._agree_px, min_votes=self._min_votes)


__all__ = ["ConsensusBallTracker", "vote"]
