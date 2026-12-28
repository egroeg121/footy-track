"""Choose a detection-based ball tracker by name.

``online`` is the streaming ``DetectionBallTracker``, the only one fit for live
output. ``bidirectional``, ``viterbi`` and ``consensus`` (the vote of all three,
what file inference uses) are offline: they buffer the clip's candidates and
decide in ``points()``.
"""

from __future__ import annotations

from footy_track.ball_trackers.bidirectional import BidirectionalBallTracker
from footy_track.ball_trackers.consensus import ConsensusBallTracker
from footy_track.ball_trackers.detection_tracker import DetectionBallTracker
from footy_track.ball_trackers.viterbi import ViterbiBallTracker

TRACKER_KINDS = ("online", "bidirectional", "viterbi", "consensus")


def make_ball_tracker(kind: str, frame_size: tuple[int, int], **params):
    """Build the tracker ``kind`` for frames of ``frame_size``; ``params`` override defaults."""
    if kind == "online":
        return DetectionBallTracker(frame_size=frame_size, **params)
    if kind == "bidirectional":
        return BidirectionalBallTracker(frame_size=frame_size, **params)
    if kind == "viterbi":
        return ViterbiBallTracker(frame_size=frame_size, **params)
    if kind == "consensus":
        return ConsensusBallTracker(frame_size=frame_size, **params)
    raise ValueError(f"unknown ball tracker {kind!r}; expected one of {TRACKER_KINDS}")
