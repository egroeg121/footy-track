"""Choose a detection-based ball tracker by name.

``online`` is the streaming ``DetectionBallTracker`` (the default everywhere);
``bidirectional``, ``viterbi`` and ``viterbi-strict`` (viterbi with stricter
parameters) are offline: they buffer the clip's candidates and decide in
``points()``, so they cannot be used for live output.
"""

from __future__ import annotations

from footy_track.ball_trackers.bidirectional import BidirectionalBallTracker
from footy_track.ball_trackers.detection_tracker import DetectionBallTracker
from footy_track.ball_trackers.viterbi import ViterbiBallTracker

#: ``viterbi`` made to want more evidence before it puts the ball anywhere: a candidate
#: has to be more likely the ball to pay for itself, and a track costs more to start.
#: Chosen on the dev half of panel ball-eval-v1 (docs/ball-bench.md, T-73).
VITERBI_STRICT = {"emission_bias": -1.0, "enter_cost": 7.0}

TRACKER_KINDS = ("online", "bidirectional", "viterbi", "viterbi-strict")


def make_ball_tracker(kind: str, frame_size: tuple[int, int], **params):
    """Build the tracker ``kind`` for frames of ``frame_size``; ``params`` override defaults."""
    if kind == "online":
        return DetectionBallTracker(frame_size=frame_size, **params)
    if kind == "bidirectional":
        return BidirectionalBallTracker(frame_size=frame_size, **params)
    if kind == "viterbi":
        return ViterbiBallTracker(frame_size=frame_size, **params)
    if kind == "viterbi-strict":
        return ViterbiBallTracker(frame_size=frame_size, **{**VITERBI_STRICT, **params})
    raise ValueError(f"unknown ball tracker {kind!r}; expected one of {TRACKER_KINDS}")
