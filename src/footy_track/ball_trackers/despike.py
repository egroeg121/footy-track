"""Drop short excursions from a finished ball track (offline, todo T-54).

The detected positions are cut into runs wherever the ball would have had to move impossibly fast. A run shorter than
``max_len_s`` that borders such a cut is taken for something else the detector saw (a boot, a spare ball) and its
frames become ``none``. Nothing is invented: no frame gains a position, so this can only lower coverage; pair it with
a tracker that bridges more (``max_missed``) and measure both.

Camera motion is not removed, so ``max_speed`` is in frame widths per second and set far above a normal pan.
"""

from __future__ import annotations

import math

from footy_track.ball_trackers.detection_tracker import DETECTED, BallPoint


def drop_excursions(
    points: list[BallPoint],
    frame_size: tuple[int, int],
    fps: float,
    *,
    max_len_s: float = 1.5,
    max_speed: float = 1.2,
    min_dist: float = 0.08,
    max_gap_s: float = 1.0,
) -> list[BallPoint]:
    """``points`` without the short runs next to an impossible move (``min_dist`` is in frame widths).

    Positions more than ``max_gap_s`` apart are not judged against each other: the ball can be anywhere by then.
    """
    w, h = frame_size
    det = [p for p in points if p.source == DETECTED]
    if not det:
        return list(points)

    def centre(p: BallPoint) -> tuple[float, float]:
        return (p.x + p.w / 2) * w, (p.y + p.h / 2) * h

    def impossible(a: BallPoint, b: BallPoint) -> bool:
        seconds = (b.frame_index - a.frame_index) / fps
        widths = math.dist(centre(a), centre(b)) / w
        # one frame is too short to divide by: box jitter would read as speed
        return (
            seconds <= max_gap_s
            and widths >= min_dist
            and widths / max(seconds, 0.04) > max_speed
        )

    def joined(a: BallPoint, b: BallPoint) -> bool:
        seconds = (b.frame_index - a.frame_index) / fps
        return seconds <= max_gap_s and not impossible(a, b)

    def seconds_of(run: list[BallPoint]) -> float:
        return (run[-1].frame_index - run[0].frame_index + 1) / fps

    runs = [[det[0]]]
    for a, b in zip(det, det[1:], strict=False):
        if joined(a, b):
            runs[-1].append(b)
        else:
            runs.append([b])

    def next_to_jump(i: int) -> bool:
        return (i > 0 and impossible(runs[i - 1][-1], runs[i][0])) or (
            i + 1 < len(runs) and impossible(runs[i][-1], runs[i + 1][0])
        )

    drop: list[tuple[int, int]] = []
    while short := [
        i for i in range(len(runs)) if seconds_of(runs[i]) <= max_len_s and next_to_jump(i)
    ]:
        # shortest first: a real stretch beside an excursion must not go before the excursion does
        i = min(short, key=lambda k: seconds_of(runs[k]))
        drop.append((runs[i][0].frame_index, runs[i][-1].frame_index))
        del runs[i]
        if 0 < i < len(runs) and joined(runs[i - 1][-1], runs[i][0]):
            runs[i - 1 : i + 1] = [runs[i - 1] + runs[i]]
    return [
        BallPoint(p.frame_index)
        if any(lo <= p.frame_index <= hi for lo, hi in drop)
        else p
        for p in points
    ]
