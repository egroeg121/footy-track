"""Flag moments where an offline ball track probably stopped following the ball (todo T-52).

Input is one clip of inference output: ``ball_track.jsonl`` and the player boxes of ``tracklets.jsonl``.
Three kinds of :class:`Flag`:

``jump``
    Two consecutive detected positions that no ball could travel between.
``spike``
    Out and back: the track leaves a place and returns to it almost at once.
``foot``
    The track stays at one player's foot for a long time *and* does not look like the ball (a shoe taken for it).
    Position alone flags real dribbles too: the caller passes ``unlike_ball`` (``ball_eval/ball_colour.py``, needs
    the video) to drop them. Without it every long run at a foot is flagged.

Distances are in **player heights** (about 1.8 m), so thresholds do not depend on resolution or zoom. Speeds are per
second, but between consecutive frames the threshold still depends on the frame rate: a jump also has to cover
``jump_dist`` in one frame (about 37 heights/s at 25 fps, 90 at 60). Camera pan and zoom are estimated from the players
tracked in both frames and removed before a distance is measured.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from statistics import median

#: Normalised boxes are scaled to this frame, so x and y distances are comparable.
FRAME_W, FRAME_H = 1920.0, 1080.0

Box = tuple[float, float, float, float]  # x, y, w, h (top-left), normalised


@dataclass(frozen=True)
class Thresholds:
    #: A jump is faster than this (player heights per second; a very hard shot is about 17) ...
    jump_speed: float = 25.0
    #: ... and longer than this (player heights), so box jitter at 50/60 fps is not a jump.
    jump_dist: float = 1.5
    #: Longer gaps between detections are not judged: the ball can be anywhere by then (seconds).
    max_gap_s: float = 1.0
    #: Both legs of a spike are at least this fast and ``jump_dist`` long.
    spike_speed: float = 12.0
    #: A spike is back within this time of leaving (seconds).
    spike_s: float = 0.5
    #: "Back" means this close to the start, as a share of the excursion (never tighter than 0.5 heights).
    spike_return: float = 0.3
    #: Foot region around a player box's bottom centre: half width (box widths), up and down (box heights).
    foot_half_w: float = 0.7
    foot_up: float = 0.15
    foot_down: float = 0.10
    #: A foot flag needs the track there this long, bridging drop-outs of up to ``foot_bridge_s``.
    foot_s: float = 2.0
    foot_bridge_s: float = 0.3
    #: ... with the ball centre inside the player's box this often. A shoe is part of the box; a dribbled ball
    #: keeps coming out beside or ahead of it (on crops, dribbles scored 0.66-0.85 and shoes 0.97-1.0).
    foot_inside: float = 0.9


@dataclass(frozen=True)
class BallAt:
    frame: int
    box: Box
    source: str  # detected | interpolated
    confidence: float | None = None  # of the detector box

    @property
    def point(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return (x + w / 2) * FRAME_W, (y + h / 2) * FRAME_H


@dataclass(frozen=True)
class Flag:
    type: str  # jump | spike | foot
    start: int
    end: int
    #: The frames to show a person: every one has a detected ball box.
    frames: tuple[int, ...]
    #: Speed in player heights per second (jump, spike) or seconds on the foot.
    score: float


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _rows(path: Path) -> Iterable[dict]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _box(b: Mapping) -> Box:
    return b["x"], b["y"], b["w"], b["h"]


def load_ball(path: Path) -> list[BallAt]:
    """The frames of ``ball_track.jsonl`` that have a box, in frame order."""
    out = [
        BallAt(r["frame_index"], _box(r["bbox"]), r["source"], r.get("confidence"))
        for r in _rows(path)
        if r.get("bbox")
    ]
    return sorted(out, key=lambda b: b.frame)


def load_players(path: Path) -> dict[int, dict[int, Box]]:
    """``{frame: {track id: box}}`` of every person in ``tracklets.jsonl``."""
    out: dict[int, dict[int, Box]] = {}
    for r in _rows(path):
        out.setdefault(r["frame_index"], {})[r["track_id"]] = _box(r["bbox"])
    return out


# ---------------------------------------------------------------------------
# Camera motion and scale
# ---------------------------------------------------------------------------


def _feet(b: Box) -> tuple[float, float]:
    return (b[0] + b[2] / 2) * FRAME_W, (b[1] + b[3]) * FRAME_H


def _fit(
    a: Mapping[int, Box], b: Mapping[int, Box]
) -> tuple[float, float, float] | None:
    """``(scale, tx, ty)`` with ``q = scale * p + t`` for the players in both frames; None if under 3."""
    ids = a.keys() & b.keys()
    if len(ids) < 3:
        return None
    pairs = [(_feet(a[i]), _feet(b[i])) for i in ids]
    # Zoom from box heights, translation from the median foot shift: both ignore a few odd players.
    s = median(b[i][3] / a[i][3] for i in ids) if len(ids) >= 5 else 1.0
    s = min(max(s, 0.7), 1.4)
    return (
        s,
        median(q[0] - s * p[0] for p, q in pairs),
        median(q[1] - s * p[1] for p, q in pairs),
    )


def compensate(
    point: tuple[float, float], f0: int, f1: int, players: Mapping[int, Mapping]
) -> tuple[float, float]:
    """Where a fixed thing seen at ``point`` in frame ``f0`` appears in frame ``f1`` (camera motion only).

    Uses the players present in both frames; when tracklets broke in between, chains frame-to-frame steps and
    takes a step with too few players as a still camera.
    """
    direct = _fit(players.get(f0, {}), players.get(f1, {}))
    if direct:
        steps = [direct]
    else:
        steps = [
            t
            for f in range(f0, f1)
            if (t := _fit(players.get(f, {}), players.get(f + 1, {})))
        ]
    x, y = point
    for s, tx, ty in steps:
        x, y = s * x + tx, s * y + ty
    return x, y


class _Heights:
    """Local player height (pixels) near a ball position: the scale at that depth of the pitch."""

    def __init__(self, players: Mapping[int, Mapping[int, Box]]):
        self.players = players
        every = [b[3] * FRAME_H for boxes in players.values() for b in boxes.values()]
        self.fallback = median(every) if every else 0.1 * FRAME_H

    def __call__(self, ball: BallAt) -> float:
        px, py = ball.point
        boxes = self.players.get(ball.frame, {}).values()
        near = sorted(boxes, key=lambda b: math.dist((px, py), _feet(b)))[:5]
        return median(b[3] * FRAME_H for b in near) if near else self.fallback


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------


def find_flags(
    ball: list[BallAt],
    players: Mapping[int, Mapping[int, Box]],
    fps: float,
    t: Thresholds | None = None,
    unlike_ball: Callable[[list[BallAt]], bool] | None = None,
) -> list[Flag]:
    """All flags of one clip, in frame order. A jump that is part of a spike is reported as the spike only.

    ``unlike_ball`` is asked about the detected boxes of each run at a foot; a run it says no to is not flagged."""
    t = t or Thresholds()
    spikes = _spikes(ball, players, fps, t)
    jumps = [
        j
        for j in _jumps(ball, players, fps, t)
        if not any(s.start <= j.start and j.end <= s.end for s in spikes)
    ]
    return sorted(
        [*spikes, *jumps, *_foot(ball, players, fps, t, unlike_ball)],
        key=lambda f: (f.start, f.type),
    )


def _leg(
    a: BallAt, b: BallAt, players, heights: _Heights, fps: float
) -> tuple[float, float]:
    """``(distance in player heights, speed in heights per second)`` from ``a`` to ``b``, camera removed."""
    d = math.dist(compensate(a.point, a.frame, b.frame, players), b.point) / (
        (heights(a) + heights(b)) / 2
    )
    # Under 0.04 s is too short to divide by: box jitter would read as speed. So between consecutive frames above
    # 25 fps the speed is overstated, and ``jump_dist`` per frame is what really limits a jump.
    return d, d / max((b.frame - a.frame) / fps, 0.04)


def _jumps(ball, players, fps: float, t: Thresholds) -> list[Flag]:
    det = [b for b in ball if b.source == "detected"]
    heights = _Heights(players)
    out = []
    for a, b in zip(det, det[1:], strict=False):
        if b.frame - a.frame > t.max_gap_s * fps:
            continue
        d, speed = _leg(a, b, players, heights, fps)
        if d >= t.jump_dist and speed > t.jump_speed:
            out.append(
                Flag("jump", a.frame, b.frame, (a.frame, b.frame), round(speed, 1))
            )
    return out


def _spikes(ball, players, fps: float, t: Thresholds) -> list[Flag]:
    det = [b for b in ball if b.source == "detected"]
    heights = _Heights(players)
    out: list[Flag] = []
    i = 0
    while i < len(det) - 2:
        a = det[i]
        d_out, v_out = _leg(a, det[i + 1], players, heights, fps)
        if d_out < t.jump_dist or v_out <= t.spike_speed:
            i += 1
            continue
        peak, d_peak = det[i + 1], d_out
        for j in range(i + 2, len(det)):
            if det[j].frame - a.frame > t.spike_s * fps:
                break
            d_home, _ = _leg(a, det[j], players, heights, fps)
            if d_home <= max(t.spike_return * d_peak, 0.5):
                d_back, v_back = _leg(det[j - 1], det[j], players, heights, fps)
                if d_back >= t.jump_dist and v_back > t.spike_speed:
                    out.append(
                        Flag(
                            "spike",
                            a.frame,
                            det[j].frame,
                            (a.frame, peak.frame),
                            round(v_out, 1),
                        )
                    )
                    i = j - 1
                break
            if d_home > d_peak:
                peak, d_peak = det[j], d_home
        i += 1
    return out


def _on_foot(ball: BallAt, player: Box, t: Thresholds) -> bool:
    bx, by = ball.point
    x, y, w, h = player
    bottom = (y + h) * FRAME_H
    return (
        abs(bx - (x + w / 2) * FRAME_W) <= t.foot_half_w * w * FRAME_W
        and bottom - t.foot_up * h * FRAME_H <= by <= bottom + t.foot_down * h * FRAME_H
    )


def _inside(ball: BallAt, player: Box) -> bool:
    bx, by = ball.point
    x, y, w, h = player
    return x * FRAME_W <= bx <= (x + w) * FRAME_W and by <= (y + h) * FRAME_H


def shoe_like(
    point: tuple[float, float],
    players: Iterable[Box],
    t: Thresholds | None = None,
) -> bool:
    """Is ``point`` (normalised centre) where a shoe is: at a player's foot and inside that player's box?"""
    t = t or Thresholds()
    ball = BallAt(0, (point[0], point[1], 0.0, 0.0), "detected")
    return any(_on_foot(ball, p, t) and _inside(ball, p) for p in players)


def _foot(ball, players, fps: float, t: Thresholds, unlike_ball=None) -> list[Flag]:
    runs: dict[
        int, list[BallAt]
    ] = {}  # player track id -> the current run on that player's foot
    done: list[tuple[int, list[BallAt]]] = []
    bridge = t.foot_bridge_s * fps
    for b in ball:
        for tid, box in players.get(b.frame, {}).items():
            if not _on_foot(b, box, t):
                continue
            run = runs.get(tid)
            if run and b.frame - run[-1].frame - 1 <= bridge:
                run.append(b)
            else:
                if run:
                    done.append((tid, run))
                runs[tid] = [b]
    out: list[Flag] = []
    for tid, run in sorted(
        [*done, *runs.items()], key=lambda r: len(r[1]), reverse=True
    ):
        start, end = run[0].frame, run[-1].frame
        seconds = (end - start + 1) / fps
        det = [b for b in run if b.source == "detected"]
        if seconds < t.foot_s or not det:
            continue
        if sum(_inside(b, players[b.frame][tid]) for b in det) < t.foot_inside * len(
            det
        ):
            continue
        if unlike_ball and not unlike_ball(det):
            continue
        # Two players standing together see the same moment twice: keep the longer run.
        if any(
            min(end, f.end) - max(start, f.start) > 0.5 * (end - start) for f in out
        ):
            continue
        mid = min(det, key=lambda b: abs(b.frame - (start + end) / 2))
        out.append(Flag("foot", start, end, (mid.frame,), round(seconds, 2)))
    return out
