"""Does a box look like this match's ball? Tells a shoe or sock from a dribbled ball (todo T-52).

Position cannot: a dribbled ball and a boot taken for the ball both sit at a player's foot. What the box shows can.
Three things, any of which makes a run at a foot suspect:

colour
    Its chroma (Lab ``a``, ``b``) is further from the ball's than the ball's own clear views get. A yellow boot.
darkness
    It stands out from the grass by less lightness than the ball ever does. A black boot, a grey or dark sock.
    Measured against the grass around the box, so shade and floodlight move both alike.
height
    What is at the box's centre carries on up or down for at least ``TALL`` boxes: a ball ends where its box does,
    a sock or a leg does not. This is the only one that can catch a white sock with a white ball.

The ball's colour and lightness are learned per match from confident, **moving** detections that are clear of every
player, so nothing about them is assumed (an orange winter ball works the same). Some of those views are still not the
ball (lens flare, a steward's vest, a boot of an untracked player), usually many from one clip, so each limit is taken
per group of views and the **median group** counts.

It cannot catch a small boot of the ball's own colour that stands alone against the grass.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from footy_track.ball_eval.path_flags import FRAME_H, FRAME_W, BallAt, Box, compensate

#: A reference view is a detection at least this confident ...
REF_CONFIDENCE = 0.6
#: ... this many box widths (heights, below) from every player box ...
REF_CLEARANCE = 0.3
#: ... that has moved this many player heights in ``REF_MOVE_S`` (a penalty spot or a logo has not).
REF_MOVE, REF_MOVE_S = 0.5, 0.4
#: Views of one clip are judged in groups of at most this many ...
GROUP = 20
#: ... and a smaller group than this is ignored.
MIN_GROUP = 5
#: Fewer reference views than this say too little about a match's ball.
MIN_REF = 30
#: A thing this many times taller than its box is not a ball.
TALL = 2.0


class VideoError(ValueError):
    pass


@dataclass(frozen=True)
class View:
    a: float
    b: float
    contrast: float  # lightness of the box's middle over that of the grass around it
    tall: float  # height of the same-coloured patch at the centre, in box heights


def view(image: np.ndarray, box: Box) -> View:
    """What a normalised ``box`` of a BGR image shows."""
    height, width = image.shape[:2]
    x, y, w, h = box
    bw, bh = w * width, h * height
    cx, cy = (x + w / 2) * width, (y + h / 2) * height
    reach = int(max(bw, bh) * 3) + 2  # the window around the box is mostly grass
    top, left = max(int(cy) - reach, 0), max(int(cx) - reach, 0)
    window = image[top : int(cy) + reach + 1, left : int(cx) + reach + 1]
    lab = cv2.cvtColor(window, cv2.COLOR_BGR2LAB).astype(float) - (0, 128, 128)
    mx, my = int(cx) - left, int(cy) - top
    half_w, half_h = max(bw / 4, 1.5), max(bh / 4, 1.5)  # the rim is mostly grass
    core = np.median(
        lab[
            max(int(my - half_h), 0) : int(my + half_h) + 1,
            max(int(mx - half_w), 0) : int(mx + half_w) + 1,
        ].reshape(-1, 3),
        axis=0,
    )
    grass = np.median(lab.reshape(-1, 3), axis=0)
    same = np.linalg.norm(lab - core, axis=2) < max(
        0.5 * np.linalg.norm(core - grass), 8
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(same.astype(np.uint8), 8)
    patch = labels[min(my, labels.shape[0] - 1), min(mx, labels.shape[1] - 1)]
    tall = stats[patch, cv2.CC_STAT_HEIGHT] / bh if patch else 0.0
    return View(float(core[1]), float(core[2]), float(core[0] - grass[0]), float(tall))


def clear_of_players(ball: BallAt, players: Sequence[Box]) -> bool:
    px, py = ball.point
    return not any(
        (x - REF_CLEARANCE * w) * FRAME_W <= px <= (x + (1 + REF_CLEARANCE) * w) * FRAME_W
        and y * FRAME_H <= py <= (y + (1 + REF_CLEARANCE / 2) * h) * FRAME_H
        for x, y, w, h in players
    )  # fmt: skip


def reference_balls(
    ball: Sequence[BallAt], players: Mapping[int, Mapping[int, Box]], fps: float
) -> list[BallAt]:
    """The detections of a clip that can teach what the ball looks like: confident, clear of players, moving."""
    detected = {b.frame: b for b in ball if b.source == "detected"}
    step = max(round(REF_MOVE_S * fps), 1)

    def moving(b: BallAt) -> bool:
        heights = sorted(p[3] * FRAME_H for p in players.get(b.frame, {}).values())
        far = REF_MOVE * (heights[len(heights) // 2] if heights else 0.1 * FRAME_H)
        for other in (b.frame - step, b.frame + step):
            near = [detected[f] for f in range(other - 2, other + 3) if f in detected]
            if near:
                first, last = sorted((near[0], b), key=lambda q: q.frame)
                was = compensate(first.point, first.frame, last.frame, players)
                return math.dist(was, last.point) > far
        return False

    return [
        b
        for b in detected.values()
        if b.confidence is not None
        and b.confidence >= REF_CONFIDENCE
        and clear_of_players(b, list(players.get(b.frame, {}).values()))
        and moving(b)
    ]


@dataclass(frozen=True)
class MatchBall:
    colour: tuple[float, float]
    spread: float  # the furthest a clear view's chroma gets from it, in a typical group
    darkest: (
        float  # the least a clear view stands out from the grass, in a typical group
    )

    @classmethod
    def fit(cls, clips: Sequence[Sequence[View]]) -> MatchBall:
        """From the clear views of each clip."""
        groups = [
            views[i : i + GROUP]
            for views in clips
            for i in range(0, len(views), GROUP)
            if len(views[i : i + GROUP]) >= MIN_GROUP
        ]
        n = sum(len(g) for g in groups)
        if n < MIN_REF:
            raise ValueError(
                f"only {n} clear views of the ball, need {MIN_REF} to know its look"
            )
        colour = np.median([(v.a, v.b) for g in groups for v in g], axis=0)
        spread = np.median(
            [max(math.dist((v.a, v.b), colour) for v in g) for g in groups]
        )
        darkest = np.median([min(v.contrast for v in g) for g in groups])
        return cls((float(colour[0]), float(colour[1])), float(spread), float(darkest))

    def unlike(self, run: Sequence[View]) -> bool:
        """Does a run of boxes not show the ball? Judged on the median view."""
        return bool(
            np.median([math.dist((v.a, v.b), self.colour) for v in run]) > self.spread
            or np.median([v.contrast for v in run]) < self.darkest
            or np.median([v.tall for v in run]) >= TALL
        )


class ClipViews:
    """``views(balls)`` -> what each box shows, read from the clip's video and kept."""

    def __init__(self, video: Path | None, clip: str):
        self.video, self.clip = video, clip
        self.known: dict[int, View] = {}

    def exists(self) -> bool:
        return self.video is not None and self.video.exists()

    def __call__(self, balls: Sequence[BallAt]) -> list[View]:
        need = sorted(
            (b for b in balls if b.frame not in self.known), key=lambda b: b.frame
        )
        if need:
            if not self.exists():
                raise VideoError(f"no video of {self.clip}")
            cap = cv2.VideoCapture(str(self.video))
            at = 0  # the frame the next grab reads; decoding in order, as seeking is not frame-exact
            for b in need:
                while at <= b.frame:
                    if not cap.grab():
                        raise VideoError(f"{self.video} ends before frame {b.frame}")
                    at += 1
                self.known[b.frame] = view(cap.retrieve()[1], b.box)
            cap.release()
        return [self.known[b.frame] for b in balls]
