"""Does a ball box look like this match's ball? Tells a shoe from a dribbled ball (todo T-52).

Position cannot: a dribbled ball and a boot taken for the ball both sit at a player's foot. Colour can: the ball looks
the same all match, so what it looks like is learned from confident boxes that are **clear of every player** (no boot
to mistake there), and a run at a foot is only suspect when its boxes are further from that colour than those clear
views are from each other. Nothing about the ball's colour is assumed, so an orange winter ball works the same.

Only chroma (Lab ``a``, ``b``) is compared: it survives shadow and floodlight better than brightness.

It cannot catch a boot of the ball's own colour (white boots, white ball).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from footy_track.ball_eval.path_flags import FRAME_H, FRAME_W, BallAt, Box

#: A reference view is a detection at least this confident ...
REF_CONFIDENCE = 0.6
#: ... and this many box widths (heights, below) from every player box.
REF_CLEARANCE = 0.3
#: The share of reference views that count as "the ball's colour". A run is unlike the ball when its median view is
#: further off than this.
REF_PERCENTILE = 90
#: Fewer reference views than this say too little about a match's ball.
MIN_REF = 30


def box_colour(image: np.ndarray, box: Box) -> tuple[float, float]:
    """Median chroma of the middle half of a normalised ``box`` of a BGR image (the rim is mostly grass)."""
    height, width = image.shape[:2]
    x, y, w, h = box
    cx, cy = (x + w / 2) * width, (y + h / 2) * height
    half_w, half_h = max(w * width / 4, 1.5), max(h * height / 4, 1.5)
    patch = image[
        max(int(cy - half_h), 0) : int(cy + half_h) + 1,
        max(int(cx - half_w), 0) : int(cx + half_w) + 1,
    ]
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    a, b = np.median(lab[:, 1:], axis=0) - 128
    return float(a), float(b)


def clear_of_players(ball: BallAt, players: Sequence[Box]) -> bool:
    px, py = ball.point
    return not any(
        (x - REF_CLEARANCE * w) * FRAME_W <= px <= (x + (1 + REF_CLEARANCE) * w) * FRAME_W
        and y * FRAME_H <= py <= (y + (1 + REF_CLEARANCE / 2) * h) * FRAME_H
        for x, y, w, h in players
    )  # fmt: skip


@dataclass(frozen=True)
class MatchBall:
    colour: tuple[float, float]
    spread: float  # chroma distance that REF_PERCENTILE of the clear views stay within

    @classmethod
    def fit(cls, views: Sequence[tuple[float, float]]) -> MatchBall:
        if len(views) < MIN_REF:
            raise ValueError(
                f"only {len(views)} clear views of the ball, need {MIN_REF} to know its colour"
            )
        colour = np.median(views, axis=0)
        off = np.linalg.norm(np.asarray(views) - colour, axis=1)
        return cls(
            (float(colour[0]), float(colour[1])),
            float(np.percentile(off, REF_PERCENTILE)),
        )

    def unlike(self, views: Sequence[tuple[float, float]]) -> bool:
        off = np.linalg.norm(np.asarray(views) - self.colour, axis=1)
        return bool(np.median(off) > self.spread)


class ClipColours:
    """``colours(balls)`` -> the box colour of each, read from the clip's video and kept."""

    def __init__(self, video: Path | None, clip: str = ""):
        self.video, self.clip = video, clip
        self.known: dict[int, tuple[float, float]] = {}

    def __call__(self, balls: Sequence[BallAt]) -> list[tuple[float, float]]:
        need = sorted(
            (b for b in balls if b.frame not in self.known), key=lambda b: b.frame
        )
        if need:
            if self.video is None or not self.video.exists():
                raise FileNotFoundError(
                    f"no video of {self.clip or self.video} for the colour check"
                )
            cap = cv2.VideoCapture(str(self.video))
            at = 0  # the frame the next grab reads; decoding in order, as seeking is not frame-exact
            for b in need:
                while at <= b.frame:
                    if not cap.grab():
                        raise ValueError(f"{self.video} ends before frame {b.frame}")
                    at += 1
                self.known[b.frame] = box_colour(cap.retrieve()[1], b.box)
            cap.release()
        return [self.known[b.frame] for b in balls]
