"""Native-scale 960 px tiles from 1920x1080 frames, in YOLO layout with one class, ``in_play_ball``.

The model sees the ball at the size it has in a full 1920 frame, so it is run on whole frames at ``imgsz=1920``.
"""
from __future__ import annotations

import random

import cv2
import numpy as np

from footy_track.ball_detector.items import HEIGHT, WIDTH, Item

TILE = 960
NEG_CROP = 384  # known neighbourhood of a rejected box in a frame whose ball is not labelled
GREY = 114
MARGIN = 16


def origin(cx: float, cy: float, rng: random.Random, margin: int = MARGIN) -> tuple[int, int]:
    """A random tile origin, inside the frame, that contains the point at least ``margin`` px from the edge."""

    def pick(c: float, frame_size: int) -> int:
        limit = frame_size - TILE  # near the frame edge the tile is pinned to it, whatever the margin
        low = min(max(0, int(c) - TILE + margin), limit)
        return rng.randint(low, max(low, min(limit, int(c) - margin)))

    return pick(cx, WIDTH), pick(cy, HEIGHT)


def labels_in(balls: list[list[float]], x0: int, y0: int, size: int = TILE) -> list[str]:
    """YOLO rows for the balls whose centre falls inside the tile (boxes clipped to it)."""
    rows = []
    for x, y, w, h in balls:
        if not (x0 <= x + w / 2 < x0 + size and y0 <= y + h / 2 < y0 + size):
            continue
        x1, y1 = max(x - x0, 0), max(y - y0, 0)
        x2, y2 = min(x - x0 + w, size), min(y - y0 + h, size)
        rows.append(f"0 {(x1 + x2) / 2 / size:.6f} {(y1 + y2) / 2 / size:.6f} {(x2 - x1) / size:.6f} {(y2 - y1) / size:.6f}")
    return rows


def motion_blur(image: np.ndarray, rng: random.Random) -> np.ndarray:
    length = rng.choice((5, 7, 9, 11))
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0 / length
    turn = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), rng.uniform(0, 180), 1.0)
    kernel = cv2.warpAffine(kernel, turn, (length, length))
    return cv2.filter2D(image, -1, kernel / max(kernel.sum(), 1e-6))


def make(item: Item, frame: np.ndarray, rng: random.Random, *, per_ball: int = 1, background: float = 0.25,
         blur: float = 0.0) -> list[tuple[str, np.ndarray, list[str]]]:
    """``[(suffix, tile image, label rows)]`` of one 1920x1080 frame."""
    out = []

    def crop(suffix: str, x0: int, y0: int) -> None:
        image = frame[y0:y0 + TILE, x0:x0 + TILE]
        rows = labels_in(item.balls, x0, y0)
        if rows and rng.random() < blur:
            image = motion_blur(image, rng)
        out.append((suffix, image, rows))

    if not item.full_known:
        for n, (x, y, w, h) in enumerate(item.negatives):
            x0 = min(max(int(x + w / 2) - NEG_CROP // 2 + rng.randint(-96, 96), 0), WIDTH - NEG_CROP)
            y0 = min(max(int(y + h / 2) - NEG_CROP // 2 + rng.randint(-96, 96), 0), HEIGHT - NEG_CROP)
            canvas = np.full((TILE, TILE, 3), GREY, np.uint8)
            px, py = rng.randint(0, TILE - NEG_CROP), rng.randint(0, TILE - NEG_CROP)
            canvas[py:py + NEG_CROP, px:px + NEG_CROP] = frame[y0:y0 + NEG_CROP, x0:x0 + NEG_CROP]
            out.append((f"n{n}", canvas, []))
        return out
    for i, (x, y, w, h) in enumerate(item.balls):
        for k in range(per_ball):
            crop(f"b{i}_{k}", *origin(x + w / 2, y + h / 2, rng))
    for n, (x, y, w, h) in enumerate(item.negatives):
        crop(f"n{n}", *origin(x + w / 2, y + h / 2, rng, margin=64))
    if not item.balls and not item.negatives:  # a frame marked "no ball"
        for k in range(2):
            crop(f"e{k}", rng.randint(0, WIDTH - TILE), rng.randint(0, HEIGHT - TILE))
    elif item.balls and rng.random() < background:
        for _ in range(8):
            x0, y0 = rng.randint(0, WIDTH - TILE), rng.randint(0, HEIGHT - TILE)
            if not labels_in(item.balls, x0, y0):
                crop("e0", x0, y0)
                break
    return out
