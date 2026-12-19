"""The found camera's pitch lines drawn onto the video, gently and behind the people.

For every frame with a homography the regulation pitch (:class:`PitchModel`) is projected through it (and the rig's lens
distortion) and blended in as a thin translucent line. It goes only where there is grass, so it stays off the crowd and
the boards, and inside a detection box only on bare grass pixels, so players, referees and the ball stand in front of
it. Lines sitting beside the painted ones show the camera estimate is off by that much.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from footy_track.calibration import geometry as geo
from footy_track.calibration.pitch_model import PitchModel
from footy_track.inference.teams import GRASS_DELTA_E, grass_colour

LINE_BGR = (255, 230, 80)  # pale cyan: told apart from the painted white lines
ALPHA = 0.5
STEP_M = 0.25


def load_cameras(out_dir: Path) -> tuple[dict[int, np.ndarray], dict | None]:
    """``({frame index: H}, distortion)`` of a clip's calibration artifacts (empty when there are none)."""
    frames = out_dir / "calibration_frames.jsonl"
    summary = out_dir / "calibration.json"
    if not (frames.exists() and summary.exists()):
        return {}, None
    rig = json.loads(summary.read_text()).get("rig") or {}
    cams = {}
    for line in frames.read_text().splitlines():
        row = json.loads(line)
        if "H" in row:
            cams[row["frame_index"]] = np.array(row["H"], float).reshape(3, 3)
    return cams, geo.make_distortion(float(rig.get("k1") or 0.0))


def is_grass(pix: np.ndarray, colour: np.ndarray | None) -> np.ndarray:
    """Which ``(N, 3)`` BGR pixels are close to this frame's grass colour (yellow kit is not)."""
    if colour is None or not len(pix):
        return np.zeros(len(pix), bool)
    lab = cv2.cvtColor(pix[:, None], cv2.COLOR_BGR2LAB)[:, 0].astype(np.float32)
    # lightness counts less: mown stripes and shadow are the same grass
    diff = (lab - colour) * np.array([0.35, 1.0, 1.0], np.float32)
    return np.linalg.norm(diff, axis=1) < GRASS_DELTA_E


def is_paint(pix: np.ndarray) -> np.ndarray:
    """Which ``(N, 3)`` BGR pixels are pale and bright, as the painted lines are."""
    if not len(pix):
        return np.zeros(0, bool)
    hsv = cv2.cvtColor(pix[:, None], cv2.COLOR_BGR2HSV)[:, 0]
    return (hsv[:, 1] < 110) & (hsv[:, 2] > 110)


def playing_surface(frame: np.ndarray, colour: np.ndarray | None) -> np.ndarray:
    """Coarse (quarter size) mask of the grass area, painted lines filled in and specks in the crowd removed."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    mask = is_grass(small.reshape(-1, 3), colour).reshape(small.shape[:2])
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) > 0


def draw_pitch_lines(
    frame: np.ndarray,
    H: np.ndarray,
    distortion: dict | None,
    boxes: list[dict],
    pitch: PitchModel | None = None,
) -> None:
    """Blend the pitch lines into ``frame`` (in place). ``boxes``: normalised ``{x, y, w, h}`` of what stands on it."""
    h, w = frame.shape[:2]
    runs = geo.project_pitch_model(H, pitch or PitchModel(), STEP_M, distortion)
    layer = np.zeros((h, w), np.uint8)
    thickness = max(1, round(h / 540))
    for pieces in runs.values():
        for run in pieces:
            # keep only the part near the frame: OpenCV cannot take huge coordinates
            near = np.all(np.abs(run - 0.5) < 1.5, axis=1)
            for a, b, ok in zip(run, run[1:], near[1:] & near[:-1], strict=False):
                if ok:
                    cv2.line(
                        layer,
                        (round(a[0] * w * 16), round(a[1] * h * 16)),
                        (round(b[0] * w * 16), round(b[1] * h * 16)),
                        255,
                        thickness,
                        cv2.LINE_AA,
                        shift=4,
                    )
    if not layer.any():
        return
    ys, xs = np.nonzero(layer)
    colour = grass_colour(frame)
    surface = playing_surface(frame, colour)
    pix = frame[ys, xs]
    grass = is_grass(pix, colour)
    boxed = np.zeros((h, w), bool)
    for box in boxes:
        x0, y0 = max(int(box["x"] * w), 0), max(int(box["y"] * h), 0)
        x1 = int(np.ceil((box["x"] + box["w"]) * w))
        y1 = int(np.ceil((box["y"] + box["h"]) * h))
        boxed[y0:y1, x0:x1] = True
    # outside the boxes: not over an undetected player or a bench, which are neither grass nor paint
    on_surface = surface[
        np.minimum(ys // 4, surface.shape[0] - 1),
        np.minimum(xs // 4, surface.shape[1] - 1),
    ]
    keep = on_surface & (grass | (is_paint(pix) & ~boxed[ys, xs]))
    ys, xs, pix = ys[keep], xs[keep], pix[keep]
    a = (layer[ys, xs].astype(np.float32) / 255.0 * ALPHA)[:, None]
    frame[ys, xs] = (pix * (1 - a) + np.array(LINE_BGR, np.float32) * a + 0.5).astype(
        np.uint8
    )
