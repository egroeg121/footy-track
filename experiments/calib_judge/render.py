"""Render what the review page shows: camera view with the projected lines, and the bird's-eye warp with the
pitch diagram drawn over it (the page's default view). Same server-side code paths as the labeller."""
from __future__ import annotations

import cv2
import numpy as np

from experiments.calib_judge.common import _stub_labeller

_stub_labeller()
from footy_track.calibration import geometry as geo  # noqa: E402
from footy_track.calibration.pitch_model import PitchModel  # noqa: E402
from footy_track.labeller import calibration as cal  # noqa: E402
from footy_track.labeller import datasets  # noqa: E402

WARP_PX, WARP_M = cal.WARP_PX_PER_M, cal.WARP_MARGIN_M
PINK, YEL = (214, 43, 255), (61, 211, 255)  # BGR of #ff2bd6 / #ffd33d


def load_frame(dataset: str, clip: str, idx: int):
    with datasets.using(dataset):
        v = cal._find_video(clip)
        if v is None:
            return None
        return cal._read_frame(v, idx)


def camera_overlay(frame, rec, width=1280):
    pitch = PitchModel(*rec["pitch_dims"])
    H = np.array(rec["H"], float)
    img = frame.copy()
    h, w = img.shape[:2]
    for name, runs in geo.project_pitch_model(H, pitch, distortion=rec.get("distortion")).items():
        col = YEL if ("CIRCLE" in name or "ARC" in name) else PINK
        for run in runs:
            cv2.polylines(img, [np.round(np.asarray(run) * np.array([w, h])).astype(np.int32)], False, col,
                          max(2, w // 450), cv2.LINE_AA)
    return cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)


def warp_overlay(frame, rec, width=1280):
    pitch = PitchModel(*rec["pitch_dims"])
    H = np.array(rec["H"], float)
    ras = geo.warp_to_pitch(frame, H, pitch, WARP_PX, WARP_M, rec.get("distortion"))
    hl, hw = pitch.length / 2, pitch.width / 2
    X = lambda x: (x + hl + WARP_M) * WARP_PX  # noqa: E731
    Y = lambda y: (hw + WARP_M - y) * WARP_PX  # noqa: E731
    for name, pts in pitch.to_dict()["polylines"].items():
        col = YEL if ("CIRCLE" in name or "ARC" in name) else PINK
        p = np.array([[X(x), Y(y)] for x, y in pts]).round().astype(np.int32)
        cv2.polylines(ras, [p], False, col, 2, cv2.LINE_AA)
    h, w = ras.shape[:2]
    return cv2.resize(ras, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)


def combo(frame, rec, width=960):
    a, b = camera_overlay(frame, rec, width), warp_overlay(frame, rec, width)
    pad = np.full((6, width, 3), 255, np.uint8)
    return np.vstack([a, pad, b])


def warp_zoom(frame, rec, px_per_m=20.0, max_w=960):
    """Warp at 20 px/m cropped to the visible (non-black) region, pitch lines drawn on it (1 m offset = 20 px)."""
    pitch = PitchModel(*rec["pitch_dims"])
    H = np.array(rec["H"], float)
    ras = geo.warp_to_pitch(frame, H, pitch, px_per_m, WARP_M, rec.get("distortion"))
    hl, hw = pitch.length / 2, pitch.width / 2
    X = lambda x: (x + hl + WARP_M) * px_per_m  # noqa: E731
    Y = lambda y: (hw + WARP_M - y) * px_per_m  # noqa: E731
    mask = ras.max(axis=2) > 8
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return cv2.resize(ras, (max_w, int(ras.shape[0] * max_w / ras.shape[1])))
    m = 40
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m, ras.shape[1])
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m, ras.shape[0])
    for name, pts in pitch.to_dict()["polylines"].items():
        col = YEL if ("CIRCLE" in name or "ARC" in name) else PINK
        p = np.array([[X(x), Y(y)] for x, y in pts]).round().astype(np.int32)
        cv2.polylines(ras, [p], False, col, 2, cv2.LINE_AA)
    crop = ras[y0:y1, x0:x1]
    s = min(1.0, max_w / crop.shape[1])
    return cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)


def zoom_combo(frame, rec, width=960):
    a, b = camera_overlay(frame, rec, width), warp_zoom(frame, rec, max_w=width)
    canvas = np.full((a.shape[0] + 6 + b.shape[0], width, 3), 255, np.uint8)
    canvas[: a.shape[0]] = a
    canvas[a.shape[0] + 6 :, : b.shape[1]] = b
    return canvas
