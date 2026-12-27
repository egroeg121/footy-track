"""Clip decoding, camera motion and multi-frame crops for the ball verifier.

Camera motion is a partial affine (LK optical flow) between consecutive frames,
composed to reach ``t + dt``; a failed estimate marks a shot cut. A candidate's
crop at ``t + dt`` is centred on the same *pitch* spot, so a parked ball, shoe or
line mark sits still in the stack and a ball in play does not.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

OFFSETS = (-4, -2, 0, 2, 4)
#: What training crops are stored with: every offset and size a ``Config`` may ask for.
SUPERSET = (-8, -4, -2, -1, 0, 1, 2, 4, 8)
CROP = 128
WIDTH = 1920  # every clip is resized to this width, so a ball has one scale


def read_frames(video: Path, wanted: set[int] | None = None) -> dict[int, np.ndarray]:
    """``{frame_index: BGR frame at WIDTH}`` by sequential decode (no seeking)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video}")
    out: dict[int, np.ndarray] = {}
    last = max(wanted) if wanted else None
    i = 0
    while last is None or i <= last:
        ok = cap.grab()
        if not ok:
            break
        if wanted is None or i in wanted:
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w != WIDTH:
                frame = cv2.resize(frame, (WIDTH, round(h * WIDTH / w)))
            out[i] = frame
        i += 1
    cap.release()
    return out


def windows(video: Path, core, pad: int, size: int = 128):
    """``(core frames of the group, {frame: image})`` in bounded memory.

    ``core`` is cut into groups spanning under ``size`` frames; each comes with every frame
    from ``pad`` before its first to ``pad`` after its last, decoded once, in order."""
    core = sorted(set(core))
    groups: list[list[int]] = []
    for f in core:
        if not groups or f - groups[-1][0] >= size:
            groups.append([])
        groups[-1].append(f)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video}")
    buf: dict[int, np.ndarray] = {}
    i = 0
    for group in groups:
        first, last = group[0] - pad, group[-1] + pad
        buf = {f: im for f, im in buf.items() if f >= first}
        while i <= last:
            if not cap.grab():
                break
            if i >= first:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                h, w = frame.shape[:2]
                if w != WIDTH:
                    frame = cv2.resize(frame, (WIDTH, round(h * WIDTH / w)))
                buf[i] = frame
            i += 1
        yield [f for f in group if f in buf], dict(buf)
    cap.release()


def _step(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """3x3 affine taking a point of ``a`` to ``b`` (quarter-scale grays); None at a cut."""
    p = cv2.goodFeaturesToTrack(a, 300, 0.01, 6)
    if p is None or len(p) < 12:
        return None
    q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=3)
    good = st.ravel() == 1
    if good.sum() < 12:
        return None
    m, inl = cv2.estimateAffinePartial2D(p[good], q[good], ransacReprojThreshold=1.5)
    if m is None or inl.sum() < 0.35 * good.sum():
        return None
    s = np.eye(3)
    s[:2, :2] = m[:, :2]
    s[:2, 2] = m[:, 2] * 4.0  # back to full-scale pixels
    return s


def camera_steps(frames: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """``{t: affine t -> t+1}`` for consecutive frames of one shot."""
    small = {
        t: cv2.cvtColor(
            cv2.resize(f, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        for t, f in frames.items()
    }
    out = {}
    for t in sorted(small):
        if t + 1 in small:
            m = _step(small[t], small[t + 1])
            if m is not None:
                out[t] = m
    return out


def transform(steps: dict[int, np.ndarray], t: int, dt: int) -> np.ndarray | None:
    """Affine taking pixels of frame ``t`` to frame ``t + dt``; None across a cut."""
    m = np.eye(3)
    for k in range(abs(dt)):
        s = steps.get(t + k if dt > 0 else t - k - 1)
        if s is None:
            return None
        m = (s if dt > 0 else np.linalg.inv(s)) @ m
    return m


def move(m: np.ndarray, x: float, y: float) -> tuple[float, float]:
    return (
        float(m[0, 0] * x + m[0, 1] * y + m[0, 2]),
        float(m[1, 0] * x + m[1, 1] * y + m[1, 2]),
    )


def crop_at(frame: np.ndarray, x: float, y: float, size: int = CROP) -> np.ndarray:
    """``size`` px square centred on (x, y), edge-padded."""
    return cv2.getRectSubPix(frame, (size, size), (float(x), float(y)))


def stack(
    frames: dict[int, np.ndarray],
    steps: dict[int, np.ndarray],
    t: int,
    x: float,
    y: float,
    *,
    offsets: tuple[int, ...] = OFFSETS,
    size: int = CROP,
    align: bool = True,
) -> np.ndarray:
    """``(len(offsets), size, size, 3)`` crops of the pitch spot at (x, y) of frame ``t``.

    A missing neighbour (cut, clip edge) repeats the centre crop."""
    centre = crop_at(frames[t], x, y, size)
    out = []
    for dt in offsets:
        m = transform(steps, t, dt) if dt else None
        if m is None or t + dt not in frames:
            out.append(centre)
        else:  # without alignment a cut still repeats the centre, so only motion differs
            out.append(
                crop_at(frames[t + dt], *(move(m, x, y) if align else (x, y)), size)
            )
    return np.stack(out)
