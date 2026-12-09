"""Project a clip's tracked players, referees and ball onto the pitch through its per-frame calibration.

Inputs are what :func:`footy_track.inference.pipeline.run_inference` already has (``tracklets``, the ball track) and a
:class:`footy_track.inference.calibration.ClipCalibration`. Output is the ``pitch_positions.jsonl`` and
``calibration_frames.jsonl`` artifacts (schema in ``docs/inference.md``) and a summary block.

Pitch frame: metres, origin at the centre spot, ``+x`` along the long axis, ``+y`` toward the far touchline, ``z`` up.

* **Players and referees**: the foot point (bottom centre of the box) through ``H`` with the rig's lens distortion, via
  :func:`footy_track.projection.players.project_boxes` (the same code the evaluation uses). On the ground plane this is
  exact; what is uncertain is *where the foot is* inside the box (``foot_sigma``) and the calibration itself
  (``CALIB_FLOOR_M``). Both go into ``sigma_m``.
* **Ball**: the pixel is a ray, the homography only intersects it with the grass. ``x_m, y_m`` is that ``h = 0``
  intersection (an *apparent ground position*: right for a rolling ball, shifted away from the camera for a ball in the
  air, by ``shift_per_m`` metres per metre of height). The ``height`` block is the
  :mod:`footy_track.projection.ball_height` estimate: a flight fit when the pixels demand one, ``ground`` when a rolling
  ball explains them, **no number** (``unresolved``) when neither is trustworthy.
* **Quality**: only frames whose camera is ``accepted`` or ``unconfirmed`` get positions (below
  ``H_QUALITY_THRESHOLD`` and outside the main camera nothing is projected, and the frame is still written with its
  state so it is visible, not silently dropped).

``sigma_m`` is a *heuristic* one-sigma radius: the foot-point pixel noise pushed through the local homography
Jacobian, added in quadrature to ``CALIB_FLOOR_M`` (0.4 m for an ``accepted`` frame with a known rig, where the solver
scored a 0.25 m median / 0.5-0.6 m p95 against hand labels; 1.5 m for ``unconfirmed``), multiplied by
``LOW_CONFIDENCE_RIG_FACTOR`` when the rig was estimated or guessed (no measurement behind that factor yet).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from footy_track.calibration import geometry as geo
from footy_track.calibration import ptz
from footy_track.constants import REFEREE_TAG
from footy_track.inference.calibration import (
    ACCEPTED,
    PROJECTABLE,
    UNCONFIRMED,
    ClipCalibration,
)
from footy_track.projection import ball_height as bh
from footy_track.projection.players import project_boxes
from footy_track.projection.projector import H_QUALITY_THRESHOLD

PITCH = (105.0, 68.0)
CALIB_FLOOR_M = {ACCEPTED: 0.4, UNCONFIRMED: 1.5}
LOW_CONFIDENCE_RIG_FACTOR = 2.5
BOUNDS_MARGIN_M = 5.0  # inside the lines + this = plausible (throw-in taker, bench); further out = flagged
FOOT_SIGMA_X, FOOT_SIGMA_Y = (
    0.10,
    0.03,
)  # foot-point uncertainty as a fraction of the box width / height
BALL_SIGMA_PX = 3.0  # ball centre noise, canonical px
MAX_PLAUSIBLE_SPEED_MS = (
    12.5  # faster than the world 100 m record sprint is a tracking / calibration error
)


def _sigma_from_jacobian(
    H: np.ndarray, dist: dict | None, uv: np.ndarray, du: np.ndarray, dv: np.ndarray
) -> np.ndarray:
    """Metres of pitch displacement for a one-sigma image displacement ``(du, dv)`` at each point (rows of ``uv``),
    both axes combined in quadrature."""
    out = np.zeros(len(uv))
    for axis, d in ((0, du), (1, dv)):
        step = np.zeros_like(uv)
        step[:, axis] = d
        a = _xy_of_points(uv + step, H, dist)
        b = _xy_of_points(uv - step, H, dist)
        out += (np.linalg.norm(a - b, axis=1) / 2.0) ** 2
    return np.sqrt(out)


def _xy_of_points(uv: np.ndarray, H: np.ndarray, dist: dict | None) -> np.ndarray:
    """Pitch metres of observed normalised points ``uv`` (N, 2) through ``H`` (+ distortion)."""
    xy, _ = geo.image_to_pitch(H, uv, dist)
    return xy


def project_objects(
    tracklets: list[dict],
    frame: int,
    H: np.ndarray,
    dist: dict | None,
    state: str,
    factor: float,
) -> list[dict]:
    """Players and referees of one frame. ``tracklets``: that frame's rows of ``tracklets.jsonl``."""
    if not tracklets:
        return []
    boxes = np.array(
        [
            [r["bbox"]["x"], r["bbox"]["y"], r["bbox"]["w"], r["bbox"]["h"]]
            for r in tracklets
        ],
        float,
    )
    xy = project_boxes(boxes, H, dist, pitch_dims=PITCH)
    foot = np.column_stack([boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3]])
    sig = _sigma_from_jacobian(
        H, dist, foot, boxes[:, 2] * FOOT_SIGMA_X, boxes[:, 3] * FOOT_SIGMA_Y
    )
    sig = np.sqrt(sig**2 + (CALIB_FLOOR_M[state] * factor) ** 2)
    out = []
    L, W = PITCH
    for r, (x, y), s in zip(tracklets, xy, sig, strict=True):
        label = r["tags"][0]
        if not (np.isfinite(x) and np.isfinite(y)):
            out.append(
                {
                    "id": r["track_id"],
                    "kind": "referee" if label == REFEREE_TAG else "player",
                    "x": None,
                    "y": None,
                    "sigma_m": None,
                    "flag": "no_ground_intersection",
                }
            )
            continue
        in_pitch = abs(x) <= L / 2 and abs(y) <= W / 2
        in_bounds = (
            abs(x) <= L / 2 + BOUNDS_MARGIN_M and abs(y) <= W / 2 + BOUNDS_MARGIN_M
        )
        out.append(
            {
                "id": r["track_id"],
                "kind": "referee" if label == REFEREE_TAG else "player",
                "x": round(float(x), 2),
                "y": round(float(y), 2),
                "sigma_m": round(float(s), 2),
                "in_pitch": bool(in_pitch),
                "flag": None if in_bounds else "out_of_bounds",
            }
        )
    return out


def ball_samples(
    ball: list, cal: ClipCalibration, fps: float, *, detected_only: bool = True
) -> list[bh.BallSample]:
    """The ball track as height-estimator samples (frame index, time, observed centre, camera)."""
    out = []
    for p in ball:
        has = p.x is not None and (p.source == "detected" or not detected_only)
        uv = (p.x + p.w / 2, p.y + p.h / 2) if has else None
        out.append(
            bh.BallSample(
                p.frame_index,
                p.frame_index / fps,
                uv,
                cal.camera(p.frame_index) if has else None,
                p.source == "detected",
            )
        )
    return out


def ball_heights(
    ball: list, cal: ClipCalibration, fps: float, stride: int
) -> dict[int, bh.FrameHeight]:
    """Height state per frame. Interpolated frames take the state of the window between their detected neighbours."""
    samples = ball_samples(ball, cal, fps)
    res = bh.estimate_track(samples, max_gap=2 * stride, step=stride, fps=fps / stride)
    by = {r.frame: r for r in res}
    det = [
        p.frame_index
        for p in ball
        if p.source == "detected"
        and p.x is not None
        and by[p.frame_index].window is not None
    ]
    for p in ball:
        if p.source != "interpolated" or p.x is None:
            continue
        prev = max((f for f in det if f < p.frame_index), default=None)
        nxt = min((f for f in det if f > p.frame_index), default=None)
        if (
            prev is None
            or nxt is None
            or by[prev].window != by[nxt].window
            or by[prev].state != by[nxt].state
        ):
            by[p.frame_index] = bh.FrameHeight(
                p.frame_index,
                bh.UNRESOLVED,
                "interpolated frame outside one fitted window",
                None,
                None,
                None,
                None,
                None,
            )
            continue
        a, b = by[prev], by[nxt]
        w = (p.frame_index - prev) / (nxt - prev)

        def lerp(u, v, w=w):
            return None if u is None or v is None else u + w * (v - u)

        by[p.frame_index] = bh.FrameHeight(
            p.frame_index,
            a.state,
            a.reason + " (interpolated frame)",
            lerp(a.z_m, b.z_m),
            lerp(a.z_sigma_m, b.z_sigma_m),
            lerp(a.x_m, b.x_m),
            lerp(a.y_m, b.y_m),
            a.window,
            a.rms_px,
        )
    return by


def project_ball(
    p,
    cal: ClipCalibration,
    frame: int,
    H: np.ndarray,
    dist: dict | None,
    state: str,
    factor: float,
    height: bh.FrameHeight | None,
) -> dict | None:
    if p is None or p.x is None:
        return None
    cx, cy = p.x + p.w / 2, p.y + p.h / 2
    xy = project_boxes(
        np.array([[p.x, p.y, p.w, p.h]]),
        H,
        dist,
        ball=np.array([True]),
        pitch_dims=PITCH,
    )[0]
    cam = cal.camera(frame)
    out: dict = {
        "source": p.source,
        "conf": None if p.confidence is None else round(float(p.confidence), 3),
        "x": None,
        "y": None,
        "sigma_m": None,
        "shift_per_m": None,
        "height": None,
    }
    if not (np.isfinite(xy[0]) and np.isfinite(xy[1])):
        return out
    sig = float(
        _sigma_from_jacobian(
            H,
            dist,
            np.array([[cx, cy]]),
            np.array([BALL_SIGMA_PX / ptz.CANON_W]),
            np.array([BALL_SIGMA_PX / ptz.CANON_H]),
        )[0]
    )
    out["x"], out["y"] = round(float(xy[0]), 2), round(float(xy[1]), 2)
    out["sigma_m"] = round(float(np.hypot(sig, CALIB_FLOOR_M[state] * factor)), 2)
    if cam is not None:
        p1, ok1 = bh.ray_to_plane(cam, np.array([[cx, cy]]), 1.0)
        if ok1[0]:
            out["shift_per_m"] = round(float(np.linalg.norm(p1[0] - xy)), 2)
    if height is not None:
        h = {"state": height.state, "reason": height.reason}
        if height.z_m is not None:
            h["z"] = round(float(height.z_m), 2)
        if height.z_sigma_m is not None:
            h["z_sigma_m"] = round(float(height.z_sigma_m), 2)
        if height.x_m is not None and height.state in (bh.AIRBORNE, bh.GROUND):
            h["x"], h["y"] = (
                round(float(height.x_m), 2),
                round(float(height.y_m), 2),
            )  # the shadow: ground point under the ball
        out["height"] = h
    return out


def build_positions(
    tracklets: list[dict],
    ball: list,
    cal: ClipCalibration,
    frame_indices: list[int],
    fps: float,
    stride: int = 1,
) -> tuple[list[dict], list[dict]]:
    """-> (``pitch_positions`` rows, ``calibration_frames`` rows), one of each per processed frame."""
    by_frame: dict[int, list[dict]] = {}
    for r in tracklets:
        by_frame.setdefault(r["frame_index"], []).append(r)
    ball_by = {p.frame_index: p for p in ball}
    heights = ball_heights(ball, cal, fps, stride)
    factor = (
        LOW_CONFIDENCE_RIG_FACTOR
        if cal.rig is not None and cal.rig.confidence == "low"
        else 1.0
    )
    dist = geo.make_distortion(float(cal.rig_vec[4]))
    pos_rows, cam_rows = [], []
    for f in frame_indices:
        state, q = cal.frame_state(f), cal.quality_of(f)
        k = cal.index(f)
        row: dict = {
            "frame_index": f,
            "t_s": round(f / fps, 3),
            "cal": state,
            "q": None if q is None else round(q, 3),
            "objects": [],
            "ball": None,
        }
        crow: dict = {"frame_index": f, "state": state, "q": row["q"]}
        if k is not None and state in PROJECTABLE:
            H = cal.H[k]
            cam = cal.camera(f)
            crow.update(
                pan_deg=round(float(np.degrees(cam.pan)), 3),
                tilt_deg=round(float(np.degrees(cam.tilt)), 3),
                f_px=round(cam.f, 1),
                H=[round(float(v), 8) for v in H.ravel()],
            )
            row["objects"] = project_objects(
                by_frame.get(f, []), f, H, dist, state, factor
            )
            row["ball"] = project_ball(
                ball_by.get(f), cal, f, H, dist, state, factor, heights.get(f)
            )
        elif ball_by.get(f) is not None and ball_by[f].x is not None:
            row["ball"] = {
                "source": ball_by[f].source,
                "x": None,
                "y": None,
                "height": None,
            }
        pos_rows.append(row)
        cam_rows.append(crow)
    return pos_rows, cam_rows


def projection_summary(rows: list[dict], fps: float, stride: int) -> dict:
    """Coverage and plausibility numbers of ``pitch_positions`` rows: how many objects landed in the pitch, how fast the
    projected players move (a sanity check that needs no ground truth), and the ball height states."""
    n_obj = n_pos = n_in = n_bounds_flag = 0
    tracks: dict[int, list[tuple[int, float, float]]] = {}
    for r in rows:
        for o in r["objects"]:
            n_obj += 1
            if o["x"] is None:
                continue
            n_pos += 1
            n_in += bool(o.get("in_pitch"))
            n_bounds_flag += o["flag"] == "out_of_bounds"
            if o["kind"] == "player" and o["flag"] is None:
                tracks.setdefault(o["id"], []).append(
                    (r["frame_index"], o["x"], o["y"])
                )
    speeds = []
    for pts in tracks.values():
        for (f0, x0, y0), (f1, x1, y1) in zip(pts, pts[1:], strict=False):
            if f1 - f0 <= 2 * stride:
                speeds.append(float(np.hypot(x1 - x0, y1 - y0) / ((f1 - f0) / fps)))
    sp = np.array(speeds)
    heights = {}
    ball_frames = ball_proj = 0
    for r in rows:
        b = r["ball"]
        if not b:
            continue
        ball_frames += 1
        if b["x"] is not None:
            ball_proj += 1
            s = (b.get("height") or {}).get("state", "none")
            heights[s] = heights.get(s, 0) + 1
    return {
        "frames": len(rows),
        "frames_projected": sum(r["cal"] in PROJECTABLE for r in rows),
        "objects": n_obj,
        "objects_projected": n_pos,
        "in_pitch_frac": None if not n_pos else round(n_in / n_pos, 4),
        "out_of_bounds": n_bounds_flag,
        "player_speed_ms": None
        if not len(sp)
        else {
            "n": int(len(sp)),
            "median": round(float(np.median(sp)), 2),
            "p95": round(float(np.percentile(sp, 95)), 2),
            "max": round(float(sp.max()), 2),
            "frac_over_plausible": round(
                float((sp > MAX_PLAUSIBLE_SPEED_MS).mean()), 4
            ),
        },
        "ball": {
            "frames": ball_frames,
            "projected": ball_proj,
            "height_states": heights,
        },
        "h_quality_threshold": H_QUALITY_THRESHOLD,
    }


def write_artifacts(out_dir: Path, pos_rows: list[dict], cam_rows: list[dict]) -> None:
    (out_dir / "pitch_positions.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in pos_rows)
    )
    (out_dir / "calibration_frames.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in cam_rows)
    )
