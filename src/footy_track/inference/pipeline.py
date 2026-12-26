"""Simple end-to-end inference: broadcast video -> tracked players and ball.

    python -m footy_track.scripts.run_inference --video clip.mp4 --out runs/clip

Steps: read frames (OpenCV) -> detect (RT-DETR via ``UltralyticsObjectDetector``,
imgsz 1280, conf >= 0.1, nothing filtered) -> track players/referees with
``LapTracker`` (through ``scripts.track_detections``, same defaults) -> track the
ball (``DetectionBallTracker`` by default; ``ball_tracker`` selects an offline
one) -> write everything to ``--out``.

Outputs (all JSONL, one row per line; ``frame_index`` is the index in the source
video, so ``--start`` / ``--stride`` runs line up with the video):

``detections.jsonl``
    Machine-label format, as ``machine_labels/*.jsonl`` and readable by the same
    tools: ``{frame_index, bbox{x,y,w,h}, center{x,y}, tags:[label, "rtdetr"],
    confidence, model_id, run_id, reviewed}``. Every detection is kept.
``tracklets.jsonl``
    Players and referees, the ``scripts.track_detections`` format that
    ``/identity/tracklets`` reads: ``{frame_index, track_id, tags:[label, "lap"],
    bbox, confidence, is_interpolated}``.
``ball_track.jsonl``
    The only new format. (NOTE(revisit): deliberately a minimal documented
    format, not in ``schema.py``; give it a shared schema when the projection
    step needs to read it.) One row per processed frame: ``{frame_index, track_id,
    source, bbox, center, confidence}``. ``source`` is ``detected``,
    ``interpolated`` (gap bridged between two detections; ``confidence`` null) or
    ``none`` (no ball; ``bbox``, ``center`` and ``track_id`` null). bbox/center are
    normalised dicts like the labeller sidecars.
``summary.json``
    Frame counts, fps, detection and track counts, ball coverage, timings, the run
    config, checkpoint and git SHA.
``overlay.mp4``
    Optional (``overlay=True``): boxes, track ids and the ball with a short trail.

``calibration.json``, ``calibration_frames.jsonl``, ``pitch_positions.jsonl``
    Only with ``calibrate=True`` (opt-in, off by default; nothing above changes when it is off). The camera
    calibration stage (PTZ temporal solver, ``inference/calibration.py``) and the projection of players, referees and
    the ball onto the pitch in metres (``inference/pitch_track.py``, with a ball height estimate and an uncertainty
    for everything). Schemas in ``docs/inference.md``; ``summary.json`` gains ``calibration`` and ``pitch`` blocks.

Not handled yet: broadcast cuts (tracks and the ball track just break at a cut; the calibration stage does handle
shots and marks non-main-camera frames).
"""

from __future__ import annotations

import collections
import json
import logging
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from footy_track.ball_trackers.detection_tracker import (
    DETECTED,
    INTERPOLATED,
    BallCandidate,
    BallPoint,
)
from footy_track.ball_trackers.factory import make_ball_tracker
from footy_track.constants import BALL_TAG, IN_PLAY_BALL_TAG
from footy_track.device import pick_device
from footy_track.inference.overlay_lines import draw_pitch_lines, load_cameras
from footy_track.schema import FrameDetections
from footy_track.scripts.track_detections import (
    DEFAULT_LABELS,
    load_detections,
    summarise,
    track_clip,
)
from footy_track.utils import get_project_root

BALL_LABELS = (IN_PLAY_BALL_TAG, BALL_TAG)
logger = logging.getLogger(__name__)


class FrameDetector(Protocol):
    """What the pipeline needs from a detector: BGR frames in, detections out."""

    def predict_frames(self, frames: list[np.ndarray]) -> list[FrameDetections]: ...


@dataclass
class InferenceConfig:
    """Everything that shapes a run; written verbatim to ``summary.json``."""

    start: int = 0
    max_frames: int | None = None
    stride: int = 1
    batch_size: int = 8
    imgsz: int = 1280
    detect_conf: float = 0.1  # keep everything; the trackers decide what to trust
    # players / referees: scripts.track_detections measured defaults
    player_conf: float = 0.5
    #: collapse every person-like detector class (player, referee, goalkeeper, coach, linesman) into one ``person``, track
    #: that, then decide player / referee / goalkeeper per tracklet segment from kit colour alone
    #: (``identity/kit_roles.py``). Teams still come from ``inference/teams.py`` (calibrated runs, or its backfill),
    #: which looks at ``player`` rows only. Off: the detector's player / referee classes, as before.
    person_only: bool = False
    #: the detector classes collapsed to ``person``; coaches and subs (``coach``, ``player_sub``, ``person``) are left
    #: out by default, as they are today, because the colour rule would call them referees.
    person_labels: tuple[str, ...] = ("player", "referee", "goalkeeper", "linesman")
    track_iou: float = 0.15
    track_max_age: int = 90
    # ball: see DetectionBallTracker for what each threshold does
    ball_start_conf: float = 0.6
    ball_jump_conf: float = 0.8
    ball_base_radius_px: float = 40.0
    ball_growth_px: float = 25.0
    ball_max_missed: int = 12
    # "online" (streaming, the default), "bidirectional" or "viterbi" (offline:
    # decide once the whole clip's candidates are in; see ball_trackers/)
    ball_tracker: str = "online"
    overlay: bool = False
    # calibration + projection to the pitch (off by default; see inference/calibration.py)
    calibrate: bool = False
    #: a ground with a camera rig ("emirates", "vitality"), "auto" (by the video / match name) or None (unknown: the
    #: generic gantry prior, flagged low confidence). ``rig_json`` (an explicit rig file) overrides it.
    ground: str | None = None
    #: with no known ground / rig file, fit the rig from the video's own frames (else the generic prior)
    estimate_rig: bool = True
    rig_json: str | None = None
    calibration_recover: bool = (
        False  # also run the (slow) weak-segment recovery pass of the solver
    )
    keep_calibration_cache: bool = False  # keep the solver's frame caches (~0.6 MB per frame) in <out>/calibration_work


def select_device() -> str:
    """cuda (incl. ROCm), then mps, then cpu; see :func:`footy_track.device.pick_device`."""
    return pick_device()


def iter_frames(
    cap: cv2.VideoCapture, start: int, max_frames: int | None, stride: int
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(frame_index, bgr_frame)`` for every ``stride``-th frame from ``start``."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    index, yielded = start, 0
    while max_frames is None or yielded < max_frames:
        ok, frame = cap.read()
        if not ok:
            return
        if (index - start) % stride == 0:
            yield index, frame
            yielded += 1
        index += 1


def detection_rows(
    frame_index: int,
    frame: FrameDetections,
    *,
    source_tag: str,
    model_id: str,
    run_id: str,
) -> list[dict]:
    """Machine-label rows for one frame (the ``machine_labels/*.jsonl`` schema)."""
    return [
        {
            "frame_index": frame_index,
            "bbox": {"x": d.x, "y": d.y, "w": d.w, "h": d.h},
            "center": {"x": d.x + d.w / 2, "y": d.y + d.h / 2},
            "tags": [d.label, source_tag],
            "confidence": round(d.confidence, 4),
            "model_id": model_id,
            "run_id": run_id,
            "reviewed": False,
        }
        for d in frame.detections
    ]


def ball_candidates(frame: FrameDetections) -> list[BallCandidate]:
    return [
        BallCandidate(d.x, d.y, d.w, d.h, d.confidence)
        for d in frame.detections
        if d.label in BALL_LABELS
    ]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=get_project_root(),
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _ball_coverage(points: list[BallPoint]) -> dict:
    counts = collections.Counter(p.source for p in points)
    n = max(len(points), 1)
    return {
        "frames": len(points),
        "detected": counts[DETECTED],
        "interpolated": counts[INTERPOLATED],
        "none": len(points) - counts[DETECTED] - counts[INTERPOLATED],
        "coverage": round((counts[DETECTED] + counts[INTERPOLATED]) / n, 4),
        "tracks": len({p.track_id for p in points if p.track_id is not None}),
    }


def write_overlay(
    video: Path,
    out_path: Path,
    frame_indices: list[int],
    tracklets: list[dict],
    ball: list[BallPoint],
    fps: float,
    trail: int = 15,
    *,
    cameras: tuple[dict, dict | None] | None = None,
    occluders: list[dict] | None = None,
) -> None:
    """Re-read the processed frames and draw players, referees and the ball.

    ``cameras`` (:func:`overlay_lines.load_cameras`) adds the found pitch lines, underneath; ``occluders``
    (detection rows) are what, besides the tracklets and the ball, stands in front of them.
    """
    cap = cv2.VideoCapture(str(video))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    by_frame: dict[int, list[dict]] = collections.defaultdict(list)
    for row in tracklets:
        by_frame[row["frame_index"]].append(row)
    ball_by_frame = {p.frame_index: p for p in ball}
    wanted = set(frame_indices)
    homographies, distortion = cameras or ({}, None)
    hidden: dict[int, list[dict]] = collections.defaultdict(list)
    for row in [*(occluders or []), *tracklets]:
        if row.get("confidence") is None or row["confidence"] >= 0.3:
            hidden[row["frame_index"]].append(row["bbox"])
    history: list[tuple[int, int]] = []
    for index, frame in iter_frames(cap, frame_indices[0], None, 1):
        if index not in wanted:
            continue
        if index in homographies:
            boxes = hidden[index]
            p = ball_by_frame.get(index)
            if p is not None and p.x is not None:
                boxes = [*boxes, {"x": p.x, "y": p.y, "w": p.w, "h": p.h}]
            draw_pitch_lines(frame, homographies[index], distortion, boxes)
        for row in by_frame[index]:
            b = row["bbox"]
            p1 = (int(b["x"] * width), int(b["y"] * height))
            p2 = (int((b["x"] + b["w"]) * width), int((b["y"] + b["h"]) * height))
            colour = (0, 165, 255) if row["tags"][0] == "referee" else (255, 144, 30)
            cv2.rectangle(frame, p1, p2, colour, 2)
            cv2.putText(
                frame, str(row["track_id"]), (p1[0], p1[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2,
            )  # fmt: skip
        point = ball_by_frame[index]
        if point.x is None:
            history = []
        else:
            centre = (
                int((point.x + point.w / 2) * width),
                int((point.y + point.h / 2) * height),
            )
            history = (history + [centre])[-trail:]
            colour = (0, 255, 255) if point.source == DETECTED else (0, 200, 0)
            cv2.circle(frame, centre, 14, colour, 2)
        for a, b in zip(history, history[1:], strict=False):
            cv2.line(frame, a, b, (0, 255, 255), 2)
        writer.write(frame)
    writer.release()
    cap.release()


def _calibrate_and_project(
    video: Path,
    out_dir: Path,
    tracklets: list[dict],
    ball: list[BallPoint],
    frame_indices: list[int],
    fps: float,
    config: InferenceConfig,
    rig,
) -> tuple[dict, dict | None]:
    """Calibration stage + projection. Never raises: a failure is recorded as ``status: failed``."""
    # imported here: the solver pulls in scipy; plain tracking does not need it
    from footy_track.inference import calibration as cb  # noqa: PLC0415
    from footy_track.inference import pitch_track as pt  # noqa: PLC0415

    try:
        passed_rig = rig is not None
        rig = rig or cb.resolve_rig(
            config.ground,
            clip_hint=video.stem,
            rig_json=Path(config.rig_json) if config.rig_json else None,
        )
        rig_search_report = None
        if not passed_rig and rig.source == cb.GENERIC and config.estimate_rig:
            # no known ground: fit the rig from this video's own frames, across the whole video
            est, rig_search_report = cb.estimate_rig_from_video(
                video, out_dir / "rig_work", start=frame_indices[0]
            )
            if est is not None:
                rig = est
        work = out_dir / "calibration_work"
        n_frames = len(frame_indices)
        cal = cb.calibrate_clip(
            video,
            work,
            rig,
            start=frame_indices[0],
            max_frames=n_frames
            if (config.max_frames is not None or config.stride > 1)
            else None,
            stride=config.stride,
            recover=config.calibration_recover,
            keep_cache=config.keep_calibration_cache,
        )
    except Exception as exc:  # noqa: BLE001 - calibration is optional; tracking output stays valid
        summary = cb.failed_summary(
            rig if isinstance(rig, cb.RigChoice) else None,
            f"{type(exc).__name__}: {exc}"[:300],
        )
        (out_dir / "calibration.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary, None
    if rig_search_report is not None:
        cal.summary["rig_search"] = rig_search_report
    pos_rows, cam_rows = pt.build_positions(
        tracklets, ball, cal, frame_indices, fps, config.stride
    )
    pt.write_artifacts(out_dir, pos_rows, cam_rows)
    pitch = pt.projection_summary(pos_rows, fps, config.stride)
    (out_dir / "calibration.json").write_text(json.dumps(cal.summary, indent=2) + "\n")
    return cal.summary, pitch


PERSON_TAG = "person"


def _kit_roles(
    video: Path, tracklets: list[dict], stride: int
) -> tuple[list[dict], dict]:
    """Person-only tracklets -> player / referee / goalkeeper rows from kit colour. Never raises: falls back to ``player``."""
    from footy_track.identity.kit_roles import assign_kit_roles  # noqa: PLC0415

    try:
        return assign_kit_roles(video, tracklets, frame_step=stride)
    except Exception:  # noqa: BLE001 - rows stay valid; the role is the weakest part
        logger.exception("kit roles failed for %s", video.name)
        for r in tracklets:
            r["tags"] = ["player", *r["tags"][1:]]
        return tracklets, {"status": "failed"}


def assign_teams(video: Path, out_dir: Path, reference: dict | None) -> dict | None:
    """Team colours (``teams.json``, ``team`` on the pitch objects). Never raises: they are a decoration."""
    from footy_track.inference.teams import backfill_clip  # noqa: PLC0415

    try:
        result = backfill_clip(video, out_dir, reference)
    except Exception:  # noqa: BLE001 - tracking and positions stay valid without teams
        logger.exception("team assignment failed for %s", video.name)
        return None
    if result:
        result.pop("tracks")  # per track: in teams.json
    return result


@dataclass
class Detected:
    """The GPU half of a run (:func:`detect_video`), everything :func:`finish_video` needs. Picklable: the job runner
    hands it to another process."""

    video: Path
    out_dir: Path
    config: InferenceConfig
    checkpoint: str
    device: str
    model_id: str
    run_id: str
    fps: float
    total_frames: int
    frame_indices: list[int]
    rows: list[dict]
    tracklets: list[dict]
    ball: list[BallPoint]
    detect_seconds: float
    seconds: float  # the whole of detect_video
    kit_roles: dict | None = None  # set when config.person_only


def run_inference(
    video: Path,
    out_dir: Path,
    detector: FrameDetector,
    config: InferenceConfig | None = None,
    *,
    checkpoint: str = "unknown",
    device: str = "unknown",
    source_tag: str = "rtdetr",
    rig=None,
    on_phase: Callable[[str], None] | None = None,
    team_reference: dict | None = None,
) -> dict:
    """Run the whole pipeline on ``video`` and write its outputs to ``out_dir``.

    ``rig``: a :class:`footy_track.inference.calibration.RigChoice` to calibrate with (the job runner passes the rig it
    estimated from the job's clips); default: resolved from ``config.rig_json`` / ``config.ground``.
    ``team_reference``: ``summary["teams"]`` of an earlier clip of the same match, so team A stays team A.
    Returns the ``summary.json`` dict.
    """
    detected = detect_video(
        video,
        out_dir,
        detector,
        config,
        checkpoint=checkpoint,
        device=device,
        source_tag=source_tag,
    )
    return finish_video(
        detected, rig=rig, on_phase=on_phase, team_reference=team_reference
    )


def detect_video(
    video: Path,
    out_dir: Path,
    detector: FrameDetector,
    config: InferenceConfig | None = None,
    *,
    checkpoint: str = "unknown",
    device: str = "unknown",
    source_tag: str = "rtdetr",
) -> Detected:
    """Detect and track (the part that needs the detector): writes detections, tracklets and the ball track."""
    config = config or InferenceConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    model_id = Path(checkpoint).parent.name or Path(checkpoint).stem
    run_id = f"{model_id}__{datetime.now():%Y%m%d-%H%M%S}"
    # the --ball-* thresholds belong to the online tracker; the offline trackers
    # use their own tuned defaults (ball_trackers/bidirectional.py, viterbi.py)
    online_params = {
        "start_conf": config.ball_start_conf,
        "jump_conf": config.ball_jump_conf,
        "base_radius_px": config.ball_base_radius_px,
        "growth_px": config.ball_growth_px,
        "max_missed": config.ball_max_missed,
    }
    ball_tracker = make_ball_tracker(
        config.ball_tracker,
        (width, height),
        **(online_params if config.ball_tracker == "online" else {}),
    )

    t0 = time.time()
    rows: list[dict] = []
    frame_indices: list[int] = []
    batch: list[tuple[int, np.ndarray]] = []

    def flush() -> None:
        results = detector.predict_frames([f for _, f in batch])
        for (index, _), result in zip(batch, results, strict=True):
            rows.extend(
                detection_rows(
                    index,
                    result,
                    source_tag=source_tag,
                    model_id=model_id,
                    run_id=run_id,
                )
            )
            ball_tracker.update(index, ball_candidates(result))
            frame_indices.append(index)
        batch.clear()

    for item in iter_frames(cap, config.start, config.max_frames, config.stride):
        batch.append(item)
        if len(batch) >= config.batch_size:
            flush()
    if batch:
        flush()
    cap.release()
    detect_s = time.time() - t0

    detections_path = out_dir / "detections.jsonl"
    _write_jsonl(detections_path, rows)

    # Players and referees: re-read what we just wrote, exactly as
    # scripts.track_detections does for machine_labels/, so both paths agree.
    if config.person_only:
        by_frame = load_detections(
            detections_path,
            min_confidence=config.player_conf,
            keep_labels=tuple(config.person_labels),
        )
        by_frame = {
            f: [(PERSON_TAG, box, conf) for _, box, conf in dets]
            for f, dets in by_frame.items()
        }
    else:
        by_frame = load_detections(
            detections_path,
            min_confidence=config.player_conf,
            keep_labels=DEFAULT_LABELS,
        )
    tracklets = track_clip(
        by_frame,
        iou_threshold=config.track_iou,
        max_age=config.track_max_age,
        fps=fps,
        width=width,
        height=height,
    )
    kit_roles_block = None
    if config.person_only:
        tracklets, kit_roles_block = _kit_roles(video, tracklets, config.stride)
    _write_jsonl(out_dir / "tracklets.jsonl", tracklets)

    ball = ball_tracker.points()
    _write_jsonl(out_dir / "ball_track.jsonl", [p.to_row() for p in ball])

    return Detected(
        video=video,
        out_dir=out_dir,
        config=config,
        checkpoint=checkpoint,
        device=device,
        model_id=model_id,
        run_id=run_id,
        fps=fps,
        total_frames=total_frames,
        frame_indices=frame_indices,
        rows=rows,
        tracklets=tracklets,
        ball=ball,
        detect_seconds=detect_s,
        seconds=time.time() - t0,
        kit_roles=kit_roles_block,
    )


def finish_video(
    detected: Detected,
    *,
    rig=None,
    on_phase: Callable[[str], None] | None = None,
    team_reference: dict | None = None,
    teams: bool = True,
    calibrate: bool = True,
    overlay_name: str = "overlay.mp4",
) -> dict:
    """The CPU part: calibrate, teams, overlay and ``summary.json``.

    ``teams=False`` leaves ``summary["teams"]`` empty, for a caller that runs :func:`assign_teams` itself once the
    earlier clips' teams are known. ``calibrate=False`` skips calibration even when the config asks for it (the job
    runner's first stage: boxes only, calibrated later from :func:`load_detected`).
    """
    d = detected
    video, out_dir, config, fps = d.video, d.out_dir, d.config, d.fps
    frame_indices, rows, tracklets, ball = (
        d.frame_indices,
        d.rows,
        d.tracklets,
        d.ball,
    )
    t0 = time.time()
    calibrate = calibrate and config.calibrate
    calibration_block, pitch_block, calib_s = None, None, None
    teams_block = None
    if calibrate and frame_indices:
        t_cal = time.time()
        if on_phase:
            on_phase("calibrating")
        calibration_block, pitch_block = _calibrate_and_project(
            video, out_dir, tracklets, ball, frame_indices, fps, config, rig
        )
        calib_s = round(time.time() - t_cal, 2)
        if teams:
            teams_block = assign_teams(video, out_dir, team_reference)

    if config.overlay and frame_indices:
        lines = calibration_block and calibration_block.get("status") != "failed"
        write_overlay(
            video, out_dir / overlay_name, frame_indices, tracklets, ball,
            fps / config.stride,
            cameras=load_cameras(out_dir) if lines else None, occluders=rows,
        )  # fmt: skip

    summary = {
        "video": str(video),
        "video_fps": fps,
        "video_frames": d.total_frames,
        "frames_processed": len(frame_indices),
        "detections": len(rows),
        "detections_by_label": dict(collections.Counter(r["tags"][0] for r in rows)),
        "players": summarise(tracklets),
        "ball": _ball_coverage(ball),
        "detect_seconds": round(d.detect_seconds, 2),
        "detect_fps": round(len(frame_indices) / max(d.detect_seconds, 1e-6), 2),
        "total_seconds": round(d.seconds + time.time() - t0, 2),
        "checkpoint": d.checkpoint,
        "model_id": d.model_id,
        "run_id": d.run_id,
        "device": d.device,
        "git_sha": _git_sha(),
        "config": asdict(config),
    }
    if d.kit_roles is not None:
        summary["kit_roles"] = d.kit_roles
    if calibrate:
        summary["calibration"] = calibration_block
        summary["pitch"] = pitch_block
        summary["calibrate_seconds"] = calib_s
        summary["teams"] = teams_block
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_detected(video: Path, out_dir: Path) -> Detected:
    """A :class:`Detected` rebuilt from the files of an earlier :func:`finish_video`, to calibrate without detecting
    again (the job runner's second stage, also after a restart)."""
    summary = json.loads((out_dir / "summary.json").read_text())
    ball = [
        BallPoint(
            frame_index=r["frame_index"],
            source=r["source"],
            track_id=r["track_id"],
            confidence=r["confidence"],
            **(r["bbox"] or {}),
        )
        for r in _read_rows(out_dir / "ball_track.jsonl")
    ]
    return Detected(
        video=video,
        out_dir=out_dir,
        config=InferenceConfig(**summary["config"]),
        checkpoint=summary["checkpoint"],
        device=summary["device"],
        model_id=summary["model_id"],
        run_id=summary["run_id"],
        fps=summary["video_fps"],
        total_frames=summary["video_frames"],
        frame_indices=[p.frame_index for p in ball],  # one row per processed frame
        rows=_read_rows(out_dir / "detections.jsonl"),
        tracklets=_read_rows(out_dir / "tracklets.jsonl"),
        ball=ball,
        detect_seconds=summary["detect_seconds"],
        seconds=summary["total_seconds"],
        kit_roles=summary.get("kit_roles"),
    )
