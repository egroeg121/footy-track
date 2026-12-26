"""Job runner for the inference web app: uploaded video -> clips -> tracking.

One job is one uploaded match video. A single worker thread runs jobs one at a
time (there is one GPU) through these stages:

1. **segment**: cut the video into broadcast-shot clips. The default segmenter
   runs ``scripts/split_broadcast_segments.py`` in a subprocess (it is a CLI that
   loads the broadcast classifier), then reads the ``segments.json`` it writes.
2. **track**: detection and tracking on every clip, with an overlay video of the boxes. A clip is viewable as soon
   as this is done for it (``clip["status"]``). With the ``person_only`` option it takes two passes: detect every clip,
   fit one kit model for the match from all of them (``kit_model.json``, outcome in ``job["kit_model"]``), then give
   each clip its roles and overlay; no clip is viewable before the fit.
3. **rig** and **calibrate** (only with the ``calibrate`` option): calibrate the camera of every tracked clip, project
   players, referees and the ball onto the pitch (``inference/calibration.py``), name the teams and redraw the overlay
   with the pitch lines. Progress per clip is ``clip["calibration"]``; a failure there leaves the clip's tracking
   results. For a ground without a camera rig, the ``rig`` stage first estimates one from the job's own clips or, with
   too few clips (or no result from them), from frames across the whole upload; the last fallback is the generic
   prior, flagged low confidence.

A job interrupted by a restart after cutting is queued again and keeps its finished clips. With ``workers`` > 1 the CPU work (overlays, calibration) runs in separate processes (``inference/parallel.py``) and
calibration starts while later clips are still being tracked; detection stays in the worker thread (one GPU).

4. **stitch**: build ``full.mp4``, the whole upload in order, with the overlay on
   tracked clips and plain footage for everything the cutter dropped
   (``inference/stitch.py``). The timeline of tracked and skipped spans is kept in
   ``job.json``. A stitch failure does not fail the job.

Everything lives under ``<jobs_dir>/<job_id>/`` and state is a ``job.json`` that
is rewritten atomically, so finished jobs survive a restart::

    <job_id>/job.json          state: status, stages, per-clip results, timings
    <job_id>/input.<ext>       the upload (extension from a fixed allow-list)
    <job_id>/clips/clip.mp4... cut clips, renamed to c000.mp4, c001.mp4, ...
    <job_id>/out/c000/         detections/tracklets/ball_track/summary/overlay
    <job_id>/kit_model.json    the match's kit model (``person_only``)
    <job_id>/full.mp4          stitched whole video (when the stitch worked)

Ids and file names on disk are generated here; the user's file name is kept only
as a display name inside ``job.json``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from footy_track.inference.heldout import ALLOWED_EXTENSIONS
from footy_track.inference.parallel import (
    DIED,
    Cancelled,
    ClipProcesses,
    InlineTasks,
)
from footy_track.inference.pipeline import (
    Detected,
    FrameDetector,
    InferenceConfig,
    apply_kit_roles,
    assign_teams,
    detect_video,
    finish_video,
    fit_match_kits,
    load_detected,
    save_detected,
    select_device,
)
from footy_track.inference.preview import make_preview
from footy_track.inference.stitch import (
    StitchCancelled,
    compute_timeline,
    fps_fraction,
    stitch_full_video,
)
from footy_track.schema import FrameDetections

logger = logging.getLogger(__name__)

#: fewest clips worth running the rig search on (the anchored-unit floor scales down with the clip count)
MIN_CLIPS_FOR_RIG_SEARCH = 4
#: how often a restart may queue a job again to finish its calibration (a clip that takes the server down must not loop)
MAX_RESUMES = 3

KIT_MODEL_FILE = "kit_model.json"

JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
CLIP_ID_RE = re.compile(r"^c\d{3,5}$")
# Downloadable per-clip files: URL name -> (folder under the job dir, file name).
CLIP_FILES = {
    "clip.mp4": ("clips", None),  # file name is the clip id + .mp4
    "overlay.mp4": ("out", "overlay.mp4"),
    "overlay_preview.mp4": ("out", "overlay_preview.mp4"),
    "detections.jsonl": ("out", "detections.jsonl"),
    "tracklets.jsonl": ("out", "tracklets.jsonl"),
    "ball_track.jsonl": ("out", "ball_track.jsonl"),
    "summary.json": ("out", "summary.json"),
}
# Only present when the job asked for calibration (docs/inference.md).
OPTIONAL_CLIP_FILES = {
    "calibration.json": ("out", "calibration.json"),
    "calibration_frames.jsonl": ("out", "calibration_frames.jsonl"),
    "pitch_positions.jsonl": ("out", "pitch_positions.jsonl"),
    "teams.json": ("out", "teams.json"),
}

QUEUED, RUNNING, DONE, FAILED, CANCELLED = (
    "queued",
    "running",
    "done",
    "failed",
    "cancelled",
)
UPLOADING = "uploading"
FINISHED = (DONE, FAILED, CANCELLED)

NO_CLIPS_MESSAGE = (
    "No broadcast shots were found in this video. The cutter keeps only stretches "
    "the classifier calls broadcast footage (and at least a couple of seconds long), "
    "so replays, crowd shots and non-match video are dropped."
)


class JobError(Exception):
    """Base class for errors the API turns into a 4xx."""


class JobNotFound(JobError):
    pass


class BadVideo(JobError):
    pass


class JobBusy(JobError):
    pass


class NoProvenance(JobError):
    """The job predates provenance (or has none), so it cannot be re-run."""


@dataclass
class DetectorHandle:
    detector: FrameDetector
    checkpoint: str
    device: str
    source_tag: str = "rtdetr"


DetectorFactory = Callable[[], DetectorHandle]


class Segmenter(Protocol):
    def __call__(
        self, video: Path, outdir: Path, cancel: threading.Event
    ) -> list[dict]:
        """Cut ``video`` into clips under ``outdir``.

        Returns ``[{"file": Path, "start_s": float, "end_s": float,
        "frame_count": int}, ...]`` in time order.
        """


# --------------------------------------------------------------------- segmenters


def subprocess_segmenter(
    video: Path,
    outdir: Path,
    cancel: threading.Event,
    *,
    sample: int = 5,
) -> list[dict]:
    """Run ``split_broadcast_segments`` as a subprocess and read its manifest."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "ffmpeg is not installed on the server; it is needed to cut clips."
        )
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir.parent / "segment.log"
    cmd = [
        sys.executable,
        "-m",
        "footy_track.scripts.split_broadcast_segments",
        str(video),
        "--outdir",
        str(outdir),
        "--sample",
        str(sample),
    ]
    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        try:
            while True:
                try:
                    rc = proc.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    if cancel.is_set():
                        proc.terminate()
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        raise Cancelled from None
        finally:
            if proc.poll() is None:
                proc.kill()
    if rc != 0:
        tail = " | ".join(_log_tail(log_path))
        raise RuntimeError(f"Cutting the video failed (exit code {rc}). {tail}")
    manifest = outdir / "segments.json"
    if not manifest.exists():
        raise RuntimeError("The cutter finished without writing a segment list.")
    segments = json.loads(manifest.read_text()).get("segments", [])
    return [
        {
            "file": outdir / s["file"],
            "start_s": s["start_s"],
            "end_s": s["end_s"],
            "frame_count": s["frame_count"],
        }
        for s in segments
        if (outdir / s["file"]).exists()
    ]


def _log_tail(path: Path, n: int = 4) -> list[str]:
    try:
        lines = [ln.strip() for ln in path.read_text(errors="replace").splitlines()]
    except OSError:
        return []
    return [ln for ln in lines if ln][-n:]


def make_chunk_segmenter(chunk_frames: int = 100, gap_frames: int = 0) -> Segmenter:
    """DEV ONLY: cut into fixed-length chunks with OpenCV, no classifier or ffmpeg.

    With ``gap_frames`` > 0, that many frames after every chunk are left out, like
    the cutaways the real cutter drops, so the stitched video has gaps to fill.

    Used with the fake detector so the whole flow runs on a machine that has
    neither the classifier weights nor a GPU. It does not find broadcast shots.
    """

    def segmenter(video: Path, outdir: Path, cancel: threading.Event) -> list[dict]:
        outdir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out: list[dict] = []
        writer = None
        count = start = 0
        index = 0
        while True:
            if cancel.is_set():
                raise Cancelled
            ok, frame = cap.read()
            if ok and writer is None:
                path = outdir / f"chunk{len(out):03d}.mp4"
                writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                start, count = index, 0
            if ok:
                writer.write(frame)
                count += 1
                index += 1
            if writer is not None and (not ok or count >= chunk_frames):
                writer.release()
                writer = None
                out.append(
                    {
                        "file": path,
                        "start_s": round(start / fps, 3),
                        "end_s": round((start + count) / fps, 3),
                        "frame_count": count,
                    }
                )
                for _ in range(gap_frames if ok else 0):  # leave a gap
                    if not cap.read()[0]:
                        break
                    index += 1
            if not ok:
                break
        cap.release()
        return out

    return segmenter


# ------------------------------------------------------------------ provenance

PARAM_KEYS = (
    "max_frames",
    "stride",
    "max_clips",
    "calibrate",
    "ground",
    "estimate_rig",
    "person_only",
)


def normalize_params(options: dict) -> dict:
    """The user-visible run options of a job, in one canonical form.

    ``options`` is what ``job.json`` stores (calibration keys only present when on, ``estimate_rig``
    only when switched off). Two runs with equal params do the same work.
    """
    calibrate = bool(options.get("calibrate"))
    return {
        "max_frames": options.get("max_frames"),
        "stride": options.get("stride") or 1,
        "max_clips": options.get("max_clips"),
        "calibrate": calibrate,
        "ground": options.get("ground") if calibrate else None,
        "estimate_rig": bool(options.get("estimate_rig", True)) if calibrate else True,
        "person_only": bool(options.get("person_only")),
    }


def package_version() -> str:
    try:
        from importlib.metadata import version  # noqa: PLC0415

        return version("footy-track")
    except Exception:  # noqa: BLE001
        return "unknown"


def code_version() -> str | None:
    """Git sha of the running checkout (``<sha>-dirty`` if tracked files are modified).

    ``FOOTY_INFERENCE_CODE_VERSION`` overrides it (for a deployment that is not a git
    checkout). ``None`` when it cannot be determined; callers must then not trust it.
    """
    env = os.environ.get("FOOTY_INFERENCE_CODE_VERSION", "").strip()
    if env:
        return env
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            return None
        dirty = subprocess.run(
            ["git", "-C", str(here), "diff", "--quiet", "HEAD"],
            check=False,
            capture_output=True,
            timeout=10,
        ).returncode
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


def weights_identifier(weights: Path | str | None) -> str | None:
    """``name:size:mtime`` of a weights file (cheap, no hashing); None if unreadable."""
    try:
        st = Path(weights).stat()  # type: ignore[arg-type]
    except (OSError, TypeError):
        return None
    return f"{Path(weights).name}:{st.st_size}:{int(st.st_mtime)}"


# --------------------------------------------------------------------- detectors


def make_real_detector_factory(
    weights: Path, device: str | None = None, imgsz: int | None = None
) -> DetectorFactory:
    """Load the RT-DETR detector once, on first use, and reuse it for every clip."""
    lock = threading.Lock()
    cache: list[DetectorHandle] = []

    def factory() -> DetectorHandle:
        with lock:
            if not cache:
                from footy_track.detectors.ultralytics import (  # noqa: PLC0415
                    DEFAULT_IMGSZ,
                    UltralyticsObjectDetector,
                )

                dev = device or select_device()
                detector = UltralyticsObjectDetector(
                    model_uri=str(weights),
                    min_confidence=InferenceConfig().detect_conf,
                    imgsz=imgsz or DEFAULT_IMGSZ,
                    use_model_names=True,
                    device=dev,
                )
                tag = "rtdetr" if "rtdetr" in str(weights).lower() else "yolo"
                cache.append(DetectorHandle(detector, str(weights), dev, tag))
            return cache[0]

    return factory


def fake_detector_factory() -> DetectorHandle:
    """DEV ONLY: a fresh fake detector per clip (it counts frames from zero)."""
    from footy_track.inference.fake_detector import FakeDetector  # noqa: PLC0415

    return DetectorHandle(FakeDetector(), "fake-detector", "none", "fake")


class _ProgressDetector:
    """Wraps a detector to report frames done and to abort on cancel."""

    def __init__(
        self,
        inner: FrameDetector,
        cancel: threading.Event,
        on_frames: Callable[[int], None],
    ) -> None:
        self.inner, self.cancel, self.on_frames = inner, cancel, on_frames
        self.done = 0

    def predict_frames(self, frames: list[np.ndarray]) -> list[FrameDetections]:
        if self.cancel.is_set():
            raise Cancelled
        result = self.inner.predict_frames(frames)
        self.done += len(frames)
        self.on_frames(self.done)
        return result


# ------------------------------------------------------------------ overlay codec


def make_overlay_browser_playable(path: Path) -> dict:
    """Re-encode ``path`` (OpenCV writes mp4v) to H.264/yuv420p for browsers.

    Returns ``{"codec": "h264"|"mp4v", "browser_playable": bool}``. Without ffmpeg,
    or if it fails, the original file is kept and reported as not playable.
    """
    fallback = {"codec": "mp4v", "browser_playable": False}
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not path.exists():
        return fallback
    tmp = path.with_name("overlay.h264.tmp.mp4")
    cmd = [
        ffmpeg, "-hide_banner", "-y", "-loglevel", "error", "-i", str(path),
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
        "-crf", "23", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-movflags", "+faststart", str(tmp),
    ]  # fmt: skip
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, timeout=1800)
    except (OSError, subprocess.TimeoutExpired):
        tmp.unlink(missing_ok=True)
        return fallback
    if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        logger.warning("overlay re-encode failed: %s", proc.stderr[-300:])
        return fallback
    os.replace(tmp, path)
    return {"codec": "h264", "browser_playable": True}


# ------------------------------------------------------------------- one clip


def _preview(src: Path, dst: Path, what: str, is_cancelled: Callable[[], bool]) -> dict:
    """Best-effort small copy of ``src``. Never raises except ``Cancelled``.

    Returns ``{"status": "done", "bytes", "seconds"}`` or ``{"status": "failed", "error"}``.
    """
    try:
        info = make_preview(src, dst, is_cancelled)
        return {"status": DONE, **info}
    except StitchCancelled:
        raise Cancelled from None
    except Exception as exc:  # noqa: BLE001 - the full-quality file is still good
        logger.warning("preview of %s failed: %s", what, exc)
        return {"status": FAILED, "error": f"{type(exc).__name__}: {exc}"[:300]}


def render_clip(
    detected: Detected,
    preview: bool,
    kits: tuple | None = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> dict:
    """First stage of a detected clip: the overlay (boxes only), its small copy and ``summary.json``. ``kits``
    (person-only jobs): ``(match kit model or None, why there is none)``, to give the tracklets their roles first."""
    t0 = time.time()
    out_dir = detected.out_dir
    if kits is not None:
        apply_kit_roles(detected, *kits)
    summary = finish_video(detected, calibrate=False)
    overlay, small = _encode(out_dir / "overlay.mp4", preview, is_cancelled)
    summary["video"] = detected.video.name  # do not leak server paths
    _write_summary(out_dir, summary)
    return _result(summary, overlay, small, t0)


def calibrate_tracked_clip(
    video: Path,
    out_dir: Path,
    rig,
    team_reference: dict | None,
    teams: bool,
    preview: bool,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> dict:
    """Second stage: calibrate a rendered clip, then swap in the overlay with the pitch lines."""
    t0 = time.time()
    shutil.rmtree(out_dir / "calibration_work", ignore_errors=True)  # interrupted run
    new = out_dir / "overlay.new.mp4"  # the boxes-only overlay stays playable meanwhile
    summary = finish_video(
        load_detected(video, out_dir),
        rig=rig,
        team_reference=team_reference,
        teams=teams,
        overlay_name=new.name,
    )
    overlay, small = _encode(new, preview, is_cancelled)
    if overlay:
        os.replace(new, out_dir / "overlay.mp4")
        made = out_dir / "overlay_preview.new.mp4"
        if made.exists():
            os.replace(made, out_dir / "overlay_preview.mp4")
        else:  # never leave the old small copy next to a new overlay
            (out_dir / "overlay_preview.mp4").unlink(missing_ok=True)
    summary["video"] = video.name
    _write_summary(out_dir, summary)
    return _result(summary, overlay, small, t0)


def _encode(
    path: Path, preview: bool, is_cancelled: Callable[[], bool]
) -> tuple[dict | None, dict | None]:
    if not path.exists():
        return None, None
    overlay = make_overlay_browser_playable(path)
    if not preview:
        return overlay, {"status": "off"}
    name = path.name.replace("overlay", "overlay_preview", 1)
    return overlay, _preview(path, path.with_name(name), path.parent.name, is_cancelled)


def _result(summary: dict, overlay, preview, t0: float) -> dict:
    return {
        "summary": summary,
        "overlay": overlay,
        "preview": preview,
        "seconds": time.time() - t0,
    }


def _calibrate_stage(total: int = 0) -> dict:
    return {"status": QUEUED, "seconds": None, "clips_done": 0, "clips_total": total}


def _write_summary(out_dir: Path, summary: dict) -> None:
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


@dataclass
class _Task:
    """A clip's overlay (``render``) or calibration task."""

    index: int
    clip: dict
    render: bool
    detected: Detected | None = None  # render only
    seconds: float = 0.0  # spent detecting
    reference: dict | None = None  # None: teams are assigned here, in clip order
    handle: object = None
    deaths: int = 0  # of its worker process
    result: dict | None = None


# ------------------------------------------------------------------------ runner


def _now() -> float:
    return round(time.time(), 2)


def probe_video(path: Path) -> dict:
    """Open ``path`` and read one frame, or raise ``BadVideo``."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise BadVideo("This file could not be opened as a video.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = cap.read()
        if not ok or width <= 0 or height <= 0:
            raise BadVideo("This video has no readable frames.")
    finally:
        cap.release()
    return {
        "fps": round(fps, 3),
        "frames": frames,
        "width": width,
        "height": height,
        "duration_s": round(frames / fps, 1) if fps else None,
    }


class JobRunner:
    """Owns the jobs directory, the job state and the single worker thread."""

    def __init__(
        self,
        jobs_dir: Path,
        *,
        detector_factory: DetectorFactory,
        segmenter: Segmenter = subprocess_segmenter,
        start_worker: bool = True,
        preview: bool = True,
        weights_id: str | None = None,
        version: str | None | type(...) = ...,
        keep_jobs: int | None = None,
        keep_days: float | None = None,
        workers: int = 1,
    ) -> None:
        self.jobs_dir = Path(jobs_dir)
        self.weights_id = weights_id  # identifies the detector weights; None = unknown
        self.code_version = code_version() if version is ... else version
        self.keep_jobs = keep_jobs or None  # retention: off unless set
        self.keep_days = keep_days or None
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.detector_factory = detector_factory
        self.segmenter = segmenter
        self.preview = preview  # also make small copies for slow networks
        #: clips calibrated / rendered at once; 1 = everything in the worker thread
        self.workers = max(int(workers), 1)
        self.tasks = ClipProcesses(self.workers) if self.workers > 1 else InlineTasks()
        self._lock = threading.RLock()
        self._jobs: dict[str, dict] = {}
        self._queue: list[str] = []
        self._wake = threading.Condition(self._lock)
        self._running_id: str | None = None
        self._cancel = threading.Event()
        self._stop = False
        self._last_save = 0.0
        self._load_existing()
        self.prune()
        self._thread: threading.Thread | None = None
        if start_worker:
            self._thread = threading.Thread(
                target=self._worker, name="inference-worker", daemon=True
            )
            self._thread.start()
            self._publish()  # catch up what an earlier run of the service did not publish

    # -- paths ------------------------------------------------------------
    def job_dir(self, job_id: str) -> Path:
        if not JOB_ID_RE.match(job_id):
            raise JobNotFound(job_id)
        return self.jobs_dir / job_id

    def clip_file(self, job_id: str, clip_id: str, name: str) -> Path:
        """Resolve a downloadable clip file, rejecting anything not allow-listed."""
        job = self.get(job_id)
        files = CLIP_FILES | OPTIONAL_CLIP_FILES
        if not CLIP_ID_RE.match(clip_id) or name not in files:
            raise JobNotFound(name)
        if clip_id not in {c["id"] for c in job["clips"]}:
            raise JobNotFound(clip_id)
        folder, fname = files[name]
        base = self.job_dir(job_id)
        path = (
            base / "clips" / f"{clip_id}.mp4"
            if folder == "clips"
            else base / "out" / clip_id / fname
        )
        if not path.is_file():
            raise JobNotFound(name)
        return path

    def full_video_file(self, job_id: str) -> Path:
        """The stitched ``full.mp4`` of a job, or ``JobNotFound``."""
        self.get(job_id)
        path = self.job_dir(job_id) / "full.mp4"
        if not path.is_file():
            raise JobNotFound("full.mp4")
        return path

    def full_preview_file(self, job_id: str) -> Path:
        """The small ``full_preview.mp4`` of a job, or ``JobNotFound``."""
        self.get(job_id)
        path = self.job_dir(job_id) / "full_preview.mp4"
        if not path.is_file():
            raise JobNotFound("full_preview.mp4")
        return path

    # -- persistence ------------------------------------------------------
    def _load_existing(self) -> None:
        interrupted: set[str] = set()
        for d in sorted(self.jobs_dir.iterdir()):
            if not (d.is_dir() and JOB_ID_RE.match(d.name)):
                continue
            try:
                job = json.loads((d / "job.json").read_text())
            except (OSError, ValueError):
                shutil.rmtree(d, ignore_errors=True)  # half-created, no state
                continue
            if job["status"] == UPLOADING:
                shutil.rmtree(d, ignore_errors=True)
                continue
            resumed = job["status"] == RUNNING and self._requeue(job)
            if job["status"] == RUNNING:
                job["status"] = FAILED
                job["error"] = "The server restarted while this job was running."
                job["finished"] = _now()
                self._mark_unfinished(job)
            job.setdefault("timeline", None)
            job.setdefault("full_video", None)
            self._jobs[job["id"]] = job
            if resumed:
                interrupted.add(job["id"])
            if job["status"] == QUEUED:
                self._queue.append(job["id"])
            self._save(job, force=True)
        # the interrupted job first, then in the order they were submitted (ids are random)
        self._queue.sort(
            key=lambda i: (i not in interrupted, self._jobs[i].get("created") or 0)
        )

    @staticmethod
    def _requeue(job: dict) -> bool:
        """Queue an interrupted job again if it got as far as cutting: clips already finished are kept, the rest is
        done. Also takes over jobs started before calibration was its own stage."""
        stages = job["stages"]
        if (
            stages["segment"]["status"] != DONE
            or not job["clips"]
            or job.get("resumes", 0) >= MAX_RESUMES
        ):
            return False
        job["status"] = QUEUED
        job["resumes"] = job.get("resumes", 0) + 1
        calibrate = bool(job["options"].get("calibrate"))
        for clip in job["clips"]:
            if clip["status"] == RUNNING:
                clip.update(status=QUEUED, phase=None, frames_done=0)
            if not calibrate:
                continue
            cal = clip.get("calibration")
            if cal is None:  # older job: a done clip was calibrated along the way
                old = (clip.get("summary") or {}).get("calibration")
                state = QUEUED
                if clip["status"] == DONE and old:
                    state = FAILED if old.get("status") == "failed" else DONE
                clip["calibration"] = {"status": state, "error": None}
            elif cal["status"] == RUNNING:
                cal["status"] = QUEUED
        if any(c["status"] == QUEUED for c in job["clips"]):
            stages["track"]["status"] = QUEUED
        if calibrate:
            stages.setdefault("calibrate", _calibrate_stage(len(job["clips"])))
        for name in ("rig", "calibrate", "stitch"):
            if stages.get(name, {}).get("status") == RUNNING:
                stages[name]["status"] = QUEUED
        return True

    @staticmethod
    def _mark_unfinished(job: dict) -> None:
        for stage in job["stages"].values():
            if stage["status"] == RUNNING:
                stage["status"] = FAILED
        for clip in job["clips"]:
            if clip["status"] in (QUEUED, RUNNING):
                clip["status"] = FAILED
                clip["error"] = "interrupted"
            cal = clip.get("calibration")
            if cal and cal["status"] in (QUEUED, RUNNING):
                cal.update(status=FAILED, error="interrupted")

    def _save(self, job: dict, force: bool = True) -> None:
        with self._lock:
            path = self.jobs_dir / job["id"] / "job.json"
            if not path.parent.exists():
                return
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(job, indent=2))
            os.replace(tmp, path)

    # -- public API -------------------------------------------------------
    def allocate(
        self,
        display_name: str,
        ext: str,
        options: dict,
        source: dict | None = None,
        rerun_of: str | None = None,
    ) -> tuple[str, Path]:
        """Create a job in the ``uploading`` state; the caller writes the file.

        ``source`` (``{"kind": "upload"|"demo"|"heldout", "key": ...}``) is recorded with the
        options, code version and weights id as ``job["provenance"]`` so the job can be re-run.
        """
        ext = ext.lower() if ext.lower() in ALLOWED_EXTENSIONS else ".mp4"
        with self._lock:
            while True:
                job_id = secrets.token_hex(6)
                if job_id not in self._jobs and not (self.jobs_dir / job_id).exists():
                    break
            (self.jobs_dir / job_id).mkdir()
            job = {
                "id": job_id,
                "name": (display_name or "video")[:120],
                "status": UPLOADING,
                "error": None,
                "created": _now(),
                "started": None,
                "finished": None,
                "options": options,
                "video": None,
                "stages": {
                    "segment": {"status": QUEUED, "seconds": None},
                    "track": {
                        "status": QUEUED,
                        "seconds": None,
                        "clips_done": 0,
                        "clips_total": 0,
                    },
                    "stitch": {"status": QUEUED, "seconds": None},
                },
                "clips": [],
                "rig": None,
                "timeline": None,
                "full_video": None,
                "full_preview": None,
                "overlay_note": None,
            }
            if source is not None:
                job["provenance"] = {
                    "source": dict(source),
                    "params": normalize_params(options),
                    "code_version": self.code_version,
                    "package_version": package_version(),
                    "weights_id": self.weights_id,
                    "rerun_of": rerun_of,
                }
            if options.get("calibrate"):
                job["stages"]["rig"] = {"status": QUEUED, "seconds": None}
                job["stages"]["calibrate"] = _calibrate_stage()
            self._jobs[job_id] = job
            self._save(job)
        return job_id, self.jobs_dir / job_id / f"input{ext}"

    def allocate_clips(
        self,
        display_name: str,
        options: dict,
        clips: list[Path],
        times: dict[str, tuple[float, float]] | None = None,
        source: dict | None = None,
        rerun_of: str | None = None,
    ) -> str:
        """Create a job over clips that are already cut (the cutting stage is skipped).

        The clips are symlinked (never copied or moved) into ``<job>/precut`` so the job
        directory is self-contained and deleting the job leaves the sources alone. ``times``
        maps a clip file name to its (start_s, end_s) in the source match; missing ones fall
        back to running offsets in clip order.
        """
        job_id, _ = self.allocate(display_name, ".mp4", options, source, rerun_of)
        job = self._jobs[job_id]
        pre = self.jobs_dir / job_id / "precut"
        pre.mkdir()
        for i, src in enumerate(clips):
            (pre / f"p{i:05d}.mp4").symlink_to(src.resolve())
        job["precut"] = {
            "count": len(clips),
            "names": [c.name for c in clips],  # the segment each clip is
            "times": [list((times or {}).get(c.name) or []) for c in clips],
        }
        job["stages"]["stitch"]["status"] = "skipped"
        return job_id

    def abort_upload(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)
        shutil.rmtree(self.jobs_dir / job_id, ignore_errors=True)

    def submit(self, job_id: str) -> dict:
        """Validate the uploaded file and queue the job. Raises ``BadVideo``."""
        job = self._jobs[job_id]
        precut = sorted((self.jobs_dir / job_id).glob("precut/p*.mp4"))
        inputs = precut[:1] or list((self.jobs_dir / job_id).glob("input.*"))
        try:
            if not inputs:
                raise BadVideo("No file was received.")
            video = probe_video(inputs[0])
        except BadVideo:
            self.abort_upload(job_id)
            raise
        with self._lock:
            job["video"] = video
            job["status"] = QUEUED
            self._queue.append(job_id)
            self._save(job)
            self._wake.notify_all()
        return self.get(job_id)

    def get(self, job_id: str) -> dict:
        if not JOB_ID_RE.match(job_id):
            raise JobNotFound(job_id)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] == UPLOADING:
                raise JobNotFound(job_id)
            return json.loads(json.dumps(job))

    def list(self) -> list[dict]:
        with self._lock:
            jobs = [j for j in self._jobs.values() if j["status"] != UPLOADING]
            jobs.sort(key=lambda j: j["created"], reverse=True)
            return [self._brief(j) for j in jobs]

    @staticmethod
    def _brief(job: dict) -> dict:
        keys = ("id", "name", "status", "error", "created", "finished", "video")
        out = {k: job[k] for k in keys}
        out["clips"] = len(job["clips"])
        prov = job.get("provenance") or {}
        out["source_kind"] = (prov.get("source") or {}).get("kind")
        out["rerun_of"] = prov.get("rerun_of")
        out["stages"] = json.loads(json.dumps(job["stages"]))
        return out

    def cancel(self, job_id: str) -> dict:
        with self._lock:
            self.get(job_id)
            job = self._jobs[job_id]
            if job["status"] == QUEUED:
                self._queue.remove(job_id)
                job["status"] = CANCELLED
                job["finished"] = _now()
                self._save(job)
            elif job["status"] == RUNNING and self._running_id == job_id:
                self._cancel.set()
        return self.get(job_id)

    def delete(self, job_id: str) -> None:
        with self._lock:
            self.get(job_id)
            job = self._jobs[job_id]
            if job["status"] in (QUEUED, RUNNING):
                raise JobBusy("Cancel the job before deleting it.")
            del self._jobs[job_id]
        shutil.rmtree(self.jobs_dir / job_id, ignore_errors=True)

    def provenance(self, job_id: str) -> dict:
        """The re-run recipe of a job; ``NoProvenance`` for jobs from before it was recorded."""
        job = self.get(job_id)
        prov = job.get("provenance")
        if not prov or not (prov.get("source") or {}).get("kind"):
            raise NoProvenance(
                "This job was created before re-runs were supported and has no recorded "
                "source or options, so it cannot be re-run. Start it again from the upload page."
            )
        return {**prov, "name": job["name"], "options": job["options"]}

    def input_file(self, job_id: str) -> Path | None:
        found = sorted(self.job_dir(job_id).glob("input.*"))
        return found[0] if found else None

    def reuse_enabled(self) -> bool:
        """Results can only be matched when the code version (clean git sha) and weights are known."""
        ver = self.code_version
        return bool(ver and not ver.endswith("-dirty") and self.weights_id)

    def find_reusable(
        self, key: str, params: dict, cut: str | None = None
    ) -> dict | None:
        """Newest finished (done) job on this instance for held-out ``key`` with equal params,
        code version and weights id. Never matches when either version is unknown or dirty, or
        a job that records a different cut of the match than ``cut``."""
        if not self.reuse_enabled():
            return None
        ver, wid = self.code_version, self.weights_id
        best: dict | None = None
        with self._lock:
            for j in self._jobs.values():
                prov = j.get("provenance") or {}
                src = prov.get("source") or {}
                if (
                    j["status"] == DONE
                    and src.get("kind") in ("heldout", "match")
                    and (not cut or src.get("cut") in (None, cut))
                    and src.get("key") == key
                    # records from before a parameter existed ran with its default
                    and {"person_only": False, **(prov.get("params") or {})} == params
                    and prov.get("code_version") == ver
                    and prov.get("weights_id") == wid
                    and (best is None or (j["finished"] or 0) > (best["finished"] or 0))
                ):
                    best = j
            return json.loads(json.dumps(best)) if best else None

    def prune(self) -> list[str]:
        """Delete the oldest finished jobs beyond ``keep_jobs`` / older than ``keep_days``.

        Does nothing unless one is set. Never touches queued/running jobs nor the newest done
        job of each held-out key. ``rmtree`` removes symlinks without following them, so
        held-out clips / source videos are never touched. Returns the deleted ids.
        """
        if not self.keep_jobs and not self.keep_days:
            return []
        with self._lock:
            fin = sorted(
                (j for j in self._jobs.values() if j["status"] in FINISHED),
                key=lambda j: j["finished"] or j["created"],
                reverse=True,
            )
            protected: set[str] = set()
            seen: set[str] = set()
            for j in fin:
                key = ((j.get("provenance") or {}).get("source") or {}).get("key") or j[
                    "options"
                ].get("source_key")
                if j["status"] == DONE and key and key not in seen:
                    seen.add(key)
                    protected.add(j["id"])
            doomed = set()
            if self.keep_jobs:
                doomed |= {j["id"] for j in fin[self.keep_jobs :]}
            if self.keep_days:
                cutoff = _now() - self.keep_days * 86400
                doomed |= {
                    j["id"] for j in fin if (j["finished"] or j["created"]) < cutoff
                }
            doomed -= protected
            for jid in doomed:
                del self._jobs[jid]
        for jid in doomed:
            shutil.rmtree(self.jobs_dir / jid, ignore_errors=True)
        if doomed:
            logger.info("retention pruned %d finished job(s)", len(doomed))
        return sorted(doomed)

    def wait_idle(self, timeout: float = 60.0) -> bool:
        """Block until no job is queued or running (for tests)."""
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                if not self._queue and self._running_id is None:
                    return True
            time.sleep(0.02)
        return False

    def shutdown(self) -> None:
        with self._lock:
            self._stop = True
            self._cancel.set()
            self._wake.notify_all()
        if self._thread:
            self._thread.join(timeout=10)

    # -- worker -----------------------------------------------------------
    def _worker(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._stop:
                    self._wake.wait()
                if self._stop:
                    return
                job_id = self._queue.pop(0)
                self._running_id = job_id
                self._cancel.clear()
            try:
                self._run_job(self._jobs[job_id])
            except Exception:  # noqa: BLE001 - never let the worker die
                logger.exception("job %s crashed", job_id)
                with self._lock:
                    job = self._jobs[job_id]
                    job["status"] = FAILED
                    job["error"] = "Unexpected server error; see the server log."
                    job["finished"] = _now()
                    self._mark_unfinished(job)
                    self._save(job)
            finally:
                with self._lock:
                    self._running_id = None
                try:
                    self.prune()
                except Exception:  # noqa: BLE001 - retention must never kill the worker
                    logger.exception("retention prune failed")

    def _update(self, job: dict, fn: Callable[[dict], None]) -> None:
        with self._lock:
            fn(job)
            self._save(job)

    def _fail(self, job: dict, message: str) -> None:
        def f(j: dict) -> None:
            j["status"], j["error"], j["finished"] = FAILED, message, _now()
            self._mark_unfinished(j)

        self._update(job, f)

    def _run_job(self, job: dict) -> None:  # noqa: PLR0915
        job_dir = self.jobs_dir / job["id"]
        precut = job.get("precut")
        video = None if precut else next(job_dir.glob("input.*"))
        seg, trk = job["stages"]["segment"], job["stages"]["track"]
        resumed = seg["status"] == DONE  # a restart: the clips are already cut
        t_job = time.time()
        self._update(
            job, lambda j: j.update(status=RUNNING, started=_now(), error=None)
        )
        try:
            if not resumed:
                self._cut_clips(job, video, job_dir, seg, trk)
            clips = job["clips"]
            self._process_clips(job, job_dir)
            ok = sum(c["status"] == DONE for c in clips)
            if ok and video is not None:  # pre-cut clips have no whole video to rebuild
                self._stitch(job, video, job_dir)

            def finish(j: dict) -> None:
                j["status"] = DONE if ok else FAILED
                if not ok:
                    j["error"] = "Tracking failed on every clip."
                j["finished"] = _now()
                j["total_seconds"] = round(time.time() - t_job, 2)

            self._update(job, finish)
        except Cancelled:
            self._update(
                job,
                lambda j: (
                    j.update(status=CANCELLED, finished=_now()),
                    self._mark_unfinished(j),
                ),
            )
        except Exception as exc:  # noqa: BLE001
            self._fail(job, str(exc))
        if job["status"] == DONE:
            self._publish()

    def _publish(self) -> None:
        """Send finished jobs to the shared store (off unless configured). Never raises or waits."""
        try:
            from footy_track.feature_store.inference_store import (  # noqa: PLC0415
                publish_in_background,
            )

            publish_in_background(self.jobs_dir)
        except Exception:  # noqa: BLE001 - publishing must never touch the jobs
            logger.exception("could not start publishing %s", self.jobs_dir)

    def _cut_clips(
        self, job: dict, video: Path | None, job_dir: Path, seg: dict, trk: dict
    ) -> None:
        """Stage 1: load the detector, cut the video and record the clips."""
        precut = job.get("precut")
        # Fail early (and cheaply) if the detector cannot load, e.g. weights missing.
        try:
            self.detector_factory()
        except Exception as exc:
            logger.exception("detector failed to load")
            raise RuntimeError(f"The detector could not be loaded: {exc}") from exc

        self._update(job, lambda _j: seg.update(status=RUNNING))
        t0 = time.time()
        clips_dir = job_dir / "clips"
        raw_dir = job_dir / "cut"
        try:
            cuts = (
                self._precut_cuts(job_dir, precut, job["options"])
                if precut
                else self.segmenter(video, raw_dir, self._cancel)
            )
        except Cancelled:
            raise
        except Exception as exc:
            self._update(job, lambda _j: seg.update(status=FAILED))
            raise RuntimeError(str(exc)) from exc
        clips_dir.mkdir(exist_ok=True)
        clips = []
        for i, cut in enumerate(cuts):
            cid = f"c{i:03d}"
            shutil.move(str(cut["file"]), clips_dir / f"{cid}.mp4")
            clips.append(
                {
                    "id": cid,
                    "source_file": cut.get("source_file"),
                    "status": QUEUED,
                    "error": None,
                    "start_s": cut["start_s"],
                    "end_s": cut["end_s"],
                    "frame_count": cut["frame_count"],
                    "frames_done": 0,
                    "frames_total": self._planned_frames(
                        cut["frame_count"], job["options"]
                    ),
                    "seconds": None,
                    "summary": None,
                    "overlay": None,
                }
            )
            if job["options"].get("calibrate"):
                clips[-1]["calibration"] = {"status": QUEUED, "error": None}
        shutil.rmtree(raw_dir, ignore_errors=True)
        seg_seconds = round(time.time() - t0, 2)

        def after_cut(j: dict) -> None:
            seg.update(status=DONE, seconds=seg_seconds)
            j["clips"] = clips
            trk["clips_total"] = len(clips)
            if j["options"].get("calibrate"):  # jobs queued by an older version too
                j["stages"].setdefault("rig", {"status": QUEUED, "seconds": None})
                j["stages"]["calibrate"] = _calibrate_stage(len(clips))

        self._update(job, after_cut)
        if not clips:
            self._update(job, lambda _j: trk.update(status=FAILED))
            raise RuntimeError(NO_CLIPS_MESSAGE)

    def _choose_rig(self, job: dict, clips: list[dict], clips_dir: Path, job_dir: Path):
        """The camera rig of the job's ground: a known one by name, else estimated from the footage, else the
        generic prior. Never raises except ``Cancelled``; the outcome is in ``job["rig"]`` (honest about which).

        The estimate first uses the job's clips (broadcast shots only) when there are enough of them; when there are
        not, or that search gives no rig, it samples frames across the whole source video. Pre-cut jobs have no
        source video, so only a lone pre-cut clip stands in for it."""
        from footy_track.inference import calibration as cb  # noqa: PLC0415

        stage = job["stages"]["rig"]
        opts = job["options"]
        t0 = time.time()
        self._update(job, lambda _j: stage.update(status=RUNNING))
        rig = cb.resolve_rig(opts.get("ground"), clip_hint=opts.get("source_key"))
        search = None
        if rig.source == cb.GENERIC and opts.get("estimate_rig", True):
            est, search = self._search_rig(job, clips, clips_dir, job_dir)
            rig = est or rig
        brief = {**rig.brief(), "search": search}
        self._update(
            job,
            lambda j: (
                j.update(rig=brief, rig_choice={**asdict(rig), "path": str(rig.path)}),
                stage.update(
                    status=DONE, seconds=round(time.time() - t0, 2), source=rig.source
                ),
            ),
        )
        return rig

    def _search_rig(
        self, job: dict, clips: list[dict], clips_dir: Path, job_dir: Path
    ) -> tuple:
        """``(rig or None, report)`` of the label-free rig search (see :meth:`_choose_rig`). The report is that of the
        last search run; when both ran, the per-clip one is under ``"clips_search"``."""
        from footy_track.calibration import rig_search  # noqa: PLC0415
        from footy_track.inference import calibration as cb  # noqa: PLC0415

        def attempt(search: Callable[[], tuple]) -> tuple:
            if self._cancel.is_set():
                raise Cancelled
            try:
                est, report = search()
            except Exception as exc:  # noqa: BLE001 - fall back to the next option
                if self._cancel.is_set():
                    raise Cancelled from None
                logger.exception("rig search failed")
                reason = f"{type(exc).__name__}: {exc}"[:200]
                return None, {"status": "failed", "reasons": [reason]}
            return est, report

        report = None
        if len(clips) >= MIN_CLIPS_FOR_RIG_SEARCH:
            files = [
                (
                    f"{c['id']}.mp4",
                    clips_dir / f"{c['id']}.mp4",
                    int(c["frame_count"]),
                )
                for c in clips
            ]
            est, report = attempt(
                lambda: cb.estimate_rig(
                    files,
                    job_dir / "rig_work",
                    name=f"job{job['id']}",
                    cancel=self._cancel,
                    min_units=min(rig_search.MIN_UNITS, max(len(clips) // 4, 3)),
                )
            )
            if est is not None:
                return est, {**report, "method": "clips"}

        video = next(job_dir.glob("input.*"), None)
        if video is None and len(clips) == 1:
            video = clips_dir / f"{clips[0]['id']}.mp4"
        if video is None:
            return None, report or {
                "status": "skipped",
                "reasons": [
                    f"only {len(clips)} pre-cut clips and no source video; the per-clip rig search "
                    f"needs at least {MIN_CLIPS_FOR_RIG_SEARCH}"
                ],
            }
        est, video_report = attempt(
            lambda: cb.estimate_rig_from_video(
                video, job_dir / "rig_work_video", cancel=self._cancel
            )
        )
        video_report = {**video_report, "method": "video"}
        if report is not None:
            video_report["clips_search"] = report
        return est, video_report

    def _precut_cuts(self, job_dir: Path, precut: dict, options: dict) -> list[dict]:
        """Describe the symlinked pre-cut clips like a segmenter would."""
        files = sorted(job_dir.glob("precut/p*.mp4"))
        limit = options.get("max_clips")
        offset = 0.0
        cuts = []
        for i, f in enumerate(files[: int(limit) if limit else None]):
            if self._cancel.is_set():
                raise Cancelled
            info = probe_video(f)
            dur = info["frames"] / info["fps"] if info["fps"] else 0.0
            times = precut["times"][i] if i < len(precut["times"]) else []
            start, end = (
                (times[0], times[1]) if len(times) == 2 else (offset, offset + dur)
            )
            offset = end
            names = precut.get("names") or []
            cuts.append(
                {
                    "file": f,
                    "source_file": names[i] if i < len(names) else None,
                    "start_s": round(start, 2),
                    "end_s": round(end, 2),
                    "frame_count": info["frames"],
                }
            )
        return cuts

    def _make_preview(self, src: Path, dst: Path, what: str) -> dict:
        """Best-effort small copy of ``src``. Never raises except ``Cancelled``.

        Returns ``{"status": "done", "bytes", "seconds"}`` or
        ``{"status": "failed", "error"}``; ``{"status": "off"}`` when disabled.
        """
        if not self.preview:
            return {"status": "off"}
        return _preview(src, dst, what, self._cancel.is_set)

    def _stitch(self, job: dict, video: Path, job_dir: Path) -> None:
        """Stage 3. Never raises except ``Cancelled``: per-clip results stay usable."""
        stitch = job["stages"]["stitch"]
        t0 = time.time()
        try:
            info = job["video"]
            fps = float(fps_fraction(info["fps"] or 25.0))  # job.json rounds fps
            stride = int(job["options"].get("stride") or 1)
            spans = compute_timeline(job["clips"], int(info["frames"]), fps, stride)
            self._update(
                job,
                lambda j: (
                    j.update(timeline=spans),
                    stitch.update(
                        status=RUNNING, pieces_done=0, pieces_total=len(spans)
                    ),
                ),
            )

            def progress(done: int, total: int) -> None:
                stitch["pieces_done"], stitch["pieces_total"] = done, total
                self._update(job, lambda _j: None)

            stitch_full_video(video, job_dir, spans, fps, self._cancel.is_set, progress)
            total = spans[-1]["end_frame"] if spans else 0
            self._update(
                job,
                lambda j: (
                    stitch.update(status=DONE, seconds=round(time.time() - t0, 2)),
                    j.update(full_video={"frames": total, "fps": fps, "audio": False}),
                ),
            )
        except StitchCancelled:
            raise Cancelled from None
        except Exception as exc:  # noqa: BLE001 - the clips are still good
            logger.exception("stitching job %s failed", job["id"])
            (job_dir / "full.tmp.mp4").unlink(missing_ok=True)
            message = f"{type(exc).__name__}: {exc}"[:300]
            self._update(
                job,
                lambda j: (
                    stitch.update(
                        status=FAILED, error=message, seconds=round(time.time() - t0, 2)
                    ),
                    j.update(full_video=None),
                ),
            )
            return
        # Outside the try above: a cancel here must stay a cancel, not a stitch failure.
        preview = self._make_preview(
            job_dir / "full.mp4", job_dir / "full_preview.mp4", "full video"
        )
        self._update(job, lambda j: j.update(full_preview=preview))

    @staticmethod
    def _planned_frames(frame_count: int, options: dict) -> int:
        n = frame_count
        stride = max(int(options.get("stride") or 1), 1)
        n = -(-n // stride)
        cap = options.get("max_frames")
        return min(n, int(cap)) if cap else n

    def _count_clips(self, job: dict) -> None:
        def f(j: dict) -> None:
            clips = j["clips"]
            j["stages"]["track"]["clips_done"] = sum(
                c["status"] in (DONE, FAILED) for c in clips
            )
            if "calibrate" in j["stages"]:
                j["stages"]["calibrate"]["clips_done"] = sum(
                    c["status"] == DONE and c["calibration"]["status"] in (DONE, FAILED)
                    for c in clips
                )

        self._update(job, f)

    def _saved_rig(self, job: dict):
        """The rig a resumed job had already chosen, if its file is still there."""
        if job["stages"]["rig"]["status"] != DONE:
            return None
        from footy_track.inference import calibration as cb  # noqa: PLC0415

        saved = job.get("rig_choice")
        if saved:
            path = Path(saved["path"])
            return cb.RigChoice(**{**saved, "path": path}) if path.is_file() else None
        brief = job.get("rig")  # older job: find the file again
        if not brief:
            return None
        job_dir = self.jobs_dir / job["id"]
        for folder in (
            job_dir / "rig_work" / "out",
            job_dir / "rig_work_video" / "out",
            cb.RIG_DIR,
        ):
            if (folder / brief["file"]).is_file():
                return cb.RigChoice(
                    folder / brief["file"],
                    brief["source"],
                    brief["ground"],
                    brief["label_derived"],
                    brief["note"],
                )
        return None

    def _detect_clip(
        self,
        job: dict,
        clip: dict,
        job_dir: Path,
        tick: Callable[[], None] | None = None,
    ) -> Detected:
        """Detection and tracking of one clip, in this thread. ``tick`` is called after every batch."""
        if self._cancel.is_set():
            raise Cancelled
        cid = clip["id"]
        self._update(job, lambda _j: clip.update(status=RUNNING))
        handle = self.detector_factory()

        def on_frames(n: int) -> None:
            clip["frames_done"] = n  # persisted with the next state save
            if time.time() - self._last_save > 1.0:
                self._last_save = time.time()
                self._update(job, lambda _j: None)
            if tick:
                tick()

        opts = job["options"]
        config = InferenceConfig(
            max_frames=opts.get("max_frames"),
            stride=opts.get("stride") or 1,
            overlay=True,
            calibrate=bool(opts.get("calibrate")),
            ground=opts.get("ground"),
            person_only=bool(opts.get("person_only")),
        )
        return detect_video(
            job_dir / "clips" / f"{cid}.mp4",
            job_dir / "out" / cid,
            _ProgressDetector(handle.detector, self._cancel, on_frames),
            config,
            checkpoint=handle.checkpoint,
            device=handle.device,
            source_tag=handle.source_tag,
        )

    def _detect_for_kits(
        self, job: dict, clips: list[dict], job_dir: Path, tick: Callable[[], None]
    ) -> None:
        """First pass of a person-only job: detect every clip and save it, to be finished once the match's kit model
        is fitted. Clips detected before a restart are not detected again."""
        for clip in clips:
            if clip["status"] != QUEUED or clip.get("detected"):
                continue
            t0 = time.time()
            try:
                save_detected(self._detect_clip(job, clip, job_dir, tick=tick))
            except Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad clip only
                logger.exception("clip %s failed", clip["id"])
                message = f"{type(exc).__name__}: {exc}"[:300]
                self._clip_failed(job, clip, message, time.time() - t0)
                self._count_clips(job)
                continue
            done = {  # queued again, not "tracking": it waits for the other clips
                "status": QUEUED,
                "detected": True,
                "detect_seconds": round(time.time() - t0, 2),
                "phase": "waiting for kits",
            }
            self._update(job, lambda _j, c=clip, d=done: c.update(d))
            self._count_detected(job)

    def _count_detected(self, job: dict) -> None:
        """``stages.track.clips_detected``: how far the first pass of a person-only job is (also for the jobs list);
        gone once the kits are fitted."""
        n = sum(bool(c.get("detected")) for c in job["clips"])
        self._update(job, lambda j: j["stages"]["track"].update(clips_detected=n))

    def _match_kits(
        self, job: dict, job_dir: Path, tick: Callable[[], None] | None = None
    ) -> tuple:
        """``(model or None, why there is none)``: the job's one kit model, fitted from all its detected clips the
        first time and read back after a restart, so that every clip gets the same one."""
        from footy_track.identity.match_kits import MatchKitModel  # noqa: PLC0415

        path = job_dir / KIT_MODEL_FILE
        saved = job.get("kit_model")
        if saved and saved["status"] == "failed":
            return None, saved["reason"]
        if saved and path.is_file():
            return MatchKitModel.load(path), None
        if self._cancel.is_set():
            raise Cancelled
        clips = [
            (job_dir / "clips" / f"{c['id']}.mp4", job_dir / "out" / c["id"])
            for c in job["clips"]
            if c.get("detected") and c["status"] != FAILED
        ]
        trk = job["stages"]["track"]
        self._update(job, lambda _j: trk.update(phase="fitting kits"))
        model, info = fit_match_kits(
            clips, InferenceConfig(person_only=True), tick=tick
        )
        if model is not None:
            tmp = path.with_suffix(".json.tmp")
            model.save(tmp)
            os.replace(tmp, path)
        self._update(
            job,
            lambda j: (
                j.update(kit_model=info),
                trk.pop("phase", None),
                trk.pop("clips_detected", None),  # the first pass is over
            ),
        )
        return model, info.get("reason")

    def _clip_tracked(self, job: dict, task: _Task, seconds: float) -> None:
        summary, overlay = task.result["summary"], task.result["overlay"]

        def ok(j: dict) -> None:
            task.clip.update(
                status=DONE,
                phase=None,
                seconds=round(seconds, 2),
                summary=summary,
                overlay=overlay,
                preview=task.result["preview"],
                frames_done=summary["frames_processed"],
            )
            if overlay and not overlay["browser_playable"]:
                j["overlay_note"] = (
                    "ffmpeg was not available (or failed), so overlay videos "
                    "are in a format many browsers cannot play. Download them "
                    "and play them locally."
                )

        self._update(job, ok)

    def _clip_calibrated(self, job: dict, task: _Task) -> None:
        d, result = task.clip["calibration"], task.result
        summary = result["summary"]
        calibration = summary.get("calibration") or {}
        failed = calibration.get("status") == "failed"

        def ok(j: dict) -> None:
            # the first clip with two kits names the teams for the rest of the job
            if summary.get("teams"):
                j.setdefault("team_reference", summary["teams"])
            task.clip.update(
                summary=summary,
                overlay=result["overlay"] or task.clip["overlay"],
                preview=result["preview"] or task.clip.get("preview"),
            )
            d.update(
                status=FAILED if failed else DONE,
                error="; ".join(calibration.get("reasons") or []) if failed else None,
                seconds=round(result["seconds"], 2),
            )

        self._update(job, ok)

    def _process_clips(self, job: dict, job_dir: Path) -> None:  # noqa: C901, PLR0912, PLR0915
        """Stages 2 and 3: track every clip, then (with ``calibrate``) calibrate every tracked one.

        Detection runs here, one clip at a time (one GPU), at most one clip ahead of its overlay. Calibrations take up
        to ``self.workers`` processes and overlap with tracking; with one worker they run in this thread after all of
        it. Team names must not depend on which clip finishes first: a clip started before the job has a team
        reference gets its teams here, after every earlier clip is finished, so the result is that of a serial run.
        """
        clips = job["clips"]
        calibrating = bool(job["options"].get("calibrate"))
        parallel = self.workers > 1
        trk, cal = job["stages"]["track"], job["stages"].get("calibrate")
        local = {"is_cancelled": self._cancel.is_set}
        renders: list[_Task] = []  # waiting
        calibrations: list[_Task] = []  # waiting
        running: list[_Task] = []
        held: dict[int, _Task] = {}  # calibrated, waiting for the earlier clips
        rig_box: dict = {}  # "rig" or "error", once chosen
        rig_thread: threading.Thread | None = None
        detected_all = [trk["status"] == DONE]
        person_only = bool(job["options"].get("person_only"))
        kits: tuple | None = None
        started: dict[str, float] = {}

        def settled(i: int) -> bool:
            c = clips[i]
            return c["status"] == FAILED or (
                c["status"] == DONE and c["calibration"]["status"] in (DONE, FAILED)
            )

        def choose_rig() -> None:
            try:
                rig_box["rig"] = self._saved_rig(job) or self._choose_rig(
                    job, clips, job_dir / "clips", job_dir
                )
            except Exception as exc:  # noqa: BLE001 - Cancelled; re-raised by pump
                rig_box["error"] = exc

        def commit(t: _Task) -> None:
            d = t.result["summary"]
            if (
                t.reference is None
                and d["config"]["calibrate"]
                and d["frames_processed"]
            ):
                out_dir = job_dir / "out" / t.clip["id"]
                d["teams"] = assign_teams(
                    job_dir / "clips" / f"{t.clip['id']}.mp4",
                    out_dir,
                    job.get("team_reference"),
                )
                _write_summary(out_dir, d)
            self._clip_calibrated(job, t)
            self._count_clips(job)

        def release() -> None:
            while held:
                first = next(
                    i for i in range(len(clips)) if i in held or not settled(i)
                )
                if first not in held:
                    return
                commit(held.pop(first))

        def failed(t: _Task, message: str) -> None:
            logger.error("clip %s failed: %s", t.clip["id"], message)
            if t.render:
                self._clip_failed(job, t.clip, message, t.seconds)
            else:
                self._update(
                    job,
                    lambda _j: t.clip["calibration"].update(
                        status=FAILED, error=message
                    ),
                )
            self._count_clips(job)

        def receive(t: _Task, kind: str, value) -> None:
            running.remove(t)
            if kind == "ok":
                t.result = value
                if t.render:
                    self._clip_tracked(job, t, t.seconds + value["seconds"])
                    self._count_clips(job)
                    if calibrating:
                        calibrations.append(_Task(t.index, t.clip, render=False))
                elif t.reference is None:
                    held[t.index] = t
                else:
                    commit(t)
            elif kind == DIED:
                t.deaths += 1
                # SIGTERM is someone stopping the server, not the clip's fault: keep it
                # unsettled, so that a restart picks it up
                if t.deaths < (5 if value == -signal.SIGTERM else 2):
                    logger.warning("clip %s: worker died (%s)", t.clip["id"], value)
                    (renders if t.render else calibrations).insert(0, t)
                else:
                    failed(t, f"the worker process died (exit code {value})")
            else:
                failed(t, value)

        def start(t: _Task) -> None:
            video = job_dir / "clips" / f"{t.clip['id']}.mp4"
            out_dir = job_dir / "out" / t.clip["id"]
            if t.render:
                target, args = render_clip, (t.detected, self.preview, kits)
            else:
                t.reference = job.get("team_reference")
                started.setdefault("calibrate", time.time())
                self._update(
                    job,
                    lambda _j: (
                        cal.update(status=RUNNING),
                        t.clip["calibration"].update(status=RUNNING),
                    ),
                )
                target = calibrate_tracked_clip
                args = (
                    video,
                    out_dir,
                    rig_box["rig"],
                    t.reference,
                    t.reference is not None,
                    self.preview,
                )
            running.append(t)
            try:
                t.handle = self.tasks.start(target, args, **local)
            except (Cancelled, StitchCancelled):
                raise Cancelled from None
            except OSError as exc:  # could not start a process
                running.remove(t)
                failed(t, f"{type(exc).__name__}: {exc}"[:300])

        def pump() -> None:
            """Record what finished and fill free slots. Never waits for a process."""
            while True:
                if self._cancel.is_set():
                    raise Cancelled
                if "error" in rig_box:
                    raise rig_box["error"]
                for t in list(running):
                    if t.handle is not None and (message := t.handle.poll()):
                        receive(t, *message)
                release()
                # one overlay at a time beside the calibrations, so results show early
                if renders and not any(t.render for t in running):
                    start(renders.pop(0))
                elif (
                    calibrations
                    and "rig" in rig_box
                    and (parallel or detected_all[0])
                    and sum(not t.render for t in running) < self.workers
                ):
                    calibrations.sort(key=lambda t: t.index)
                    start(calibrations.pop(0))
                else:
                    return

        def wait() -> None:
            if parallel and running:
                self.tasks.wait([t.handle for t in running], 0.5)
            else:
                time.sleep(0.05)  # the rig search is still running
            pump()

        def start_rig() -> None:
            nonlocal rig_thread
            if parallel:  # beside tracking, so it does not delay the first results
                rig_thread = threading.Thread(target=choose_rig, daemon=True)
                rig_thread.start()
            else:
                choose_rig()

        try:
            if calibrating:  # resumed: clips tracked earlier, not yet calibrated
                calibrations += [
                    _Task(i, c, render=False)
                    for i, c in enumerate(clips)
                    if c["status"] == DONE and c["calibration"]["status"] == QUEUED
                ]
            if not detected_all[0]:
                t_track = time.time()
                self._update(job, lambda _j: trk.update(status=RUNNING))
                if calibrating and parallel:
                    start_rig()
                self._count_clips(job)
                # finished before a restart: not queued
                todo = [(i, c) for i, c in enumerate(clips) if c["status"] == QUEUED]
                if person_only and todo:
                    self._detect_for_kits(job, clips, job_dir, tick=pump)
                    kits = self._match_kits(job, job_dir, tick=pump)
                for index, clip in todo:
                    if clip["status"] == FAILED:  # in the first pass
                        continue
                    while renders:
                        wait()
                    t0 = time.time()
                    try:
                        if person_only:
                            self._update(
                                job, lambda _j, c=clip: c.update(status=RUNNING)
                            )
                            detected = load_detected(
                                job_dir / "clips" / f"{clip['id']}.mp4",
                                job_dir / "out" / clip["id"],
                            )
                        else:
                            detected = self._detect_clip(job, clip, job_dir, tick=pump)
                    except Cancelled:
                        raise
                    except Exception as exc:  # noqa: BLE001 - one bad clip only
                        logger.exception("clip %s failed", clip["id"])
                        message = f"{type(exc).__name__}: {exc}"[:300]
                        self._clip_failed(job, clip, message, time.time() - t0)
                        self._count_clips(job)
                        continue
                    self._update(job, lambda _j, c=clip: c.update(phase="rendering"))
                    task = _Task(index, clip, render=True, detected=detected)
                    task.seconds = time.time() - t0 + clip.get("detect_seconds", 0)
                    renders.append(task)
                    pump()
                while renders or any(t.render for t in running):
                    wait()
                ok = sum(c["status"] == DONE for c in clips)

                def tracked(j: dict) -> None:
                    trk.update(
                        status=DONE if ok else FAILED,
                        seconds=round(time.time() - t_track, 2),
                    )
                    if cal is not None:
                        cal["clips_total"] = ok

                self._update(job, tracked)
                detected_all[0] = True
            # already done when a restart only interrupted the stitching
            if (
                calibrating
                and cal["status"] != DONE
                and any(c["status"] == DONE for c in clips)
            ):
                if "rig" not in rig_box and rig_thread is None:
                    choose_rig()
                pump()
                while running or calibrations or held:
                    wait()
                done = [
                    c["calibration"]["status"] for c in clips if c["status"] == DONE
                ]
                self._update(
                    job,
                    lambda _j: cal.update(
                        status=DONE if DONE in done else FAILED,
                        seconds=round(
                            time.time() - started.get("calibrate", time.time()), 2
                        ),
                    ),
                )
        finally:
            for t in running:
                if t.handle is not None:
                    t.handle.kill()
            if rig_thread is not None:
                if rig_thread.is_alive() and sys.exc_info()[0] is not None:
                    self._cancel.set()  # stop the search of a job that is failing
                rig_thread.join()

    def _clip_failed(self, job: dict, clip: dict, message: str, seconds: float) -> None:
        self._update(
            job,
            lambda _j: clip.update(
                status=FAILED, error=message, phase=None, seconds=round(seconds, 2)
            ),
        )


def jobs_dir_from_env() -> Path:
    return Path(os.environ.get("FOOTY_INFERENCE_JOBS_DIR", "runs/web"))
