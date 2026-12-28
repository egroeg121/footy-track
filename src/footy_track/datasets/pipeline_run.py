"""Run the served pipeline over the held-out segments the ``pipeline`` model is scored on, and store it.

``inference.pipeline.run_inference`` (detector + ball tracker + ``LapTracker``, default config) is run
over every frame of every clip that holds an eval-panel item or a track ground-truth item of a ``tracking``
version. Outputs are kept per detector weights and per pipeline config::

    <out>/<weights sha12>/<config hash 8>/<canonical clip>/
        detections.jsonl tracklets.jsonl ball_track.jsonl summary.json   (run_inference's own files)
        run.json                                                         (written last: the clip is done)

The config hash covers the :class:`~footy_track.inference.pipeline.InferenceConfig` values that shape the output and
the code of the modules in :data:`CODE_FILES`, so a tracker or threshold change is a new model version
(:func:`model_version`) and old outputs are never reused for it.

Detector outputs. With ``--dets`` (the ``dets/`` of :mod:`footy_track.datasets.detector_run` for the same weights)
``run_inference`` is fed the stored detections instead of running the model again: the detector pass is identical
(same size, floor, NMS), so a pipeline change needs no GPU. Without usable stored detections the weights are run; the
nightly pass is at 1280 px and the pipeline at 1920, so its ``dets/`` are not usable today (docs/todo.md T-91).

    python -m footy_track.datasets.pipeline_run plan --version N
    python -m footy_track.datasets.pipeline_run run --version N --weights best.pt --out DIR [--dets DIR] [--videos DIR]
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from footy_track.datasets import detector_run as dr
from footy_track.datasets.detector_eval import ClipDetections
from footy_track.datasets.snapshot import DatasetVersion, load_version
from footy_track.inference.pipeline import InferenceConfig, run_inference
from footy_track.schema import FrameDetections, ObjectDetection
from footy_track.splits import EVAL_HELDOUT

RUN_FILE = "run.json"
#: modules (under ``footy_track``) whose code decides what the pipeline outputs from given detections
CODE_FILES = (
    "inference/pipeline.py",
    "scripts/track_detections.py",
    "trackers/lap.py",
    "trackers/base.py",
    "ball_trackers/detection_tracker.py",
    "ball_trackers/bidirectional.py",
    "ball_trackers/viterbi.py",
    "ball_trackers/consensus.py",
    "ball_trackers/factory.py",
)
#: config values that never change the outputs of a whole-clip run
_NOT_HASHED = ("overlay", "batch_size", "start", "max_frames", "stride")


def default_config() -> InferenceConfig:
    """The pipeline as served: every default of ``run_inference``."""
    return InferenceConfig()


def code_fingerprint(files: tuple[str, ...] = CODE_FILES) -> str:
    """sha256 over the syntax trees of ``files``: comments and layout do not count, code does."""
    package = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for name in files:
        h.update(name.encode())
        h.update(ast.dump(ast.parse((package / name).read_text())).encode())
    return h.hexdigest()


def config_hash(config: InferenceConfig | None = None, fingerprint: str | None = None) -> str:
    values = {k: v for k, v in asdict(config or default_config()).items() if k not in _NOT_HASHED}
    doc = {"config": values, "code": fingerprint or code_fingerprint()}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:8]


def model_version(weights_sha256: str, config: InferenceConfig | None = None) -> str:
    """``eval_result.model_version`` of the ``pipeline`` model."""
    return f"{weights_sha256[:12]}-{config_hash(config)}"


def run_dir(root: Path, weights_sha256: str, config: InferenceConfig | None = None) -> Path:
    return Path(root) / weights_sha256[:12] / config_hash(config)


# --------------------------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------------------------
def pipeline_clips(dv: DatasetVersion) -> dict[str, set[str]]:
    """``{canonical clip: {game_id}}`` of the held-out clips the pipeline is scored on: panel and track-GT items."""
    out: dict[str, set[str]] = {}
    for r in dv.select(EVAL_HELDOUT, panel="include"):
        payload = json.loads(r["payload"])
        if "panel" in payload or "track" in payload:
            out.setdefault(r["clip"], set()).add(r["game_id"])
    return out


# --------------------------------------------------------------------------------------------
# stored detections as a detector
# --------------------------------------------------------------------------------------------
class ReplayDetector:
    """Serves one clip's stored detections to ``run_inference``, which feeds frames in order from frame 0.
    One instance per video."""

    def __init__(self, stored: ClipDetections) -> None:
        self.stored, self.seen = stored, 0

    def predict_frames(self, frames: list) -> list[FrameDetections]:
        out = []
        for frame in frames:
            index = self.seen
            self.seen += 1
            if not self.stored.has_frame(index):
                raise ValueError(f"{self.stored.clip}: no stored detections for frame {index} (another video?)")
            height, width = frame.shape[:2]
            labels, boxes, conf = self.stored.frame(index)
            dets = [
                ObjectDetection(label=label, confidence=float(c), x=float(b[0]), y=float(b[1]), w=float(b[2]),
                                h=float(b[3]))
                for label, b, c in zip(labels, boxes, conf, strict=True)
            ]  # fmt: skip
            out.append(FrameDetections(uri=Path(f"frame_{index}"), width=width, height=height, detections=dets))
        return out


def stored_detections(dets_dir: Path | None, clip: str, config: InferenceConfig) -> ClipDetections | None:
    """The clip's stored detections, only if they were made with this pipeline's detector settings."""
    if dets_dir is None or not (path := Path(dets_dir) / f"{clip}.npz").is_file():
        return None
    stored = ClipDetections.load(path)
    want = dr.settings(config.imgsz, config.detect_conf)
    return stored if stored.meta.get("settings") == want else None


# --------------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------------
def read_run(clip_dir: Path) -> dict | None:
    try:
        return json.loads((Path(clip_dir) / RUN_FILE).read_text())
    except (OSError, ValueError):
        return None


def _frame_size(video: Path) -> tuple[int, int]:
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {video}")
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()


def run_clip(video: Path, final: Path, clip: str, *, detector: Any, config: InferenceConfig, weights_sha256: str,
             checkpoint: str, source: str) -> int:
    """``run_inference`` on one whole clip into ``final`` (written aside, then renamed). Returns frames processed."""
    tmp = final.with_name(f".{final.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        size = _frame_size(video)
        summary = run_inference(video, tmp, detector, config, checkpoint=checkpoint, device=source)
        frames = summary["frames_processed"]
        if isinstance(detector, ReplayDetector) and frames != len(detector.stored.frames):
            raise ValueError(f"{clip}: video has {frames} frames, stored detections {len(detector.stored.frames)}")
        meta = {"clip": clip, "weights_sha256": weights_sha256, "config_hash": config_hash(config),
                "config": asdict(config), "frame_size": list(size), "frames": frames, "detections_source": source}
        (tmp / RUN_FILE).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        shutil.rmtree(final, ignore_errors=True)  # a leftover without run.json
        os.replace(tmp, final)
        return frames
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_clips(
    videos: dict[str, Path], out: Path, *, weights_sha256: str, dets_dir: Path | None = None,
    make_detector: Callable[[], Any] | None = None, config: InferenceConfig | None = None, checkpoint: str = "unknown",
    log: Callable[[str], None] = print, max_seconds: float | None = None,
) -> dict[str, Any]:
    """Run the pipeline on every clip of ``videos`` not yet done under ``out`` (resumable per clip).

    ``make_detector`` builds the real detector, only if some clip has no usable stored detections; without it such
    clips are reported as failed. One bad clip never stops the others."""
    config = config or default_config()
    target = run_dir(out, weights_sha256, config)
    target.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {"dir": str(target), "config_hash": target.name, "done": [], "skipped": [], "failed": {},
                              "replayed": 0, "frames": 0, "stopped_early": False}
    detector = None
    t0 = time.time()
    for n, (clip, video) in enumerate(sorted(videos.items()), 1):
        if read_run(target / clip):
            status["skipped"].append(clip)
            continue
        if max_seconds is not None and time.time() - t0 > max_seconds:
            status["stopped_early"] = True
            break
        try:
            stored = stored_detections(dets_dir, clip, config)
            if stored is not None:
                clip_detector, source = ReplayDetector(stored), "replay"
            elif make_detector is not None:
                detector = detector or make_detector()
                clip_detector, source = detector, "model"
            else:
                raise FileNotFoundError("no usable stored detections and no detector")
            frames = run_clip(video, target / clip, clip, detector=clip_detector, config=config,
                              weights_sha256=weights_sha256, checkpoint=checkpoint, source=source)
        except Exception as e:  # noqa: BLE001 - one bad clip is retried next time, the rest still run
            status["failed"][clip] = f"{type(e).__name__}: {e}"
            log(f"[{n}/{len(videos)}] {clip}: FAILED {status['failed'][clip]}")
            continue
        status["done"].append(clip)
        status["frames"] += frames
        status["replayed"] += source == "replay"
        log(f"[{n}/{len(videos)}] {clip}: {frames} frames ({source})")
    status["wall_seconds"] = round(time.time() - t0, 1)
    return status


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
def _videos(dv: DatasetVersion, videos_dir: Path | None) -> tuple[dict[str, Path], list[str]]:
    return dr.resolve_videos(pipeline_clips(dv), [videos_dir] if videos_dir else dr.video_dirs())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m footy_track.datasets.pipeline_run", description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None, help="datasets root (default $FOOTY_DATASETS_ROOT / $FOOTY_DATA)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--version", type=int, default=None)
        p.add_argument("--videos", type=Path, default=None, help="default: the labeller registry's clip dirs")
        if name == "run":
            p.add_argument("--weights", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--dets", type=Path, default=None, help="detector_run dets/ of the SAME weights")
            p.add_argument("--device", default=None)
            p.add_argument("--max-seconds", type=float, default=None)
    a = ap.parse_args(argv)
    dv = load_version("tracking", a.version, a.root)
    videos, missing = _videos(dv, a.videos)
    if a.cmd == "plan":
        print(json.dumps({"version": dv.version, "config_hash": config_hash(), "clips": len(videos),
                          "missing": missing}, sort_keys=True))  # fmt: skip
        return 0
    with open(a.weights, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    config = default_config()
    st = run_clips(
        videos, a.out, weights_sha256=sha, dets_dir=a.dets, config=config,
        checkpoint=str(a.weights), max_seconds=a.max_seconds, log=lambda m: print(m, flush=True),
        make_detector=lambda: dr.make_detector(a.weights, config.imgsz, config.detect_conf, a.device),
    )  # fmt: skip
    st["missing_videos"] = missing
    print("::result::" + json.dumps(st, sort_keys=True))
    return 1 if st["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
