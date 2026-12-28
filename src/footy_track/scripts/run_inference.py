"""Run the simple end-to-end inference pipeline on a video or clip.

    python -m footy_track.scripts.run_inference \
        --video data/arsenal_mancity_example_video.mp4 \
        --weights model_saves/detector/rtdetr_1920_v11/best.pt \
        --out runs/example --max-frames 300 --overlay

Writes detections.jsonl, tracklets.jsonl, ball_track.jsonl and summary.json (plus
overlay.mp4 with --overlay) to --out. With several --video (the clips of one match, in
match order) each clip gets its own folder --out/<video name>; a clip that fails is reported and left out, and the
exit code is 1.

--person-only learns one kit model per match: from all the --video given, saved as
--out/kit_model.json. For one more clip of that match, pass it back with --kit-model;
a lone clip without it is its own match, which has few officials to learn from. Formats are in
``footy_track.inference.pipeline``; usage and thresholds in docs/inference.md.

Ball defaults come from the Ball Check precision bands (0.04 at conf 0.1-0.2,
0.42 at 0.5-0.6, 0.79 at 0.6-0.7, 0.96 at 0.7-0.8, 1.0 at 0.8-0.9): a track may
only START on a candidate that is usually right (--ball-start-conf 0.6), and a
candidate of --ball-jump-conf 0.8 or more is believed even outside the gate.
These thresholds configure --ball-tracker online only; the default, consensus, has
its own, and giving a --ball-* threshold with it is an error.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

from footy_track.ball_trackers.factory import TRACKER_KINDS
from footy_track.detectors.ultralytics import (
    CURRENT_BEST_DETECTOR_CHECKPOINT,
    UltralyticsObjectDetector,
)
from footy_track.identity.match_kits import MatchKitModel
from footy_track.inference.pipeline import (
    Detected,
    InferenceConfig,
    apply_kit_roles,
    detect_video,
    finish_video,
    fit_match_kits,
    load_detected,
    save_detected,
    select_device,
)
from footy_track.utils import get_project_root

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    d = InferenceConfig()
    ap.add_argument(
        "--video",
        type=Path,
        nargs="+",
        required=True,
        help="one clip, or the clips of one match in match order",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--weights",
        type=Path,
        default=get_project_root() / CURRENT_BEST_DETECTOR_CHECKPOINT,
        help="detector checkpoint (not in git)",
    )
    ap.add_argument("--device", default=None, help="default: cuda, then mps, then cpu")
    ap.add_argument("--imgsz", type=int, default=d.imgsz)
    ap.add_argument("--detect-conf", type=float, default=d.detect_conf)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--start", type=int, default=d.start, help="first frame index")
    ap.add_argument("--max-frames", type=int, default=None, help="frames to process")
    ap.add_argument(
        "--stride", type=int, default=d.stride, help="process every Nth frame"
    )
    ap.add_argument("--overlay", action="store_true", help="also write overlay.mp4")
    ap.add_argument("--player-conf", type=float, default=d.player_conf)
    ap.add_argument(
        "--person-only",
        action="store_true",
        help="track one 'person' class, then decide player/referee/goalkeeper from kit colour (identity/kit_roles.py)",
    )
    ap.add_argument(
        "--kit-model",
        type=Path,
        default=None,
        help="with --person-only: the saved kit model of this match (default: fit one from --video)",
    )
    ap.add_argument("--track-iou", type=float, default=d.track_iou)
    ap.add_argument("--track-max-age", type=int, default=d.track_max_age)
    ap.add_argument("--ball-start-conf", type=float, default=d.ball_start_conf)
    ap.add_argument("--ball-jump-conf", type=float, default=d.ball_jump_conf)
    ap.add_argument("--ball-base-radius-px", type=float, default=d.ball_base_radius_px)
    ap.add_argument("--ball-growth-px", type=float, default=d.ball_growth_px)
    ap.add_argument("--ball-max-missed", type=int, default=d.ball_max_missed)
    ap.add_argument(
        "--calibrate",
        action="store_true",
        help="also calibrate the camera (PTZ temporal solver) and project players, referees and "
        "the ball onto the pitch (writes calibration.json, pitch_positions.jsonl, ...)",
    )
    ap.add_argument(
        "--ground",
        default=None,
        help="ground with a camera rig (emirates, vitality), or 'auto' to take it from the video name; "
        "unknown ground = generic prior, flagged low confidence",
    )
    ap.add_argument(
        "--no-estimate-rig",
        action="store_true",
        help="with no known ground, use the generic prior instead of fitting the rig from the video",
    )
    ap.add_argument(
        "--rig-json",
        type=Path,
        default=None,
        help="explicit rig file (overrides --ground)",
    )
    ap.add_argument(
        "--calibration-recover",
        action="store_true",
        help="run the slow weak-segment recovery pass of the solver too",
    )
    ap.add_argument(
        "--ball-tracker",
        choices=TRACKER_KINDS,
        default=d.ball_tracker,
        help="consensus (default), bidirectional and viterbi see the whole clip; online is the streaming one",
    )
    args = ap.parse_args(argv)

    if not args.weights.exists():
        ap.error(f"weights not found: {args.weights} (pass --weights)")
    if args.stride < 1:
        ap.error("--stride must be >= 1")
    online_only = (
        "ball_start_conf", "ball_jump_conf", "ball_base_radius_px", "ball_growth_px", "ball_max_missed"
    )  # fmt: skip
    if args.ball_tracker != "online" and any(getattr(args, k) != getattr(d, k) for k in online_only):
        ap.error("the --ball-* thresholds configure --ball-tracker online only")
    if args.kit_model and not args.person_only:
        ap.error("--kit-model needs --person-only")
    if len({v.stem for v in args.video}) != len(args.video):
        ap.error("--video names must differ: each gets the folder --out/<name>")
    kit_model = None
    if args.kit_model:
        try:
            kit_model = MatchKitModel.load(args.kit_model)
        except (OSError, ValueError, KeyError) as exc:
            ap.error(f"cannot read the kit model {args.kit_model}: {exc}")

    device = args.device or select_device()
    detector = UltralyticsObjectDetector(
        model_uri=str(args.weights),
        min_confidence=args.detect_conf,
        imgsz=args.imgsz,
        use_model_names=True,
        device=device,
    )
    config = InferenceConfig(
        start=args.start,
        max_frames=args.max_frames,
        stride=args.stride,
        batch_size=args.batch_size,
        imgsz=args.imgsz,
        detect_conf=args.detect_conf,
        player_conf=args.player_conf,
        person_only=args.person_only,
        track_iou=args.track_iou,
        track_max_age=args.track_max_age,
        ball_start_conf=args.ball_start_conf,
        ball_jump_conf=args.ball_jump_conf,
        ball_base_radius_px=args.ball_base_radius_px,
        ball_growth_px=args.ball_growth_px,
        ball_max_missed=args.ball_max_missed,
        ball_tracker=args.ball_tracker,
        overlay=args.overlay,
        calibrate=args.calibrate,
        estimate_rig=not args.no_estimate_rig,
        ground=args.ground,
        rig_json=str(args.rig_json) if args.rig_json else None,
        calibration_recover=args.calibration_recover,
    )
    source_tag = "rtdetr" if "rtdetr" in str(args.weights).lower() else "yolo"
    outs = (
        [args.out] if len(args.video) == 1 else [args.out / v.stem for v in args.video]
    )
    failed = _process(args, detector, config, outs, kit_model, device, source_tag)
    if failed:
        print(
            f"failed clips ({len(failed)} of {len(args.video)}): "
            + ", ".join(str(v) for v in failed),
            file=sys.stderr,
        )
    return 1 if failed else 0


def _process(args, detector, config, outs, kit_model, device, source_tag) -> list[Path]:
    """Run every clip, holding one in memory at a time, and return those that failed. A lone clip's error is raised.

    With ``--person-only`` every clip is detected (and saved) before any is finished: the match's kit model needs
    them all."""
    lone = len(args.video) == 1
    clips = list(zip(args.video, outs, strict=True))
    failed: list[Path] = []
    kept: dict[Path, Detected] = {}  # a lone clip is not written and read back
    team_reference = None

    def attempt(video: Path, step: Callable[[], None]) -> bool:
        if lone:
            step()
            return True
        try:
            step()
        except Exception as exc:  # noqa: BLE001 - the other clips still count
            logger.exception("clip %s failed", video)
            print(f"FAILED {video}: {type(exc).__name__}: {exc}", file=sys.stderr)
            failed.append(video)
            return False
        return True

    def detect(video: Path, out: Path) -> Detected:
        return detect_video(
            video,
            out,
            detector,
            config,
            checkpoint=str(args.weights),
            device=device,
            source_tag=source_tag,
        )

    def finish(detected: Detected) -> None:
        nonlocal team_reference
        summary = finish_video(detected, team_reference=team_reference)
        team_reference = team_reference or summary.get("teams")
        _report(summary, detected.out_dir)

    if not args.person_only:
        for video, out in clips:
            attempt(video, lambda v=video, o=out: finish(detect(v, o)))
        return failed

    def first_pass(video: Path, out: Path) -> None:
        if lone:
            kept[out] = detect(video, out)
        else:
            save_detected(detect(video, out))

    detected = [
        (video, out)
        for video, out in clips
        if attempt(video, lambda v=video, o=out: first_pass(v, o))
    ]
    failure = None
    if kit_model is None and detected:
        kit_model, info = fit_match_kits(detected, config)
        failure = info.get("reason")
        if kit_model is not None:
            kit_model.save(args.out / "kit_model.json")
        print(json.dumps({"kit_model": info}, indent=2))

    def second_pass(video: Path, out: Path) -> None:
        clip = kept.pop(out, None) or load_detected(video, out)
        apply_kit_roles(clip, kit_model, failure)
        finish(clip)

    for video, out in detected:
        attempt(video, lambda v=video, o=out: second_pass(v, o))
    return failed


def _report(summary: dict, out: Path) -> None:
    keys = ("frames_processed", "detect_fps", "players", "ball", "pitch", "kit_roles")
    brief = {k: summary[k] for k in keys if k in summary}
    if summary.get("calibration"):
        brief["calibration"] = {
            k: summary["calibration"].get(k)
            for k in ("status", "confidence", "reasons")
        }
    print(json.dumps(brief, indent=2))
    print(f"  -> {out}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
