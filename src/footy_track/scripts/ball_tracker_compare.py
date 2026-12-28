"""Replay ball trackers over the saved detections of whole inference runs (todo T-54).

    # where the runs are (reads video headers for the frame size)
    python -m footy_track.scripts.ball_tracker_compare extract --out <data> --job <runs/web/ID> ... --mined <dir> ...
    # anywhere, CPU only
    python -m footy_track.scripts.ball_tracker_compare run --data <data> --gt <marks dir> ... \\
        --config online --config online:max_missed=25,despike_s=1.5 [--split train] [--json out.json]

``--job`` is a web inference job (``job.json``, ``clips/cNNN.mp4``, ``out/cNNN/``); ``--mined`` a folder of
``clips/<clip>.mp4`` and ``out/<clip>/`` named after its match. A ``--config`` is ``tracker[:key=value,...]``.
``foot_penalty`` (viterbi only) is given the players of the clip; ``despike_s`` (any tracker) drops short
excursions from the finished track (``ball_trackers/despike.py``). Tune with ``--split train`` only.
Human marks are only read. See ``docs/ball-tracking-eval.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from footy_track import splits
from footy_track.ball_eval import detection_replay as dr
from footy_track.ball_eval import path_flags as pf
from footy_track.ball_eval import tracker_compare as tc
from footy_track.ball_trackers.despike import drop_excursions
from footy_track.ball_trackers.factory import make_ball_tracker


def _frame_size(video: Path) -> tuple[int, int]:
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(str(video))
    size = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    if not all(size):
        raise FileNotFoundError(f"Cannot open video: {video}")
    return size


def extract(out: Path, jobs: list[Path], mined: list[Path]) -> None:
    sources: list[tuple[str, str, Path, Path]] = []  # match, clip, run dir, video
    for job in jobs:
        match = json.loads((job / "job.json").read_text())["name"]
        for d in sorted((job / "out").iterdir()):
            clip = f"{match}_seg{d.name.removeprefix('c')}"
            sources.append((match, clip, d, job / "clips" / f"{d.name}.mp4"))
    for root in mined:
        for d in sorted((root / "out").iterdir()):
            sources.append((root.name, d.name, d, root / "clips" / f"{d.name}.mp4"))
    done = 0
    for match, clip, run_dir, video in sources:
        if not (run_dir / "summary.json").exists():
            print(f"skip {clip}: no summary.json")
            continue
        (out / match).mkdir(parents=True, exist_ok=True)
        tc.extract_clip(run_dir, out / match, clip, _frame_size(video))
        done += 1
    print(f"extracted {done} clips to {out}")


def detect(clips: Path, out: Path, weights: Path | None, imgsz: int | None = None) -> None:
    """Detect and track every clip of ``clips`` (GPU) and keep the replay data, one folder per match."""
    import tempfile  # noqa: PLC0415

    from footy_track.clip_id import canonical_clip_id  # noqa: PLC0415
    from footy_track.detectors.ultralytics import (  # noqa: PLC0415
        CURRENT_BEST_DETECTOR_CHECKPOINT,
        UltralyticsObjectDetector,
    )
    from footy_track.inference.pipeline import (  # noqa: PLC0415
        InferenceConfig,
        detect_video,
        select_device,
    )
    from footy_track.utils import get_project_root  # noqa: PLC0415

    weights = weights or get_project_root() / CURRENT_BEST_DETECTOR_CHECKPOINT
    config = InferenceConfig()
    device = select_device()
    detector = UltralyticsObjectDetector(
        model_uri=str(weights),
        min_confidence=config.detect_conf,
        imgsz=imgsz or config.imgsz,
        use_model_names=True,
        device=device,
    )
    for video in sorted(clips.glob("*.mp4")):
        clip = canonical_clip_id(video.stem)
        match = clip.rsplit("_", 1)[0]
        (out / match).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            done = detect_video(video, Path(tmp), detector, config, device=device)
            summary = {
                "video_fps": done.fps,
                "frames_processed": len(done.ball),
                "config": {},
            }
            (Path(tmp) / "summary.json").write_text(json.dumps(summary))
            tc.extract_clip(Path(tmp), out / match, clip, _frame_size(video))


def _grey_frames(video: Path, wanted: set[int]) -> dict:
    """``{frame: small grey image}``, decoded in order (seeking is not exact)."""
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(str(video))
    out, i = {}, 0
    while wanted and i <= max(wanted) and cap.grab():
        if i in wanted:
            frame = cap.retrieve()[1]
            out[i] = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180)
            ).astype("float32")
        i += 1
    cap.release()
    return out


def check_frames(gts: dict, marked: Path, replayed: Path) -> bool:
    """Is frame N of a marked clip the frame N that was replayed? Compares pixels at every marked frame with the
    replayed frames N-1, N, N+1. ``replayed`` holds ``<clip>.mp4`` (links are fine)."""
    total = same = best = 0
    bad: list[str] = []
    for clip, gt in sorted(gts.items()):
        frames = set(gt.marks[dr.HUMAN]) | gt.no_ball
        a, b = marked / f"{clip}.mp4", replayed / f"{clip}.mp4"
        if not (frames and a.exists() and b.exists()):
            continue
        ours = _grey_frames(a, set(frames))
        theirs = _grey_frames(
            b, {g for f in frames for g in (f - 1, f, f + 1) if g >= 0}
        )
        for f, img in ours.items():
            diffs = {
                k: float(abs(img - theirs[f + k]).mean())
                for k in (-1, 0, 1)
                if f + k in theirs
            }
            total += 1
            if diffs.get(0, 255.0) < 3.0:
                same += 1
                best += diffs[0] <= min(diffs.values()) + 0.2
            else:
                bad.append(f"{clip}:{f} {diffs}")
    print(f"marked frames checked {total}; same picture {same}; of those no neighbour is closer {best}")
    print("\n".join(bad[:20]))
    return total > 0 and same == total


def parse_config(text: str) -> tuple[str, dict[str, float]]:
    kind, _, rest = text.partition(":")
    params = dict(kv.split("=", 1) for kv in rest.split(",") if kv)
    return kind, {k: float(v) for k, v in params.items()}


def tracker_fn(text: str):
    kind, params = parse_config(text)
    despike_s = params.pop("despike_s", 0)

    def track(cache: dr.CandidateCache, players: dict):
        tracker = make_ball_tracker(kind, cache.frame_size, **params)
        if params.get("foot_penalty"):
            tracker.set_players({f: list(b.values()) for f, b in players.items()})
        points = dr.replay(tracker, cache)
        if despike_s:
            points = drop_excursions(
                points, cache.frame_size, cache.meta["fps"], max_len_s=despike_s
            )
        return points

    return track


def load_marks(dirs: list[Path]) -> dict[str, dr.ClipGT]:
    """Marks of several folders. The blind panel's repeat clips (``__b``) are left out: same frames again."""
    out: dict[str, dr.ClipGT] = {}
    for d in dirs:
        for clip, gt in dr.load_gt(d).items():
            if clip.endswith("__b"):
                continue
            have = out.setdefault(clip, dr.ClipGT(clip))
            for f, cs in gt.marks[dr.HUMAN].items():
                have.marks[dr.HUMAN].setdefault(f, []).extend(cs)
            have.no_ball |= gt.no_ball
            have.not_broadcast |= gt.not_broadcast
    return out


def run(
    data: Path, gts: dict, configs: list[str], radius: float, split: str | None = None
) -> dict:
    """``{config: {match: [ClipResult]}}``; one clip in memory at a time."""
    results: dict[str, dict[str, list[tc.ClipResult]]] = {c: {} for c in configs}
    trackers = {c: tracker_fn(c) for c in configs}
    for match, path in tc.clip_paths(data):
        if split and splits.split_of_name(path.stem) != split:
            continue
        cache = dr.read_cache(path)
        players = pf.load_players(tc.players_of(path))
        for config, track in trackers.items():
            res = tc.run_clip(
                match, cache, players, track, gts.get(cache.clip), (radius,)
            )
            results[config].setdefault(match, []).append(res)
    return results


def report(results: dict, radius: float) -> tuple[str, dict]:
    rows, out = [], {}
    matches = sorted(next(iter(results.values())))
    for match in [*matches, "ALL"]:
        for config, by_match in results.items():
            clips = (
                [r for rs in by_match.values() for r in rs]
                if match == "ALL"
                else by_match[match]
            )
            s = tc.summarise(clips, radius)
            rows.append((match, config, s))
            out.setdefault(config, {})[match] = s
    return tc.table(rows), out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--job", type=Path, action="append", default=[])
    e.add_argument("--mined", type=Path, action="append", default=[])
    d = sub.add_parser("detect")
    d.add_argument("--clips", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--weights", type=Path)
    d.add_argument("--imgsz", type=int, help="default: what inference uses")
    c = sub.add_parser("check-frames")
    c.add_argument("--gt", type=Path, action="append", required=True)
    c.add_argument("--marked-clips", type=Path, required=True)
    c.add_argument("--replayed-clips", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--gt", type=Path, action="append", default=[])
    r.add_argument("--config", action="append", required=True)
    r.add_argument("--split", help="only clips of this split of match_splits.json")
    r.add_argument("--radius", type=float, default=25.0)
    r.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "extract":
        extract(args.out, args.job, args.mined)
        return 0
    if args.cmd == "detect":
        detect(args.clips, args.out, args.weights, args.imgsz)
        return 0
    if args.cmd == "check-frames":
        ok = check_frames(
            load_marks(args.gt), args.marked_clips, args.replayed_clips
        )
        return 0 if ok else 1
    marks = load_marks(args.gt)
    results = run(args.data, marks, args.config, args.radius, args.split)
    text, numbers = report(results, args.radius)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(numbers, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
