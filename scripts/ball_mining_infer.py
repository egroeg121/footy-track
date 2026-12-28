"""Detect and ball-track many clips for ball mining (T-55): no calibration, no overlay.

Runs on the GPU box with the inference checkout on the path, one model load for all clips:

    PYTHONPATH=~/footy-track-infer/src python ball_mining_infer.py --root ~/ball_mining --weights .../best.pt

Reads ``<root>/<match>/clips/*.mp4`` and writes ``<root>/<match>/out/<clip stem>/``. A clip is written to a
``.tmp`` folder and renamed when complete, so a re-run skips finished clips. The GPU may be shared, so an
out-of-memory error retries the clip with half the batch, then waits.
"""

import argparse
import shutil
import time
import traceback
from pathlib import Path

import torch

from footy_track.detectors.ultralytics import UltralyticsObjectDetector
from footy_track.inference.pipeline import InferenceConfig, run_inference


def is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many clips")
    args = ap.parse_args()

    detector = UltralyticsObjectDetector(
        model_uri=str(args.weights),
        min_confidence=0.1,
        imgsz=1280,
        use_model_names=True,
        device="cuda",
    )
    clips = sorted(args.root.glob("*/clips/*.mp4"))[: args.limit]
    failed = []
    for i, clip in enumerate(clips, 1):
        out = clip.parent.parent / "out" / clip.stem
        if (out / "summary.json").exists():
            continue
        tmp = out.with_name(out.name + ".tmp")
        batch = args.batch_size
        for attempt in range(8):
            shutil.rmtree(tmp, ignore_errors=True)
            try:
                summary = run_inference(
                    clip,
                    tmp,
                    detector,
                    # pinned to what its finished clips were made with: a re-run skips those, and one tree must not mix settings
                    InferenceConfig(batch_size=batch, imgsz=1280, detect_conf=0.1, ball_tracker="online"),
                    checkpoint=str(args.weights),
                    device="cuda",
                )
                tmp.rename(out)
                print(
                    f"[{i}/{len(clips)}] {clip.stem}: {summary['frames_processed']}/{summary['video_frames']} "
                    f"frames, {summary['detect_fps']} fps, batch {batch}",
                    flush=True,
                )
                break
            except Exception as exc:  # noqa: BLE001 - one bad clip must not stop the batch
                traceback.print_exc()
                if not is_oom(exc) or attempt == 7:
                    failed.append(clip.stem)
                    break
                torch.cuda.empty_cache()
                if batch > 1:
                    batch //= 2
                else:
                    time.sleep(60)
    print(f"done: {len(clips)} clips, {len(failed)} failed {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
