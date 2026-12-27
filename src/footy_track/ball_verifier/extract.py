"""GPU stage: detector candidates, camera motion and training crops for the manifest clips."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from footy_track.ball_eval.detection_replay import CandidateCache, write_cache
from footy_track.ball_trackers.detection_tracker import BallCandidate
from footy_track.ball_verifier.data import candidate_label
from footy_track.ball_verifier.video import (
    OFFSETS,
    WIDTH,
    camera_steps,
    read_frames,
    stack,
)

DETECT_CONF = 0.02
TOP_K = 16
BALL_CLASSES = ("in_play_ball", "ball", "out_of_play_ball")


def detect(model, frames: dict[int, np.ndarray], imgsz: int, device: str):
    """``[(frame, [BallCandidate])]`` with every ball box at ``DETECT_CONF`` or more."""
    classes = [i for i, n in model.names.items() if n in BALL_CLASSES]
    keys = sorted(frames)
    out = []
    for i in range(0, len(keys), 8):
        chunk = keys[i : i + 8]
        res = model.predict(
            [frames[k] for k in chunk], imgsz=imgsz, conf=DETECT_CONF, classes=classes,
            device=device, half=device != "cpu", verbose=False,
        )  # fmt: skip
        for k, r in zip(chunk, res, strict=True):
            boxes = r.boxes.xyxyn.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            order = np.argsort(-conf)[:TOP_K]
            out.append(
                (
                    k,
                    [
                        BallCandidate(
                            float(x1),
                            float(y1),
                            float(x2 - x1),
                            float(y2 - y1),
                            float(conf[j]),
                        )
                        for j in order
                        for x1, y1, x2, y2 in [boxes[j]]
                    ],
                )
            )
    return out


def save_steps(path: Path, steps: dict[int, np.ndarray]) -> None:
    keys = sorted(steps)
    np.savez_compressed(
        path,
        t=np.array(keys),
        m=np.stack([steps[k] for k in keys]) if keys else np.zeros((0, 3, 3)),
    )


def load_steps(path: Path) -> dict[int, np.ndarray]:
    with np.load(path) as z:
        return {int(t): m for t, m in zip(z["t"], z["m"], strict=True)}


def wanted_frames(entry: dict) -> set[int]:
    pad = max(OFFSETS)
    return {f for a, b in entry["ranges"] for f in range(max(0, a - pad), b + pad + 1)}


def labelled_crops(entry: dict, cache: CandidateCache, frames, steps):
    """Crop stacks of the labelled candidates, plus one at the mark where the detector missed."""
    w, h = cache.frame_size
    cands = dict(cache.frames)
    crops, y, where = [], [], []
    for key, lab in entry["frames"].items():
        f = int(key)
        if f not in frames:
            continue
        fh, fw = frames[f].shape[:2]
        found = False
        for i, c in enumerate(cands.get(f, [])):
            cls = candidate_label(c.center, lab, (w, h), max(c.w * w, c.h * h))
            if cls < 0:
                continue
            found |= cls == 1
            crops.append(stack(frames, steps, f, c.center[0] * fw, c.center[1] * fh))
            y.append(cls)
            where.append((f, i))
        if not found:
            for x, yy in lab["ball"][:1]:
                crops.append(stack(frames, steps, f, x * fw, yy * fh))
                y.append(1)
                where.append((f, -1))
    return crops, y, where


def extract(
    manifest: dict, clip_dir: Path, out: Path, weights: Path, imgsz: int, device: str
):
    from ultralytics import RTDETR  # noqa: PLC0415

    model = RTDETR(str(weights))
    (out / "cache").mkdir(parents=True, exist_ok=True)
    (out / "steps").mkdir(exist_ok=True)
    (out / "crops").mkdir(exist_ok=True)
    start = time.time()
    for n, (clip, entry) in enumerate(sorted(manifest["clips"].items())):
        done = out / "crops" / f"{clip}.npz"
        if done.exists():
            continue
        if not (clip_dir / f"{clip}.mp4").exists():
            print(f"no video yet for {clip}, skipped (run again)", flush=True)
            continue
        frames = read_frames(clip_dir / f"{clip}.mp4", wanted_frames(entry))
        fh, fw = next(iter(frames.values())).shape[:2]
        keep = {
            f: im
            for f, im in frames.items()
            if any(a <= f <= b for a, b in entry["ranges"])
        }
        cache = CandidateCache(
            clip, (fw, fh), detect(model, keep, imgsz, device),
            {"weights": str(weights), "imgsz": imgsz, "detect_conf": DETECT_CONF},
        )  # fmt: skip
        assert fw == WIDTH
        steps = camera_steps(frames)
        write_cache(out / "cache" / f"{clip}.jsonl", cache)
        save_steps(out / "steps" / f"{clip}.npz", steps)
        crops, y, where = labelled_crops(entry, cache, frames, steps)
        tmp = done.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            x=np.stack(crops) if crops else np.zeros((0,), np.uint8),
            y=np.array(y, np.int8),
            where=np.array(where, np.int32).reshape(-1, 2),
        )
        tmp.replace(done)
        print(
            f"{n + 1}/{len(manifest['clips'])} {clip} crops={len(y)} pos={sum(y)} t={time.time() - start:.0f}s",
            flush=True,
        )
