"""GPU stage: detector candidates, camera motion and training crops for the manifest clips."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from footy_track.ball_eval.detection_replay import CandidateCache, write_cache
from footy_track.ball_trackers.detection_tracker import BallCandidate
from footy_track.ball_verifier.data import candidate_label
from footy_track.ball_verifier.video import (
    CROP,
    SUPERSET,
    WIDTH,
    camera_steps,
    stack,
    windows,
)

DETECT_CONF = 0.02
TOP_K = 16
# Crops are stored for every offset, both alignments (~0.9 MB a row), so rows are rationed
# to fit the GPU box's 6 GB job limit: neighbouring frames of a long clip say little new.
MAX_NEGATIVES = 4  # per frame, most confident first
RANDOM_NEGATIVES = 3  # and this many of the rest: the tracker meets the weak ones too
LONG_CLIP = 200  # labelled frames; longer clips store crops of every third one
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


def labelled_crops(entry: dict, cache: CandidateCache, frames, steps):
    """Crop stacks of the labelled candidates, plus one at the mark where the detector missed.

    ``(aligned, unaligned, labels, (frame, candidate index or -1))``."""
    w, h = cache.frame_size
    cands = dict(cache.frames)
    picks = []
    for key, lab in entry["frames"].items():
        f = int(key)
        if f not in frames:
            continue
        found, negatives = False, []
        for i, c in enumerate(cands.get(f, [])):  # most confident first
            cls = candidate_label(c.center, lab, (w, h), max(c.w * w, c.h * h))
            if cls == 1:
                found = True
                picks.append((f, i, 1, c.center))
            elif cls == 0:
                negatives.append((f, i, 0, c.center))
        rest = negatives[MAX_NEGATIVES:]
        chosen = np.random.default_rng(f).permutation(len(rest))[:RANDOM_NEGATIVES]
        picks += negatives[:MAX_NEGATIVES] + [rest[n] for n in sorted(chosen)]
        if not found:
            picks += [(f, -1, 1, m) for m in lab["ball"][:1]]
    aligned, raw = [], []
    for f, _, _, (x, y) in picks:
        fh, fw = frames[f].shape[:2]
        for align, out in ((True, aligned), (False, raw)):
            out.append(
                stack(
                    frames,
                    steps,
                    f,
                    x * fw,
                    y * fh,
                    offsets=SUPERSET,
                    size=CROP,
                    align=align,
                )
            )
    return aligned, raw, [p[2] for p in picks], [p[:2] for p in picks]


def save_crops(path: Path, aligned, raw, y, where) -> None:
    empty = np.zeros((0, len(SUPERSET), CROP, CROP, 3), np.uint8)
    tmp = path.with_suffix(".tmp.npz")
    stacked = []
    for crops in (aligned, raw):  # free each list once stacked: they are large
        stacked.append(np.stack(crops) if crops else empty)
        crops.clear()
    np.savez(
        tmp,
        x=stacked[0],
        x_raw=stacked[1],
        y=np.array(y, np.int8),
        where=np.array(where, np.int32).reshape(-1, 2),
    )
    tmp.replace(path)


def extract_clip(model, entry: dict, video: Path, imgsz: int, device: str, meta: dict):
    """``(cache, camera steps, labelled crops)`` of one clip, a window at a time."""
    core = [f for a, b in entry["ranges"] for f in range(a, b + 1)]
    cands, steps, crops = [], {}, ([], [], [], [])
    size = None
    labelled = sorted(entry["frames"], key=int)
    learned = set(labelled[:: 3 if len(labelled) >= LONG_CLIP else 1])
    for group, frames in windows(video, core, max(SUPERSET), size=64):
        if not group:
            continue
        size = frames[group[0]].shape[1::-1]
        assert size[0] == WIDTH
        found = detect(model, {f: frames[f] for f in group}, imgsz, device)
        cands += found
        local = camera_steps(frames)
        steps |= local
        labels = {str(f): entry["frames"][str(f)] for f in group if str(f) in learned}
        part = labelled_crops(
            {"frames": labels}, CandidateCache("", size, found), frames, local
        )
        for total, more in zip(crops, part, strict=True):
            total.extend(more)
    return CandidateCache(video.stem, size, cands, meta), steps, crops


def extract(
    manifest: dict, clip_dir: Path, out: Path, weights: Path, imgsz: int, device: str
):
    from ultralytics import RTDETR  # noqa: PLC0415

    model = RTDETR(str(weights))
    (out / "cache").mkdir(parents=True, exist_ok=True)
    (out / "steps").mkdir(exist_ok=True)
    (out / "crops").mkdir(exist_ok=True)
    meta = {"weights": str(weights), "imgsz": imgsz, "detect_conf": DETECT_CONF}
    start = time.time()
    for n, (clip, entry) in enumerate(sorted(manifest["clips"].items())):
        done = out / "crops" / f"{clip}.npz"
        if done.exists():
            continue
        if not (clip_dir / f"{clip}.mp4").exists():
            print(f"no video yet for {clip}, skipped (run again)", flush=True)
            continue
        cache, steps, crops = extract_clip(
            model, entry, clip_dir / f"{clip}.mp4", imgsz, device, meta
        )
        write_cache(out / "cache" / f"{clip}.jsonl", cache)
        save_steps(out / "steps" / f"{clip}.npz", steps)
        save_crops(done, *crops)
        print(
            f"{n + 1}/{len(manifest['clips'])} {clip} crops={len(crops[2])} pos={sum(crops[2])} t={time.time() - start:.0f}s",
            flush=True,
        )
