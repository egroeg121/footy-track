"""Successive halving over the crop model's inputs and training, on grouped TRAIN-side folds.

``crops`` stores a superset of crop stacks (more offsets, larger, with and without camera
alignment) for the labelled candidates, so every trial trains on the same rows. ``search``
scores each configuration by out-of-fold candidate AP (mean of the dense clips and the
sparse, many-match clips) and keeps the best for longer training.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from footy_track.ball_eval.detection_replay import read_cache
from footy_track.ball_verifier.extract import load_steps, wanted_frames
from footy_track.ball_verifier.video import camera_steps, read_frames, stack

SUPERSET = (-8, -4, -2, -1, 0, 1, 2, 4, 8)
SIZE = 128
MAX_NEGATIVES = 10
NARROW = (-2, -1, 0, 1, 2)
WIDE = (-8, -4, 0, 4, 8)


def rows_of(manifest: dict, work: Path) -> list[dict]:
    """The labelled candidates of ``extract``, negatives capped per frame (most confident first)."""
    rows = []
    for clip in sorted(manifest["clips"]):
        with np.load(work / "crops" / f"{clip}.npz") as z:
            y, where = z["y"], z["where"]
        negatives: dict[int, int] = {}
        # candidates are stored most confident first, so the index is the confidence rank
        for label, (f, i) in zip(y.tolist(), where.tolist(), strict=True):
            rank = 0
            if label == 0:
                rank = negatives[f] = negatives.get(f, 0) + 1
            if rank <= MAX_NEGATIVES:
                rows.append({"clip": clip, "f": f, "i": i, "y": label, "rank": rank})
    return rows


def crops(manifest: dict, clip_dir: Path, work: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = rows_of(manifest, work)
    shape = (len(rows), len(SUPERSET), SIZE, SIZE, 3)
    stores = {
        align: np.lib.format.open_memmap(
            out / f"x_{'aligned' if align else 'raw'}.npy", "w+", np.uint8, shape
        )
        for align in (True, False)
    }
    by_clip: dict[str, list[int]] = {}
    for n, r in enumerate(rows):
        by_clip.setdefault(r["clip"], []).append(n)
    start = time.time()
    for k, (clip, indices) in enumerate(by_clip.items()):
        entry = manifest["clips"][clip]
        pad = max(SUPERSET)
        wanted = {
            g for f in wanted_frames(entry) for g in (f - pad, f, f + pad) if g >= 0
        }
        frames = read_frames(clip_dir / f"{clip}.mp4", wanted)
        steps = load_steps(work / "steps" / f"{clip}.npz")
        # steps reach 4 frames past each range; the wider offsets need them computed here
        need = {
            g
            for n in indices
            for g in range(rows[n]["f"] - pad, rows[n]["f"] + pad + 1)
        }
        missing = {
            g for g in need if g in frames and g + 1 in frames and g not in steps
        }
        if missing:
            steps |= camera_steps({g: frames[g] for m in missing for g in (m, m + 1)})
        cands = dict(read_cache(work / "cache" / f"{clip}.jsonl").frames)
        for n in indices:
            f, i = rows[n]["f"], rows[n]["i"]
            fh, fw = frames[f].shape[:2]
            x, y = cands[f][i].center if i >= 0 else entry["frames"][str(f)]["ball"][0]
            for align, store in stores.items():
                store[n] = stack(
                    frames,
                    steps,
                    f,
                    x * fw,
                    y * fh,
                    offsets=SUPERSET,
                    size=SIZE,
                    align=align,
                )
        print(
            f"{k + 1}/{len(by_clip)} {clip} {len(indices)} t={time.time() - start:.0f}s",
            flush=True,
        )
    for store in stores.values():
        store.flush()
    (out / "rows.json").write_text(json.dumps(rows))


def select(superset: Path, cfg, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """``(x, row indices)`` for ``cfg``: its offsets, a border for jitter, its negative cap."""
    keep = np.flatnonzero([r["rank"] <= cfg.negatives for r in rows])
    x = np.load(superset / f"x_{'aligned' if cfg.align else 'raw'}.npy", mmap_mode="r")
    size = min(cfg.crop + 16, SIZE)
    o = (SIZE - size) // 2
    frames = [SUPERSET.index(d) for d in cfg.offsets]
    out = np.empty((len(keep), len(frames), size, size, 3), np.uint8)
    for a in range(0, len(keep), 500):
        part = x[keep[a : a + 500]][:, frames, o : o + size, o : o + size]
        out[a : a + 500] = part
    return out, keep


def candidates():
    """The baseline, one change at a time, then random combinations."""
    from footy_track.ball_verifier.model import Config  # noqa: PLC0415

    base = Config(negatives=MAX_NEGATIVES)
    space = {
        "arch": ["resnet34", "resnet50"],
        "crop": [64, 112],
        "offsets": [(0,), (-2, 0, 2), NARROW, WIDE, (-8, -4, -2, 0, 2, 4, 8)],
        "align": [False],
        "stem_stride": [2],
        "lr": [2e-4, 2e-3],
        "negatives": [3],
        "pos_weight": [1.0],
        "weight_decay": [0.3],
    }
    out = [base] + [replace(base, **{k: v}) for k, vs in space.items() for v in vs]
    rng = np.random.default_rng(0)
    for _ in range(12):
        change = {}
        for k in rng.choice(list(space), size=3, replace=False):
            change[str(k)] = space[str(k)][rng.integers(len(space[str(k)]))]
        out.append(replace(base, **change))
    return list(dict.fromkeys(out))


def oof_score(manifest, rows, superset, cfg, fold_of, device, seed=0) -> dict:
    """Out-of-fold candidate AP of ``cfg``."""
    from sklearn.metrics import average_precision_score  # noqa: PLC0415

    from footy_track.ball_verifier.model import logits  # noqa: PLC0415
    from footy_track.ball_verifier.train import N_FOLDS, fit  # noqa: PLC0415

    x, keep = select(superset, replace(cfg, negatives=MAX_NEGATIVES), rows)
    clips = manifest["clips"]
    y = np.array([rows[i]["y"] for i in keep])
    fold = np.array([fold_of[clips[rows[i]["clip"]]["group"]] for i in keep])
    learn = np.array([clips[rows[i]["clip"]]["learn"] for i in keep])
    rank = np.array([rows[i]["rank"] for i in keep])
    z = np.zeros(len(y))
    for k in range(N_FOLDS):
        train = learn & (fold != k) & (rank <= cfg.negatives)
        net = fit(x[train], y[train], cfg, device, seed)
        z[fold == k] = logits([net], x[fold == k], cfg.crop, device)
    # scored on the same rows whatever the negative cap: the detector's own candidates
    real = np.array([rows[i]["i"] >= 0 for i in keep])
    dense = np.array([clips[rows[i]["clip"]]["dense"] for i in keep])
    out = {
        name: float(average_precision_score(y[m], z[m]))
        for name, m in (("dense", real & dense), ("sparse", real & ~dense))
    }
    out["score"] = (out["dense"] + out["sparse"]) / 2
    out["rows"] = int(len(y))
    return out


def search(
    manifest: dict, superset: Path, out: Path, device: str, budget_s: float
) -> None:
    """Rungs of (epochs, how many survive); every trial is appended to ``out/trials.jsonl``."""
    from footy_track.ball_verifier.train import folds  # noqa: PLC0415

    rows = json.loads((superset / "rows.json").read_text())
    sizes: dict[str, int] = {}
    for r in rows:
        sizes[r["clip"]] = sizes.get(r["clip"], 0) + 1
    fold_of = folds(manifest, sizes)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "trials.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done[(r["rung"], r["key"])] = r
    alive = candidates()
    start = time.time()
    for rung, (epochs, survivors) in enumerate(((3, 8), (8, 3), (16, 1))):
        results = []
        for candidate in alive:
            cfg = replace(candidate, epochs=epochs)
            key = json.dumps(asdict(cfg), sort_keys=True)
            if (rung, key) not in done:
                if time.time() - start > budget_s:
                    print("time budget spent; run again to continue")
                    return
                t = time.time()
                score = oof_score(manifest, rows, superset, cfg, fold_of, device)
                done[(rung, key)] = {
                    "rung": rung, "key": key, "config": asdict(cfg), **score,
                    "seconds": round(time.time() - t),
                }  # fmt: skip
                with log.open("a") as fh:
                    fh.write(json.dumps(done[(rung, key)]) + "\n")
                print(
                    "trial", json.dumps(done[(rung, key)]["config"]), score, flush=True
                )
            results.append((done[(rung, key)]["score"], cfg))
        results.sort(key=lambda r: -r[0])
        alive = [c for _, c in results[:survivors]]
    (out / "best.json").write_text(json.dumps(asdict(alive[0])))
    print("best", asdict(alive[0]))
