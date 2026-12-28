"""Successive halving over the crop model's inputs and training, on grouped TRAIN-side folds.

``extract`` stores every frame offset, size and alignment a trial may ask for, so all trials
train on the same rows. A configuration is scored by the out-of-fold AP of the emission the
tracker uses (confidence log-odds plus the CNN's logit), averaged over the dense clips and the
sparse, many-match clips; the best train longer.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from footy_track.ball_eval.detection_replay import read_cache
from footy_track.ball_trackers.viterbi import confidence_logodds
from footy_track.ball_verifier.extract import MAX_NEGATIVES, RANDOM_NEGATIVES
from footy_track.ball_verifier.train import load_crops

WEIGHT = 0.5  # of the CNN logit in the scored emission; flat from 0.3 to 0.8

NARROW = (-2, -1, 0, 1, 2)
WIDE = (-8, -4, 0, 4, 8)


def candidates():
    """The baseline, one change at a time, then random combinations."""
    from footy_track.ball_verifier.model import Config  # noqa: PLC0415

    base = Config(negatives=MAX_NEGATIVES + RANDOM_NEGATIVES)
    space = {
        "arch": ["resnet34", "resnet50"],
        "crop": [64, 112],
        "offsets": [(0,), (-2, 0, 2), NARROW, WIDE, (-8, -4, -2, 0, 2, 4, 8)],
        "align": [False],
        "stem_stride": [2],
        "lr": [2e-4, 2e-3],
        "negatives": [2],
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


def confidence_rank(y: np.ndarray, where: np.ndarray, names: np.ndarray) -> np.ndarray:
    """For negatives, 1 for the frame's most confident, 2 for the next; 0 for the rest."""
    seen: dict = {}
    out = np.zeros(len(y), int)
    # a clip's candidates are stored most confident first
    for n, (label, (f, _), clip) in enumerate(zip(y, where, names, strict=True)):
        if label == 0:
            out[n] = seen[clip, f] = seen.get((clip, f), 0) + 1
    return out


def confidences(work: Path, where: np.ndarray, names: np.ndarray) -> np.ndarray:
    """Detector confidence of each row; 0 for the crops made at a mark."""
    caches: dict = {}
    out = np.zeros(len(names))
    for n, ((f, i), clip) in enumerate(zip(where.tolist(), names, strict=True)):
        if clip not in caches:
            caches[clip] = dict(read_cache(work / "cache" / f"{clip}.jsonl").frames)
        if i >= 0:
            out[n] = caches[clip][f][i].confidence
    return out


def oof_score(manifest, work: Path, store: Path, cfg, fold_of, device, seed=0) -> dict:
    """Out-of-fold AP of the emission the tracker uses: confidence corrected by ``cfg``'s logit.

    AP of the CNN alone misled: it rose while tracking got worse."""
    from sklearn.metrics import average_precision_score  # noqa: PLC0415

    from footy_track.ball_verifier.model import logits  # noqa: PLC0415
    from footy_track.ball_verifier.train import N_FOLDS, fit  # noqa: PLC0415

    clips = manifest["clips"]
    x, y, where, names = load_crops([(work, sorted(clips))], store, cfg)
    rank = confidence_rank(y, where, names)
    fold = np.array([fold_of[clips[c]["group"]] for c in names])
    learn = np.array([clips[c]["learn"] for c in names])
    z = np.zeros(len(y))
    for k in range(N_FOLDS):
        train = learn & (fold != k) & (rank <= cfg.negatives)
        net = fit(x, y, cfg, device, seed, np.flatnonzero(train))
        z[fold == k] = logits([net], x[fold == k], cfg.crop, device)
    # scored on the detector's own candidates, the same rows whatever the negative cap
    real = where[:, 1] >= 0
    dense = np.array([clips[c]["dense"] for c in names])
    real &= rank <= MAX_NEGATIVES + RANDOM_NEGATIVES
    z = confidence_logodds(confidences(work, where, names)) + WEIGHT * z
    out = {
        name: float(average_precision_score(y[m], z[m]))
        for name, m in (("dense", real & dense), ("sparse", real & ~dense))
    }
    out["score"] = (out["dense"] + out["sparse"]) / 2
    out["rows"] = int(len(y))
    return out


def search(manifest: dict, work: Path, out: Path, device: str, budget_s: float) -> None:
    """Rungs of (epochs, how many survive); every trial is appended to ``out/trials.jsonl``."""
    from footy_track.ball_verifier.train import folds  # noqa: PLC0415

    sizes = {}
    for clip in manifest["clips"]:
        with np.load(work / "crops" / f"{clip}.npz") as z:
            sizes[clip] = len(z["y"])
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
                score = oof_score(manifest, work, out / "x.npy", cfg, fold_of, device)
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
