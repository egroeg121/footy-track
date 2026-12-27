"""GPU stage: cross-fitted crop CNN + trajectory fusion, and out-of-fold ``p_ball`` for every candidate.

Folds are whole matches. The fold model scores its held-back clips, so every
``p_ball`` written here comes from a model that never saw that match. The final
model (all train-split labels) is what gets applied to unseen clips.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from footy_track.ball_eval.detection_replay import read_cache, write_cache
from footy_track.ball_verifier.data import match_group
from footy_track.ball_verifier.extract import load_steps, wanted_frames
from footy_track.ball_verifier.features import NAMES, clip_features
from footy_track.ball_verifier.model import Config, Net, logits, to_input
from footy_track.ball_verifier.video import read_frames, stack

N_FOLDS = 4


def folds(manifest: dict, sizes: dict[str, int]) -> dict[str, int]:
    """Match group -> fold, balancing labelled candidates (largest first)."""
    total: dict[str, int] = {}
    for clip, e in manifest["clips"].items():
        total[e["group"]] = total.get(e["group"], 0) + sizes.get(clip, 0)
    load = [0] * N_FOLDS
    out = {}
    for g in sorted(total, key=lambda g: (-total[g], g)):
        k = int(np.argmin(load))
        out[g] = k
        load[k] += total[g]
    return out


def augment(x: torch.Tensor, size: int) -> torch.Tensor:
    """``x``: ``(n, frames, s, s, 3)`` uint8 on the device, ``s >= size`` -> model input."""
    n = len(x)
    dev = x.device
    # jitter of up to 8 px about the candidate
    slack = x.shape[2] - size
    lo = max(0, slack // 2 - 8)
    dx, dy = torch.randint(lo, slack - lo + 1, (2,)).tolist()
    x = x[:, :, dy : dy + size, dx : dx + size]
    if torch.rand(1) < 0.5:
        x = x.flip(1)  # time reversal: the same ball, the other way
    z = to_input(x)
    flip = torch.rand(n, device=dev) < 0.5
    z = torch.where(flip[:, None, None, None], z.flip(3), z)
    gain = 1 + 0.3 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5)
    bias = 0.3 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5)
    # per-channel colour jitter: new kits and grounds, so colour is not the only cue
    tint = 1 + 0.2 * (torch.rand(n, 3, device=dev) - 0.5)
    z = z * gain * tint.repeat(1, z.shape[1] // 3)[:, :, None, None] + bias
    return z


def fit(x: np.ndarray, y: np.ndarray, cfg: Config, device: str, seed: int = 0) -> Net:
    torch.manual_seed(seed)
    net = Net(cfg, pretrained=True).to(device)
    epochs = cfg.epochs
    data = torch.from_numpy(x)
    target = torch.from_numpy(y.astype(np.float32))
    n_pos = float(y.sum())
    weight = torch.tensor(
        min((len(y) - n_pos) / max(n_pos, 1), cfg.pos_weight), device=device
    )
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg.lr / 2, weight_decay=cfg.weight_decay
    )
    batch = 128
    steps = epochs * (len(y) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=device != "cpu")
    net.train()
    for ep in range(epochs):
        perm = torch.randperm(len(y))
        total = 0.0
        for i in range(len(y) // batch):
            j = perm[i * batch : (i + 1) * batch]
            xb = augment(data[j].to(device), cfg.crop)
            with torch.autocast(
                device_type=device.split(":")[0], enabled=device != "cpu"
            ):
                loss = loss_fn(net(xb), target[j].to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss.detach())
        print(
            f"  epoch {ep + 1}/{epochs} loss {total / max(len(y) // batch, 1):.4f}",
            flush=True,
        )
    return net.eval()


def score_clip(
    nets, cfg: Config, entry: dict, cache, steps, video: Path, device: str
) -> dict[int, np.ndarray]:
    """CNN logit of every candidate of the clip."""
    frames = read_frames(video, wanted_frames(entry))
    keys, crops, out = [], [], {}
    for f, cs in cache.frames:
        out[f] = np.zeros(len(cs), np.float32)
        h, w = frames[f].shape[:2]
        for i, c in enumerate(cs):
            keys.append((f, i))
            crops.append(
                stack(
                    frames,
                    steps,
                    f,
                    c.center[0] * w,
                    c.center[1] * h,
                    offsets=cfg.offsets,
                    size=cfg.crop,
                    align=cfg.align,
                )
            )
    if crops:
        for (f, i), z in zip(
            keys, logits(nets, np.stack(crops), cfg.crop, device), strict=True
        ):
            out[f][i] = z
    return out


def fusion():
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415

    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.03, max_iter=250, l2_regularization=5.0,
        min_samples_leaf=50, random_state=0,
    )  # fmt: skip


def load_crops(work: Path, clips: list[str]):
    """``(x, y, where, clip of each row)`` of the clips' labelled crops."""
    xs, ys, wheres, names = [], [], [], []
    for clip in clips:
        with np.load(work / "crops" / f"{clip}.npz") as z:
            if len(z["y"]):
                xs.append(z["x"])
                ys.append(z["y"])
                wheres.append(z["where"])
                names += [clip] * len(z["y"])
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(wheres),
        np.array(names),
    )


def load_extra(extra: Path | None):
    """Auto-labelled crops as ``(x, y, match group of each row)``; empty without ``extra``."""
    if extra is None:
        return None
    clips = sorted(p.stem for p in (extra / "crops").glob("*.npz"))
    x, y, _, names = load_crops(extra, clips)
    print(f"extra (auto-labelled) crops {len(y)} pos {int(y.sum())}", flush=True)
    return x, y, np.array([match_group(c) for c in names])


def cross_fit(
    manifest, clip_dir, work, model_dir, labelled, extra, fold_of, cfg, device
):
    """Fold nets and the final net; returns the held-back CNN logits and features of every clip."""
    x, y, _, names = labelled
    clips = manifest["clips"]
    learn = np.array([clips[c]["learn"] for c in names])
    fold = np.array([fold_of[clips[c]["group"]] for c in names])

    def train_one(k: int | None, seed: int) -> Net:
        mask = learn & (fold != k if k is not None else True)
        tx, ty = x[mask], y[mask]
        if extra is not None:
            ex, ey, egroup = extra
            keep = np.array([fold_of.get(g) != k or k is None for g in egroup])
            tx, ty = np.concatenate([tx, ex[keep]]), np.concatenate([ty, ey[keep]])
        return fit(tx, ty, cfg, device, seed)

    t0 = time.time()
    raw, feats = {}, {}
    for k in range(N_FOLDS):
        net = train_one(k, 0)
        torch.save(net.state_dict(), model_dir / f"fold{k}.pt")
        for clip, e in sorted(clips.items()):
            if fold_of[e["group"]] == k:
                cache = read_cache(work / "cache" / f"{clip}.jsonl")
                steps = load_steps(work / "steps" / f"{clip}.npz")
                raw[clip] = score_clip(
                    [net], cfg, e, cache, steps, clip_dir / f"{clip}.mp4", device
                )
                feats[clip] = clip_features(cache, steps)
        print(f"fold {k} done t={time.time() - t0:.0f}s", flush=True)
        del net
        torch.cuda.empty_cache()
    torch.save(train_one(None, 1).state_dict(), model_dir / "full.pt")
    return raw, feats


def write_scored(work: Path, clips: list[str], raw, feats, model) -> None:
    """``scored_cnn`` / ``scored_fused`` caches of ``clips``, from models that never saw them."""
    (work / "oof").mkdir(exist_ok=True)
    for clip in clips:
        cache = read_cache(work / "cache" / f"{clip}.jsonl")
        # kept so the fusion and the tracker weights can be tuned without a GPU (``tune``)
        np.savez_compressed(
            work / "oof" / f"{clip}.npz",
            frame=np.array([f for f, cs in cache.frames for _ in cs], np.int32),
            logit=np.concatenate(
                [raw[clip][f] for f, _ in cache.frames] or [np.zeros(0)]
            ),
            feats=np.concatenate(
                [feats[clip][f] for f, _ in cache.frames] or [np.zeros((0, len(NAMES)))]
            ),
        )
        for variant in ("cnn", "fused"):
            frames = []
            for f, cs in cache.frames:
                if not cs:
                    p = []
                elif variant == "cnn":
                    p = 1 / (1 + np.exp(-raw[clip][f]))
                else:
                    p = model.predict_proba(
                        np.column_stack([raw[clip][f], feats[clip][f]])
                    )[:, 1]
                frames.append(
                    (
                        f,
                        [
                            replace(c, p_ball=float(q))
                            for c, q in zip(cs, p, strict=True)
                        ],
                    )
                )
            write_cache(
                work / f"scored_{variant}" / f"{clip}.jsonl",
                replace(cache, frames=frames),
            )


def run(
    manifest: dict,
    clip_dir: Path,
    work: Path,
    model_dir: Path,
    cfg: Config,
    device: str,
    extra: Path | None = None,
):
    """``extra``: a folder of auto-labelled ``crops/<clip>.npz``, learned from, never scored."""
    import joblib  # noqa: PLC0415
    from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: PLC0415

    clips = manifest["clips"]
    labelled = load_crops(work, sorted(clips))
    _, y, where, names = labelled
    fold_of = folds(manifest, {c: int((names == c).sum()) for c in clips})
    fold = np.array([fold_of[clips[c]["group"]] for c in names])
    sizes = [(int((fold == k).sum()), int(y[fold == k].sum())) for k in range(N_FOLDS)]
    print(f"crops {len(y)} pos {int(y.sum())} folds {sizes}", flush=True)
    pseudo = load_extra(extra)
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(model_dir)
    raw, feats = cross_fit(
        manifest, clip_dir, work, model_dir, labelled, pseudo, fold_of, cfg, device
    )

    # fusion table: the labelled candidates the detector really produced
    real = where[:, 1] >= 0
    table = np.stack(
        [
            np.concatenate([[raw[c][f][i]], feats[c][f][i]])
            for c, (f, i) in zip(names[real], where[real], strict=True)
        ]
    )
    target, tfold = y[real], fold[real]
    learn = np.array([clips[c]["learn"] for c in names])[real]
    oof = np.zeros(len(target))
    for k in range(N_FOLDS):
        rows = (tfold != k) & learn
        model = fusion().fit(table[rows], target[rows])
        oof[tfold == k] = model.predict_proba(table[tfold == k])[:, 1]
        held = [c for c, e in clips.items() if fold_of[e["group"]] == k]
        write_scored(work, held, raw, feats, model)
    final = fusion().fit(table[learn], target[learn])
    joblib.dump(
        {"fusion": final, "features": ["cnn_logit", *NAMES]},
        model_dir / "fusion.joblib",
    )

    def quality(s):
        return {
            "auc": float(roc_auc_score(target, s)),
            "ap": float(average_precision_score(target, s)),
        }

    digest = hashlib.sha1(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    report = {
        "n": int(len(target)),
        "pos": int(target.sum()),
        "config": asdict(cfg),
        "extra_crops": 0 if pseudo is None else int(len(pseudo[1])),
        "detector_conf": quality(table[:, 1]),
        "cnn": quality(table[:, 0]),
        "fused": quality(oof),
        "train_clips": len(clips),
        "manifest_sha1": digest[:12],
    }
    (model_dir / "report.json").write_text(
        json.dumps(report | {"folds": fold_of}, indent=1)
    )
    print(json.dumps(report, indent=1), flush=True)
