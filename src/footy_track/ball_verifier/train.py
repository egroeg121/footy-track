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
from footy_track.ball_verifier.extract import load_steps
from footy_track.ball_verifier.features import NAMES, clip_features
from footy_track.ball_verifier.model import Config, Net, logits, to_input
from footy_track.ball_verifier.video import CROP, SUPERSET, camera_steps, stack, windows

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


def fit(
    x: np.ndarray,
    y: np.ndarray,
    cfg: Config,
    device: str,
    seed: int = 0,
    rows: np.ndarray | None = None,
) -> Net:
    """Train on ``x[rows]``; ``x`` may be a memory map (only batches are read into RAM)."""
    torch.manual_seed(seed)
    net = Net(cfg, pretrained=True).to(device)
    rows = np.arange(len(y)) if rows is None else rows
    n = len(rows)
    target = torch.from_numpy(y.astype(np.float32))
    n_pos = float(y[rows].sum())
    weight = torch.tensor(
        min((n - n_pos) / max(n_pos, 1), cfg.pos_weight), device=device
    )
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg.lr / 2, weight_decay=cfg.weight_decay
    )
    batch = min(128, n)
    steps = cfg.epochs * (n // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=device != "cpu")
    net.train()
    for ep in range(cfg.epochs):
        perm = torch.randperm(n).numpy()
        total = 0.0
        for i in range(n // batch):
            j = np.sort(rows[perm[i * batch : (i + 1) * batch]])
            xb = augment(torch.from_numpy(np.asarray(x[j])).to(device), cfg.crop)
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
            f"  epoch {ep + 1}/{cfg.epochs} loss {total / max(n // batch, 1):.4f}",
            flush=True,
        )
    return net.eval()


def clip_logits(nets, cfg: Config, frames_wanted: list, video: Path, device: str):
    """``({frame: CNN logit per candidate}, camera steps, frame size)`` of one clip.

    ``frames_wanted``: ``[(frame, candidates)]``, a candidate cache's frames."""
    cands = dict(frames_wanted)
    pad = max(abs(o) for o in cfg.offsets)
    out = {f: np.zeros(len(cs), np.float32) for f, cs in cands.items()}
    steps, size = {}, None
    for group, frames in windows(video, cands, max(pad, 4)):
        if not group:
            continue
        size = frames[group[0]].shape[1::-1]
        local = camera_steps(frames)
        steps |= local
        keys = [(f, i) for f in group for i in range(len(cands[f]))]
        if not keys:
            continue
        crops = np.stack(
            [
                stack(
                    frames, local, f, cands[f][i].center[0] * size[0], cands[f][i].center[1] * size[1],
                    offsets=cfg.offsets, size=cfg.crop, align=cfg.align,
                )
                for f, i in keys
            ]
        )  # fmt: skip
        for (f, i), z in zip(keys, logits(nets, crops, cfg.crop, device), strict=True):
            out[f][i] = z
    return out, steps, size


def fusion():
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415

    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.03, max_iter=250, l2_regularization=5.0,
        min_samples_leaf=50, random_state=0,
    )  # fmt: skip


def load_crops(folders: list[tuple[Path, list[str]]], store: Path, cfg: Config):
    """``(x, y, where, clip of each row)`` of the clips' labelled crops as ``cfg`` reads them.

    ``folders``: ``(work dir, clip names)``; rows come out in that order. ``x`` is a memory map
    at ``store``: ``cfg``'s frames and alignment, with a border for jitter."""
    ys, wheres, names, parts = [], [], [], []
    for work, clips in folders:
        for clip in clips:
            path = work / "crops" / f"{clip}.npz"
            with np.load(path) as z:
                if len(z["y"]):
                    ys.append(z["y"])
                    wheres.append(z["where"])
                    names += [clip] * len(z["y"])
                    parts.append(path)
    y = np.concatenate(ys)
    size = min(cfg.crop + 16, CROP)
    o = (CROP - size) // 2
    frames = [SUPERSET.index(d) for d in cfg.offsets]
    x = np.lib.format.open_memmap(
        store, "w+", np.uint8, (len(y), len(frames), size, size, 3)
    )
    n = 0
    for path in parts:
        with np.load(path) as z:
            part = z["x" if cfg.align else "x_raw"]
        x[n : n + len(part)] = part[:, frames, o : o + size, o : o + size]
        n += len(part)
    return x, y, np.concatenate(wheres), np.array(names)


def cross_fit(
    manifest, clip_dir, work, model_dir, labelled, extra, fold_of, cfg, device
):
    """Fold nets and the final net; returns the held-back CNN logits and features of every clip.

    ``labelled``: ``(x, y, names)`` of the human labels, followed in ``x`` / ``y`` by the
    auto-labelled rows whose match groups are ``extra``."""
    x, y, names = labelled
    clips = manifest["clips"]
    learn = np.array([clips[c]["learn"] for c in names])
    fold = np.array([fold_of[clips[c]["group"]] for c in names])

    def train_one(k: int | None, seed: int) -> Net:
        mask = learn & (fold != k if k is not None else True)
        pseudo = [k is None or fold_of.get(g) != k for g in extra]
        rows = np.flatnonzero(np.concatenate([mask, np.array(pseudo, bool)]))
        return fit(x, y, cfg, device, seed, rows)

    t0 = time.time()
    raw, feats = {}, {}
    for k in range(N_FOLDS):
        net = train_one(k, 0)
        torch.save(net.state_dict(), model_dir / f"fold{k}.pt")
        for clip, e in sorted(clips.items()):
            if fold_of[e["group"]] == k:
                cache = read_cache(work / "cache" / f"{clip}.jsonl")
                steps = load_steps(work / "steps" / f"{clip}.npz")
                raw[clip], _, _ = clip_logits(
                    [net], cfg, cache.frames, clip_dir / f"{clip}.mp4", device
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
    folders = [(work, sorted(clips))]
    if extra is not None:
        folders.append((extra, sorted(p.stem for p in (extra / "crops").glob("*.npz"))))
    store = work / "train_x.npy"
    x, y, where, names = load_crops(folders, store, cfg)
    # the first folder's rows are the human labels; a clip can be mined for auto-labels too
    n_labelled = 0
    for clip in clips:
        with np.load(work / "crops" / f"{clip}.npz") as z:
            n_labelled += len(z["y"])
    pseudo = [match_group(c) for c in names[n_labelled:]]
    names, where = names[:n_labelled], where[:n_labelled]
    fold_of = folds(manifest, {c: int((names == c).sum()) for c in clips})
    fold = np.array([fold_of[clips[c]["group"]] for c in names])
    sizes = [
        (int((fold == k).sum()), int(y[:n_labelled][fold == k].sum()))
        for k in range(N_FOLDS)
    ]
    print(
        f"crops {n_labelled} (+{len(pseudo)} auto) pos {int(y.sum())} folds {sizes}",
        flush=True,
    )
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(model_dir)
    raw, feats = cross_fit(
        manifest, clip_dir, work, model_dir, (x, y, names), pseudo, fold_of, cfg, device
    )
    store.unlink()
    y = y[:n_labelled]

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
        "extra_crops": len(pseudo),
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
