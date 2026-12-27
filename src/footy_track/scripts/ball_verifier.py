"""Train and run the multi-frame ball candidate verifier. See ``docs/ball-verifier.md``.

manifest  (merlin, CPU)  labelled TRAIN-split clips and frames -> manifest.json
extract   (GPU)          detector candidates, camera motion, training crops
allow     (merlin)       keep the TRAIN-split names of the mined clips
autolabel (CPU)          pseudo-labelled crops from those clips
train     (GPU)          fold models + final model, out-of-fold p_ball caches
compare   (CPU)          tracker hit / wrong / miss on the held-back folds
score     (GPU or CPU)   add p_ball to candidate caches of other clips
"""

from __future__ import annotations

import argparse
import json
import shutil
from itertools import product
from pathlib import Path

ROOT = "/mnt/storage/footy_data"
GT_DIRS = [
    "ball_gt_marks",
    "ball_gt_marks_ball_train_v1",
    "ball_gt_marks_ball_mining_train",
]


def cmd_manifest(a) -> None:
    from footy_track.ball_verifier.data import build_manifest  # noqa: PLC0415

    m = build_manifest(a.root, a.gt_dirs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(m, indent=1))
    links = a.out.parent / "clips"
    links.mkdir(exist_ok=True)
    for clip, e in m["clips"].items():
        link = links / f"{clip}.mp4"
        if not link.exists():
            link.symlink_to(e["video"])
    clips = m["clips"].values()
    print(f"{len(clips)} clips, {sum(len(e['frames']) for e in clips)} labelled frames, "
          f"{len({e['group'] for e in clips})} match groups")  # fmt: skip


def cmd_extract(a) -> None:
    from footy_track.ball_verifier.extract import extract  # noqa: PLC0415

    extract(
        json.loads(a.manifest.read_text()),
        a.clips,
        a.work,
        a.weights,
        a.imgsz,
        a.device,
    )


def cmd_allow(a) -> None:
    """Names of the mined clips the split register calls TRAIN (run where the register is)."""
    from footy_track import splits  # noqa: PLC0415

    names = [n.strip() for n in a.clips_list.read_text().split() if n.strip()]
    keep = [n for n in names if splits.split_of_name(n) == splits.TRAIN]
    a.out.write_text("\n".join(keep) + "\n")
    print(f"{len(keep)} of {len(names)} clips are train")


def cmd_autolabel(a) -> None:
    from footy_track.ball_verifier.autolabel import autolabel  # noqa: PLC0415

    autolabel(a.mined, a.allow.read_text().split(), a.work)


def cmd_train(a) -> None:
    from dataclasses import replace  # noqa: PLC0415

    from footy_track.ball_verifier.model import Config  # noqa: PLC0415
    from footy_track.ball_verifier.train import run  # noqa: PLC0415

    cfg = Config.load(a.config) if a.config else Config()
    if a.epochs:
        cfg = replace(cfg, epochs=a.epochs)
    run(
        json.loads(a.manifest.read_text()),
        a.clips,
        a.work,
        a.model,
        cfg,
        a.device,
        a.extra,
    )
    shutil.copy(a.manifest, a.model / "manifest.json")


def cmd_sweep_crops(a) -> None:
    from footy_track.ball_verifier.sweep import crops  # noqa: PLC0415

    crops(json.loads(a.manifest.read_text()), a.clips, a.work, a.out)


def cmd_sweep(a) -> None:
    from footy_track.ball_verifier.sweep import search  # noqa: PLC0415

    search(
        json.loads(a.manifest.read_text()),
        a.superset,
        a.out,
        a.device,
        a.budget_min * 60,
    )


def cmd_compare(a) -> None:
    """Pooled counts at ``--radius`` on the labelled frames, per tracker setting."""
    from footy_track.ball_eval.detection_replay import (  # noqa: PLC0415
        HUMAN,
        PROPAGATED,
        Counts,
        load_gt,
        read_cache,
        replay,
        score_clip,
    )  # fmt: skip
    from footy_track.ball_trackers.factory import make_ball_tracker  # noqa: PLC0415

    manifest = json.loads(a.manifest.read_text())["clips"]
    gts: dict = {}
    for d in a.gt_dirs:
        for clip, gt in load_gt(a.root / d).items():
            have = gts.setdefault(clip, gt)
            if have is not gt:
                for tier, marks in gt.marks.items():
                    have.marks[tier].update(marks)
                have.no_ball |= gt.no_ball
    caches = {
        name: {
            c: read_cache(a.work / name / f"{c}.jsonl") for c in manifest if c in gts
        }
        for name in ("cache", "scored_cnn", "scored_fused")
    }
    runs = [
        ("online (production)", "cache", "online", {}, 0.1),
        ("viterbi, detector conf", "cache", "viterbi", {}, 0.1),
    ]
    for variant, scale, bias, gap in product(
        ("cnn", "fused"), a.scales, a.biases, (0.3, 1.0)
    ):
        runs.append(
            (f"viterbi + {variant} s={scale} b={bias} gap={gap}", f"scored_{variant}", "viterbi",
             {"emission_scale": scale, "emission_bias": bias, "gap_cost": gap, "min_conf": 0.02}, 0.02)
        )  # fmt: skip
    results = []
    for label, src, kind, params, floor in runs:
        pooled = {"all": Counts(), "dense": Counts(), "sparse": Counts()}
        for clip, cache in sorted(caches[src].items()):
            cache.frames = (
                [
                    (f, [c for c in cs if c.confidence >= floor])
                    for f, cs in cache.frames
                ]
                if floor > 0.02
                else cache.frames
            )
            # sparse clips have separate windows: track each on its own
            points = []
            for first, last in manifest[clip]["ranges"]:
                part = type(cache)(
                    clip,
                    cache.frame_size,
                    [x for x in cache.frames if first <= x[0] <= last],
                    {},
                )
                points += replay(
                    make_ball_tracker(kind, cache.frame_size, **params), part
                )
            c = score_clip(
                points, cache, gts[clip], tiers=(HUMAN, PROPAGATED), radii=(a.radius,)
            )[a.radius]
            pooled["all"].add(c)
            pooled["dense" if manifest[clip]["dense"] else "sparse"].add(c)
        results.append((label, pooled))
    rows = [_row(label, p) for label, p in results]
    best = sorted(rows[2:], key=lambda r: -(r["all"]["f1"] + r["sparse"]["f1"]))[
        : a.show
    ]
    for r in rows[:2] + best:
        print(r["label"])
        for k in ("all", "dense", "sparse"):
            v = r[k]
            print(f"    {k:6s} F1 {v['f1']:.3f} P {v['precision']:.3f} R {v['recall']:.3f} "
                  f"hit {v['hit']} wrong {v['wrong']} miss {v['miss']} false {v['false']} / ball {v['ball']}")  # fmt: skip
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))


def _row(label: str, pooled: dict) -> dict:
    out = {"label": label}
    for k, c in pooled.items():
        r = c.ratios()
        p, rec = r["precision"] or 0.0, r["recall"] or 0.0
        out[k] = {
            "f1": 2 * p * rec / (p + rec) if p + rec else 0.0, "precision": p, "recall": rec,
            "hit": c.hit, "wrong": c.wrong, "miss": c.miss, "false": c.false, "ball": c.ball_frames,
            "det_upper": r["det_upper_bound"] or 0.0,
        }  # fmt: skip
    return out


def cmd_score(a) -> None:
    from footy_track.ball_eval.detection_replay import (  # noqa: PLC0415
        read_cache,
        write_cache,
    )
    from footy_track.ball_verifier.apply import Verifier  # noqa: PLC0415

    verifier = Verifier(a.model, a.device, a.variant)
    a.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(a.cache.glob("*.jsonl"))
    if a.only:
        paths = [p for p in paths if p.stem.startswith(tuple(a.only))]
    for path in paths:
        if (a.out / path.name).exists():
            continue
        video = a.videos / f"{path.stem}.mp4"
        if not video.exists():
            print(f"no video for {path.stem}, skipped")
            continue
        write_cache(a.out / path.name, verifier.score(read_cache(path), video))
        print(path.stem, flush=True)


def main(argv: list[str] | None = None) -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(required=True)

    def add(name, fn):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        return p

    p = add("manifest", cmd_manifest)
    p.add_argument("--root", type=Path, default=Path(ROOT))
    p.add_argument("--gt-dirs", nargs="+", default=GT_DIRS)
    p.add_argument("--out", type=Path, required=True)
    for name, fn in (("extract", cmd_extract), ("train", cmd_train)):
        p = add(name, fn)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--clips", type=Path, required=True)
        p.add_argument("--work", type=Path, required=True)
        p.add_argument("--device", default="cuda:0")
        if name == "extract":
            p.add_argument("--weights", type=Path, required=True)
            p.add_argument("--imgsz", type=int, default=1280)
        else:
            p.add_argument("--model", type=Path, required=True)
            p.add_argument("--epochs", type=int)
            p.add_argument(
                "--config", type=Path, help="Config json, e.g. a sweep winner"
            )
            p.add_argument(
                "--extra",
                type=Path,
                help="work dir of auto-labelled crops to add to training",
            )
    p = add("allow", cmd_allow)
    p.add_argument("--clips-list", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = add("autolabel", cmd_autolabel)
    p.add_argument(
        "--mined",
        type=Path,
        required=True,
        help="ball mining root: <match>/{clips,out}",
    )
    p.add_argument(
        "--allow",
        type=Path,
        required=True,
        help="train-split clip names (from 'allow')",
    )
    p.add_argument("--work", type=Path, required=True)
    p = add("sweep-crops", cmd_sweep_crops)
    for flag in ("--manifest", "--clips", "--work", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p = add("sweep", cmd_sweep)
    for flag in ("--manifest", "--superset", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--budget-min", type=float, default=25, help="stop starting trials after this"
    )
    p = add("compare", cmd_compare)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path(ROOT))
    p.add_argument("--gt-dirs", nargs="+", default=GT_DIRS)
    p.add_argument("--radius", type=float, default=10.0)
    p.add_argument("--scales", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--biases", type=float, nargs="+", default=[0.0, 1.0, 2.0])
    p.add_argument("--show", type=int, default=6)
    p.add_argument("--out", type=Path)
    p = add("score", cmd_score)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variant", choices=("fused", "cnn"), default="fused")
    p.add_argument("--device")
    p.add_argument(
        "--only", nargs="+", help="clip name prefixes (e.g. the dev-half matches)"
    )
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
