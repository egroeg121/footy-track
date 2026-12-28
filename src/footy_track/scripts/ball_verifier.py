"""Train and run the multi-frame ball candidate verifier. See ``docs/ball-verifier.md``.

manifest  (merlin, CPU)  labelled TRAIN-split clips and frames -> manifest.json
extract   (GPU)          detector candidates, camera motion, training crops
allow     (merlin)       keep the TRAIN-split names of the mined clips
autolabel (CPU)          pseudo-labelled crops from those clips
train     (GPU)          fold models + final model, out-of-fold p_ball caches
tune      (CPU)          fusion features and Viterbi weights on the held-back folds
score     (GPU)          CNN logit and features of the candidates of other clips
    panel     (CPU)          the ball benchmark, one half of the panel, against a recorded run
"""

from __future__ import annotations

import argparse
import json
import shutil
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


def cmd_sweep(a) -> None:
    from footy_track.ball_verifier.sweep import search  # noqa: PLC0415

    search(
        json.loads(a.manifest.read_text()),
        a.superset,
        a.out,
        a.device,
        a.budget_min * 60,
    )


def cmd_tune(a) -> None:
    from footy_track.ball_verifier.tune import run  # noqa: PLC0415

    manifest = json.loads(a.manifest.read_text())
    run(manifest, a.work, a.root, a.gt_dirs, a.model, a.out, a.trials, a.write_scored)


def cmd_score(a) -> None:
    import numpy as np  # noqa: PLC0415

    from footy_track.ball_eval.detection_replay import (  # noqa: PLC0415
        read_cache,
        write_cache,
    )
    from footy_track.ball_verifier.apply import Scorer, trim  # noqa: PLC0415

    scorer = Scorer(a.model, a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(a.cache.glob("*.jsonl"))
    if a.only:
        paths = [p for p in paths if p.stem.startswith(tuple(a.only))]
    for n, path in enumerate(paths, 1):
        done = a.out / f"{path.stem}.npz"
        if done.exists():
            continue
        video = a.videos / f"{path.stem}.mp4"
        if not video.exists():
            print(f"no video for {path.stem}, skipped")
            continue
        cache = trim(read_cache(path), a.min_conf, a.top_k)
        table = scorer.table(cache, video)
        write_cache(a.out / path.name, cache)
        np.savez_compressed(
            done, table=table.astype(np.float32)
        )  # last: marks the clip done
        print(f"[{n}/{len(paths)}] {path.stem} {len(table)}", flush=True)


def cmd_union(a: argparse.Namespace) -> None:
    from footy_track.ball_eval.detection_replay import (  # noqa: PLC0415
        read_cache,
        write_cache,
    )
    from footy_track.ball_verifier.union import union  # noqa: PLC0415

    for path in sorted(a.first.glob("*.jsonl")):
        other = a.second / path.name
        if other.exists():
            write_cache(a.out / path.name, union(read_cache(path), read_cache(other)))


def cmd_panel(a) -> None:
    from footy_track.ball_verifier.panel import run  # noqa: PLC0415

    run(a.scored, a.model, a.variant, a.tracker, a.baseline, a.half, a.name)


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
    p = add("sweep", cmd_sweep)
    for flag in ("--manifest", "--work", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--budget-min", type=float, default=25, help="stop starting trials after this"
    )
    p = add("tune", cmd_tune)
    for flag in ("--manifest", "--work", "--model", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path(ROOT))
    p.add_argument("--gt-dirs", nargs="+", default=GT_DIRS)
    p.add_argument(
        "--trials", type=int, default=60, help="Viterbi settings tried per emission"
    )
    p.add_argument("--write-scored", action="store_true")
    p = add("score", cmd_score)
    for flag in ("--model", "--cache", "--videos", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--min-conf", type=float, default=0.02)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--device")
    p.add_argument(
        "--only", nargs="+", help="clip name prefixes (e.g. the dev-half matches)"
    )
    p = add("union", cmd_union)
    for flag in ("--first", "--second", "--out"):
        p.add_argument(flag, type=Path, required=True)
    p = add("panel", cmd_panel)
    p.add_argument("--scored", type=Path, required=True, help="what 'score' wrote")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--variant",
        default="tuned",
        help="'tuned' (tracker.json), 'conf+<w>', 'cnn' or 'fusion'",
    )
    p.add_argument(
        "--tracker", default="tuned", help="a ball_bench tracker spec, or 'tuned'"
    )
    p.add_argument("--baseline", default="prod1920-consensus")
    p.add_argument("--half", choices=("dev", "confirm"), default="dev")
    p.add_argument("--name", help="record the run in the bench under this name")
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
