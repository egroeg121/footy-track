"""Ball-only detector pipeline (docs/ball-training.md).

    python -m footy_track.scripts.ball_detector human  --data-root /mnt/storage/footy_data --v4 <ball_v4> --out <dir>
    python -m footy_track.scripts.ball_detector pseudo --mining-root ~/ball_mining --out <dir>
    python -m footy_track.scripts.ball_detector external --data-root <root> --labels <sidecar dir> --name X --out <dir>
    python -m footy_track.scripts.ball_detector tiles  --items <dir> [--items <dir>] [--sources human ...] --out <dataset>
    python -m footy_track.scripts.ball_detector train  --data <dataset>/data.yaml --name <run> --project <dir>
    python -m footy_track.scripts.ball_detector sweep  --configs <rung.json> --data <data.yaml> --items <dir> --project <dir>
    python -m footy_track.scripts.ball_detector eval   --items <dir> --weights <best.pt> [--weights ...]
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2

from footy_track import ball_labels
from footy_track.ball_detector import autolabel, human, items, scoring, tiles
from footy_track.ball_detector.items import HEIGHT, TRAIN, VAL, WIDTH, Item

CLASS = "in_play_ball"  # the production class name, so inference and the trackers read the new model unchanged


def _save(frame, out: Path, item: Item) -> None:
    if frame.shape[:2] != (HEIGHT, WIDTH):
        frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(out / "frames" / f"{item.id}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])


def _decode(video: Path, wanted: dict[int, Item], out: Path) -> list[Item]:
    """Sequential decode (seeking is not frame exact); returns the items whose frame was read. Frames already
    written are kept, so a job that ran out of time carries on."""
    done = [it for it in wanted.values() if (out / "frames" / f"{it.id}.jpg").exists()]
    wanted = {f: it for f, it in wanted.items() if it not in done}
    if not wanted:
        return done
    cap, got = cv2.VideoCapture(str(video)), done
    for index in range(max(wanted) + 1):
        if not cap.grab():
            break
        if index in wanted:
            ok, frame = cap.retrieve()
            if ok:
                _save(frame, out, wanted[index])
                got.append(wanted[index])
    cap.release()
    return got


def _report(rows: list[Item]) -> None:
    for (role, source), n in sorted(Counter((i.role, i.source.split("/")[0]) for i in rows).items()):
        part = [i for i in rows if i.role == role and i.source.split("/")[0] == source]
        print(f"{role:5s} {source:34s} frames {n:5d} balls {sum(len(i.balls) for i in part):5d} "
              f"rejected {sum(len(i.negatives) for i in part):5d} clips {len({i.clip for i in part}):4d}")


def _warn(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr, flush=True)


def cmd_human(args) -> None:  # noqa: PLR0912 (one pass per source)
    out = args.out
    (out / "frames").mkdir(parents=True, exist_ok=True)
    records: dict[str, tuple[object, Item]] = {}
    for image, item in human.v4_items(args.v4):
        records[item.id] = (image, item)
    videos: dict[str, Path | None] = {}
    for stem, item in human.mark_items(args.data_root):
        if item.id in records:  # the marks are newer than ball_v4: add their boxes and rejections
            old = records[item.id][1]
            for box in item.balls:
                human._add(old.balls, box)
            old.negatives += item.negatives
            if items.family(item.source) == items.HAND_SAMPLED:  # a randomly sampled frame stays one
                old.source = item.source
        else:
            videos.setdefault(stem, human.clip_video(args.data_root, stem))
            records[item.id] = (stem, item)
    rows, by_clip, missing = [], defaultdict(dict), Counter()
    per_clip: dict[str, int] = Counter()
    for _, (where, item) in sorted(records.items()):
        if item.role == TRAIN:
            if per_clip[item.clip] >= args.cap:
                continue
            per_clip[item.clip] += 1
        if isinstance(where, Path):
            _save(cv2.imread(str(where)), out, item)
            rows.append(item)
        elif videos[where] is None:
            missing[where] += 1
        else:
            by_clip[where][item.frame] = item
    with ThreadPoolExecutor(args.threads) as pool:  # decoding releases the GIL
        jobs = {pool.submit(_decode, videos[stem], wanted, out): stem for stem, wanted in sorted(by_clip.items())}
        for n, job in enumerate(as_completed(jobs)):
            stem, got = jobs[job], job.result()
            rows += got
            if len(got) < len(by_clip[stem]):
                missing[stem] += len(by_clip[stem]) - len(got)
            if n % 50 == 0:
                print(f"{n}/{len(by_clip)} clips", flush=True)
    rows.sort(key=lambda it: it.id)
    items.write(out / "items.jsonl", rows)
    for stem, n in sorted(missing.items()):
        _warn(f"{stem}: {n} labelled frames SKIPPED (no video, or video too short or unreadable)")
    _report(rows)


def cmd_external(args) -> None:
    """Another producer's sidecar labels as a store of their own, to switch on with ``tiles --items``."""
    out = args.out
    (out / "frames").mkdir(parents=True, exist_ok=True)
    by_clip: dict[str, dict[int, Item]] = defaultdict(dict)
    found, skipped = human.sidecar_items(args.labels, args.name)
    for stem, item in found:
        by_clip[stem][item.frame] = item
    rows, resolver = [], ball_labels.clip_resolver(args.data_root)
    for stem, wanted in sorted(by_clip.items()):
        video = resolver.find(stem)
        got = _decode(video, wanted, out) if video else []
        rows += got
        if len(got) < len(wanted):
            why = "no video" if video is None else "video too short or unreadable"
            _warn(f"{stem}: {why}, {len(wanted) - len(got)} of {len(wanted)} labelled frames SKIPPED")
            skipped[f"frames: {why}"] += len(wanted) - len(got)
    items.write(out / "items.jsonl", rows)
    _report(rows)
    for reason, n in sorted(skipped.items()):
        _warn(f"skipped {n} {reason}")


def cmd_pseudo(args) -> None:
    out = args.out
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rows, skipped, used = [], Counter(), 0
    for clip_dir in sorted(args.mining_root.glob("*/out/*")):
        clip = clip_dir.name
        if items.role_for(clip) != TRAIN:  # pseudo-labels never validate, so only training clips are read
            skipped["not a training clip"] += 1
            continue
        video = clip_dir.parent.parent / "clips" / f"{clip}.mp4"
        if not video.exists() or not (clip_dir / "summary.json").exists():
            skipped["no video or output"] += 1
            continue
        picked = autolabel.clip_labels(clip_dir, cap=args.cap)
        wanted = {f: Item(clip, f, TRAIN, "pseudo_hard" if hard else "pseudo", [ball], neg) for f, ball, neg, hard in picked}
        if wanted:
            rows += _decode(video, wanted, out)
            used += 1
        else:
            skipped["no agreed track"] += 1
    items.write(out / "items.jsonl", rows)
    print(f"clips used {used}, skipped {dict(skipped)}")
    _report(rows)


def _load(dirs: list[Path]) -> list[tuple[Path, Item]]:
    """Items of several stores; the first directory wins a repeated frame (list human labels before pseudo)."""
    seen: dict[str, tuple[Path, Item]] = {}
    for d in dirs:
        for it in items.read(d / "items.jsonl"):
            seen.setdefault(it.id, (d / "frames" / f"{it.id}.jpg", it))
    return list(seen.values())


def cmd_tiles(args) -> None:
    rng = random.Random(args.seed)
    counts: Counter = Counter()
    for role in (TRAIN, VAL):
        for kind in ("images", "labels"):
            (args.out / kind / role).mkdir(parents=True, exist_ok=True)
    # Validation is the same whatever is switched on (always every human frame), so runs stay comparable.
    wanted = set(args.sources)
    for path, it in _load(args.items):
        family = items.family(it.source)
        if it.role == TRAIN and family not in wanted:
            continue
        if it.role == VAL and family in (items.PSEUDO, items.EXTERNAL):
            continue
        counts[("frames", it.role, family)] += 1
        frame = cv2.imread(str(path))
        human_label = family not in (items.PSEUDO, items.EXTERNAL)
        per_ball = 1 if it.role == VAL else (3 if family == items.HAND_SAMPLED else
                                             2 if human_label or it.source == "pseudo_hard" else 1)
        for suffix, image, rows in tiles.make(it, frame, rng, per_ball=per_ball,
                                             background=args.background, blur=args.blur if it.role == TRAIN else 0.0):
            stem = f"{it.id}__{suffix}"
            cv2.imwrite(str(args.out / "images" / it.role / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 93])
            (args.out / "labels" / it.role / f"{stem}.txt").write_text("\n".join(rows))
            counts[(it.role, "ball" if rows else "empty")] += 1
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: {CLASS}\n")
    for key, n in sorted(counts.items()):
        print(*key, n)


#: Settings every run shares; a config's ``args`` override them.
TRAIN_ARGS = {"imgsz": tiles.TILE, "seed": 0, "cos_lr": True, "scale": 0.35, "degrees": 5.0, "translate": 0.1,
              "mosaic": 0.5, "close_mosaic": 2, "fliplr": 0.5, "plots": False, "workers": 2}


def _model(spec: str, load: str | None = None, kind: str = ""):
    from ultralytics import RTDETR, YOLO  # noqa: PLC0415 (torch: only for train and eval)

    model = (RTDETR if "rtdetr" in f"{spec} {load} {kind}".lower() else YOLO)(spec)
    return model.load(load) if load else model


def _free_gpu() -> None:
    import torch  # noqa: PLC0415 (torch: only for train and eval)

    gc.collect()
    torch.cuda.empty_cache()


def _name_ball(weights: Path) -> None:
    """Make the checkpoint's one class ``in_play_ball``: ``single_cls`` training calls it ``item``, which inference
    and ``ball_bench`` do not recognise."""
    import torch  # noqa: PLC0415 (torch: only for train and eval)

    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    models = [m for m in (ckpt.get("model"), ckpt.get("ema")) if m is not None]
    if any(m.names != {0: CLASS} for m in models):
        for m in models:
            m.names = {0: CLASS}
        torch.save(ckpt, weights)


def train_one(config: dict, data: Path, project: Path) -> Path:
    """Train ``config`` (``name``, ``model``, ``load``, ``args``), resuming an interrupted run. Returns best.pt."""
    run = project / config["name"]
    last, done = run / "weights" / "last.pt", run / "DONE"
    if not done.exists():
        start = time.time()
        args = {**TRAIN_ARGS, **config.get("args", {})}
        while True:
            try:
                if last.exists():
                    # no ``load`` here: it would overwrite the trained weights with the starting ones
                    _model(str(last), kind=config["model"]).train(resume=True, batch=args.get("batch", 16))
                else:
                    _model(config["model"], config.get("load")).train(
                        data=str(data), project=str(project), name=config["name"], exist_ok=True, **args)
                break
            except RuntimeError as error:  # the GPU is shared with the live inference server: its free memory varies
                if "out of memory" not in str(error).lower() or args.get("batch", 16) <= 1:
                    raise
                args["batch"] = args.get("batch", 16) * 2 // 3
                if not last.exists():  # with a checkpoint, carry on from it at the smaller batch
                    shutil.rmtree(run, ignore_errors=True)
                _free_gpu()
                print(f"{config['name']}: out of GPU memory, retrying at batch {args['batch']}", flush=True)
        done.write_text(f"{time.time() - start:.0f} {args.get('batch')}")
    _name_ball(run / "weights" / "best.pt")
    return run / "weights" / "best.pt"


def cmd_train(args) -> None:
    config = {"name": args.name, "model": args.model,
              "args": {"epochs": args.epochs, "batch": args.batch, "patience": args.patience}}
    print(train_one(config, args.data, args.project))


def cmd_name(args) -> None:
    for weights in args.weights:
        _name_ball(weights)


def cmd_sweep(args) -> None:
    """Train and score every config of one rung; finished ones are skipped, so a re-submitted job carries on."""
    results = args.project / "results.jsonl"
    seen = {json.loads(line)["name"] for line in results.read_text().splitlines()} if results.exists() else set()
    rows = [(p, i) for p, i in _load(args.items) if i.role == VAL and i.full_known]
    for config in json.loads(args.configs.read_text()):
        if config["name"] in seen:
            continue
        try:
            best = train_one(config, args.data, args.project)
            dets, fps = _detect(str(best), [p for p, _ in rows], args.imgsz)
        except Exception as error:  # one config that runs out of memory must not end the rung
            print(f"{config['name']} failed: {error!r}", flush=True)
            continue
        scores = _grouped(rows, dets)
        record = {**config, "imgsz_infer": args.imgsz, "train_s": int((best.parent.parent / "DONE").read_text().split()[0]),
                  "batch_used": (best.parent.parent / "DONE").read_text().split()[1],
                  "fps": round(fps, 1), "scores": scores, "weights": str(best)}
        with results.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        _print_scores(config["name"], scores)
        print(f"{config['name']}: train {record['train_s']} s, {record['fps']} frames/s", flush=True)


def _detect(weights: str, paths: list[Path], imgsz: int) -> tuple[list[list[tuple[list[float], float]]], float]:
    """Ball boxes of every frame, and frames per second after warm-up (decode included)."""
    model = _model(weights)
    wanted = [i for i, n in model.names.items() if n == CLASS] or [0]
    out, start = [], time.time()
    for k, p in enumerate(paths):
        if k == 10:
            start = time.time()
        boxes = model.predict(str(p), imgsz=imgsz, conf=0.02, classes=wanted, verbose=False, max_det=20,
                              half=True)[0].boxes
        out.append([([x1, y1, x2 - x1, y2 - y1], c) for (x1, y1, x2, y2), c in
                    zip(boxes.xyxy.tolist(), boxes.conf.tolist(), strict=True)])
    return out, max(len(paths) - 10, 0) / max(time.time() - start, 1e-6)


def _grouped(rows: list[tuple[Path, Item]], dets: list) -> dict:
    groups = defaultdict(list)
    for n, (_, it) in enumerate(rows):
        groups["all"].append(n)
        groups[it.source.split("/")[0]].append(n)
    return {g: {str(r): scoring.score([(rows[n][1].balls, dets[n]) for n in idx], r) for r in (10, 25)}
            for g, idx in sorted(groups.items())}


def _print_scores(name: str, scores: dict) -> None:
    for g, by_r in scores.items():
        s = by_r["10"]
        print(f"{name[:40]:40s} {g:30s} n={s['frames']:4d} F1@10 {s['f1']:.3f} P {s['precision']:.3f} "
              f"R {s['recall']:.3f} thr {s['threshold']:.2f} cand@10 {s['candidate_recall']:.3f} "
              f"F1@25 {by_r['25']['f1']:.3f}", flush=True)


def cmd_eval(args) -> None:
    rows = [(p, i) for p, i in _load(args.items) if i.role == args.role and i.full_known]
    results = {}
    for weights in args.weights:
        for imgsz in args.imgsz:
            dets, fps = _detect(weights, [p for p, _ in rows], imgsz)
            key = f"{Path(weights).parent.parent.name}@{imgsz}"
            results[key] = {"weights": weights, "fps": round(fps, 1), "scores": _grouped(rows, dets)}
            _print_scores(key, results[key]["scores"])
            print(f"{key}: {fps:.1f} frames/s", flush=True)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("human")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--v4", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cap", type=int, default=150, help="training frames per clip")
    p.add_argument("--threads", type=int, default=4, help="clips decoded at once")
    p = sub.add_parser("pseudo")
    p.add_argument("--mining-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cap", type=int, default=30, help="frames per clip")
    p = sub.add_parser("tiles")
    p.add_argument("--items", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--background", type=float, default=0.25, help="ball-free tiles per frame with a ball")
    p.add_argument("--blur", type=float, default=0.15, help="share of ball tiles given motion blur")
    p.add_argument("--sources", nargs="+", default=list(items.FAMILIES), choices=items.FAMILIES,
                   help="label sources to train on (external stores also need their --items)")
    p = sub.add_parser("external")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("train")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="yolo11s.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--patience", type=int, default=12)
    p = sub.add_parser("name", help="rename the one class of trained weights to in_play_ball")
    p.add_argument("--weights", type=Path, action="append", required=True)
    p = sub.add_parser("sweep")
    p.add_argument("--configs", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--items", type=Path, action="append", required=True)
    p.add_argument("--imgsz", type=int, default=1920)
    p = sub.add_parser("eval")
    p.add_argument("--items", type=Path, action="append", required=True)
    p.add_argument("--weights", action="append", required=True)
    p.add_argument("--imgsz", type=int, nargs="+", default=[1920])
    p.add_argument("--role", default=VAL, choices=(TRAIN, VAL))
    p.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    {"human": cmd_human, "external": cmd_external, "pseudo": cmd_pseudo, "tiles": cmd_tiles, "train": cmd_train, "sweep": cmd_sweep, "name": cmd_name, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
