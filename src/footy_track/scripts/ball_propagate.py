"""Multiply human ball labels by following them through neighbouring frames (T-75, docs/ball-autolabel.md).

    python -m footy_track.scripts.ball_propagate plan   --stage data/ball_auto_stage [--sample N] [--shard I/K]
        [--skip-tracked <raw dir> ...]      # only the anchors those raw results do not hold
    heavy --gpu --with data/ball_auto_stage --out data/ball_auto_raw \\
        <gpu python> -m footy_track.scripts.ball_propagate track --stage data/ball_auto_stage --out data/ball_auto_raw \
        --time-limit 3000
    python -m footy_track.scripts.ball_propagate labels --raw data/ball_auto_raw --out <labels dir> [--allow-partial]
    python -m footy_track.scripts.ball_propagate render --labels <labels dir> --out sheet.jpg [--sample 48]
    python -m footy_track.scripts.ball_propagate audit  --labels <labels dir> [--n 100 --controls 10]
    python -m footy_track.scripts.ball_propagate score  --job <job id>

The label files are the only output: automatic labels are never written to the feature store.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import shutil
import socket
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from footy_track import splits
from footy_track.ball_mining import propagate as P
from footy_track.ball_mining import propagate_audit as A
from footy_track.ball_mining.clips import read_live_verdicts
from footy_track.ball_mining.traindata import ClipResolver
from footy_track.clip_id import canonical_clip_id

DATA_ROOT = Path(os.environ.get("FOOTY_DATA", "/mnt/storage/footy_data"))
LABELS_DIR = DATA_ROOT / "ball_auto" / "anchor_prop_v1"
WEIGHTS = Path("/mnt/storage/models/rtdetr_1920_v11/best.pt")
CLIP_DIRS = ("ball_train/clips", "eval_clips_kf10", "ballcheck_clips_kf10", "clips", "ballcheck_clips")
REACH_S = 4.0
#: Neutral on purpose: the reviewer sees the dataset name and must not learn what is being checked.
AUDIT_DATASET = "ball_spot_check"
SAM2_REPO = "facebook/sam2.1-hiera-small"


def resolver(root: Path) -> ClipResolver:
    return ClipResolver([root / d for d in CLIP_DIRS] + sorted(root.glob("*/split_video_broadcast_frames")))


def find_video(res: ClipResolver, lab: P.ClipLabels) -> Path | None:
    return res.find(lab.stem) or res.find(lab.clip)


def build_plan(root: Path) -> list[dict]:
    res, clips = resolver(root), []
    for cid, lab in P.human_labels(root).items():
        video = find_video(res, lab)
        if video is None:
            print(f"no video: {cid}")
            continue
        cap = cv2.VideoCapture(str(video))
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        step, reach = P.step_of(fps), round(REACH_S * fps)
        anchors = []
        for f, box in sorted(lab.balls.items()):
            walks = {k: P.direction_frames(lab, f, d, reach, step, n) for k, d in (("fwd", 1), ("bwd", -1))}
            if walks["fwd"] or walks["bwd"]:
                anchors.append({"frame": f, "box": [round(v, 1) for v in box], **walks})
        if anchors:
            clips.append({"clip": cid, "stem": lab.stem, "match": splits.match_key_of(cid), "fps": fps,
                          "video": f"{cid}{video.suffix}", "source": str(video), "anchors": anchors})  # fmt: skip
    return clips


def read_raw(dirs: list[Path]) -> list[dict]:
    docs = []
    for d in dirs:
        for path in sorted(d.glob("*.json.gz")):
            with gzip.open(path, "rt") as fh:
                docs.append(json.load(fh))
    return docs


def same_ball(a: list[float], b: list[float]) -> bool:
    return P.dist(P.centre(a), P.centre(b)) <= P.AGREE_PX


def untracked(clips: list[dict], docs: list[dict]) -> list[dict]:
    """The planned clips cut down to the anchors that no raw result holds (a shard not run or cut off by its time
    limit, a label added or moved since)."""
    done = defaultdict(list)
    for doc in docs:
        for t in doc["tracks"]:
            done[doc["clip"], t["anchor"]].append(t["box"])
    out = []
    for c in clips:
        left = [a for a in c["anchors"] if not any(same_ball(a["box"], b) for b in done[c["clip"], a["frame"]])]
        if left:
            out.append({**c, "anchors": left})
    return out


def pack(clips: list[dict], max_mb: int) -> list[list[dict]]:
    """Shards whose videos total at most ``max_mb`` (``heavy`` copies at most 1 GB per job), the clips with the most
    frames to gain per byte first."""
    size = {c["clip"]: os.path.getsize(c["source"]) / 1e6 for c in clips}
    gain = lambda c: sum(len(a["fwd"]) + len(a["bwd"]) for a in c["anchors"]) / size[c["clip"]]  # noqa: E731
    shards, used = [[]], 0.0
    for c in sorted(clips, key=lambda c: (-gain(c), c["clip"])):
        if shards[-1] and used + size[c["clip"]] > max_mb:
            shards.append([])
            used = 0.0
        shards[-1].append(c)
        used += size[c["clip"]]
    return shards


def cmd_plan(args) -> None:
    clips = build_plan(args.data_root)
    if args.skip_tracked:
        clips = untracked(clips, read_raw(args.skip_tracked))
    if args.sample:  # trial: a few anchors, one per clip, spread over matches
        rng = random.Random(args.seed)
        by_match = defaultdict(list)
        for c in clips:
            by_match[c["match"]].append(c)
        order = sorted(by_match)
        rng.shuffle(order)
        picked: list[dict] = []
        while len(picked) < args.sample and any(by_match.values()):
            for m in order:
                if by_match[m] and len(picked) < args.sample:
                    c = by_match[m].pop(rng.randrange(len(by_match[m])))
                    picked.append({**c, "anchors": [rng.choice(c["anchors"])]})
        clips = picked
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        shards = pack(clips, args.max_mb)
        if len(shards) != k:
            raise SystemExit(f"--shard {i}/{k}: these clips make {len(shards)} shards of {args.max_mb} MB")
        clips = shards[i]
    elif args.count_shards:
        print(len(pack(clips, args.max_mb)))
        return
    videos = args.stage / "videos"
    shutil.rmtree(args.stage, ignore_errors=True)
    videos.mkdir(parents=True)
    for src, dst in [(Path(c.pop("source")), videos / c["video"]) for c in clips] + [(args.weights, args.stage / "weights.pt")]:
        try:
            os.link(os.path.realpath(src), dst)  # same disk: no extra space
        except OSError:
            shutil.copy(src, dst)
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    model = Path(snapshot_download(SAM2_REPO, allow_patterns=["*.json", "model.safetensors"]))
    (args.stage / "sam2").mkdir()
    for f in model.iterdir():
        shutil.copy(f.resolve(), args.stage / "sam2" / f.name)  # the job runs without network or the HF cache
    (args.stage / "plan.json").write_text(json.dumps({"clips": clips}))
    n = sum(len(c["anchors"]) for c in clips)
    visits = sum(len(a["fwd"]) + len(a["bwd"]) for c in clips for a in c["anchors"])
    print(f"clips {len(clips)} anchors {n} frame visits (upper bound) {visits}")


def cmd_track(args) -> None:
    from footy_track.ball_mining import propagate_track  # noqa: PLC0415 (GPU only)

    propagate_track.run(args.stage, args.out, time_limit_s=args.time_limit, device=args.device)


def cmd_labels(args) -> None:
    labels = P.human_labels(args.data_root)
    docs = read_raw(args.raw)
    missing = untracked(build_plan(args.data_root), docs)
    missing_anchors = sum(len(c["anchors"]) for c in missing)
    if missing:
        have = {d["clip"] for d in docs}
        print(f"MISSING from the raw results: {missing_anchors} anchors in {len(missing)} clips")
        for c in missing:
            print(f"  {c['clip']}: {len(c['anchors'])} anchors{'' if c['clip'] in have else ' (no raw file)'}")
        if not args.allow_partial:
            raise SystemExit("nothing written: track them (plan --skip-tracked) or pass --allow-partial")
    hits, meta, tracked = defaultdict(list), {}, defaultdict(set)
    for doc in docs:
        meta[doc["clip"]] = doc
        lab = labels.get(doc["clip"])
        if lab is None:  # withdrawn, or no longer a train clip
            continue
        for t in doc["tracks"]:
            now = lab.balls.get(t["anchor"])
            if now is None or not same_ball(t["box"], now):  # the person changed their mind since tracking
                continue
            tracked[doc["clip"]].add(t["anchor"])
            sam = {int(f): v for f, v in t["sam"].items()}
            hits[doc["clip"]] += P.accept(t["box"], t["linked"], sam, lab, anchor=t["anchor"], fps=doc["fps"])
    tmp = args.out.with_name(args.out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    per_match = defaultdict(Counter)
    for cid, doc in sorted(meta.items()):
        lab = labels.get(cid)
        if lab is None:
            continue
        fps = doc["fps"]
        kept = P.merge(hits[cid], lab)
        distinct = P.distinct_frames({h["frame"]: h["box"] for h in kept}, lab.balls, fps)
        per_match[doc["match"]].update(human=len(tracked[cid]), auto=len(kept), distinct=len(distinct))
        rows = []
        for h in kept:
            x, y, w, hh = h["box"]
            rows.append({
                "frame_index": h["frame"], "tags": [P.LABEL, P.PROVENANCE], "clip": doc["stem"], "match": doc["match"],
                "bbox": {"x": x / P.WIDTH, "y": y / P.HEIGHT, "w": w / P.WIDTH, "h": hh / P.HEIGHT},
                "det_conf": round(h["det_conf"], 4), "agree_px": h["agree_px"], "anchor_frame": h["anchor"],
                "distinct": h["frame"] in distinct, "method": P.METHOD,
            })  # fmt: skip
        if rows:
            (tmp / f"{doc['stem']}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    # every human label on a train clip counts in the yield, including those with nothing to propagate into
    total_human = sum(len(lab.balls) for lab in labels.values())
    auto, distinct_n = sum(c["auto"] for c in per_match.values()), sum(c["distinct"] for c in per_match.values())
    covered = sum(c["human"] for c in per_match.values())
    summary = {
        "provenance": P.PROVENANCE, "method": P.METHOD, "human_labels_train": total_human,
        "anchors_tracked": covered, "auto_frames": auto, "distinct_frames": distinct_n,
        "near_duplicate_share": round(1 - distinct_n / auto, 3) if auto else None,
        "distinct_per_tracked_anchor": round(distinct_n / covered, 2) if covered else None,
        "distinct_per_human_label": round(distinct_n / total_human, 2) if total_human else None,
        "missing_anchors": missing_anchors, "missing_clips": [c["clip"] for c in missing],
        "per_match": {m: dict(c) for m, c in sorted(per_match.items())},
    }  # fmt: skip
    (tmp / "summary.json").write_text(json.dumps(summary, indent=1))
    shutil.rmtree(args.out, ignore_errors=True)
    tmp.replace(args.out)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_match", "missing_clips")}, indent=1))


def read_labels(d: Path) -> list[dict]:
    return [json.loads(line) for p in sorted(d.glob("*.jsonl")) for line in p.read_text().splitlines() if line.strip()]


def decode(video: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """Sequential decode (the labeller's frame numbering)."""
    cap, out = cv2.VideoCapture(str(video)), {}
    for i in range(max(wanted) + 1):
        if not cap.grab():
            break
        if i in wanted:
            ok, img = cap.retrieve()
            if ok:
                out[i] = cv2.resize(img, (P.WIDTH, P.HEIGHT))
    cap.release()
    return out


def _tile(img: np.ndarray, box: list[float], colour, text: str, size: int = 96, scale: int = 3) -> np.ndarray:
    cx, cy = P.centre(box)
    x0, y0 = round(cx - size / 2), round(cy - size / 2)
    pad = cv2.copyMakeBorder(img, size, size, size, size, cv2.BORDER_CONSTANT)
    tile = cv2.resize(pad[y0 + size : y0 + 2 * size, x0 + size : x0 + 2 * size], None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_CUBIC)  # fmt: skip
    p1 = (int((box[0] - x0) * scale) - 2, int((box[1] - y0) * scale) - 2)
    p2 = (int((box[0] + box[2] - x0) * scale) + 2, int((box[1] + box[3] - y0) * scale) + 2)
    cv2.rectangle(tile, p1, p2, colour, 1)
    cv2.putText(tile, text, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    return tile


def cmd_render(args) -> None:
    """A sheet of automatic labels (yellow); with ``--anchors`` each is preceded by its human anchor (green)."""
    rows = read_labels(args.labels)
    rows = random.Random(args.seed).sample(rows, min(args.sample, len(rows)))
    if args.far:  # the hardest ones: furthest in time from the human label
        rows = sorted(read_labels(args.labels), key=lambda r: -abs(r["frame_index"] - r["anchor_frame"]))[: args.sample]
    labels, res = P.human_labels(args.data_root), resolver(args.data_root)
    wanted = defaultdict(set)
    for r in rows:
        wanted[r["clip"]] |= {r["frame_index"], r["anchor_frame"]}
    frames = {}
    for stem, fs in wanted.items():
        lab = labels[canonical_clip_id(stem)]
        frames[stem] = decode(find_video(res, lab), fs)
    tiles = []
    for r in rows:
        img = frames[r["clip"]]
        if args.anchors:
            lab = labels[canonical_clip_id(r["clip"])]
            tiles.append(_tile(img[r["anchor_frame"]], lab.balls[r["anchor_frame"]], (0, 255, 0), r["clip"][:30]))
        tiles.append(_tile(img[r["frame_index"]], P.px(r["bbox"]), (0, 255, 255),
                           f"{r['frame_index'] - r['anchor_frame']:+d} c{r['det_conf']:.2f}"))  # fmt: skip
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(args.out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


def audit_marks_dir(root: Path) -> Path:
    return root / f"ball_gt_marks_{AUDIT_DATASET}"


def cmd_audit(args) -> None:
    """Submit the blind audit job (:mod:`~footy_track.ball_mining.propagate_audit`) in its own dataset, whose verdicts
    are never ingested (they measure the labels; they are not training data)."""
    from footy_track.ball_mining import traindata  # noqa: PLC0415
    from footy_track.labeller import datasets, jobs_client  # noqa: PLC0415

    cards = A.build_cards(read_labels(args.labels), P.human_labels(args.data_root), n=args.n, controls=args.controls,
                          seed=args.seed)  # fmt: skip
    print(dict(Counter(c["audit_kind"] for c in cards)))
    cdir, mdir = args.data_root / AUDIT_DATASET / "clips", audit_marks_dir(args.data_root)
    cdir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    datasets.register(AUDIT_DATASET, {"label": "Ball spot check", "clips_dir": str(cdir), "marks_dir": str(mdir),
                                      "ingest": False})  # fmt: skip
    cards, report = traindata.link_cards(cards, cdir, data_root=args.data_root, resolver=resolver(args.data_root))
    print(report)
    # no branch in the requester, and nothing in the words, that says where the boxes come from
    job = jobs_client.submit(
        "Ball spot check", "ball_check", cards, dataset=AUDIT_DATASET, key=args.key, prepare=True, device="phone",
        requester={"host": socket.gethostname()},
        why=f"{len(cards)} cards: is the box on the match ball? If the ball is elsewhere, drag the box onto it; "
            "answer unsure if you cannot tell.")  # fmt: skip
    print(json.dumps(job, indent=1))


def cmd_score(args) -> None:
    from footy_track.labeller import jobs_client  # noqa: PLC0415

    items = jobs_client.get(args.job)["items"]
    print(json.dumps(A.score(items, read_live_verdicts(audit_marks_dir(args.data_root))), indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--data-root", type=Path, default=DATA_ROOT)
        return p

    p = add("plan", cmd_plan)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--shard", default="", help="I/K: the I-th of K shards of --max-mb videos")
    p.add_argument("--count-shards", action="store_true")
    p.add_argument("--max-mb", type=int, default=700)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-tracked", type=Path, nargs="+", help="raw dirs: plan only the anchors they do not hold")
    p = add("track", cmd_track)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--time-limit", type=float, default=0, help="stop between clips after this many seconds")
    p.add_argument("--device", default="cuda")
    p = add("labels", cmd_labels)
    p.add_argument("--raw", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, default=LABELS_DIR)
    p.add_argument("--allow-partial", action="store_true", help="write labels although anchors are missing from --raw")
    p = add("render", cmd_render)
    p.add_argument("--labels", type=Path, default=LABELS_DIR)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sample", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--anchors", action="store_true")
    p.add_argument("--far", action="store_true")
    p = add("audit", cmd_audit)
    p.add_argument("--labels", type=Path, default=LABELS_DIR)
    p.add_argument("--n", type=int, default=100, help="cards in the job, controls included")
    p.add_argument("--controls", type=int, default=10, help="known balls, and as many known non-balls")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--key", default="t75/spot-check-2")
    p = add("score", cmd_score)
    p.add_argument("--job", required=True)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
