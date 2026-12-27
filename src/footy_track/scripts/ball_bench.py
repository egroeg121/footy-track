"""The ball benchmark CLI (todo T-70): detect once on the GPU, score any tracker on the CPU.

    # which frames to detect (where the panel files are)
    python -m footy_track.scripts.ball_bench plan --out panel_manifest.json
    # on the GPU box, resumable
    python -m footy_track.scripts.ball_bench detect --weights W.pt --imgsz 1280 --manifest panel_manifest.json \\
        --clips CLIPS --out CACHE_ROOT
    # CPU
    python -m footy_track.scripts.ball_bench score --cache <root>/<sha8>-<imgsz> --tracker viterbi \\
        --name prod1280-viterbi [--baseline prod1280-online]
    python -m footy_track.scripts.ball_bench table [NAME ...]

See ``docs/ball-bench.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from footy_track import splits
from footy_track.ball_eval import detection_replay as dr

#: Source frames detected either side of a panel window (or a marked frame).
CONTEXT_FRAMES = 200
CONF_FLOOR = 0.02
TOP_K = 30
PLAYER_MIN_CONF = 0.5


def bench_dir() -> Path:
    return splits.data_root() / "ball_bench"


def merge_ranges(spans: list[tuple[int, int]]) -> list[list[int]]:
    """Union of inclusive frame ranges."""
    out: list[list[int]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def panel_manifest(panels: list[dict], context: int = CONTEXT_FRAMES) -> dict:
    spans: dict[str, list[tuple[int, int]]] = {}
    for p in panels:
        for w in p["windows"]:
            span = (max(0, min(w["frames"]) - context), max(w["frames"]) + context)
            spans.setdefault(w["clip"], []).append(span)
    return {"clips": {c: merge_ranges(s) for c, s in sorted(spans.items())}}


def marks_manifest(marks: list[Path], context: int = CONTEXT_FRAMES) -> dict:
    """Ranges round every human ball mark of the TRAIN-split clips of ``marks`` (held-out and eval clips refused)."""
    spans: dict[str, list[tuple[int, int]]] = {}
    for d in marks:
        for clip, gt in dr.load_gt(d).items():
            if splits.split_of_name(clip) != splits.TRAIN:
                continue
            frames = gt.marks[dr.HUMAN]
            spans.setdefault(clip, []).extend((max(0, f - context), f + context) for f in frames)
    return {"clips": {c: merge_ranges(s) for c, s in sorted(spans.items()) if s}}


def weights_sha8(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:8]


# ------------------------------------------------------------------------------ detect


def _frames(video: Path, ranges: list[list[int]]):
    """``(index, frame)`` of every wanted frame, decoded in order (seeking is not exact)."""
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    i = 0
    for a, b in ranges:
        while i <= b and cap.grab():
            if i >= a:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield i, frame
            i += 1
    cap.release()


def _prefetch(items, size: int = 32):
    """``items`` decoded on a second thread, so the GPU does not wait for the video."""
    q: queue.Queue = queue.Queue(maxsize=size)
    end = object()

    def read() -> None:
        try:
            for item in items:
                q.put(item)
            q.put(end)
        except BaseException as e:  # noqa: BLE001 - re-raised by the reader
            q.put(e)

    threading.Thread(target=read, daemon=True).start()
    while (item := q.get()) is not end:
        if isinstance(item, BaseException):
            raise item
        yield item


class Detector:
    """Ball candidates (and player boxes) of an ultralytics checkpoint, predicting as inference does."""

    def __init__(self, weights: Path, imgsz: int) -> None:
        from ultralytics import YOLO  # noqa: PLC0415

        from footy_track.device import pick_device, use_half  # noqa: PLC0415

        self.model = YOLO(str(weights))
        self.device = pick_device()
        self.half = use_half(self.device)
        self.imgsz = imgsz
        names = dict(self.model.names)
        by_name = {v: k for k, v in names.items()}
        self.ball = by_name.get("in_play_ball", by_name.get("ball"))
        if self.ball is None:
            raise ValueError(f"{weights}: no ball class in {names}")
        self.players = {k for k, v in names.items() if v in ("player", "goalkeeper", "referee")}
        #: 4 = the prior-conditioned checkpoints: RGB plus a prior heatmap, left empty here
        self.channels = int(getattr(self.model.model, "yaml", {}).get("channels", 3))

    def __call__(self, frames: list) -> list[tuple[list, list]]:
        """Per frame: ``(ball rows, player rows)``, each ``[x, y, w, h, conf]`` normalised top-left."""
        import numpy as np  # noqa: PLC0415

        if self.channels == 4:
            frames = [np.dstack([f[..., ::-1], np.zeros(f.shape[:2], f.dtype)]) for f in frames]
        results = self.model.predict(
            frames, imgsz=self.imgsz, conf=CONF_FLOOR, iou=0.9, device=self.device, half=self.half, verbose=False
        )
        out = []
        for res in results:
            balls, players = [], []
            b = res.boxes
            for (x1, y1, x2, y2), conf, cls in zip(b.xyxyn.tolist(), b.conf.tolist(), b.cls.tolist(), strict=True):
                row = [round(v, 5) for v in (x1, y1, x2 - x1, y2 - y1)] + [round(conf, 4)]
                if int(cls) == self.ball:
                    balls.append(row)
                elif int(cls) in self.players and conf >= PLAYER_MIN_CONF:
                    players.append(row)
            balls.sort(key=lambda r: -r[4])
            out.append((balls[:TOP_K], players))
        return out


def _done(path: Path, ranges: list[list[int]]) -> bool:
    if not path.is_file():
        return False
    with path.open() as fh:
        return json.loads(fh.readline())["meta"].get("ranges") == ranges


def _write_lines(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    os.replace(tmp, path)


def detect(weights: Path, imgsz: int, manifest: Path, clips: Path, out: Path, batch: int) -> None:
    import cv2  # noqa: PLC0415

    want = json.loads(manifest.read_text())["clips"]
    sha = weights_sha8(weights)
    out = out / f"{sha}-{imgsz}"
    out.mkdir(parents=True, exist_ok=True)
    detector = None
    total, start, absent = 0, time.time(), []
    for n, (clip, ranges) in enumerate(want.items(), 1):
        path = out / f"{clip}.jsonl"
        if _done(path, ranges):
            continue
        video = clips / f"{clip}.mp4"
        if not video.is_file():
            absent.append(clip)
            continue
        cap = cv2.VideoCapture(str(video))
        size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if not all(size):
            raise FileNotFoundError(f"Cannot open video: {video}")
        detector = detector or Detector(weights, imgsz)
        rows, boxes, pending = [], [], []

        def flush() -> None:
            for (i, _), (balls, players) in zip(pending, detector([f for _, f in pending]), strict=True):  # noqa: B023
                rows.append({"f": i, "c": balls})  # noqa: B023
                boxes.append({"f": i, "p": players})  # noqa: B023
            pending.clear()  # noqa: B023

        for item in _prefetch(_frames(video, ranges)):
            pending.append(item)
            if len(pending) >= batch:
                flush()
        if pending:
            flush()
        meta = {
            "clip": clip, "frame_size": size, "fps": fps, "weights": str(weights), "weights_sha8": sha,
            "imgsz": imgsz, "detect_conf": CONF_FLOOR, "top_k": TOP_K, "half": detector.half,
            "channels": detector.channels, "ranges": ranges,
        }  # fmt: skip
        if detector.players:
            (out / "boxes").mkdir(exist_ok=True)
            _write_lines(out / "boxes" / f"{clip}.jsonl", boxes)
        _write_lines(path, [{"meta": meta}, *rows])  # last: its presence means the clip is done
        total += len(rows)
        rate = total / (time.time() - start)
        print(f"[{n}/{len(want)}] {clip}: {len(rows)} frames ({rate:.1f} frames/s)", flush=True)
    if absent:
        raise SystemExit(f"{len(absent)} clips have no video in {clips} (run again when they do): {absent[:3]}")
    print(f"done: {out}", flush=True)


# ------------------------------------------------------------------------------ score


def _code_sha() -> str | None:
    from footy_track.utils import get_project_root  # noqa: PLC0415

    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=get_project_root(), capture_output=True, text=True, check=True,
        )  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def read_runs(path: Path) -> dict[str, dict]:
    """The latest record of each run name."""
    if not path.is_file():
        return {}
    return {r["name"]: r for r in map(json.loads, path.read_text().splitlines())}


def run_score(
    cache_dir: Path,
    tracker: str,
    name: str,
    *,
    baseline: str | None = None,
    record: bool = True,
    out: Path | None = None,
    root: Path | None = None,
    draws: int = 2000,
) -> dict:
    """Replay ``tracker`` over the cache, score it, save its predictions and append the record to ``runs.jsonl``."""
    from footy_track.ball_eval import bench  # noqa: PLC0415
    from footy_track.ball_eval import panel_score as PS  # noqa: N812, PLC0415

    out = out or bench_dir()
    panels = bench.load_panels(root=root)
    human = bench.load_human(panels, root=root)
    caches = bench.load_caches(cache_dir, panels)
    base_preds = None
    if baseline:
        runs = read_runs(out / "runs.jsonl")
        if baseline not in runs:
            raise ValueError(f"no run named {baseline!r} in {out / 'runs.jsonl'}")
        base_preds = PS.load_predictions(out / "preds" / f"{baseline}.jsonl")
    points, path = bench.run_tracker(bench.make_tracker(tracker), caches)
    preds = bench.panel_predictions(points, panels)
    rec = {
        "name": name,
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cache": str(cache_dir),
        "tracker": tracker,
        "code": _code_sha(),
        "baseline": baseline,
        "halves": bench.score_run(panels, human, caches, preds, path, baseline=base_preds, draws=draws, root=root),
    }
    if record:
        pred_path = out / "preds" / f"{name}.jsonl"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        _write_lines(pred_path, [{"clip": c, "frame": f, "x": x, "y": y, "score": s} for (c, f), (x, y, s) in preds.items()])
        rec["predictions"] = str(pred_path)
        with (out / "runs.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
    return rec


TABLE_HEAD = (
    "| run | half | F1@10 (95% CI) | F1@25 | recall@10 | precision@10 | false-ball | ceiling@10 / @25 "
    "| coverage | jumps/min | blind F1@10 | diff F1@10 |\n|---|---|---|---|---|---|---|---|---|---|---|---|"
)


def table_rows(rec: dict) -> list[str]:
    def v(cell) -> str:
        x = cell["est"] if isinstance(cell, dict) else cell
        return "-" if x is None else f"{x:.3f}"

    def ci(cell) -> str:
        return "-" if cell["est"] is None else f"{cell['est']:.3f} ({cell['lo']:.3f}, {cell['hi']:.3f})"

    rows = []
    for half, h in rec["halves"].items():
        a, b = h["r10"], h["r25"]
        diff = f"{ci(h['diff_f1']['r10'])} vs {rec['baseline']}" if "diff_f1" in h else ""
        blind = v(h["blind"]["r10"]["f1"]) if "blind" in h else "-"
        rows.append(
            f"| {rec['name']} | {half} | {ci(a['f1'])} | {v(b['f1'])} | {v(a['recall'])} | {v(a['precision'])} "
            f"| {v(a['false_ball'])} | {v(a['ceiling'])} / {v(b['ceiling'])} | {h['coverage']:.3f} "
            f"| {h['jumps_per_min']:.1f} | {blind} | {diff} |"
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="write the manifest of frames to detect")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--marks", type=Path, nargs="+", help="mark folders: TRAIN-split marked frames instead of the panel")
    p.add_argument("--context", type=int, default=CONTEXT_FRAMES, help="source frames either side")
    d = sub.add_parser("detect", help="run a detector over a manifest (GPU)")
    d.add_argument("--weights", type=Path, required=True)
    d.add_argument("--imgsz", type=int, required=True)
    d.add_argument("--manifest", type=Path, required=True)
    d.add_argument("--clips", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True, help="cache root; <sha8>-<imgsz> is added")
    d.add_argument("--batch", type=int, default=4)
    s = sub.add_parser("score", help="replay a tracker over a cache and score it on the panel")
    s.add_argument("--cache", type=Path, required=True)
    s.add_argument("--tracker", required=True, help="top1:conf=0.5 | online | bidirectional | viterbi | module:function")
    s.add_argument("--name", required=True)
    s.add_argument("--baseline", help="name of a recorded run: paired F1 difference against it")
    s.add_argument("--no-record", action="store_true")
    t = sub.add_parser("table", help="markdown table of recorded runs")
    t.add_argument("names", nargs="*")
    args = ap.parse_args(argv)

    if args.cmd == "plan":
        if args.marks:
            doc = marks_manifest(args.marks, args.context)
        else:
            from footy_track.ball_eval import bench  # noqa: PLC0415

            doc = panel_manifest(bench.load_panels(), args.context)
        args.out.write_text(json.dumps(doc, indent=1))
        frames = sum(b - a + 1 for r in doc["clips"].values() for a, b in r)
        print(f"{len(doc['clips'])} clips, {frames} frames -> {args.out}")
    elif args.cmd == "detect":
        detect(args.weights, args.imgsz, args.manifest, args.clips, args.out, args.batch)
    elif args.cmd == "score":
        rec = run_score(args.cache, args.tracker, args.name, baseline=args.baseline, record=not args.no_record)
        print("\n".join([TABLE_HEAD, *table_rows(rec)]))
    else:
        runs = read_runs(bench_dir() / "runs.jsonl")
        print(TABLE_HEAD)
        for name in args.names or runs:
            print("\n".join(table_rows(runs[name])))


if __name__ == "__main__":
    main()
