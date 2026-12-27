"""Similar-scene mining (todo T-70): ``train`` scenes that look like the held-out ball failures.

    W=runs/similar   # git-ignored
    python -m footy_track.scripts.ball_similar_scenes queries --results r.json -o $W/queries.jsonl
    python -m footy_track.scripts.ball_similar_scenes train-clips -o $W/train_clips.json
    heavy --on desktop --with $W/train_clips.json --out $W/candidates.jsonl \\
        python -m footy_track.scripts.ball_similar_scenes candidates --clips $W/train_clips.json -o $W/candidates.jsonl
    python -m footy_track.scripts.ball_similar_scenes tasks $W/queries.jsonl $W/candidates.jsonl -o $W/tasks.jsonl
    heavy --gpu --with $W ... embed --tasks $W/tasks.jsonl -o $W/vectors.parquet
    python -m footy_track.scripts.ball_similar_scenes ingest $W/vectors.parquet

``tasks`` leaves out everything the feature store already holds, so nothing is embedded twice.
"""

from __future__ import annotations

import argparse
import json

from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from footy_track import splits
from footy_track.ball_mining import similar as sim
from footy_track.ball_mining import traindata
from footy_track.feature_store.embeddings import EmbeddingStore, embedding_key
from footy_track.feature_store.lock import default_db_path, store_lock

#: The stored inference runs of the three query matches (feature store ``inference_run``).
QUERY_RUNS = {
    "brentford-vs-chelsea-2026-27": "web_2b447dc54fea",
    "everton-vs-crystal-palace-2026-27": "web_c7a95f33ff57",
    "arsenal_nottinghamforest": "web_7d9f720afd64",
}
MARKS = "ball_gt_marks_ball_eval_v1"
#: The labeller dataset of the training cards (the one of the earlier "Ball mining" rounds).
DATASET = "ball_mining_train"
TRAIN_MATCHES = (
    "chelsea-vs-hull-city-2026-27",
    "leeds-united-vs-crystal-palace-2026-27",
    "liverpool-vs-manchester-united-2026-27",
    "nottingham-forest-vs-arsenal-2026-27",
    "tottenham-hotspur-vs-newcastle-united-2026-27",
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def segment_video(clip: str) -> Path:
    match = clip.rsplit("_seg", 1)[0]
    return splits.data_root() / match / "split_video_broadcast_frames" / f"{clip}.mp4"


def stored_boxes(clips_frames: dict[str, set[int]]) -> tuple[dict, dict, dict]:
    """``(ball detections, reported ball, people)`` per ``(clip, frame)`` from the query matches' stored runs."""
    import duckdb  # noqa: PLC0415

    dets: dict = defaultdict(list)
    track: dict = {}
    people: dict = defaultdict(list)
    db = default_db_path()
    with store_lock(db, exclusive=False, timeout=120):
        con = duckdb.connect(str(db), read_only=True)
        for match, run in QUERY_RUNS.items():
            want = [(c, f) for c, fs in clips_frames.items() if sim.query_match(c) == match for f in fs]
            if not want:
                continue
            con.execute("CREATE OR REPLACE TEMP TABLE want (game_id VARCHAR, frame_index INTEGER)")
            con.executemany("INSERT INTO want VALUES (?,?)", want)
            join = "JOIN want USING (game_id, frame_index) WHERE run_id = ?"
            cols = "game_id, frame_index, bbox_x, bbox_y, bbox_w, bbox_h"
            for c, f, *box, label in con.execute(f"SELECT {cols}, label FROM inference_detection {join}", [run]).fetchall():
                if label == "in_play_ball":
                    dets[c, f].append(tuple(box))
                elif label in ("player", "referee", "player_sub", "person"):
                    people[c, f].append(tuple(box))
            for c, f, *box in con.execute(f"SELECT {cols} FROM inference_ball_track {join}", [run]).fetchall():
                if box[0] is not None:
                    track[c, f] = tuple(box)
        con.close()
    return dets, track, people


def build_queries(results: dict, marks_root: Path) -> list[dict]:
    from_job = sim.job_queries(results)
    marks = {}
    for path in sorted(marks_root.glob("*.jsonl")):
        if sim.query_match(path.stem):
            marks[path.stem] = read_jsonl(path)
    frames: dict[str, set[int]] = defaultdict(set)
    for clip, rows in marks.items():
        frames[clip] |= {r["frame_index"] for r in rows}
    for q in from_job:
        frames[q["clip"]].add(q["frame_index"])
    dets, track, people = stored_boxes(frames)
    out = list(from_job)
    for clip, rows in marks.items():
        here = {f: v for (c, f), v in dets.items() if c == clip}
        reported = {f: v for (c, f), v in track.items() if c == clip}
        out += sim.mark_queries(clip, rows, here, reported)
    seen: list[dict] = []
    for q in out:
        same = (q["clip"], q["frame_index"], q["qtype"])
        if any((o["clip"], o["frame_index"], o["qtype"]) == same and sim.distance_px(o["ball"], q["ball"]) < 20 for o in seen):
            continue
        p = sim.nearest_player(q["ball"], people.get((q["clip"], q["frame_index"]), []))
        seen.append({**q, "player": list(p) if p else None, "source": "query"})
    return seen


def cmd_queries(a) -> None:
    queries = build_queries(json.loads(a.results.read_text()), splits.data_root() / MARKS)
    images = a.out.parent / "query_frames"
    images.mkdir(parents=True, exist_ok=True)
    by_clip: dict[str, list[dict]] = defaultdict(list)
    for q in queries:
        by_clip[q["clip"]].append(q)
    for clip, rows in sorted(by_clip.items()):
        for frame, image in sim.read_frames(segment_video(clip), [q["frame_index"] for q in rows]):
            path = images / f"{clip}_{frame}.jpg"
            cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            for q in rows:
                if q["frame_index"] == frame:
                    q["image"] = str(path.relative_to(a.out.parent))
    write_jsonl(a.out, queries)
    print(Counter((q["match"], q["qtype"], q["origin"]) for q in queries))


def cmd_train_clips(a) -> None:
    """The clips of the mined matches the split authority calls train."""
    out = []
    for match in TRAIN_MATCHES:
        root = a.runs / match
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            if splits.split_of_name(d.name) == splits.TRAIN:
                out.append([match, d.name])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out))
    print(f"{len(out)} train clips", Counter(m for m, _ in out))


def cmd_candidates(a) -> None:
    out = []
    for match, clip in json.loads(a.clips.read_text()):
        root = a.mining.expanduser() / match
        out += sim.clip_candidates(root / "out" / clip, clip, match, str(root / "clips" / f"{clip}.mp4"), a.every_s)
    write_jsonl(a.out, out)
    print(len(out), Counter(c["source"] for c in out))


def cmd_tasks(a) -> None:
    store = EmbeddingStore(a.store)
    items = [i for p in a.items for i in read_jsonl(p)]
    want = [{**w, "_item": n} for n, it in enumerate(items) for w in sim.wanted(it)]
    kinds: dict[int, list[str]] = defaultdict(list)
    for w in store.missing(want):
        kinds[w["_item"]].append(w["kind"])
    tasks = [{**items[n], "kinds": k} for n, k in sorted(kinds.items())]
    write_jsonl(a.out, tasks)
    print(f"{sum(len(k) for k in kinds.values())} of {len(want)} vectors to compute, {len(tasks)} items")


def cmd_embed(a) -> None:
    """GPU step: needs only torch / transformers, not the store or the split registers."""
    import torch  # noqa: PLC0415
    from transformers import AutoModel  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(sim.MODEL).eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    rows: list[dict] = []
    batches: dict[str, list] = defaultdict(list)  # "frame" and "square" have different sizes

    def flush(shape: str) -> None:
        batch, batches[shape] = batches[shape], []
        if not batch:
            return
        x = torch.from_numpy(np.stack([b[0] for b in batch])).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.inference_mode(), torch.autocast(device, enabled=device == "cuda"):
            h = model(pixel_values=(x - mean) / std).last_hidden_state.float()
        cls = h[:, 0].cpu().numpy()
        side = sim.INPUT // 14
        mid = side // 2
        for i, (_, item, kinds) in enumerate(batch):
            for kind in kinds:
                if kind == "patch":
                    grid = h[i, 1:].reshape(side, side, -1)
                    vector = grid[mid - 1 : mid + 1, mid - 1 : mid + 1].mean((0, 1)).cpu().numpy()
                else:
                    vector = cls[i]
                box = sim.object_box(item, kind)
                rows.append({"clip": item["clip"], "frame_index": item["frame_index"], "kind": kind, "box": box,
                             "vector": vector})  # fmt: skip

    def take(item: dict, image: np.ndarray) -> None:
        square = {"context": ["context", "patch"], "patch": ["context", "patch"]}
        done = set()
        for kind in item["kinds"]:
            if kind in done:
                continue
            kinds = [k for k in square.get(kind, [kind]) if k in item["kinds"]]
            done.update(kinds)
            picture = sim.crop(image, item, "context" if kind == "patch" else kind)
            shape = "frame" if kind == "frame" else "square"
            batches[shape].append((picture[:, :, ::-1].copy(), item, kinds))
            if len(batches[shape]) >= a.batch:
                flush(shape)

    tasks = read_jsonl(a.tasks)
    videos: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        if "image" in t:
            take(t, cv2.imread(str(a.tasks.parent / t["image"])))
        else:
            videos[t["video"]].append(t)
    for n, (video, items) in enumerate(sorted(videos.items())):
        by_frame: dict[int, list[dict]] = defaultdict(list)
        for t in items:
            by_frame[t["frame_index"]].append(t)
        for frame, image in sim.read_frames(video, by_frame):
            for t in by_frame[frame]:
                take(t, image)
        if n % 20 == 0:
            print(f"video {n + 1}/{len(videos)}, {len(rows)} vectors", flush=True)
    for shape in list(batches):
        flush(shape)
    table = {k: [r[k] for r in rows] for k in ("clip", "frame_index", "kind", "box", "vector")}
    pq.write_table(pa.table(table), a.out, compression="zstd")
    print(f"{len(rows)} vectors -> {a.out}")


def cmd_ingest(a) -> None:
    store = EmbeddingStore(a.store)
    n = 0
    for path in a.vectors:
        rows = pq.read_table(path).to_pylist()
        n += store.add({**r, "model": sim.MODEL, "version": sim.VERSION} for r in rows)
    backup = store.register()
    size = sum(p.stat().st_size for p in store.root.glob("part-*.parquet"))
    print(f"added {n} vectors; store {store.root} is {size / 1e6:.1f} MB; database backup: {backup}")


# ---------------------------------------------------------------------------
# Looking at the neighbours
# ---------------------------------------------------------------------------


def vectors_for(store: EmbeddingStore, items: list[dict], kind: str) -> tuple[list[dict], np.ndarray]:
    """The items that have a stored vector of ``kind``, and those vectors (unit length)."""
    rows, matrix = store.load(sim.MODEL, sim.VERSION, kind)
    at = {r["key"]: i for i, r in enumerate(rows)}
    have, index = [], []
    for it in items:
        if kind != "frame" and not it.get("ball"):
            continue
        if kind == "player" and not it.get("player"):
            continue
        key = embedding_key(it["clip"], it["frame_index"], kind, sim.object_box(it, kind), sim.MODEL, sim.VERSION)
        if key in at:
            have.append(it)
            index.append(at[key])
    return have, matrix[index] if index else np.zeros((0, 384), np.float32)


def thumbnails(items: list[dict], root: Path, side: int = 224, kind: str = "context") -> list[np.ndarray]:
    """One picture per item (its ``context`` crop, the whole frame without a box), ball marked."""
    out: list = [None] * len(items)
    videos: dict[Path, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for n, it in enumerate(items):
        if "image" in it:
            out[n] = _mark(cv2.imread(str(root / it["image"])), it, side, kind)
        else:
            videos[segment_video(it["clip"])][it["frame_index"]].append(n)
    for video, frames in videos.items():
        for frame, image in sim.read_frames(video, frames):
            for n in frames[frame]:
                out[n] = _mark(image, items[n], side, kind)
    return out


def _mark(image: np.ndarray, item: dict, side: int, kind: str) -> np.ndarray:
    box = item.get("ball")
    if not box or kind == "frame":
        return cv2.resize(image, (int(side * 16 / 9), side))
    h, w = image.shape[:2]
    image = image.copy()
    x0, y0, x1, y1 = int(box[0] * w), int(box[1] * h), int((box[0] + box[2]) * w), int((box[1] + box[3]) * h)
    cv2.rectangle(image, (x0 - 6, y0 - 6), (x1 + 6, y1 + 6), (0, 255, 255), 1)
    cx, cy = (box[0] + box[2] / 2) * w, (box[1] + box[3] / 2) * h
    return sim.square_crop(image, cx, cy, sim.CONTEXT_SIDE * w / 1280, side)


def sheet(rows: list[tuple[str, list[np.ndarray]]], path: Path, label_w: int = 150) -> None:
    """A contact sheet: one labelled row per entry, the first picture (the query) set off with a white bar."""
    height = max(p.shape[0] for _, ps in rows for p in ps)
    width = label_w + max(sum(p.shape[1] + 2 for p in ps) + 8 for _, ps in rows)
    out = np.zeros(((height + 4) * len(rows), width, 3), np.uint8)
    for i, (label, pictures) in enumerate(rows):
        y, x = i * (height + 4), label_w
        for j, line in enumerate(label.split("|")):
            cv2.putText(out, line, (4, y + 20 + 18 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        for n, p in enumerate(pictures):
            out[y : y + p.shape[0], x : x + p.shape[1]] = p
            x += p.shape[1] + 2
            if n == 0:
                out[y : y + height, x : x + 6] = 255
                x += 8
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 85])


def cmd_compare(a) -> None:
    """Which kind of embedding finds like with like. (1) On the Ball mining 1 answers, the share of a failed card's
    nearest cards *of other matches* that also failed, against the base rate. (2) A sheet of train neighbours."""
    store = EmbeddingStore(a.store)
    queries = read_jsonl(a.queries)
    labelled = [q for q in queries if q["origin"] == "job" and q["qtype"] in ("ok", "false_fire")]
    for kind in sim.KINDS:
        items, m = vectors_for(store, labelled, kind)
        bad = np.array([i["qtype"] == "false_fire" for i in items])
        match = np.array([i["match"] for i in items])
        hits, base = [], []
        for n in np.flatnonzero(bad):
            other = np.flatnonzero(match != match[n])
            near = other[np.argsort(-(m[other] @ m[n]))[:5]]
            hits.append(bad[near].mean())
            base.append(bad[other].mean())
        print(f"{kind:8} n={len(items)} failed={bad.sum()} neighbours failed {np.mean(hits):.2f} vs base {np.mean(base):.2f}")
    if not a.sheet:
        return
    candidates = read_jsonl(a.candidates)
    picked = [q for q in queries if q["qtype"] != "ok"]
    random.Random(a.seed).shuffle(picked)
    picked = picked[: a.n]
    found: dict[str, list] = {}
    for kind in sim.KINDS:
        items, m = vectors_for(store, candidates, kind)
        _, qm = vectors_for(store, picked, kind)
        have, _ = vectors_for(store, picked, kind)
        for q, v in zip(have, qm, strict=True):
            near = sim.retrieve(v[None], items, m, a.k, sim.Dedupe(per_clip=1))
            found[f"{picked.index(q)}:{kind}"] = [items[i] for i, _, _ in near]
    flat = picked + [i for v in found.values() for i in v]
    pictures = thumbnails(flat, a.queries.parent, side=a.side)
    by_id = {id(i): p for i, p in zip(flat, pictures, strict=True)}
    for n, q in enumerate(picked):
        rows = [
            (f"q{n} {q['qtype']}|{kind}", [by_id[id(q)], *[by_id[id(i)] for i in found[f"{n}:{kind}"]]])
            for kind in sim.KINDS
            if f"{n}:{kind}" in found
        ]
        sheet(rows, a.sheet / f"q{n:02d}.jpg")


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------


def query_id(q: dict) -> str:
    return f"{q['clip']}|{q['frame_index']}|{q['qtype']}|{q['ball'][0]:.3f}"


def select(a, qtype: str, n_total: int, dedupe: sim.Dedupe) -> tuple[list[dict], dict]:
    """``(cards, per-type counts)``: retrieved train candidates per scene type, then random controls."""
    store = EmbeddingStore(a.store)
    types = json.loads(a.types.read_text())
    queries = [q for q in read_jsonl(a.queries) if q["qtype"] == qtype]
    groups: dict[str, list[dict]] = defaultdict(list)
    for q in queries:
        if types["queries"].get(query_id(q)):
            groups[types["queries"][query_id(q)]].append(q)
    candidates = [c for c in read_jsonl(a.candidates) if c["source"] in sim.SOURCES[qtype]]
    n_control = round(n_total * a.control_share)
    share = sim.quotas({k: len(v) for k, v in groups.items()}, n_total - n_control)
    picked, counts = [], {}
    # rarest first, so a common type cannot use up the near-duplicates a rare one needs
    for name in sorted(groups, key=lambda k: len(groups[k])):
        kind = types["kind"].get(name, types["kind"]["default"])
        items, m = vectors_for(store, candidates, kind)
        asked, qm = vectors_for(store, groups[name], kind)
        found = sim.retrieve(qm, items, m, share[name], dedupe)
        counts[name] = {"failures": len(groups[name]), "kind": kind, "cards": len(found),
                        "median_cosine": float(np.median([s for *_, s in found])) if found else None}  # fmt: skip
        picked += [
            {**items[i], "scene_type": name, "sample": "retrieved", "similarity": round(s, 4), "embedding": kind,
             "like": query_id(asked[q])}
            for i, q, s in found
        ]  # fmt: skip
    rng = random.Random(a.seed)
    picked += [
        {**c, "scene_type": "control", "sample": "control"}
        for c in sim.controls(candidates, [p["source"] for p in picked], n_control, dedupe, rng)
    ]
    rng.shuffle(picked)
    return picked, counts


def cmd_cards(a) -> None:
    """Items of the two jobs: inline ``ball_check`` cards for false fires, ``ball_place`` frames for misses."""
    taken = [i for p in a.exclude_job for i in json.loads(p.read_text())["items"]]
    dedupe = sim.Dedupe(per_clip=a.per_clip, gap_s=2.0, taken=taken)
    checks, check_counts = select(a, "false_fire", a.n, dedupe)
    places, place_counts = select(a, "miss", a.n_miss, dedupe)
    keep = ("match", "scene_type", "sample", "similarity", "embedding", "like", "source")

    def card(c: dict) -> dict:
        hidden = {k: c[k] for k in keep if k in c}
        x, y, w, h = c["ball"]
        return {"clip": c["clip"], "frame_index": c["frame_index"], "bbox": {"x": x, "y": y, "w": w, "h": h},
                "det_conf": c["conf"], "stratum": f"{c['scene_type']}/{c['source']}", **hidden}  # fmt: skip

    def frame(c: dict) -> dict:
        return {"clip": c["clip"], "frame": c["frame_index"], "stratum": c["scene_type"],
                **{k: c[k] for k in keep if k in c}}  # fmt: skip

    data = splits.data_root()
    traindata.register_dataset(data, DATASET)
    for name, rows in (("cards", [card(c) for c in checks]), ("places", [frame(c) for c in places])):
        assert all(splits.split_of_name(r["clip"]) == splits.TRAIN for r in rows)
        rows, report = traindata.link_cards(rows, traindata.clips_dir(data, DATASET), data_root=data)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / f"items_{name}.json").write_text(json.dumps(rows, indent=1))
        print(name, len(rows), report)
    print(json.dumps({"false_fire": check_counts, "miss": place_counts}, indent=1))


def cmd_sheets(a) -> None:
    """One sheet per scene type: its queries, each next to what was picked for it, then random candidates."""
    types = json.loads(a.types.read_text())
    queries = {query_id(q): q for q in read_jsonl(a.queries)}
    rows = [r for p in a.items for r in json.loads(p.read_text())]
    candidates = {(c["clip"], c["frame_index"], c["source"]): c for c in read_jsonl(a.candidates)}

    def of(r: dict) -> dict:
        frame = r.get("frame_index", r.get("frame"))
        return candidates[r["clip"], frame, r["source"]]

    for name in sorted({r["scene_type"] for r in rows}):
        here = [r for r in rows if r["scene_type"] == name]
        here.sort(key=lambda r: r.get("like", ""))
        lines = []
        if name == "control":
            shown = [of(r) for r in here][: a.k * a.rows]
            pictures = thumbnails(shown, a.queries.parent, side=a.side)
            lines = [("random control", pictures[i : i + a.k]) for i in range(0, len(shown), a.k)]
        else:
            by_query: dict[str, list] = defaultdict(list)
            for r in here:
                by_query[r["like"]].append(of(r))
            for like, found in list(by_query.items())[: a.rows]:
                items = [queries[like], *found[: a.k]]
                lines.append((f"{name}|{types['kind'].get(name, types['kind']['default'])}",
                              thumbnails(items, a.queries.parent, side=a.side)))  # fmt: skip
        sheet(lines, a.out / f"{name.replace(' ', '_')}.jpg")
        print(name, len(here))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, help="embeddings dir (default: beside the feature store)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queries")
    q.add_argument("--results", type=Path, required=True, help="results of the Ball mining 1 job")
    q.add_argument("-o", "--out", type=Path, required=True)
    t = sub.add_parser("train-clips")
    t.add_argument("--runs", type=Path, default=splits.data_root() / "ball_mining_train" / "inference")
    t.add_argument("-o", "--out", type=Path, required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--clips", type=Path, required=True)
    c.add_argument("--mining", type=Path, default=Path("~/ball_mining"))
    c.add_argument("--every-s", type=float, default=0.75)
    c.add_argument("-o", "--out", type=Path, required=True)
    k = sub.add_parser("tasks")
    k.add_argument("items", nargs="+", type=Path)
    k.add_argument("-o", "--out", type=Path, required=True)
    e = sub.add_parser("embed")
    e.add_argument("--tasks", type=Path, required=True)
    e.add_argument("--batch", type=int, default=64)
    e.add_argument("-o", "--out", type=Path, required=True)
    m = sub.add_parser("compare")
    m.add_argument("--queries", type=Path, required=True)
    m.add_argument("--candidates", type=Path, required=True)
    m.add_argument("--sheet", type=Path)
    m.add_argument("--n", type=int, default=20)
    m.add_argument("--k", type=int, default=6)
    m.add_argument("--side", type=int, default=160)
    m.add_argument("--seed", type=int, default=1)
    d = sub.add_parser("cards")
    d.add_argument("--queries", type=Path, required=True)
    d.add_argument("--candidates", type=Path, required=True)
    d.add_argument("--types", type=Path, required=True, help="{queries: {id: scene type}, kind: {type|default: kind}}")
    d.add_argument("--exclude-job", type=Path, action="append", default=[], help="job file whose frames not to repeat")
    d.add_argument("--n", type=int, default=300)
    d.add_argument("--n-miss", type=int, default=80)
    d.add_argument("--control-share", type=float, default=0.15)
    d.add_argument("--per-clip", type=int, default=4)
    d.add_argument("--seed", type=int, default=70)
    d.add_argument("-o", "--out", type=Path, required=True)
    h = sub.add_parser("sheets")
    h.add_argument("items", nargs="+", type=Path)
    h.add_argument("--queries", type=Path, required=True)
    h.add_argument("--candidates", type=Path, required=True)
    h.add_argument("--types", type=Path, required=True)
    h.add_argument("--k", type=int, default=8)
    h.add_argument("--rows", type=int, default=8)
    h.add_argument("--side", type=int, default=150)
    h.add_argument("-o", "--out", type=Path, required=True)
    i = sub.add_parser("ingest")
    i.add_argument("vectors", nargs="+", type=Path)
    a = ap.parse_args(argv)
    globals()[f"cmd_{a.cmd.replace('-', '_')}"](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
