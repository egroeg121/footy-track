"""Similar-scene mining (todo T-70): ``train`` scenes that look like the held-out ball failures.

    W=runs/similar   # git-ignored
    python -m footy_track.scripts.ball_similar_scenes queries --results r.json -o $W/queries.jsonl   # reads the store
    python -m footy_track.scripts.ball_similar_scenes train-clips -o $W/train_clips.json
    heavy --on desktop --with $W/train_clips.json --out $W/candidates.jsonl \\
        python -m footy_track.scripts.ball_similar_scenes candidates --clips $W/train_clips.json -o $W/candidates.jsonl
    python -m footy_track.scripts.ball_similar_scenes tasks $W/queries.jsonl $W/candidates.jsonl -o $W/tasks.jsonl
    heavy --gpu --with $W/tasks.jsonl --with $W/videos --out $W/vectors.parquet \\
        python -m footy_track.scripts.ball_similar_scenes embed --tasks $W/tasks.jsonl -o $W/vectors.parquet
    python -m footy_track.scripts.ball_similar_scenes ingest $W/vectors.parquet

``tasks`` leaves out everything the feature store already holds, so nothing is embedded twice.

The next batch comes from the *training* answers, not the held-out failures. With ``candidates.jsonl`` already made::

    python -m footy_track.scripts.ball_similar_scenes train-queries -o $N/queries.jsonl
    python -m footy_track.scripts.ball_similar_scenes tasks $N/queries.jsonl -o $N/tasks.jsonl --batch-mb 900
    for b in $N/tasks/b*; do heavy --gpu --with $b --out $b/vectors.parquet \
        python -m footy_track.scripts.ball_similar_scenes embed --tasks $b/tasks.jsonl -o $b/vectors.parquet; done
    python -m footy_track.scripts.ball_similar_scenes ingest $N/tasks/b*/vectors.parquet
    # then
    python -m footy_track.scripts.ball_similar_scenes cards --queries $N/queries.jsonl --candidates $W/candidates.jsonl \
        --types $N/types.json --exclude-job $N/exclude.json --n-miss 0 -o $N/cards
    python -m footy_track.scripts.labelling_jobs submit --kind ball_check --dataset ball_mining_train \
        --items $N/cards/items_cards.json --prepare --title ... --key ...
"""

from __future__ import annotations

import argparse
import copy
import json
import random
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
        con.execute("SET threads = 2")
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
        if sim.query_match(path.stem) and "__" not in path.stem:  # "__b" files are the panel's QA repeats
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


def write_queries(queries: list[dict], out: Path, video_of) -> None:
    """Writes the queries and links their clips into ``videos/`` beside them: ``heavy --with`` sends those along."""
    videos = out.parent / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    for q in queries:
        link = videos / f"{q['clip']}.mp4"
        if not link.exists():
            link.symlink_to(video_of(q["clip"]))
        q["video"] = str(link)
    write_jsonl(out, queries)
    print(Counter((q["match"], q["qtype"], q["origin"]) for q in queries))


def cmd_queries(a) -> None:
    queries = build_queries(json.loads(a.results.read_text()), splits.data_root() / MARKS)
    write_queries(queries, a.out, segment_video)


#: The "scene type" of the candidates found from training answers.
TRAIN_TYPE = "like a training not-ball"


def cmd_train_queries(a) -> None:
    """The training ``not_ball`` answers as queries (and the ``ball`` answers as the real balls to tell them from), with
    the two files ``cards`` needs beside them: ``types.json``, and ``exclude.json`` = every card already asked."""
    data = splits.data_root()
    queries = sim.train_queries(v for d in a.dataset for v in traindata.training_verdicts(traindata.marks_dir(data, d)))
    write_queries(queries, a.out, lambda clip: (traindata.clips_dir(data) / f"{clip}.mp4").resolve(strict=True))
    types = {query_id(q): TRAIN_TYPE for q in queries if q["qtype"] == "false_fire"}
    (a.out.parent / "types.json").write_text(json.dumps({"queries": types, "kind": {"default": "patch"}}))
    asked = []
    for path in sorted((data / "labelling_jobs").glob("j-*.json")):
        job = json.loads(path.read_text())
        if job.get("status") != "cancelled" and job.get("dataset") in a.dataset:
            asked += [i for i in job["items"] if "frame_index" in i or "frame" in i]
    (a.out.parent / "exclude.json").write_text(json.dumps({"items": asked}))
    print(f"{len(types)} not-ball queries, {len(asked)} cards already asked")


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


def batches_by_size(tasks: list[dict], max_bytes: float) -> list[list[dict]]:
    """The tasks in groups whose videos add up to at most ``max_bytes`` (``heavy --with`` copies at most 1 GB)."""
    out: list[list[dict]] = [[]]
    size, seen = 0, set()
    for t in sorted(tasks, key=lambda t: t["video"]):
        extra = 0 if t["video"] in seen else Path(t["video"]).stat().st_size
        if out[-1] and size + extra > max_bytes:
            out.append([])
            size, seen, extra = 0, set(), Path(t["video"]).stat().st_size
        out[-1].append(t)
        seen.add(t["video"])
        size += extra
    return out


def cmd_tasks(a) -> None:
    store = EmbeddingStore(a.store)
    items = [i for p in a.items for i in read_jsonl(p)]
    want = [{**w, "_item": n} for n, it in enumerate(items) for w in sim.wanted(it)]
    kinds: dict[int, list[str]] = defaultdict(list)
    for w in store.missing(want):
        kinds[w["_item"]].append(w["kind"])
    tasks = [{**items[n], "kinds": k} for n, k in sorted(kinds.items())]
    print(f"{sum(len(k) for k in kinds.values())} of {len(want)} vectors to compute, {len(tasks)} items")
    if not a.batch_mb:
        write_jsonl(a.out, tasks)
        return
    # one folder per batch, holding its tasks and links to just its videos
    for n, batch in enumerate(batches_by_size(tasks, a.batch_mb * 1e6) if tasks else []):
        folder = a.out.with_suffix("") / f"b{n:02d}"
        (folder / "videos").mkdir(parents=True, exist_ok=True)
        for t in batch:
            link = folder / "videos" / Path(t["video"]).name
            if not link.exists():
                link.symlink_to(Path(t["video"]).resolve(strict=True))
            t["video"] = str(link)
        write_jsonl(folder / "tasks.jsonl", batch)
        print(folder)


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


def thumb_name(item: dict) -> str:
    box = item.get("ball")
    at = "-" if not box else f"{box[0]:.4f}_{box[1]:.4f}"
    return f"{item['clip']}_{item['frame_index']}_{at}.jpg"


def thumbnail(image: np.ndarray, item: dict, side: int = 192) -> np.ndarray:
    """The item's ``context`` crop with its ball box marked; the whole frame when it has no box."""
    box = item.get("ball")
    if not box:
        return cv2.resize(image, (side, side))
    h, w = image.shape[:2]
    image = image.copy()
    x0, y0, x1, y1 = int(box[0] * w), int(box[1] * h), int((box[0] + box[2]) * w), int((box[1] + box[3]) * h)
    cv2.rectangle(image, (x0 - 6, y0 - 6), (x1 + 6, y1 + 6), (0, 255, 255), 1)
    cx, cy = (box[0] + box[2] / 2) * w, (box[1] + box[3] / 2) * h
    return sim.square_crop(image, cx, cy, sim.CONTEXT_SIDE * w / 1280, side)


def cmd_thumbs(a) -> None:
    """One small picture per item, for the contact sheets (CPU, decodes every clip)."""
    cv2.setNumThreads(2)
    videos: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for item in [i for p in a.items for i in read_jsonl(p)]:
        videos[item["video"]][item["frame_index"]].append(item)
    a.out.mkdir(parents=True, exist_ok=True)
    for video, frames in sorted(videos.items()):
        for frame, image in sim.read_frames(video, frames):
            for item in frames[frame]:
                cv2.imwrite(str(a.out / thumb_name(item)), thumbnail(image, item), [cv2.IMWRITE_JPEG_QUALITY, 80])


def thumbnails(items: list[dict], root: Path, side: int) -> list[np.ndarray]:
    return [cv2.resize(cv2.imread(str(root / thumb_name(i))), (side, side)) for i in items]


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
    """Which kind of embedding finds like with like. (1) On the Ball mining 1 answers, leaving the card's own match out:
    how well likeness to failures (with and without subtracting likeness to real balls) ranks failed cards, and the
    share of a failed card's nearest cards that also failed, against the base rate. (2) A sheet of train neighbours."""
    store = EmbeddingStore(a.store)
    queries = read_jsonl(a.queries)
    labelled = [q for q in queries if q["origin"] == "job" and q["qtype"] in ("ok", "false_fire")]
    for kind in sim.KINDS:
        items, m = vectors_for(store, labelled, kind)
        bad = np.array([i["qtype"] == "false_fire" for i in items])
        match = np.array([i["match"] for i in items])
        _, fails = vectors_for(store, [q for q in queries if q["qtype"] == "false_fire"], kind)
        have_f, _ = vectors_for(store, [q for q in queries if q["qtype"] == "false_fire"], kind)
        have_r, real = vectors_for(store, [q for q in queries if q["qtype"] in ("ok", "miss")], kind)
        for lam in (0.0, 1.0):
            score = np.array([
                sim.likeness(v[None], fails[[q["match"] != i["match"] for q in have_f]])[0]
                - lam * sim.likeness(v[None], real[[q["match"] != i["match"] for q in have_r]])[0]
                for i, v in zip(items, m, strict=True)
            ])  # fmt: skip
            gap = score[bad][:, None] - score[~bad][None, :]
            auc = (gap > 0).mean() + 0.5 * (gap == 0).mean()
            top = bad[np.argsort(-score)][:25].mean()
            print(f"{kind:8} like failures less {lam:.0f}x like balls: AUC {auc:.2f}, top 25 failed {top:.2f}")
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
    pictures = thumbnails(flat, a.thumbs, a.side)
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
    everything = read_jsonl(a.queries)
    queries = [q for q in everything if q["qtype"] == qtype]
    # false fires are told apart from the real balls of the same held-out matches (kept balls and missed ones)
    balls = [q for q in everything if q["qtype"] in ("ok", "miss")] if qtype == "false_fire" else []
    groups: dict[str, list[dict]] = defaultdict(list)
    for q in queries:
        if types["queries"].get(query_id(q)):
            groups[types["queries"][query_id(q)]].append(q)
    candidates = [c for c in read_jsonl(a.candidates) if c["source"] in sim.SOURCES[qtype]]
    n_control = round(n_total * a.control_share)
    share = sim.quotas({k: len(v) for k, v in groups.items()}, n_total - n_control)

    def retrieved(accept: sim.Dedupe) -> tuple[list[dict], dict]:
        picked, counts = [], {}
        # rarest first, so a common type cannot use up the near-duplicates a rare one needs
        for name in sorted(groups, key=lambda k: len(groups[k])):
            kind = types["kind"].get(name, types["kind"]["default"])
            items, m = vectors_for(store, candidates, kind)
            asked, qm = vectors_for(store, groups[name], kind)
            _, real = vectors_for(store, balls, kind)
            found = sim.retrieve(qm, items, m, share[name], accept, real if len(real) else None)
            counts[name] = {"failures": len(groups[name]), "kind": kind, "cards": len(found),
                            "median_cosine": float(np.median([s for *_, s in found])) if found else None}  # fmt: skip
            picked += [
                {**items[i], "scene_type": name, "sample": "retrieved", "similarity": round(s, 4), "embedding": kind,
                 "like": query_id(asked[q])}
                for i, q, s in found
            ]  # fmt: skip
        return picked, counts

    # The controls are drawn first, from the whole pool, so the retrieval cannot use up their part of it. Equal numbers
    # per source: compare retrieved with control *within* a source (a rejected box is rarely the ball to begin with,
    # a tracked one usually is). A dry run of the retrieval says which sources it uses.
    mix = sorted({p["source"] for p in retrieved(copy.deepcopy(dedupe))[0]})
    rng = random.Random(a.seed)
    drawn = [
        {**c, "scene_type": "control", "sample": "control"}
        for c in sim.controls(candidates, mix, n_control, dedupe, rng)
    ]
    picked, counts = retrieved(dedupe)
    picked += drawn
    rng.shuffle(picked)
    return picked, counts


def cmd_cards(a) -> None:
    """Items of the two jobs: inline ``ball_check`` cards for false fires, ``ball_place`` frames for misses."""
    # ball_check items say "frame_index", ball_place items "frame"
    taken = [{"clip": i["clip"], "frame_index": i.get("frame_index", i.get("frame"))}
             for p in a.exclude_job for i in json.loads(p.read_text())["items"]]  # fmt: skip
    dedupe = sim.Dedupe(per_clip=a.per_clip, gap_s=2.0, taken=taken)
    checks, check_counts = select(a, "false_fire", a.n, dedupe)
    # the frames job has its own clip cap, but repeats neither an earlier job's frames nor a card's
    places, place_counts = select(a, "miss", a.n_miss, sim.Dedupe(per_clip=a.per_clip, taken=[*taken, *checks]))
    # "source" is a Ball Check key of its own, so the candidate's source goes as "cand_source"
    keep = ("match", "scene_type", "sample", "similarity", "embedding", "like", "cand_source")

    def card(c: dict) -> dict:
        hidden = {k: c[k] for k in keep if k in c}
        x, y, w, h = c["ball"]
        return {"clip": c["clip"], "frame_index": c["frame_index"], "bbox": {"x": x, "y": y, "w": w, "h": h},
                "det_conf": c["conf"], "stratum": f"{c['scene_type']}/{c['source']}", **hidden}  # fmt: skip

    def frame(c: dict) -> dict:
        # no "stratum": the labeller prints it, which would tell the controls from the rest
        return {"clip": c["clip"], "frame": c["frame_index"],
                **{k: c[k] for k in keep if k in c}}  # fmt: skip

    for c in [*checks, *places]:
        c["cand_source"] = c["source"]
    data = splits.data_root()
    traindata.register_dataset(data, DATASET)
    for name, rows in (("cards", [card(c) for c in checks]), ("places", [frame(c) for c in places])):
        assert all(splits.split_of_name(r["clip"]) == splits.TRAIN for r in rows)
        linked, report = traindata.link_cards(rows, traindata.clips_dir(data, DATASET), data_root=data)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / f"items_{name}.json").write_text(json.dumps(linked, indent=1))
        print(name, len(linked), report)
    print(json.dumps({"false_fire": check_counts, "miss": place_counts}, indent=1))


def cmd_sheets(a) -> None:
    """One sheet per scene type: its queries, each next to what was picked for it, then random candidates."""
    types = json.loads(a.types.read_text())
    queries = {query_id(q): q for q in read_jsonl(a.queries)}
    rows = [r for p in a.items for r in json.loads(p.read_text())]
    candidates = {(c["clip"], c["frame_index"], c["source"]): c for c in read_jsonl(a.candidates)}

    def of(r: dict) -> dict:
        frame = r.get("frame_index", r.get("frame"))
        return candidates[r["clip"], frame, r["cand_source"]]

    for name in sorted({r["scene_type"] for r in rows}):
        here = [r for r in rows if r["scene_type"] == name]
        here.sort(key=lambda r: r.get("like", ""))
        lines = []
        if name == "control":
            shown = [of(r) for r in here][: a.k * a.rows]
            pictures = thumbnails(shown, a.thumbs, a.side)
            lines = [("random control", pictures[i : i + a.k]) for i in range(0, len(shown), a.k)]
        else:
            by_query: dict[str, list] = defaultdict(list)
            for r in here:
                by_query[r["like"]].append(of(r))
            for like, found in list(by_query.items())[: a.rows]:
                items = [queries[like], *found[: a.k]]
                lines.append((f"{name}|{types['kind'].get(name, types['kind']['default'])}",
                              thumbnails(items, a.thumbs, a.side)))  # fmt: skip
        sheet(lines, a.out / f"{name.replace(' ', '_')}.jpg")
        print(name, len(here))


def parser() -> argparse.ArgumentParser:  # noqa: PLR0915 (one block per subcommand)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, help="embeddings dir (default: beside the feature store)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queries")
    q.add_argument("--results", type=Path, required=True, help="results of the Ball mining 1 job")
    q.add_argument("-o", "--out", type=Path, required=True)
    tq = sub.add_parser("train-queries")
    tq.add_argument("--dataset", action="append", help="labeller datasets whose answers to use")
    tq.add_argument("-o", "--out", type=Path, required=True)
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
    k.add_argument("--batch-mb", type=float, help="split into <out without suffix>/bNN/ folders of this much video")
    e = sub.add_parser("embed")
    e.add_argument("--tasks", type=Path, required=True)
    e.add_argument("--batch", type=int, default=64)
    e.add_argument("-o", "--out", type=Path, required=True)
    m = sub.add_parser("compare")
    m.add_argument("--queries", type=Path, required=True)
    m.add_argument("--candidates", type=Path, required=True)
    m.add_argument("--sheet", type=Path)
    m.add_argument("--thumbs", type=Path)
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
    h.add_argument("--thumbs", type=Path, required=True)
    h.add_argument("--k", type=int, default=8)
    h.add_argument("--rows", type=int, default=8)
    h.add_argument("--side", type=int, default=150)
    h.add_argument("-o", "--out", type=Path, required=True)
    th = sub.add_parser("thumbs")
    th.add_argument("items", nargs="+", type=Path)
    th.add_argument("-o", "--out", type=Path, required=True)
    i = sub.add_parser("ingest")
    i.add_argument("vectors", nargs="+", type=Path)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if a.cmd == "train-queries":
        a.dataset = a.dataset or [DATASET, traindata.TRAIN_DATASET]
    globals()[f"cmd_{a.cmd.replace('-', '_')}"](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
