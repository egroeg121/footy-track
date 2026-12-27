"""Claude answers the easy unanswered ball mining cards (T-75), only where it can be checked.

    python -m footy_track.scripts.ball_auto_verify --run <dir> [--cap 400] [--calibrate 100]

A card is asked only if its box sits on a tracker track (the candidate pool's ``track_id`` / ``plausible``), and is
accepted only if Claude (prompt ``verify-v2.2``, ``claude -p`` on the subscription) also says ``ball``. The same rule is
first scored against training cards a person has already answered; nothing is accepted unless it is right at least
:data:`MIN_PRECISION` of the time there. Answers are logged and reused, so a rerun asks nothing twice; the total number
of questions ever asked in a run directory is capped.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

from footy_track.autolabel.claude_cli import ask_batch
from footy_track.autolabel.render_v2 import render_question
from footy_track.autolabel.verify_v2 import Candidate, normalise_answer
from footy_track.ball_mining import propagate as P
from footy_track.ball_mining.clips import read_live_verdicts
from footy_track.clip_id import canonical_clip_id
from footy_track.labeller import jobs_client
from footy_track.scripts.ball_propagate import DATA_ROOT, decode, resolver

PROVENANCE = "ball_auto_claude"
DATASETS = ("ball_train_v1", "ball_mining_train")
OUT = DATA_ROOT / "ball_auto" / "claude_verify_v1"
PROMPT = "verify-v2.2"
MIN_CONF = 0.8
MIN_PRECISION = 0.95
BATCH = 12


def pool_nodes(root: Path, match: str, cache: dict) -> pd.DataFrame | None:
    if match not in cache:
        files = sorted((root / "ball_pool" / match).glob("pool.*.parquet"))
        cache[match] = (
            pd.read_parquet(files[-1], columns=["clip", "frame", "x", "y", "w", "h", "track_id", "plausible", "p_real"])
            if files else None
        )  # fmt: skip
    return cache[match]


def on_track(root: Path, card: dict, cache: dict) -> bool:
    df = pool_nodes(root, card["match"], cache)
    if df is None:
        return False
    clip = card.get("pool_clip") or card["clip"]
    near = df[(df["clip"] == clip) & (df["frame"] == card["frame_index"])]
    b = card["bbox"]
    cx, cy = b["x"] + b["w"] / 2, b["y"] + b["h"] / 2  # the pool stores centres, cards top-left corners
    near = near[((near["x"] - cx).abs() < 0.002) & ((near["y"] - cy).abs() < 0.003)]
    return bool(len(near)) and bool((near["track_id"].notna() & (near["plausible"] != False)).any())  # noqa: E712


def cards_and_verdicts(root: Path) -> tuple[list[dict], dict]:
    """Every card of the training mining jobs and the live human verdicts on them ``{(clip, frame, box): verdict}``."""
    cards, verdicts = {}, {}
    for job in jobs_client._request("GET", "/api/jobs")["jobs"]:  # noqa: SLF001 (no public list in the client)
        if job["kind"] != "ball_check" or job.get("dataset") not in DATASETS or job["status"] == "cancelled":
            continue
        for c in jobs_client._request("GET", f"/api/jobs/{job['id']}")["items"]:  # noqa: SLF001
            if c.get("bbox") and c.get("match"):
                cards[(canonical_clip_id(c["clip"]), c["frame_index"], c["box_index"])] = c
    for name in DATASETS:
        for v in read_live_verdicts(root / f"ball_gt_marks_{name}"):
            verdicts[(v["clip"], int(v["frame_index"]), int(v["box_index"]))] = v["verdict"]
    return list(cards.values()), verdicts


def question(card: dict) -> str:
    return f"{canonical_clip_id(card['clip']).replace(' ', '_')}_{card['frame_index']:06d}_{card['box_index']}"


def ask(root: Path, run: Path, cards: list[dict], model: str, cap: int) -> dict[str, dict]:
    """Answers by question id, asking only what the log does not hold yet and never more than ``cap`` in total."""
    log = run / "answers.jsonl"
    have = {}
    if log.exists():
        have = {r["id"]: r for r in map(json.loads, log.read_text().splitlines())}
    todo = [c for c in cards if question(c) not in have][: max(cap - len(have), 0)]
    res, by_clip = resolver(root), defaultdict(list)
    for c in todo:
        by_clip[c["clip"]].append(c)
    items = []
    for clip, cs in by_clip.items():
        video = res.find(clip) or res.find(cs[0].get("pool_clip") or clip)
        if video is None:
            continue
        frames = decode(video, {c["frame_index"] for c in cs})
        for c in cs:
            x, y, w, h = P.px(c["bbox"])
            path = run / "images" / f"{question(c)}.png"
            render_question(frames[c["frame_index"]], Candidate(x + w / 2, y + h / 2, w, h, 0.0, "tracker"), path)
            items.append({"id": question(c), "image": str(path.resolve())})
    for i in range(0, len(items), BATCH):
        batch = items[i : i + BATCH]
        for call in ask_batch(batch, model, run, prompt_version=PROMPT):
            if call.answers is None:
                continue
            with log.open("a") as fh:
                for qid, raw in zip(call.ids, call.answers, strict=True):
                    rec = {"id": qid, "model": model, "prompt": PROMPT, **normalise_answer(raw)}
                    have[qid] = rec
                    fh.write(json.dumps(rec) + "\n")
        print(f"asked {min(i + BATCH, len(items))}/{len(items)}", flush=True)
    return have


def says_ball(answer: dict | None) -> bool:
    return bool(answer) and answer["verdict"] == "ball" and (answer.get("confidence") or 0) >= MIN_CONF


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--calibrate", type=int, default=100)
    ap.add_argument("--model", default="opus")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.run.mkdir(parents=True, exist_ok=True)
    root, cache, rng = args.data_root, {}, random.Random(args.seed)
    cards, verdicts = cards_and_verdicts(root)
    cards = sorted((c for c in cards if P.is_trainable(c["clip"]) and on_track(root, c, cache)), key=question)
    key = lambda c: (canonical_clip_id(c["clip"]), c["frame_index"], c["box_index"])  # noqa: E731
    answered = [c for c in cards if verdicts.get(key(c)) in ("ball", "corrected", "not_ball")]
    labels = P.human_labels(root)
    open_cards = [c for c in cards if key(c) not in verdicts
                  and c["frame_index"] not in getattr(labels.get(canonical_clip_id(c["clip"])), "known", ())]  # fmt: skip
    open_cards.sort(key=lambda c: -c.get("p_real", 0))  # easiest first
    calib = rng.sample(answered, min(args.calibrate, len(answered)))
    print(f"on-track cards: answered {len(answered)}, open {len(open_cards)}")
    answers = ask(root, args.run, calib, args.model, args.cap)
    said = [c for c in calib if says_ball(answers.get(question(c)))]
    right = sum(verdicts[key(c)] in ("ball", "corrected") for c in said)
    truth = sum(verdicts[key(c)] in ("ball", "corrected") for c in calib)
    precision = right / len(said) if said else 0.0
    report = {"calibration_cards": len(calib), "human_says_ball": truth, "accepted": len(said),
              "accepted_right": right, "precision": round(precision, 3),
              "tracker_alone_precision": round(truth / len(calib), 3) if calib else None}  # fmt: skip
    print(report)
    if precision < MIN_PRECISION:
        report["result"] = "precision below the bar: nothing accepted"
        (args.run / "report.json").write_text(json.dumps(report, indent=1))
        return
    answers = ask(root, args.run, open_cards, args.model, args.cap)
    accepted = [c for c in open_cards if says_ball(answers.get(question(c)))]
    by_clip = defaultdict(dict)
    for c in accepted:
        by_clip[c.get("pool_clip") or c["clip"]][c["frame_index"]] = c
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.jsonl"):
        old.unlink()
    for clip, frames in by_clip.items():
        rows = [{"frame_index": f, "bbox": c["bbox"], "tags": [P.LABEL, PROVENANCE], "clip": clip, "match": c["match"],
                 "method": f"tracker+{PROMPT}/{args.model}"} for f, c in sorted(frames.items())]  # fmt: skip
        (args.out / f"{clip}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report.update(open_asked=sum(question(c) in answers for c in open_cards), open_accepted=len(accepted),
                  questions_total=len(answers))  # fmt: skip
    (args.run / "report.json").write_text(json.dumps(report, indent=1))
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(report)


if __name__ == "__main__":
    main()
