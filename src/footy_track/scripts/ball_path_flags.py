"""Run the ball path flags (``ball_eval/path_flags.py``) over inference runs and pick Ball Check cards from them.

    python -m footy_track.scripts.ball_path_flags find --runs <dir> --match <job>=<match> ... -o flags.json
    python -m footy_track.scripts.ball_path_flags cards --flags flags.json -o items.json

``<dir>/<job>/<cNNN>/`` holds one clip's ``ball_track.jsonl``, ``tracklets.jsonl`` and ``summary.json``; ``cNNN``
is segment ``NNN`` of the match. ``cards`` writes the items of a blind, evaluation-only ``ball_check`` job (submit
them with ``scripts.labelling_jobs``): about ``--n`` cards spread over (match, flag type) strata, plus unflagged
random controls. It refuses clips that are not held out, so these verdicts cannot become training data.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from footy_track import splits
from footy_track.ball_eval import path_flags as pf

#: A control frame is at least this many seconds from any flag of its clip.
CONTROL_CLEARANCE_S = 2.0


def find(runs: Path, matches: dict[str, str]) -> dict:
    """``{"clips": {clip: {...}}, "flags": [...]}`` for every clip of the given runs."""
    clips, flags = {}, []
    for job, match in matches.items():
        for d in sorted(
            p for p in (runs / job).iterdir() if (p / "ball_track.jsonl").exists()
        ):
            clip = f"{match}_seg{d.name.removeprefix('c')}"
            summary = json.loads((d / "summary.json").read_text())
            fps = summary["video_fps"]
            found = pf.find_flags(
                pf.load_ball(d / "ball_track.jsonl"),
                pf.load_players(d / "tracklets.jsonl"),
                fps,
            )
            clips[clip] = {
                "match": match,
                "dir": str(d),
                "fps": fps,
                "minutes": summary["frames_processed"] / fps / 60,
            }
            flags.extend(
                {"clip": clip, "match": match, "type": f.type, "start": f.start, "end": f.end,
                 "frames": list(f.frames), "score": f.score}
                for f in found
            )  # fmt: skip
    return {"clips": clips, "flags": flags}


def counts_table(found: dict) -> str:
    n = Counter((f["match"], f["type"]) for f in found["flags"])
    minutes: Counter = Counter()
    for c in found["clips"].values():
        minutes[c["match"]] += c["minutes"]
    lines = [
        f"{'match':48} {'minutes':>7} {'jump':>5} {'spike':>5} {'foot':>5} {'per min':>7}"
    ]
    for m, mins in sorted(minutes.items()):
        row = [n[m, t] for t in ("jump", "spike", "foot")]
        lines.append(
            f"{m:48} {mins:7.1f} {row[0]:5} {row[1]:5} {row[2]:5} {sum(row) / mins:7.2f}"
        )
    return "\n".join(lines)


def pick_flagged(
    flags: list[dict], budget: int, rng: random.Random
) -> list[tuple[int, dict, int]]:
    """``(flag number, flag, frame)`` cards, about ``budget``: each moment goes to the (match, type) stratum that
    has the fewest cards, so rare strata are used up before common ones grow. One moment per clip and type, and
    all the frames of a moment stay together."""
    strata: dict[tuple, list[tuple[int, dict]]] = defaultdict(list)
    for i, f in enumerate(flags):
        strata[f["match"], f["type"]].append((i, f))
    for rows in strata.values():
        rng.shuffle(rows)
    cards: list[tuple[int, dict, int]] = []
    n: Counter = Counter()
    used_frames: set[tuple] = set()
    used_clips: set[tuple] = set()
    while len(cards) < budget and any(strata.values()):
        key = min((k for k in sorted(strata) if strata[k]), key=lambda k: n[k])
        i, f = strata[key].pop()
        frames = [(f["clip"], fr) for fr in f["frames"]]
        if (f["clip"], f["type"]) in used_clips or used_frames.intersection(frames):
            continue
        used_clips.add((f["clip"], f["type"]))
        used_frames.update(frames)
        n[key] += len(frames)
        cards.extend((i, f, fr) for fr in f["frames"])
    return cards


def pick_controls(
    found: dict, balls: dict, n: int, taken: set, rng: random.Random
) -> list[tuple[str, int]]:
    """``n`` detected ball frames away from every flag, split evenly over the matches.

    ``balls(clip)`` loads a clip's ball track: only the clips drawn are read."""
    near: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for f in found["flags"]:
        pad = CONTROL_CLEARANCE_S * found["clips"][f["clip"]]["fps"]
        near[f["clip"]].append((f["start"] - pad, f["end"] + pad))
    by_match: dict[str, list[str]] = defaultdict(list)
    for clip, c in sorted(found["clips"].items()):
        by_match[c["match"]].append(clip)
    out: list[tuple[str, int]] = []
    matches = sorted(by_match)
    for k, match in enumerate(matches):
        want = n // len(matches) + (k < n % len(matches))
        pool = by_match[match][:]
        rng.shuffle(pool)
        for clip in pool:
            if not want:
                break
            free = [
                b.frame for b in balls(clip)
                if b.source == "detected" and (clip, b.frame) not in taken
                and not any(lo <= b.frame <= hi for lo, hi in near[clip])
            ]  # fmt: skip
            if free:
                out.append((clip, rng.choice(free)))
                want -= 1
    return out


def cards(
    found: dict, n: int = 150, control_share: float = 0.15, seed: int = 52
) -> list[dict]:
    """Inline ``ball_check`` items in a shuffled order. Everything about why a card was picked is a hidden key."""
    for clip in found["clips"]:
        if splits.split_of_name(clip) != splits.EVAL_HELDOUT:
            raise ValueError(
                f"{clip} is not a held-out clip: these cards are for evaluation only"
            )
    rng = random.Random(seed)
    loaded: dict[str, list] = {}

    def balls(clip: str) -> list:
        if clip not in loaded:
            loaded[clip] = pf.load_ball(
                Path(found["clips"][clip]["dir"]) / "ball_track.jsonl"
            )
        return loaded[clip]

    def item(clip: str, frame: int, flag_type: str, **hidden) -> dict:
        x, y, w, h = next(b.box for b in balls(clip) if b.frame == frame)
        match = found["clips"][clip]["match"]
        return {"clip": clip, "frame_index": frame, "bbox": {"x": x, "y": y, "w": w, "h": h},
                "match": match, "flag_type": flag_type, "stratum": f"{match}/{flag_type}", **hidden}  # fmt: skip

    n_control = round(n * control_share)
    flagged = pick_flagged(found["flags"], n - n_control, rng)
    out = [
        item(
            f["clip"],
            fr,
            f["type"],
            flag_id=i,
            flag_frames=f["frames"],
            flag_score=f["score"],
        )
        for i, f, fr in flagged
    ]
    taken = {(o["clip"], o["frame_index"]) for o in out}
    out += [
        item(c, fr, "control")
        for c, fr in pick_controls(found, balls, n_control, taken, rng)
    ]
    rng.shuffle(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("--runs", type=Path, required=True)
    f.add_argument("--match", action="append", required=True, metavar="JOB=MATCH")
    f.add_argument("-o", "--out", type=Path, required=True)
    c = sub.add_parser("cards")
    c.add_argument("--flags", type=Path, required=True)
    c.add_argument("--n", type=int, default=150)
    c.add_argument("--seed", type=int, default=52)
    c.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "find":
        found = find(args.runs, dict(m.split("=", 1) for m in args.match))
        args.out.write_text(json.dumps(found))
        print(counts_table(found))
    else:
        items = cards(json.loads(args.flags.read_text()), n=args.n, seed=args.seed)
        args.out.write_text(json.dumps(items, indent=1))
        print(f"{len(items)} cards")
        for k, v in sorted(Counter(i["stratum"] for i in items).items()):
            print(f"  {v:3} {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
