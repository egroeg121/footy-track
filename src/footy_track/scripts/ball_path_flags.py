"""Run the ball path flags (``ball_eval/path_flags.py``) over inference runs and pick Ball Check cards from them.

    python -m footy_track.scripts.ball_path_flags find --runs <dir> --match <job>=<match> ... --data-root <root> \
        -o flags.json
    python -m footy_track.scripts.ball_path_flags cards --flags flags.json -o items.json

``<dir>/<job>/`` holds one folder per clip with its ``ball_track.jsonl``, ``tracklets.jsonl`` and ``summary.json``:
either ``<cNNN>/`` (segment ``NNN`` of the match) or ``out/<clip stem>/`` (``scripts/ball_mining_infer.py``, where
``<job>`` is the match folder). The segment videos under ``<root>`` are read too: a run at a foot is only flagged when
its boxes do not look like the match's ball (``ball_eval/ball_look.py``). ``--position-only`` skips that, for training
mining: the look check drops runs that look like the ball
(mostly dribbles, but also any shoe it misses), and mining cards should cover those too. ``cards`` writes the items of a blind, evaluation-only ``ball_check`` job (submit
them with ``scripts.labelling_jobs``): about ``--n`` cards spread over (match, flag type) strata, plus unflagged
random controls. It refuses clips that are not held out, so these verdicts cannot become training data. For a fresh
batch, ``--types`` limits the flag types and ``--exclude <items.json>`` leaves out moments an earlier job carded.

``train-cards`` is the opposite (todo T-56): cards whose verdicts *are* training data, so it only takes clips of split
``train`` (checked per clip: about 1 clip in 5 of a train match is kept for evaluation). Flagged jumps and spikes (both sides), some foot runs and some low-confidence boxes, spread over matches and
clips without near-duplicates. ``--register`` adds the labeller dataset and links the card clips into it.

``score`` says how often the finder was right, from the results of a ``cards`` job
(``scripts.labelling_jobs results <job> -o results.json``). A flagged moment is right if any of its cards is not the
ball and wrong if all of them are. ``box_off`` and a ``corrected`` box that still overlaps the original count as the
ball; a box dragged somewhere else counts as not the ball; ``unsure`` and unanswered cards count as neither, so a
moment with one and no "not ball" is undecided and left out.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import random
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from footy_track import splits
from footy_track.ball_eval import ball_look as bl
from footy_track.ball_eval import path_flags as pf
from footy_track.ball_mining import traindata

#: A control frame is at least this many seconds from any flag of its clip.
CONTROL_CLEARANCE_S = 2.0

#: The labeller dataset of the training cards (ingested by ``feature_store.ingest_all``).
TRAIN_DATASET = "ball_mining_train"
#: Low-confidence cards: detected boxes in ``[lo, hi)`` (the run kept boxes from 0.1).
LOW_CONF = (0.15, 0.5)
#: The ball's look is learned from at most REF_CLIPS clips of a match, about REF_PER_CLIP clear views of each, and more
#: of each when clips are few, to about REF_VIEWS in all.
REF_PER_CLIP, REF_CLIPS, REF_VIEWS = 20, 30, 300


class MatchLook:
    """``look(clip, run)``: should this run at a foot stay flagged, going by what its boxes show?

    The match's ball is only learned once a run needs it. When it cannot be (no video, too few clear views) the run
    stays flagged, as on position alone, with a warning: one match must not stop the others."""

    def __init__(self, dirs: dict[str, Path], data_root: Path, match: str):
        self.dirs, self.match = dirs, match
        self.videos = {
            c: bl.ClipViews(traindata.pool_video(data_root, match, c), c) for c in dirs
        }
        self.ball: bl.MatchBall | None = None
        self.failed = False
        self.position_only: set[str] = set()  # clips with a run the look could not judge

    def __call__(self, clip: str, run: list[pf.BallAt]) -> bool:
        if not self.failed and self.ball is None:
            try:
                self.ball = self._learn()
            except ValueError as e:
                self.failed = True
                warnings.warn(
                    f"{self.match}: foot flags judged on position only ({e})",
                    stacklevel=2,
                )
        if self.ball is None:
            self.position_only.add(clip)
            return True
        try:
            return self.ball.unlike(self.videos[clip](run))
        except bl.VideoError as e:
            self.position_only.add(clip)
            warnings.warn(
                f"{clip}: foot flag judged on position only ({e})", stacklevel=2
            )
            return True

    def _learn(self) -> bl.MatchBall:
        """From views spread over the match's clips that have a video."""
        names = [c for c in sorted(self.dirs) if self.videos[c].exists()]
        found = {}
        for clip in names[:: max(1, math.ceil(len(names) / REF_CLIPS))]:
            d = self.dirs[clip]
            views = bl.reference_balls(
                pf.load_ball(d / "ball_track.jsonl"),
                pf.load_players(d / "tracklets.jsonl"),
                json.loads((d / "summary.json").read_text())["video_fps"],
            )
            if views:
                found[clip] = views
        per_clip = max(REF_PER_CLIP, math.ceil(REF_VIEWS / max(len(found), 1)))
        seen = []
        for clip, views in found.items():
            try:
                seen.append(
                    self.videos[clip](
                        views[:: max(1, len(views) // per_clip)][:per_clip]
                    )
                )
            except bl.VideoError as e:
                warnings.warn(
                    f"{clip}: left out of the ball's look ({e})", stacklevel=2
                )
        return bl.MatchBall.fit(seen)


def find(
    runs: Path,
    matches: dict[str, str],
    thresholds: pf.Thresholds | None = None,
    data_root: Path | None = None,
) -> dict:
    """``{"clips": {clip: {...}}, "flags": [...]}`` for every clip of the given runs.

    ``data_root`` holds the segment videos for the look check of foot flags; without it they are judged on position
    only, which ``foot_rule`` records in the result. ``foot_position_only`` lists the clips where the look check was
    asked for but could not judge a run."""
    if data_root and not data_root.is_dir():
        raise FileNotFoundError(f"data root {data_root} is not a directory")
    clips, flags, position_only = {}, [], set()
    for job, match in matches.items():
        root = runs / job / "out" if (runs / job / "out").is_dir() else runs / job
        dirs = {
            f"{match}_seg{d.name[1:]}" if re.fullmatch(r"c\d+", d.name) else d.name: d
            for d in sorted(root.iterdir())
            if (d / "ball_track.jsonl").exists() and d.suffix != ".tmp"  # unfinished
        }
        look = MatchLook(dirs, data_root, match) if data_root else None
        for clip, d in dirs.items():
            summary = json.loads((d / "summary.json").read_text())
            fps = summary["video_fps"]
            found = pf.find_flags(
                pf.load_ball(d / "ball_track.jsonl"),
                pf.load_players(d / "tracklets.jsonl"),
                fps,
                thresholds,
                functools.partial(look, clip) if look else None,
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
        if look:
            position_only |= look.position_only
    return {
        "foot_rule": "look" if data_root else "position",
        "foot_position_only": sorted(position_only),
        "clips": clips,
        "flags": flags,
    }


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
    flags: list[dict], budget: int, rng: random.Random, accept=None, types=None, skip=()
) -> list[tuple[int, dict, int]]:
    """``(flag number, flag, frame)`` cards, about ``budget``: each moment goes to the (match, type) stratum that
    has the fewest cards, so rare strata are used up before common ones grow. One moment per clip and type, and
    all the frames of a moment stay together.

    ``types`` limits the flag types and ``skip`` leaves out flag numbers. ``accept(clip, frames)`` replaces the one-per-clip-and-type rule."""
    strata: dict[tuple, list[tuple[int, dict]]] = defaultdict(list)
    for i, f in enumerate(flags):
        if (types is None or f["type"] in types) and i not in skip:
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
        if used_frames.intersection(frames):
            continue
        if accept is None:
            if (f["clip"], f["type"]) in used_clips:
                continue
        elif not accept(f["clip"], f["frames"]):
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


class Spread:
    """Keeps a card set free of near-duplicates: at most ``per_clip`` cards of a clip, none within ``gap_s`` seconds of
    another, and none on a spot already taken in that clip (camera motion removed), which is how a static false
    positive comes back again and again. The frames of one moment are judged and taken together."""

    def __init__(
        self, fps, balls, players, per_clip: int = 5, gap_s: float = 1.0,
        same_spot: float = 0.75,
    ):  # fmt: skip
        self.fps, self.balls, self.players = fps, balls, players
        self.per_clip, self.gap_s, self.same_spot = per_clip, gap_s, same_spot
        self.taken: dict[str, list[pf.BallAt]] = defaultdict(list)

    def __call__(self, clip: str, frames) -> bool:
        have = self.taken[clip]
        if len(have) + len(frames) > self.per_clip:
            return False
        by_frame = {b.frame: b for b in self.balls(clip)}
        new = [by_frame[f] for f in frames]
        if have:
            players = self.players(clip)
            gap = self.gap_s * self.fps(clip)
            for b in new:
                near = players.get(b.frame, {}).values()
                height = sorted(p[3] * pf.FRAME_H for p in near)
                height = height[len(height) // 2] if height else 0.1 * pf.FRAME_H
                for a in have:
                    if abs(a.frame - b.frame) < gap:
                        return False
                    first, last = sorted((a, b), key=lambda x: x.frame)
                    moved = pf.compensate(first.point, first.frame, last.frame, players)
                    if math.dist(moved, last.point) < self.same_spot * height:
                        return False
        have.extend(new)
        return True


def pick_low_conf(
    found: dict, balls, budget: int, accept, rng: random.Random
) -> list[tuple[str, int]]:
    """``budget`` detected boxes the detector was unsure of, away from every flag, split over the matches and taking
    one clip after another."""
    near: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for f in found["flags"]:
        pad = found["clips"][f["clip"]]["fps"]
        near[f["clip"]].append((f["start"] - pad, f["end"] + pad))
    queues: dict[str, list[list]] = defaultdict(list)  # match -> [clip, frames]
    for clip, c in sorted(found["clips"].items()):
        pool = [
            b.frame for b in balls(clip)
            if b.source == "detected" and b.confidence is not None
            and LOW_CONF[0] <= b.confidence < LOW_CONF[1]
            and not any(lo <= b.frame <= hi for lo, hi in near[clip])
        ]  # fmt: skip
        if pool:
            rng.shuffle(pool)
            queues[c["match"]].append([clip, pool])
    for q in queues.values():
        rng.shuffle(q)
    out: list[tuple[str, int]] = []
    matches = sorted(queues)
    k = 0
    while len(out) < budget and any(queues.values()):
        q = queues[matches[k % len(matches)]]
        k += 1
        while q:
            clip, pool = q.pop(0)
            while (
                pool
            ):  # a refused frame is dropped; a clip with no frame left leaves the queue
                frame = pool.pop()
                if accept(clip, [frame]):
                    out.append((clip, frame))
                    q.append([clip, pool])
                    break
            else:
                continue
            break
    return out


def train_cards(
    found: dict, n: int = 500, foot_share: float = 0.15, low_share: float = 0.25,
    seed: int = 56,
) -> list[dict]:  # fmt: skip
    """Inline ``ball_check`` items for training, in a shuffled order. Only clips of split ``train`` are used; a
    held-out match is an error, the in-match eval clips of a train match are left out.

    ``found`` must come from ``find --position-only``, so that runs the look check drops are carded too."""
    if found.get("foot_rule") == "look":
        raise ValueError("training cards need flags from `find --position-only`")
    keep = {}
    for clip, c in found["clips"].items():
        split = splits.split_of_name(clip)
        if split == splits.EVAL_HELDOUT:
            raise ValueError(
                f"{clip} is held out: its verdicts must not be training data"
            )
        if split == splits.TRAIN:
            keep[clip] = c
    found = {"clips": keep, "flags": [f for f in found["flags"] if f["clip"] in keep]}
    rng = random.Random(seed)
    loaded: dict[str, list] = {}
    people: dict[str, dict] = {}

    def balls(clip: str) -> list:
        if clip not in loaded:
            loaded[clip] = pf.load_ball(Path(keep[clip]["dir"]) / "ball_track.jsonl")
        return loaded[clip]

    def players(clip: str) -> dict:
        if clip not in people:
            people[clip] = pf.load_players(Path(keep[clip]["dir"]) / "tracklets.jsonl")
        return people[clip]

    spread = Spread(lambda c: keep[c]["fps"], balls, players)
    n_foot, n_low = round(n * foot_share), round(n * low_share)
    picked: list[tuple[str, int, str, dict]] = []
    for budget, types in ((n - n_foot - n_low, ("jump", "spike")), (n_foot, ("foot",))):
        # A two-frame moment may not overshoot the budget: stop one short.
        room = min(budget, n - len(picked)) - (len(types) > 1)
        for i, f, fr in pick_flagged(found["flags"], room, rng, spread, types):
            picked.append(
                (
                    f["clip"],
                    fr,
                    f["type"],
                    {
                        "flag_id": i,
                        "flag_frames": f["frames"],
                        "flag_score": f["score"],
                    },
                )
            )
    picked += [
        (c, fr, "low_conf", {})
        for c, fr in pick_low_conf(found, balls, n - len(picked), spread, rng)
    ]  # fmt: skip
    out = []
    for clip, frame, kind, hidden in picked:
        b = next(b for b in balls(clip) if b.frame == frame)
        x, y, w, h = b.box
        match = keep[clip]["match"]
        out.append({"clip": clip, "frame_index": frame, "bbox": {"x": x, "y": y, "w": w, "h": h},
                    "match": match, "flag_type": kind, "stratum": f"{match}/{kind}",
                    "det_conf": b.confidence, **hidden})  # fmt: skip
    rng.shuffle(out)
    return out


def carded_flags(found: dict, carded: list[dict]) -> set[int]:
    """Numbers of the flags that span (within ``CONTROL_CLEARANCE_S``) a frame of an earlier card."""
    seen: dict[str, list[int]] = defaultdict(list)
    for c in carded:
        seen[c["clip"]].append(c["frame_index"])
    out = set()
    for i, f in enumerate(found["flags"]):
        if f["clip"] in seen:
            pad = CONTROL_CLEARANCE_S * found["clips"][f["clip"]]["fps"]
            if any(f["start"] - pad <= fr <= f["end"] + pad for fr in seen[f["clip"]]):
                out.add(i)
    return out


def cards(
    found: dict, n: int = 150, control_share: float = 0.15, seed: int = 52,
    types: tuple[str, ...] | None = None, carded: list[dict] = (),
) -> list[dict]:  # fmt: skip
    """Inline ``ball_check`` items in a shuffled order. Everything about why a card was picked is a hidden key.

    ``carded``: items of earlier jobs, whose moments are not asked again."""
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
    flagged = pick_flagged(
        found["flags"],
        n - n_control,
        rng,
        types=types,
        skip=carded_flags(found, carded),
    )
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
    taken = {(o["clip"], o["frame_index"]) for o in [*out, *carded]}
    out += [
        item(c, fr, "control")
        for c, fr in pick_controls(found, balls, n_control, taken, rng)
    ]
    rng.shuffle(out)
    return out


def _not_ball(label: dict | None) -> bool | None:
    """True: the card's box is not on the ball. False: it is. None: no answer."""
    verdict = label["verdict"] if label else None
    if verdict == "corrected":
        a, b = label["bbox"], label.get("corrected_bbox")
        if not b:
            return None
        return not all(
            a[k] < b[k] + b[s] and b[k] < a[k] + a[s]
            for k, s in (("x", "w"), ("y", "h"))
        )
    return {"not_ball": True, "ball": False, "box_off": False}.get(verdict)


def score(found: dict, results: dict) -> dict:
    """Precision of the flags from a ``cards`` job's results (rules in the module docstring).

    ``weighted`` weighs each (match, type) stratum by its number of flags in ``found``, because the cards were
    drawn evenly over strata, not in proportion."""

    def key(d: dict) -> tuple:
        return d["clip"], d["frame_index"], d["box_index"]

    answers = {key(x): x for x in results["labels"]}
    moments: dict[int, list] = defaultdict(list)
    stratum: dict[int, tuple] = {}
    controls = []
    for row in results["items"]:
        it = row["item"]
        call = _not_ball(answers.get(key(it)))
        if it["flag_type"] == "control":
            controls.append(call)
        else:
            moments[it["flag_id"]].append(call)
            stratum[it["flag_id"]] = it["match"], it["flag_type"]
    tally: dict[tuple, list[int]] = defaultdict(
        lambda: [0, 0, 0]
    )  # right, wrong, undecided
    for i, calls in moments.items():
        col = 0 if True in calls else 2 if None in calls else 1
        tally[stratum[i]][col] += 1
    real = Counter((f["match"], f["type"]) for f in found["flags"])

    def summary(keys: list[tuple]) -> dict:
        right = sum(tally[k][0] for k in keys)
        decided = right + sum(tally[k][1] for k in keys)
        covered = [k for k in keys if sum(tally[k][:2])]
        flags = sum(real[k] for k in covered)
        return {
            "right": right,
            "decided": decided,
            "undecided": sum(tally[k][2] for k in keys),
            "pooled": right / decided if decided else None,
            "weighted": sum(real[k] * tally[k][0] / sum(tally[k][:2]) for k in covered)
            / flags
            if flags
            else None,
        }

    judged = [c for c in controls if c is not None]
    return {
        "types": {
            t: summary([k for k in tally if k[1] == t])
            for t in sorted({k[1] for k in tally})
        },
        "all": summary(list(tally)),
        "matches": {
            m: summary([k for k in tally if k[0] == m])
            for m in sorted({k[0] for k in tally})
        },
        "strata_without_answers": sorted(
            f"{m}/{t}" for m, t in real if not sum(tally.get((m, t), [0])[:2])
        ),
        "controls": {
            "cards": len(controls),
            "judged": len(judged),
            "not_ball": sum(judged),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("--runs", type=Path, required=True)
    f.add_argument("--match", action="append", required=True, metavar="JOB=MATCH")
    f.add_argument("-o", "--out", type=Path, required=True)
    f.add_argument(
        "--foot-s",
        type=float,
        default=pf.Thresholds.foot_s,
        help="seconds on a foot before it is flagged (training mining uses 1: rarer shoes are worth a card)",
    )
    how = f.add_mutually_exclusive_group(required=True)
    how.add_argument(
        "--data-root",
        type=Path,
        help="holds <match>/split_video_broadcast_frames/<clip>.mp4, for the look check of foot flags",
    )
    how.add_argument(
        "--position-only",
        action="store_true",
        help="flag every long run at a foot, no video read: for training mining (train-cards)",
    )
    c = sub.add_parser("cards")
    c.add_argument("--types", nargs="+", choices=("jump", "spike", "foot"))
    c.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="items.json of an earlier job",
    )
    c.add_argument("--flags", type=Path, required=True)
    c.add_argument("--n", type=int, default=150)
    c.add_argument("--seed", type=int, default=52)
    c.add_argument("-o", "--out", type=Path, required=True)
    t = sub.add_parser("train-cards")
    t.add_argument("--flags", type=Path, required=True)
    t.add_argument("--n", type=int, default=500)
    t.add_argument("--seed", type=int, default=56)
    t.add_argument("-o", "--out", type=Path, required=True)
    t.add_argument(
        "--register",
        type=Path,
        metavar="DATA_ROOT",
        help=f"add the {TRAIN_DATASET} labeller dataset and link the card clips into it",
    )
    sc = sub.add_parser("score")
    sc.add_argument("--flags", type=Path, required=True)
    sc.add_argument("--results", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "score":
        flags, results = (json.loads(p.read_text()) for p in (args.flags, args.results))
        print(json.dumps(score(flags, results), indent=1))
    elif args.cmd == "find":
        found = find(
            args.runs,
            dict(m.split("=", 1) for m in args.match),
            pf.Thresholds(foot_s=args.foot_s),
            args.data_root,
        )
        args.out.write_text(json.dumps(found))
        print(counts_table(found))
    else:
        pick, extra = train_cards, {}
        if args.cmd == "cards":
            carded = [c for p in args.exclude for c in json.loads(p.read_text())]
            pick, extra = cards, {"types": args.types, "carded": carded}
        items = pick(
            json.loads(args.flags.read_text()), n=args.n, seed=args.seed, **extra
        )
        if args.cmd == "train-cards" and args.register:
            traindata.register_dataset(args.register, TRAIN_DATASET)
            items, report = traindata.link_cards(
                items,
                traindata.clips_dir(args.register, TRAIN_DATASET),
                data_root=args.register,
            )
            print(report)
        args.out.write_text(json.dumps(items, indent=1))
        print(f"{len(items)} cards")
        for k, v in sorted(Counter(i["stratum"] for i in items).items()):
            print(f"  {v:3} {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
