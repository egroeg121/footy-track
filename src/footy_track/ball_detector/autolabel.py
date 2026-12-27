"""Auto-labels from whole-clip detector output: a ball is where a confident, smooth, *moving* track agrees.

Candidates are linked forwards and backwards with a constant-velocity gate after removing camera motion (median
displacement of the tracked players). A detection is a positive when it lies on an accepted chain in both passes.
That keeps the low-confidence frames inside a good chain (hard positives) and turns the other confident boxes of
those frames into rejected boxes (hard negatives). Frames without an accepted chain are not used.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from footy_track.ball_detector.items import HEIGHT, WIDTH

MAX_GAP = 4  # frames a chain may miss
BASE_GATE = 18.0  # px around the predicted position
GATE_PER_FRAME = 22.0  # extra px per missed frame or unknown velocity
MIN_LEN = 12  # detections in a chain
MIN_MAX_CONF = 0.65
MIN_MEAN_CONF = 0.4
MIN_TRAVEL = 70.0  # px of camera-compensated spread: a parked spare ball or a penalty spot does not move
HARD_CONF = 0.4  # below this an accepted positive counts as hard
NEG_CONF = 0.4  # a rejected box at least this confident is a hard negative
# Seen in the first labelled sample: crowd shots, a ball boy's armful and a referee's shirt formed confident tracks.
MAX_SIDE = 40.0  # px: larger boxes are not a ball in a playing shot
MIN_TOP = 60.0  # px: the top band of a frame is stand, not pitch
MIN_PLAYERS = 4  # fewer tracked players means a close-up, crowd or replay shot


def plausible(c: Candidate, players: dict[int, dict]) -> bool:
    return max(c.box[2], c.box[3]) <= MAX_SIDE and c.centre[1] >= MIN_TOP and len(players.get(c.frame, {})) >= MIN_PLAYERS


@dataclass(frozen=True)
class Candidate:
    frame: int
    box: tuple[float, float, float, float]  # x, y, w, h in 1920x1080
    conf: float

    @property
    def centre(self) -> tuple[float, float]:
        return self.box[0] + self.box[2] / 2, self.box[1] + self.box[3] / 2


def camera_offsets(players: dict[int, dict[int, tuple[float, float]]], n_frames: int) -> list[tuple[float, float]]:
    """Cumulative camera shift per frame: the median movement of players seen in consecutive frames."""
    out, x, y = [], 0.0, 0.0
    for f in range(n_frames):
        prev, cur = players.get(f - 1, {}), players.get(f, {})
        shared = prev.keys() & cur.keys()
        if shared:
            x += median(cur[t][0] - prev[t][0] for t in shared)
            y += median(cur[t][1] - prev[t][1] for t in shared)
        out.append((x, y))
    return out


def link(cands: list[Candidate], offsets: list[tuple[float, float]], *, reverse: bool = False) -> list[list[Candidate]]:
    """Greedy constant-velocity chains over camera-compensated positions, in one time direction."""
    by_frame: dict[int, list[Candidate]] = defaultdict(list)
    for c in cands:
        by_frame[c.frame].append(c)

    def pos(c: Candidate) -> tuple[float, float]:
        ox, oy = offsets[c.frame] if c.frame < len(offsets) else (0.0, 0.0)
        return c.centre[0] - ox, c.centre[1] - oy

    chains: list[list[Candidate]] = []
    live: list[int] = []
    for frame in sorted(by_frame, reverse=reverse):
        live = [i for i in live if abs(frame - chains[i][-1].frame) <= MAX_GAP + 1]
        pairs = []
        for i in live:
            last = chains[i][-1]
            gap = abs(frame - last.frame)
            vx = vy = 0.0
            if len(chains[i]) > 1:
                before = chains[i][-2]
                step = abs(last.frame - before.frame)
                vx, vy = (pos(last)[0] - pos(before)[0]) / step, (pos(last)[1] - pos(before)[1]) / step
            gate = BASE_GATE + GATE_PER_FRAME * (gap if len(chains[i]) == 1 else gap - 1) + 0.5 * (vx**2 + vy**2) ** 0.5
            for j, c in enumerate(by_frame[frame]):
                d = ((pos(c)[0] - pos(last)[0] - vx * gap) ** 2 + (pos(c)[1] - pos(last)[1] - vy * gap) ** 2) ** 0.5
                if d <= gate:
                    pairs.append((d - 40.0 * c.conf, i, j))
        used_i, used_j = set(), set()
        for _, i, j in sorted(pairs):
            if i not in used_i and j not in used_j:
                chains[i].append(by_frame[frame][j])
                used_i.add(i)
                used_j.add(j)
        for j, c in enumerate(by_frame[frame]):
            if j not in used_j:
                live.append(len(chains))
                chains.append([c])
    return chains


def accepted(chain: list[Candidate], offsets: list[tuple[float, float]]) -> bool:
    if len(chain) < MIN_LEN:
        return False
    confs = [c.conf for c in chain]
    if max(confs) < MIN_MAX_CONF or sum(confs) / len(confs) < MIN_MEAN_CONF:
        return False
    pts = [(c.centre[0] - offsets[c.frame][0], c.centre[1] - offsets[c.frame][1]) for c in chain]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2) ** 0.5 >= MIN_TRAVEL


def agreed(cands: list[Candidate], offsets: list[tuple[float, float]]) -> dict[int, Candidate]:
    """``{frame: ball}`` where exactly one detection is on an accepted chain both forwards and backwards."""
    sets = []
    for reverse in (False, True):
        sets.append({c for chain in link(cands, offsets, reverse=reverse) if accepted(chain, offsets) for c in chain})
    per_frame: dict[int, list[Candidate]] = defaultdict(list)
    for c in sets[0] & sets[1]:
        per_frame[c.frame].append(c)
    return {f: cs[0] for f, cs in per_frame.items() if len(cs) == 1}


def pick_frames(balls: dict[int, Candidate], rejected: dict[int, list[Candidate]], *, cap: int = 30,
                min_step: int = 6) -> list[int]:
    """At most ``cap`` frames of one clip, ``min_step`` apart: hard positives first, then frames with hard
    negatives, then the rest spread over the clip."""
    chosen: list[int] = []

    def take(frames: list[int], limit: int) -> None:
        taken = 0
        for f in frames:
            if taken >= limit or len(chosen) >= cap:
                return
            if all(abs(f - g) >= min_step for g in chosen):
                chosen.append(f)
                taken += 1

    take(sorted((f for f, c in balls.items() if c.conf < HARD_CONF), key=lambda f: balls[f].conf), cap * 2 // 5)
    take(sorted((f for f in balls if rejected.get(f)), key=lambda f: -max(c.conf for c in rejected[f])), cap * 2 // 5)
    rest = sorted(balls)
    step = max(1, len(rest) // cap)
    take(rest[::step] + rest, cap)
    return sorted(chosen)


def load_clip(out_dir: Path) -> tuple[list[Candidate], dict[int, dict[int, tuple[float, float]]], int]:
    """Candidates, tracked player centres and frame count of one ``ball_mining_infer`` clip directory."""
    summary = json.loads((out_dir / "summary.json").read_text())
    cands = []
    with (out_dir / "detections.jsonl").open() as fh:
        for line in fh:
            if "in_play_ball" not in line:
                continue
            r = json.loads(line)
            b = r["bbox"]
            cands.append(Candidate(r["frame_index"], (b["x"] * WIDTH, b["y"] * HEIGHT, b["w"] * WIDTH, b["h"] * HEIGHT),
                                   r["confidence"]))
    players: dict[int, dict[int, tuple[float, float]]] = defaultdict(dict)
    with (out_dir / "tracklets.jsonl").open() as fh:
        for line in fh:
            r = json.loads(line)
            b = r["bbox"]
            players[r["frame_index"]][r["track_id"]] = ((b["x"] + b["w"] / 2) * WIDTH, (b["y"] + b["h"] / 2) * HEIGHT)
    return cands, players, int(summary["video_frames"])


def clip_labels(out_dir: Path, *, cap: int = 30) -> list[tuple[int, list[float], list[list[float]], bool]]:
    """``[(frame, ball box, rejected boxes, hard positive)]`` chosen from one clip."""
    cands, players, n = load_clip(out_dir)
    offsets = camera_offsets(players, max(n, max((c.frame for c in cands), default=0) + 1))
    balls = {f: c for f, c in agreed(cands, offsets).items() if plausible(c, players)}
    rejected: dict[int, list[Candidate]] = defaultdict(list)
    for c in cands:
        ball = balls.get(c.frame)
        if ball and c.conf >= NEG_CONF and ((c.centre[0] - ball.centre[0]) ** 2 + (c.centre[1] - ball.centre[1]) ** 2) > 40**2:
            rejected[c.frame].append(c)
    return [(f, list(balls[f].box), [list(c.box) for c in rejected.get(f, [])], balls[f].conf < HARD_CONF)
            for f in pick_frames(balls, rejected, cap=cap)]
