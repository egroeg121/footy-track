"""Find ``train`` scenes that look like the held-out ball failures (todo T-70).

An *item* is one moment to look at: ``{clip, frame_index, ball: box|None, player: box|None, source, ...}``. Every item is
embedded several ways (:data:`KINDS`) and the vectors live in the feature store (``feature_store.embeddings``).

* candidates: moments of ``train`` clips from the mining inference runs (:func:`clip_candidates`);
* queries: held-out moments where the ball path was wrong (:func:`job_queries`, :func:`mark_queries`);
* :func:`retrieve` gives the candidates nearest to a set of queries, never from a clip that is not ``train``, with
  near-duplicates removed.

Boxes are ``(x, y, w, h)`` normalised, top-left, as everywhere in footy_track.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np

from footy_track import splits

MODEL = "facebook/dinov2-small"
#: Names the preprocessing below: change a crop, change this.
VERSION = "crop-v1"
#: ball: the box itself (x3, at least 48 px of a 1280-wide frame). context: a wider crop around the ball.
#: patch: the image-patch tokens under the ball within the context crop. player: the person nearest the ball.
#: frame: the whole picture.
KINDS = ("ball", "context", "patch", "player", "frame")

#: Crop sides in pixels of a 1280-wide frame.
BALL_MIN_SIDE, CONTEXT_SIDE = 48, 192
INPUT = 224
FRAME_INPUT = (392, 224)


# ---------------------------------------------------------------------------
# Geometry and images
# ---------------------------------------------------------------------------


def _centre_px(box, width: int = 1280, height: int = 720) -> tuple[float, float]:
    return (box[0] + box[2] / 2) * width, (box[1] + box[3] / 2) * height


def distance_px(a, b) -> float:
    """Distance between box centres in pixels of a 1280x720 frame."""
    return math.dist(_centre_px(a), _centre_px(b))


def nearest_player(ball, people: Iterable[tuple]) -> tuple | None:
    """The person box closest to the ball (0 inside it), if within two of its heights."""
    best, best_d = None, math.inf
    bx, by = _centre_px(ball)
    for p in people:
        x0, y0, x1, y1 = p[0] * 1280, p[1] * 720, (p[0] + p[2]) * 1280, (p[1] + p[3]) * 720
        d = math.hypot(max(x0 - bx, 0, bx - x1), max(y0 - by, 0, by - y1))
        if d < best_d and d <= 2 * (y1 - y0):
            best, best_d = p, d
    return tuple(best) if best else None


def square_crop(image: np.ndarray, cx: float, cy: float, side: float, size: int = INPUT) -> np.ndarray:
    """A square of ``side`` px around ``(cx, cy)``, black outside the picture, resized to ``size``."""
    side = max(8, int(round(side)))
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    out = np.zeros((side, side, 3), np.uint8)
    h, w = image.shape[:2]
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = image[sy0:sy1, sx0:sx1]
    interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(out, (size, size), interpolation=interp)


def crop(image: np.ndarray, item: dict, kind: str) -> np.ndarray | None:
    """The picture that ``kind`` embeds (``patch`` shares ``context``'s); None when the item has no such object."""
    h, w = image.shape[:2]
    scale = w / 1280
    if kind == "frame":
        return cv2.resize(image, FRAME_INPUT, interpolation=cv2.INTER_AREA)
    box = item.get("player") if kind == "player" else item.get("ball")
    if not box:
        return None
    cx, cy = (box[0] + box[2] / 2) * w, (box[1] + box[3] / 2) * h
    if kind == "ball":
        side = max(3 * max(box[2] * w, box[3] * h), BALL_MIN_SIDE * scale)
    elif kind == "player":
        side = 1.2 * max(box[2] * w, box[3] * h)
    else:
        side = CONTEXT_SIDE * scale
    return square_crop(image, cx, cy, side)


def kinds_of(item: dict) -> list[str]:
    out = ["frame"]
    if item.get("ball"):
        out += ["ball", "context", "patch"]
        if item.get("player"):
            out.append("player")
    return out


def object_box(item: dict, kind: str):
    """The box a vector of ``kind`` is stored under."""
    if kind == "frame":
        return None
    return item["player"] if kind == "player" else item["ball"]


def wanted(item: dict) -> list[dict]:
    """The store entries one item needs."""
    return [
        {"clip": item["clip"], "frame_index": item["frame_index"], "kind": k, "box": object_box(item, k),
         "model": MODEL, "version": VERSION}
        for k in kinds_of(item)
    ]  # fmt: skip


def read_frames(video: Path | str, frames: Iterable[int]):
    """Yield ``(frame_index, image)`` in order, decoding sequentially (seeking is not frame-exact in H.264)."""
    want = sorted(set(frames))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video}")
    at = 0
    for f in want:
        while at < f:
            if not cap.grab():
                raise OSError(f"{video}: ends before frame {f}")
            at += 1
        ok, image = cap.read()
        at += 1
        if not ok:
            raise OSError(f"{video}: cannot read frame {f}")
        yield f, image
    cap.release()


# ---------------------------------------------------------------------------
# Candidates (train)
# ---------------------------------------------------------------------------


def _rows(path: Path) -> Iterable[dict]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _xywh(b: dict) -> tuple:
    return (b["x"], b["y"], b["w"], b["h"])


def clip_candidates(run_dir: Path, clip: str, match: str, video: str, every_s: float = 0.75) -> list[dict]:
    """Moments of one clip, every ``every_s`` seconds, from its inference run. ``source`` says what the run had:

    ``track`` the box the tracker reported; ``interp`` the tracker bridged a miss (the box is its guess);
    ``reject`` a detector ball box the track did not take; ``gap`` nothing on the ball track (no box).
    """
    summary = json.loads((run_dir / "summary.json").read_text())
    fps, n = summary["video_fps"], summary["frames_processed"]
    grid = {int(round(i * every_s * fps)) for i in range(int(n / (every_s * fps)) + 1)}
    grid = {f for f in grid if f < n}
    track = {r["frame_index"]: r for r in _rows(run_dir / "ball_track.jsonl") if r["frame_index"] in grid}
    people: dict[int, list] = defaultdict(list)
    for r in _rows(run_dir / "tracklets.jsonl"):
        if r["frame_index"] in grid:
            people[r["frame_index"]].append(_xywh(r["bbox"]))
    balls: dict[int, list] = defaultdict(list)
    for r in _rows(run_dir / "detections.jsonl"):
        if r["frame_index"] in grid and "in_play_ball" in r["tags"]:
            balls[r["frame_index"]].append((r["confidence"], _xywh(r["bbox"])))

    out = []

    def add(frame: int, source: str, box, conf) -> None:
        out.append({"clip": clip, "match": match, "frame_index": frame, "fps": fps, "video": video, "source": source,
                    "ball": [round(float(v), 5) for v in box] if box else None, "conf": conf,
                    "player": [round(float(v), 5) for v in p] if box and (p := nearest_player(box, people[frame])) else None})  # fmt: skip

    for f in sorted(grid):
        t = track.get(f) or {}
        box = _xywh(t["bbox"]) if t.get("bbox") else None
        if box and t["source"] == "detected":
            add(f, "track", box, t.get("confidence"))
        elif box:
            add(f, "interp", box, t.get("confidence"))
        else:
            add(f, "gap", None, None)
        other = [(c, b) for c, b in balls[f] if c >= 0.15 and (box is None or distance_px(b, box) > 30)]
        if other:
            c, b = max(other)
            add(f, "reject", b, c)
    return out


# ---------------------------------------------------------------------------
# Queries (held-out failures)
# ---------------------------------------------------------------------------

#: Failure queries come from these held-out matches only; Man Utd v Man City and Marseille v PSG stay unseen.
QUERY_MATCHES = ("brentford-vs-chelsea-2026-27", "everton-vs-crystal-palace-2026-27", "arsenal_nottinghamforest")


def query_match(clip: str) -> str | None:
    return next((m for m in QUERY_MATCHES if clip.startswith(m + "_")), None)


def _moved_off(a: dict, b: dict) -> bool:
    return not all(a[k] < b[k] + b[s] and b[k] < a[k] + a[s] for k, s in (("x", "w"), ("y", "h")))


def _asks(v: dict) -> list[tuple[str, list]]:
    """``(qtype, box)`` of one Ball Check verdict: ``not_ball`` gives ``false_fire`` on the card's box; a box dragged
    elsewhere gives that and a ``miss`` at the new place; ``ball`` gives ``ok`` (a real ball, for reference)."""
    box = [v["bbox"][k] for k in "xywh"]
    fixed = v.get("corrected_bbox")
    if v["verdict"] == "not_ball":
        return [("false_fire", box)]
    if v["verdict"] == "corrected" and fixed and _moved_off(v["bbox"], fixed):
        return [("false_fire", box), ("miss", [fixed[k] for k in "xywh"])]
    return [("ok", box)] if v["verdict"] in ("ball", "box_off", "corrected") else []


def job_queries(results: dict) -> list[dict]:
    """Queries from a Ball Check job's verdicts, query matches only: verdicts of other matches are not even read."""
    out = []
    for x in results["labels"]:
        match = query_match(x["clip"])
        if match:
            base = {"clip": x["clip"], "match": match, "frame_index": x["frame_index"], "origin": "job"}
            out += [{**base, "qtype": qtype, "ball": box} for qtype, box in _asks(x)]
    return out


def train_queries(verdicts: Iterable[dict]) -> list[dict]:
    """Queries from training verdicts (``traindata.training_verdicts``); a clip that is not ``train`` is refused."""
    out = []
    for v in verdicts:
        if splits.split_of_name(v["clip"]) != splits.TRAIN:
            raise ValueError(f"{v['clip']} is not a train clip")
        base = {"clip": v["clip"], "match": v["clip"].rsplit("_seg", 1)[0], "frame_index": v["frame_index"],
                "origin": "train", "source": "query", "player": None}  # fmt: skip
        out += [{**base, "qtype": qtype, "ball": box} for qtype, box in _asks(v)]
    return out


#: A detection this close to the human mark (px at 1280) is on the ball; a track box this far off is on something else.
ON_BALL_PX, ELSEWHERE_PX = 20, 40


def mark_queries(
    clip: str, marks: Iterable[dict], detections: dict[int, list], track: dict[int, tuple]
) -> list[dict]:
    """Queries from one clip's human ball marks. ``detections[frame]`` is every ball box the detector gave,
    ``track[frame]`` the box the ball tracker reported. ``miss``: no detection at the ball. ``false_fire``: the track
    was elsewhere (also on a frame marked as having no ball)."""
    match = query_match(clip)
    if not match:
        return []
    out = []
    for m in marks:
        tags, frame = m.get("tags", []), m["frame_index"]
        base = {"clip": clip, "match": match, "frame_index": frame, "origin": "marks"}
        reported = track.get(frame)
        if "no_ball" in tags:
            if reported:
                out.append({**base, "qtype": "false_fire", "ball": list(reported)})
            continue
        if "in_play_ball" not in tags or not ({"labeller", "human_checked"} & set(tags)):
            continue
        truth = list(_xywh(m["bbox"]))
        if not any(distance_px(truth, d) <= ON_BALL_PX for d in detections.get(frame, [])):
            out.append({**base, "qtype": "miss", "ball": truth})
        if reported and distance_px(truth, reported) > ELSEWHERE_PX:
            out.append({**base, "qtype": "false_fire", "ball": list(reported)})
    return out


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


class Dedupe:
    """No near-duplicates: at most ``per_clip`` picks of a clip, none within ``gap_s`` seconds of one another or of a
    frame already labelled (``taken``), and none on an image spot already picked in that clip."""

    def __init__(self, per_clip: int = 3, gap_s: float = 2.0, spot_px: float = 12, taken: Iterable[dict] = ()):
        self.per_clip, self.gap_s, self.spot_px = per_clip, gap_s, spot_px
        self.picked: dict[str, list[dict]] = defaultdict(list)
        self.taken: dict[str, list[int]] = defaultdict(list)
        for t in taken:
            self.taken[t["clip"]].append(t["frame_index"])

    def __call__(self, item: dict) -> bool:
        """Accept and remember the item, or refuse it."""
        clip, frame = item["clip"], item["frame_index"]
        gap = self.gap_s * item.get("fps", 50)
        have = self.picked[clip]
        if len(have) >= self.per_clip or any(abs(frame - f) < gap for f in self.taken[clip]):
            return False
        box = item.get("ball")
        for o in have:
            if abs(frame - o["frame_index"]) < gap:
                return False
            if box and o.get("ball") and distance_px(box, o["ball"]) < self.spot_px:
                return False
        have.append(item)
        return True


def likeness(vectors: np.ndarray, examples: np.ndarray, k: int = 3) -> np.ndarray:
    """Mean cosine of every vector to its ``k`` nearest examples."""
    return np.sort(vectors @ examples.T, axis=1)[:, -k:].mean(axis=1)


def retrieve(
    queries: np.ndarray,
    candidates: Sequence[dict],
    vectors: np.ndarray,
    n: int,
    accept: Dedupe,
    real: np.ndarray | None = None,
) -> list[tuple[int, int, float]]:
    """About ``n`` ``(candidate index, query index, cosine)``: the queries take turns at their nearest unused candidate,
    so every query has a say. Only candidates of clips the split authority calls ``train`` can come back. Vectors are
    unit length.

    ``real`` are vectors of real balls. A candidate then ranks by its cosine to the query less its likeness to them
    (:func:`likeness`), so a false fire on a boot does not bring back every ball at a player's feet. The number
    returned stays the plain cosine."""
    if not len(queries) or not len(candidates):
        return []
    split = {c: splits.split_of_name(c) for c in {c["clip"] for c in candidates}}
    usable = np.array([split[c["clip"]] == splits.TRAIN for c in candidates])
    sims = queries @ vectors.T
    sims[:, ~usable] = -np.inf
    order = np.argsort(-(sims if real is None else sims - likeness(vectors, real)), axis=1)
    at = [0] * len(queries)
    used: set[int] = set()
    out: list[tuple[int, int, float]] = []
    while len(out) < n and any(a < len(candidates) for a in at):
        for q in range(len(queries)):
            if len(out) >= n:
                break
            while at[q] < len(candidates):
                i = int(order[q, at[q]])
                at[q] += 1
                if i not in used and np.isfinite(sims[q, i]) and accept(candidates[i]):
                    used.add(i)
                    out.append((i, q, float(sims[q, i])))
                    break
    return out


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------

#: Which candidates can show each kind of failure again: a false fire is a box the detector gave; a miss is a moment
#: where the tracker had no detection.
SOURCES = {"false_fire": ("track", "reject"), "miss": ("interp", "gap")}


def quotas(sizes: dict[str, int], n: int) -> dict[str, int]:
    """``n`` shared over scene types in proportion to the square root of their number of failures: a common type gets
    more, a rare one is not lost."""
    weights = {k: math.sqrt(v) for k, v in sizes.items() if v}
    total = sum(weights.values())
    out = {k: int(n * w / total) for k, w in weights.items()}
    for k in sorted(weights, key=lambda k: -(n * weights[k] / total - out[k]))[: n - sum(out.values())]:
        out[k] += 1
    return out


def controls(candidates: Sequence[dict], sources: Sequence[str], n: int, accept: Dedupe, rng) -> list[dict]:
    """``n`` random train candidates with the mix of ``source`` given by ``sources``."""
    split = {c: splits.split_of_name(c) for c in {c["clip"] for c in candidates}}
    pools: dict[str, list[dict]] = defaultdict(list)
    for c in candidates:
        if split[c["clip"]] == splits.TRAIN:
            pools[c["source"]].append(c)
    want = {s: int(n * k / len(sources)) for s, k in _counts(sources).items()}
    for s in sorted(want, key=lambda s: -want[s])[: n - sum(want.values())]:
        want[s] += 1
    out: list[dict] = []
    for source, k in sorted(want.items()):
        pool = list(pools[source])
        rng.shuffle(pool)
        got = 0
        for c in pool:
            if got == k:
                break
            if accept(c):
                out.append(c)
                got += 1
    return out


def _counts(values: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for v in values:
        out[v] += 1
    return out
