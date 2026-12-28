"""The human audit of automatic ball labels (T-75, docs/ball-autolabel.md): which cards to ask, and how to score them.

A blind Ball Check job: a uniform random sample of the labels the trainer uses (``distinct``), shuffled together with
control cards whose answer is already known. Nothing the page shows differs between the kinds; the kind is a hidden key
of the job item.
"""

from __future__ import annotations

import random

from footy_track import splits
from footy_track.ball_mining import propagate as P
from footy_track.clip_id import canonical_clip_id

SAMPLE, CONTROL_BALL, CONTROL_NOT_BALL = "sample", "control_ball", "control_not_ball"
BAR = 0.95


def _card(clip: str, frame: int, bbox: dict, kind: str) -> dict:
    return {"clip": clip, "match": splits.match_key_of(canonical_clip_id(clip)), "frame_index": frame, "bbox": bbox,
            "audit_kind": kind}  # fmt: skip


def _norm(box: list[float]) -> dict:
    x, y = max(box[0] / P.WIDTH, 0.0), max(box[1] / P.HEIGHT, 0.0)
    return {"x": x, "y": y, "w": min(box[2] / P.WIDTH, 1.0 - x), "h": min(box[3] / P.HEIGHT, 1.0 - y)}


def build_cards(rows: list[dict], labels: dict[str, P.ClipLabels], *, n: int, controls: int, seed: int) -> list[dict]:
    """``n`` cards in random order: ``controls`` known balls, ``controls`` human-rejected boxes (fewer if there are
    not that many) and the rest drawn uniformly from the ``distinct`` rows of ``rows``."""
    rng = random.Random(seed)
    balls = [(lab.stem, f, b) for lab in labels.values() for f, b in sorted(lab.balls.items())]
    wrong = [(lab.stem, f, b) for lab in labels.values() for f, bs in sorted(lab.forbidden.items()) for b in bs]
    cards = [
        _card(clip, f, _norm(box), kind)
        for pool, kind in ((balls, CONTROL_BALL), (wrong, CONTROL_NOT_BALL))
        for clip, f, box in rng.sample(pool, min(controls, len(pool)))
    ]
    used = [r for r in rows if r["distinct"]]
    cards += [_card(r["clip"], r["frame_index"], r["bbox"], SAMPLE)
              for r in rng.sample(used, min(n - len(cards), len(used)))]  # fmt: skip
    rng.shuffle(cards)
    return cards


def _overlap(a: dict, b: dict) -> bool:
    return all(min(a[k] + a[s], b[k] + b[s]) > max(a[k], b[k]) for k, s in (("x", "w"), ("y", "h")))


def judge(card: dict, record: dict | None) -> bool | None:
    """Is the card's box on the ball, by one verdict record? ``None``: undecided (unsure or unanswered).

    ``ball`` and ``box_off`` (loose box, but on it) yes; ``corrected`` yes if the person's box overlaps the card's,
    no if they dragged it somewhere else; ``not_ball`` no."""
    verdict = (record or {}).get("verdict")
    if verdict in ("ball", "box_off"):
        return True
    if verdict == "corrected":
        return _overlap(card["bbox"], record["corrected_bbox"])
    return False if verdict == "not_ball" else None


def score(items: list[dict], records: list[dict]) -> dict:
    """``items`` are the job's cards, ``records`` the live verdicts of its dataset. ``precision`` is over the decided
    sample cards; the audit passes only when every sample card is answered, at most one in ten is ``unsure`` and it
    is at least :data:`BAR`."""
    by_key = {(canonical_clip_id(r["clip"]), int(r["frame_index"]), int(r["box_index"])): r for r in records}
    tally = {k: {"cards": 0, "on_ball": 0, "not_on_ball": 0, "unsure": 0, "unanswered": 0}
             for k in (SAMPLE, CONTROL_BALL, CONTROL_NOT_BALL)}  # fmt: skip
    for c in items:
        rec = by_key.get((canonical_clip_id(c["clip"]), c["frame_index"], c["box_index"]))
        said = judge(c, rec)
        t = tally[c["audit_kind"]]
        t["cards"] += 1
        t["unanswered" if rec is None else {True: "on_ball", False: "not_on_ball", None: "unsure"}[said]] += 1
    s = tally[SAMPLE]
    decided = s["on_ball"] + s["not_on_ball"]
    precision = s["on_ball"] / decided if decided else None
    return {
        **tally,
        "precision": None if precision is None else round(precision, 4),
        "bar": BAR,
        "passed": s["unanswered"] == 0 and 10 * s["unsure"] <= s["cards"] and precision is not None and precision >= BAR,
    }
