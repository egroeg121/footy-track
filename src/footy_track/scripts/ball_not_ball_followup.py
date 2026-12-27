"""Ask where the ball is on the training frames George answered "not ball" (todo T-70).

    python -m footy_track.scripts.ball_not_ball_followup --url http://localhost:8011 [--dry-run]

A ``not_ball`` verdict says only that one box is wrong, so the frame reaches no training export. This puts such frames
in a ``ball_place`` job on the same dataset: a marked ball or "no ball" completes the frame, and ``ingest_all`` then
exports it. Run it again after more answers: a frame already in a job, or whose ball is already known, is left out;
new frames join the open follow-up job, or start the next one. Only ``train`` clips are asked about.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

from footy_track import splits
from footy_track.ball_mining import traindata
from footy_track.labeller import datasets, jobs_client

TITLE = "Ball mining: where is the ball?"
WHY = (
    "You said the box here was not on the ball. Mark where the ball is, or 'no ball' if it is not in the picture. "
    "Either answer turns the frame into training data."
)
#: Sidecar tags that already say where the ball is on a frame.
BALL_DECIDED = {"in_play_ball", "out_of_play_ball", "ball", "no_ball", "not_broadcast"}


def decided_frames(marks: Path) -> set[tuple[str, int]]:
    out = set()
    for path in marks.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line) if line.strip() else {}
            if BALL_DECIDED & set(row.get("tags", [])):
                out.add((path.stem, row["frame_index"]))
    return out


def job_frames(items: Iterable[dict]) -> set[tuple[str, int]]:
    """The frames of ``ball_place`` items (``frame``, or a window)."""
    out = set()
    for i in items:
        frames = [i["frame"]] if "frame" in i else range(i["frame_start"], i["frame_end"] + 1, i.get("step") or 1)
        out |= {(i["clip"], f) for f in frames}
    return out


def followup_items(verdicts: Iterable[dict], done: set[tuple[str, int]]) -> list[dict]:
    """One item per ``not_ball`` frame whose ball is unknown: not in ``done``, and no card of the frame said where the
    ball is (``ball`` / ``corrected``)."""
    by_frame: dict[tuple[str, int], set[str]] = {}
    for v in verdicts:
        by_frame.setdefault((v["clip"], v["frame_index"]), set()).add(v["verdict"])
    keys = sorted(k for k, said in by_frame.items() if "not_ball" in said and not said & {"ball", "corrected"})
    return [{"clip": c, "frame": f} for c, f in keys if (c, f) not in done]


def follow_up(dataset: str, marks: Path, *, url: str | None = None, client=jobs_client, dry_run: bool = False) -> dict:
    placed = [client.get(j["id"], url=url) for j in client.list_jobs(url=url, kind="ball_place", dataset=dataset)]
    # a cancelled job keeps its key, so it still counts when numbering the next one
    numbered = sum(j["title"].startswith(TITLE) for j in placed)
    placed = [j for j in placed if j["status"] != "cancelled"]
    done = decided_frames(marks).union(*(job_frames(j["items"]) for j in placed))
    items = followup_items(traindata.training_verdicts(marks), done)
    assert all(splits.split_of_name(i["clip"]) == splits.TRAIN for i in items)
    if dry_run or not items:
        return {"new_frames": len(items), "job": None}
    mine = [j for j in placed if j["title"].startswith(TITLE)]
    live = next((j for j in mine if j["status"] in ("open", "in_progress")), None)
    if live:
        client.append(live["id"], items, by="ball_not_ball_followup", url=url)
        return {"new_frames": len(items), "job": live["id"]}
    n = numbered + 1
    job = client.submit(f"{TITLE} ({n})", kind="ball_place", dataset=dataset, items=items, why=WHY, priority=2,
                        key=f"ball-mining/not-ball-followup/{dataset}/{n}", url=url)  # fmt: skip
    return {"new_frames": len(items), "job": job["id"], "url": job.get("url")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="ball_mining_train")
    ap.add_argument("--url", help="labeller base URL")
    ap.add_argument("--dry-run", action="store_true", help="only count the frames")
    a = ap.parse_args(argv)
    print(json.dumps(follow_up(a.dataset, datasets.get(a.dataset).marks_dir, url=a.url, dry_run=a.dry_run)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
