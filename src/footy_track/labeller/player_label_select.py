"""Pick the frames a ``player_label`` job should ask for, and submit the job.

"Needs marking" means: the clip's GT sidecar holds at least ``min_boxes`` UNTOUCHED machine player boxes on the frame
(status ``proposal``: the boxes the labeller draws dotted; ``human_checked`` / human boxes do not count), and the frame is NOT yet player-complete: no ``players_complete`` marker in
the sidecar and no player ``frame_label_state = complete`` in the feature store. Frames with no boxes at all are not
picked (there is nothing to fix; they would need a from-scratch pass, not a proposal review).

The picked frames are spread evenly over each clip's sorted candidate frames, and the ``limit`` is split across
clips, so a job samples the whole match instead of its first minutes.

    python -m footy_track.labeller.player_label_select --dataset nottinghamforest --limit 60 \\
        [--clip CLIP ...] [--min-boxes 3] [--title T] [--key K] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from footy_track.labeller import datasets, jobs

DEFAULT_LIMIT = 100


def needs_marking(ds: datasets.Dataset, clip: str, min_boxes: int = 1) -> list[int]:
    """Sorted frames of ``clip`` that carry proposals but are not player-complete (see module docstring)."""
    boxes, done, _ = jobs.player_label_state(ds, clip)
    return sorted(
        f
        for f, rows in boxes.items()
        if f not in done and max(1, min_boxes) <= sum(1 for r in rows if r["status"] == "proposal")
    )


VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}  # mirrors the labeller's /clips listing


def openable_clips(ds: datasets.Dataset) -> set[str]:
    """Clip stems the default labeller lists (videos directly in ``clips_dir``), i.e. the ones a job can open."""
    if not ds.clips_dir.is_dir():
        return set()
    return {p.stem for p in ds.clips_dir.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES and not p.name.startswith(".")}


def spread(frames: list[int], n: int) -> list[int]:
    """``n`` frames evenly spread over the sorted ``frames`` (all of them when ``n`` >= len)."""
    if n <= 0:
        return []
    if n >= len(frames):
        return list(frames)
    return [frames[(2 * i + 1) * len(frames) // (2 * n)] for i in range(n)]


def build_items(
    dataset: str,
    clips: list[str] | None = None,
    limit: int = DEFAULT_LIMIT,
    min_boxes: int = 1,
) -> list[dict]:
    """``[{clip, frame}, ...]`` for a ``player_label`` job: at most ``limit`` frames, spread over clips and time."""
    ds = datasets.get(dataset)
    openable = openable_clips(ds)
    if not clips:
        clips = sorted(p.stem for p in ds.marks_dir.glob("*.jsonl"))
    # the labeller page can only open clips whose video is in the dataset's clips_dir (a sidecar can outlive its video)
    skipped = [c for c in clips if c not in openable]
    if skipped:
        print(f"skipping {len(skipped)} clip(s) with no video in {ds.clips_dir}: {', '.join(skipped[:5])}", file=sys.stderr)
    clips = [c for c in clips if c in openable]
    pools = {c: needs_marking(ds, c, min_boxes) for c in clips}
    pools = {c: f for c, f in pools.items() if f}
    if not pools:
        return []
    # split the limit across clips (clips with fewer candidates than their share give the rest back)
    quota = dict.fromkeys(pools, 0)
    left = limit
    while left > 0 and any(quota[c] < len(pools[c]) for c in pools):
        open_clips = [c for c in pools if quota[c] < len(pools[c])]
        share = max(1, left // len(open_clips))
        for c in open_clips:
            take = min(share, len(pools[c]) - quota[c], left)
            quota[c] += take
            left -= take
            if left == 0:
                break
    return [{"clip": c, "frame": f} for c in pools for f in spread(pools[c], quota[c])]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Submit a player_label labelling job for frames that need player boxes."
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument(
        "--clip",
        action="append",
        help="restrict to this clip (repeatable); default every clip with a sidecar",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"max frames (default {DEFAULT_LIMIT})",
    )
    ap.add_argument(
        "--min-boxes",
        type=int,
        default=1,
        help="only frames with at least this many proposed player boxes",
    )
    ap.add_argument("--title")
    ap.add_argument(
        "--key",
        help="idempotency key (re-submitting the same key returns the existing job)",
    )
    ap.add_argument(
        "--why", default="Fix / confirm the proposed player boxes on these frames"
    )
    ap.add_argument("--device", default="laptop", choices=["phone", "laptop", "either"])
    ap.add_argument(
        "--url",
        help="labeller base URL (default $FOOTY_LABELLER_URL or http://merlin:8011)",
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="print the picked items, submit nothing"
    )
    a = ap.parse_args(argv)
    items = build_items(a.dataset, a.clip, a.limit, a.min_boxes)
    if not items:
        print("no frames need player marking", file=sys.stderr)
        return 1
    if a.dry_run:
        print(json.dumps(items))
        return 0
    from footy_track.labeller import jobs_client  # noqa: PLC0415

    title = a.title or f"Player boxes: {a.dataset} ({len(items)} frames)"
    if a.url:
        os.environ["FOOTY_LABELLER_URL"] = a.url
    job = jobs_client.submit(
        title,
        "player_label",
        items,
        dataset=a.dataset,
        why=a.why,
        device=a.device,
        key=a.key,
    )
    print(json.dumps({k: job.get(k) for k in ("id", "url", "status", "created")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
