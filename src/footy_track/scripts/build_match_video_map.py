"""Check which full match video a job's pre-cut clips came from and write ``match_videos.json`` for the long view.

    python -m footy_track.scripts.build_match_video_map --key <match key> --video /path/match.mp4 \
        --clips-dir <data>/<key>/split_video_broadcast_frames --out match_videos.json

``--clips-dir`` holds ``segments.json`` (and, for the picture check, the clips; a few copied files are enough). The
video's fps and frame count must match ``segments.json``, and the first and last frame of the sampled clips must look
like the original frames at the stated place; the best ``frame_offset`` (clip frame 0 = original ``start_frame +
offset``) must agree across samples. Nothing is written otherwise.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_W, _H = 320, 180
MAX_OFFSET = 3
MAX_DIFF = 6.0  # mean absolute grey difference of a re-encoded copy of the same frame is ~1


def _probe(video: Path) -> tuple[float, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate,nb_frames",
         "-of", "json", str(video)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    s = json.loads(out)["streams"][0]
    num, den = s["avg_frame_rate"].split("/")
    return int(num) / int(den), int(s.get("nb_frames") or 0)


def _frames(video: Path, first: int, count: int, fps: float) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{max((first - 0.5) / fps, 0):.6f}", "-i", str(video), "-frames:v", str(count),
         "-vf", f"scale={_W}:{_H},format=gray", "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(out, np.uint8).reshape(-1, _H, _W).astype(np.int16)


def find_offset(video: Path, clips_dir: Path, samples: int = 8) -> int:
    """The verified ``frame_offset`` of ``video`` against the clips in ``clips_dir``; raises ``ValueError``."""
    manifest = json.loads((clips_dir / "segments.json").read_text())
    fps, frames = _probe(video)
    if abs(fps - manifest["fps"]) > 0.01 or (frames and frames != manifest["total_frames"]):
        raise ValueError(f"{video.name}: {fps} fps / {frames} frames, clips came from "
                         f"{manifest['fps']} fps / {manifest['total_frames']} frames")  # fmt: skip
    present = [s for s in manifest["segments"] if (clips_dir / s["file"]).is_file()]
    if not present:
        raise ValueError("no clips to compare with; copy a few next to segments.json")
    picked = [present[i] for i in np.unique(np.linspace(0, len(present) - 1, samples).astype(int))]
    votes: Counter = Counter()
    for seg in picked:
        for k in (0, seg["frame_count"] - 1):
            clip = _frames(clips_dir / seg["file"], k, 1, fps)[0]
            first = max(seg["start_frame"] + k - MAX_OFFSET, 0)
            original = _frames(video, first, 2 * MAX_OFFSET + 1, fps)
            diffs = np.abs(original - clip).mean(axis=(1, 2))
            best = int(np.argmin(diffs))
            if diffs[best] > MAX_DIFF:
                raise ValueError(f"{seg['file']} frame {k} is not in {video.name} there (difference {diffs[best]:.1f})")
            votes[first + best - (seg["start_frame"] + k)] += 1
    offset, n = votes.most_common(1)[0]
    if n < 0.75 * sum(votes.values()) or abs(offset) >= MAX_OFFSET:
        raise ValueError(f"no consistent frame offset: {dict(votes)}")
    return offset


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--key", required=True, help="match key, as in the job's source")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--clips-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        offset = find_offset(args.video, args.clips_dir)
    except ValueError as exc:
        print(f"NOT written: {exc}", file=sys.stderr)
        return 1
    data = json.loads(args.out.read_text()) if args.out.exists() else {}
    data[args.key] = {"path": str(args.video.resolve()), "frame_offset": offset}
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(f"{args.key}: {args.video.name}, frame_offset {offset}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
