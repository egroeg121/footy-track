"""Held-out matches (from the match split register) as runnable inference sources.

The register (:mod:`footy_track.match_splits`, env ``FOOTY_MATCH_SPLITS``) says which
matches are ``heldout``. For each one this looks under ``<data root>/<key>/`` for a video
source, in order of preference:

``clips``
    ``split_video_broadcast_frames/<key>_segNNN.mp4``: the broadcast-only shots the cutter
    already made. The job skips the cutting stage and tracks these directly.
``video``
    ``proxy_1080p25/*`` (else ``original_video/*``): one whole video, cut like an upload.

Nothing here returns server paths to the browser: the API only sees match keys and counts.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from footy_track import match_splits as ms
from footy_track.splits import data_root

#: Video file types the inference app accepts.
ALLOWED_EXTENSIONS = (".mp4", ".mov", ".mkv", ".ts", ".avi", ".webm", ".m4v")
CLIPS_DIR = "split_video_broadcast_frames"
VIDEO_DIRS = ("proxy_1080p25", "original_video")
_SEG_RE = re.compile(r"_seg(\d+)\.mp4$")
_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")  # a match key is a bare folder name


@dataclass
class HeldoutSource:
    key: str
    kind: str | None  # "clips" | "video" | None (no usable video)
    clips: list[Path]  # kind == "clips", in time order
    video: Path | None  # kind == "video"

    def brief(self) -> dict:
        if self.kind == "clips":
            note = f"{len(self.clips)} pre-cut broadcast clips (cutting is skipped)"
        elif self.kind == "video":
            note = (
                f"one video ({self.video.name}); it is cut into broadcast shots first"
            )
        else:
            note = "no video found on this server"
        return {
            "key": self.key,
            "name": self.key.replace("_", " ").replace("-", " "),
            "source": self.kind,
            "clips": len(self.clips),
            "note": note,
            "usable": self.kind is not None,
        }


def _seg_number(path: Path) -> int:
    m = _SEG_RE.search(path.name)
    return int(m.group(1)) if m else -1


def resolve_source(key: str, root: Path | None = None) -> HeldoutSource:
    base = (root or data_root()) / key
    clips_dir = base / CLIPS_DIR
    clips = (
        sorted(
            (p for p in clips_dir.glob("*.mp4") if _SEG_RE.search(p.name)),
            key=_seg_number,
        )
        if clips_dir.is_dir()
        else []
    )
    if clips:
        return HeldoutSource(key, "clips", clips, None)
    for d in VIDEO_DIRS:
        folder = base / d
        if not folder.is_dir():
            continue
        vids = sorted(
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        )
        if vids:
            return HeldoutSource(key, "video", [], vids[0])
    return HeldoutSource(key, None, [], None)


def match_source(key: str, root: Path | None = None) -> HeldoutSource | None:
    """Any match (held-out or not) that can be run: cut segments that ``segments.json`` places
    in the match, so the results keep their match identity. ``None`` otherwise."""
    if not _KEY_RE.match(key):
        return None
    source = resolve_source(key, root)
    if source.kind != "clips":
        return None
    times = clip_times(source)
    return source if all(c.name in times for c in source.clips) else None


def cut_id(source: HeldoutSource) -> str | None:
    """Fingerprint of a match's cut (``segments.json`` and segment sizes): a re-cut changes it."""
    if not source.clips:
        return None
    h = hashlib.sha256()
    listing = source.clips[0].parent / "segments.json"
    if listing.is_file():
        h.update(listing.read_bytes())
    for clip in source.clips:
        h.update(f"{clip.name}:{clip.stat().st_size};".encode())
    return h.hexdigest()[:16]


def list_heldout(root: Path | None = None) -> list[HeldoutSource]:
    """Every held-out match in the register with what can be run. Raises ``RegisterError``."""
    return [
        resolve_source(key, root)
        for key, entry in sorted(ms.load_register().items())
        if entry.get("split") == ms.HELDOUT
    ]


def clip_times(source: HeldoutSource) -> dict[str, tuple[float, float]]:
    """``{file name: (start_s, end_s)}`` in the source match, when ``segments.json`` has them."""
    path = source.clips[0].parent / "segments.json" if source.clips else None
    if not path or not path.is_file():
        return {}
    try:
        segs = json.loads(path.read_text())["segments"]
        return {s["file"]: (float(s["start_s"]), float(s["end_s"])) for s in segs}
    except (OSError, ValueError, KeyError, TypeError):
        return {}
