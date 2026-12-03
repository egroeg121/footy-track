"""Random, ever-growing sample of dense held-out track windows (set ``track-eval-v1``): emits ``track-window-spec/v1``.

**Population** of a held-out match: each segment of its ``segments.json`` (main-camera cuts) is cut into disjoint
:data:`TILE_S` second tiles, labelled every ``step`` source frames (about :data:`TARGET_HZ` Hz: 2 at 25 fps, 3 at
30 fps, 5 at 50 fps). A tile never crosses a segment boundary; the last frame of a clip is not used. Tiles whose
frame range holds any ball-panel frame are **removed** (an item cannot belong to both samples). The ``N`` tiles left
are the population: it is frozen at the first release (stored in the window set) and reused by every later one.

**Sampling.** One seeded permutation of the eligible tiles per match (they are sorted by
``sha256(sampler:set:match:window_id)``, so it depends on no library's PRNG). A release of ``n`` windows is its first
``n`` entries, so it is a uniform sample without replacement with ``pi_window = n / N`` at every size, and growing a
match only appends: earlier windows never change, their ``pi_window`` rises to the new ``n / N``.

**What the estimates describe.** The eligible tiles. The removed ones were picked by the panel's own random draw, but
not with the same probability for every tile (a tile at the end of a segment holds fewer panel windows), so reading
the scores as "all main-camera time of the match" is a close approximation, not a design-unbiased estimate. A match
without a ball panel is refused (``--allow-no-panel``): a panel built later could land on sampled windows.

**Growth is explicit and bounded.** ``release`` is the only command that creates labelling work, always to a stated
total ``--n``, and refuses when the set would then hold more than ``--max-pending`` windows that are not fully
labelled (``FOOTY_TRACK_MAX_PENDING_WINDOWS``, default :data:`DEFAULT_MAX_PENDING`).

    python -m footy_track.ball_eval.track_sampler status
    python -m footy_track.ball_eval.track_sampler plan    --match M --n 2 [--out spec.json]     # writes nothing else
    python -m footy_track.ball_eval.track_sampler release --match M --n 2 [--max-pending 10] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

from footy_track.ball_eval import panel as P  # noqa: N812
from footy_track.ball_eval import track_windows as W  # noqa: N812
from footy_track.clip_id import canonical_clip_id

SAMPLER = "track-sampler/v1"
TILE_S = 4.0
TARGET_HZ = 10
MAX_PENDING_ENV = "FOOTY_TRACK_MAX_PENDING_WINDOWS"
DEFAULT_MAX_PENDING = 10

Probe = Callable[[Path], "dict | None"]


class OverCap(W.TrackWindowError):
    """The release would leave more unlabelled windows than the configured cap."""


def max_pending_default() -> int:
    return int(os.environ.get(MAX_PENDING_ENV) or DEFAULT_MAX_PENDING)


def tile_shape(fps: float) -> tuple[int, int, int]:
    """``(step, labelled frames, source frames)`` of one tile."""
    step = max(1, round(fps / TARGET_HZ))
    n_frames = round(TILE_S * fps / step)
    return step, n_frames, n_frames * step


def tiles(match: str, record: dict) -> list[dict]:
    """Every tile of a population record, eligible or not, in segment then time order."""
    step, n_frames, tile = record["step"], record["n_frames"], record["tile_frames"]
    out: list[dict] = []
    for seg in record["segments"]:
        for k in range(
            max(0, seg["frame_count"] - 1) // tile
        ):  # the last frame of a clip is never used
            start = k * tile
            out.append(
                {
                    "window_id": f"{match}:t{len(out):05d}",
                    "clip": seg["clip"],
                    "file": seg["file"],
                    "frame_start": start,
                    "frame_end": start + (n_frames - 1) * step,
                    "step": step,
                }
            )
    return out


def panel_versions(match: str, root: Path | None = None) -> list[str]:
    """Ball-panel versions that have a panel of ``match``."""
    base = P.panel_root(root) / P.PANEL_DIRNAME
    return sorted(p.parent.name for p in base.glob(f"*/{match}.json"))


def _sha1(text: bytes) -> str:
    return hashlib.sha1(text).hexdigest()  # noqa: S324 (not security)


def population(
    match: str,
    *,
    root: Path | None = None,
    probe: Probe = P.cv2_probe,
    allow_no_panel: bool = False,
) -> dict:
    """The frozen population record of ``match``. Reads ``segments.json``, the clip headers and the ball panels."""
    P.require_heldout(match)
    path = P.segments_path(match, root)
    if path is None:
        raise W.TrackWindowError(
            f"{match}: no segments.json under {P.panel_root(root) / match}/{P.SEGMENTS_GLOB}"
        )
    versions = panel_versions(match, root)
    if not versions and not allow_no_panel:
        raise W.TrackWindowError(
            f"{match}: no ball panel yet; build it first, or pass --allow-no-panel"
        )
    doc = P.load_segments(path)
    segments = []
    for seg in sorted(doc["segments"], key=lambda s: int(s["index"])):
        info = probe(path.parent / seg["file"])
        frames = 0 if info is None else min(int(seg["frame_count"]), info["frames"])
        segments.append(
            {"clip": Path(seg["file"]).stem, "file": seg["file"], "frame_count": frames}
        )
    step, n_frames, tile = tile_shape(float(doc["fps"]))
    record = {
        "name": SAMPLER,
        "order": "permutation",
        "fps": float(doc["fps"]),
        "tile_s": TILE_S,
        "step": step,
        "n_frames": n_frames,
        "tile_frames": tile,
        "segments_json": str(path),
        "segments_sha1": _sha1(path.read_bytes()),
        "segments": segments,
        "panel_versions": versions,
    }
    sampled = W.panel_frames(root)
    every = tiles(match, record)
    excluded = [
        t["window_id"]
        for t in every
        if any(
            t["frame_start"] <= f < t["frame_start"] + tile
            for f in sampled.get(canonical_clip_id(t["clip"]), ())
        )
    ]
    record["n_tiles"] = len(every)
    record["excluded_panel"] = excluded
    record["N_windows"] = len(every) - len(excluded)
    record["population_sha"] = _sha1(
        json.dumps([segments, step, n_frames, excluded], sort_keys=True).encode()
    )
    if not record["N_windows"]:
        raise W.TrackWindowError(
            f"{match}: no {TILE_S:g} s tile without ball-panel frames fits in any segment"
        )
    return record


def permutation(match: str, record: dict, track_set: str = W.TRACK_SET) -> list[dict]:
    """The eligible tiles in sampling order. Every release is a prefix."""
    excluded = set(record["excluded_panel"])
    return sorted(
        (t for t in tiles(match, record) if t["window_id"] not in excluded),
        key=lambda t: hashlib.sha256(
            f"{SAMPLER}:{track_set}:{match}:{t['window_id']}".encode()
        ).hexdigest(),
    )


def _stored(match: str, track_set: str, root: Path | None) -> dict | None:
    path = W.doc_path(match, track_set, root)
    return W.read_doc(path) if path.is_file() else None


def build_spec(
    match: str,
    n: int,
    *,
    track_set: str = W.TRACK_SET,
    root: Path | None = None,
    probe: Probe = P.cv2_probe,
    allow_no_panel: bool = False,
) -> dict:
    """The ``track-window-spec/v1`` of the first ``n`` windows of ``match`` (all of them, not only the new ones).
    Writes nothing."""
    P.require_heldout(match)
    old = _stored(match, track_set, root)
    if old is None:
        record = population(
            match, root=root, probe=probe, allow_no_panel=allow_no_panel
        )
    else:
        record = dict(old.get("sampler") or {})
        if record.get("name") != SAMPLER:
            raise W.TrackWindowError(
                f"{match}: the stored window set was not drawn by {SAMPLER}; it cannot be grown"
            )
        path = Path(record["segments_json"])
        if not path.is_file() or _sha1(path.read_bytes()) != record["segments_sha1"]:
            raise W.TrackWindowError(
                f"{match}: {path} changed since the first release; the population is frozen"
            )
        if n < old["n_windows"]:
            raise W.TrackWindowError(
                f"{match}: {old['n_windows']} windows are released; a sample never shrinks"
            )
    total = record["N_windows"]
    if not 1 <= n <= total:
        raise W.TrackWindowError(f"{match}: n must be 1..{total}, got {n}")
    clip_dir = Path(record["segments_json"]).parent
    windows = [
        {
            "window_id": t["window_id"],
            "clip": t["clip"],
            "video": str(clip_dir / t["file"]),
            "frame_start": t["frame_start"],
            "frame_end": t["frame_end"],
            "step": t["step"],
            "pi_window": n / total,
        }
        for t in permutation(match, record, track_set)[:n]
    ]
    return {"schema": W.SPEC_SCHEMA, "set": track_set, "match": match, "windows": windows,
            "sampler": {**record, "n": n}}  # fmt: skip


def pending_windows(track_set: str = W.TRACK_SET, root: Path | None = None) -> int:
    """Released windows of the set that are not fully labelled, over all matches."""
    return sum(
        not w["done"]
        for doc in W.all_docs(root)
        if doc["set"] == track_set
        for w in W.window_status(doc, root=root)
    )


def release(
    match: str,
    n: int,
    *,
    track_set: str = W.TRACK_SET,
    root: Path | None = None,
    max_pending: int | None = None,
    dry_run: bool = False,
    probe: Probe = P.cv2_probe,
    allow_no_panel: bool = False,
) -> dict:
    """Grow ``match`` to ``n`` windows in total and store them (``track_windows.create``), within the cap.
    The same ``n`` again is a no-op. ``dry_run`` writes nothing."""
    cap = max_pending_default() if max_pending is None else max_pending

    def run() -> dict:
        old = _stored(match, track_set, root)
        have = old["n_windows"] if old else 0
        pending = pending_windows(track_set, root)
        out = {
            "match": match,
            "set": track_set,
            "pending_before": pending,
            "max_pending": cap,
        }
        if old and n == have:
            return {**out, "status": "unchanged", "n_windows": have, "added": []}
        if pending + n - have > cap:
            raise OverCap(
                f"{match}: releasing {n - have} window(s) would leave {pending + n - have} unlabelled in {track_set}, "
                f"above the cap of {cap}; label some first or raise --max-pending"
            )
        spec = build_spec(
            match,
            n,
            track_set=track_set,
            root=root,
            probe=probe,
            allow_no_panel=allow_no_panel,
        )
        added = spec["windows"][have:]
        record = spec["sampler"]
        out.update(
            n_windows=n,
            N_windows=record["N_windows"],
            n_tiles=record["n_tiles"],
            excluded_panel=len(record["excluded_panel"]),
            pi_window=n / record["N_windows"],
            added=[
                {
                    k: w[k]
                    for k in ("window_id", "clip", "frame_start", "frame_end", "step")
                }
                for w in added
            ],
            frames_to_label=len(added) * record["n_frames"],
        )
        if dry_run:
            return {**out, "status": "dry-run"}
        doc = W.create(spec, root=root)
        out["blind"] = [
            w["window_id"] for w in doc["windows"][have:] if w["prefill"] == W.R.BLIND
        ]
        return {**out, "status": "released", "release": len(doc["releases"])}

    if dry_run:
        return run()
    with W.locked(W.set_dir(track_set, root) / ".release.lock"):
        return run()


def status(track_set: str = W.TRACK_SET, root: Path | None = None) -> dict:
    """What is released, what is unlabelled, which held-out matches are not sampled yet."""
    docs = {d["match"]: d for d in W.all_docs(root) if d["set"] == track_set}
    matches = {}
    for match, doc in sorted(docs.items()):
        windows = W.window_status(doc, root=root)
        matches[match] = {
            "n_windows": doc["n_windows"],
            "N_windows": (doc.get("sampler") or {}).get("N_windows"),
            "releases": len(doc.get("releases") or [1]),
            "pending": sum(not w["done"] for w in windows),
            "unfilled": [
                w["window_id"]
                for w in windows
                if not (w["done"] or w["filled"] or w["blind"])
            ],
        }
    fresh = [m for m in P.segmented_heldout_matches(root) if m not in docs]
    ready = [m for m in fresh if panel_versions(m, root)]
    # a fixed random order: which new match goes first when the cap does not cover them all
    ready.sort(
        key=lambda m: hashlib.sha256(f"{SAMPLER}:{track_set}:{m}".encode()).hexdigest()
    )
    return {
        "set": track_set,
        "pending": sum(m["pending"] for m in matches.values()),
        "max_pending": max_pending_default(),
        "matches": matches,
        "new_matches": ready,
        "waiting_for_panel": sorted(set(fresh) - set(ready)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m footy_track.ball_eval.track_sampler",
        description=__doc__.split("\n")[0],
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("status", "plan", "release"):
        sp = sub.add_parser(name)
        sp.add_argument(
            "--root",
            type=Path,
            default=None,
            help="footy data dir (default $FOOTY_DATA)",
        )
        sp.add_argument("--set", dest="track_set", default=W.TRACK_SET)
        if name == "status":
            continue
        sp.add_argument("--match", required=True)
        sp.add_argument(
            "--n",
            type=int,
            required=True,
            help="windows of the match in TOTAL after this release",
        )
        sp.add_argument("--allow-no-panel", action="store_true")
        if name == "plan":
            sp.add_argument(
                "--out",
                type=Path,
                default=None,
                help="write the spec here instead of printing it",
            )
        else:
            sp.add_argument("--max-pending", type=int, default=None)
            sp.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "status":
            print(json.dumps(status(a.track_set, a.root)))
        elif a.cmd == "plan":
            spec = build_spec(
                a.match,
                a.n,
                track_set=a.track_set,
                root=a.root,
                allow_no_panel=a.allow_no_panel,
            )
            if a.out:
                a.out.write_text(json.dumps(spec, indent=1) + "\n")
                print(
                    json.dumps(
                        {
                            "match": a.match,
                            "windows": len(spec["windows"]),
                            "out": str(a.out),
                        }
                    )
                )
            else:
                print(json.dumps(spec, indent=1))
        else:
            print(json.dumps(release(a.match, a.n, track_set=a.track_set, root=a.root, max_pending=a.max_pending,
                                     dry_run=a.dry_run, allow_no_panel=a.allow_no_panel)))  # fmt: skip
    except OverCap as e:
        print(json.dumps({"match": a.match, "status": "over_cap", "error": str(e)}))
        return 3
    except (P.PanelError, OSError, ValueError) as e:
        print(
            json.dumps(
                {"match": getattr(a, "match", None), "status": "error", "error": str(e)}
            )
        )
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
