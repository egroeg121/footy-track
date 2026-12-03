"""Track-labelling windows of a held-out sampling set: window spec in, labeller dataset / pre-fill / job out.

The sampler (separate) emits one **window spec** per match; nothing here chooses windows::

    {"schema": "track-window-spec/v1",
     "set": "track-eval-v1",            # sampling frame
     "match": "<match key>",            # stratum; must be a held-out match
     "windows": [                       # ALL windows sampled in this match (n_windows = len)
       {"window_id": "<unique within the set>",
        "clip": "<clip stem>",          # sidecar / video name; frames index this video
        "video": "/path/to/<clip>.mp4",
        "frame_start": 0, "frame_end": 297, "step": 3,   # inclusive; 25 / 30 fps footage at about 10 Hz: 2 or 3
        "pi_window": 0.02}],            # inclusion probability, 0 < pi <= 1
     "sampler": {...}}                  # optional provenance, stored unchanged

Commands (``python -m footy_track.ball_eval.track_windows <cmd>``):

``create --spec F``      validate, draw the blind control once (``player_regime``: the same seeded share as the panel),
                         store ``<FD>/track_eval/<set>/<match>.json`` (append-only), link the clips and register the
                         labeller dataset ``track_eval_v1`` (``"ingest": "track_eval"``).
``prefill --match M``    propose boxes and ids on the non-blind windows nobody has worked on, from a stored pipeline run
                         (``--runs <out>/<weights sha12>/<config>``) or by running ``LapTracker`` over stored detections
                         (``--dets <detector_run dets dir>``). Never runs a model.
``job --match M``        submit the ``track_label`` job (``--dry-run`` prints it).

Rules (fail closed): match and clips held out; windows of all sets disjoint, and disjoint from the ball evaluation
panel's sampled frames (one item cannot belong to both).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from footy_track import splits
from footy_track.ball_eval import panel as P  # noqa: N812
from footy_track.ball_eval import player_regime as R  # noqa: N812
from footy_track.clip_id import canonical_clip_id
from footy_track.labeller import datasets, track_gt

SPEC_SCHEMA = "track-window-spec/v1"
SET_SCHEMA = "track-window-set/v1"
#: the set ``datasets.track_eval`` scores (a test keeps the two equal)
TRACK_SET = "track-eval-v1"
DIRNAME = "track_eval"
#: value of a labeller-registry entry's ``"ingest"`` key that selects ``feature_store.ingest_track``
INGEST_MODE = "track_eval"
MAX_WINDOW_FRAMES = 600
PREFILL_PIPELINE = "prefill:pipeline"
PREFILL_LAP = "prefill:lap"
#: detections below this are not proposed (the pipeline's own player threshold)
PREFILL_CONF = 0.5
_CORE = ("window_id", "clip", "frame_start", "frame_end", "step", "pi_window")


class TrackWindowError(P.PanelError):
    """A window spec or set that breaks the rules above."""


def set_dir(track_set: str = TRACK_SET, root: Path | None = None) -> Path:
    return P.panel_root(root) / DIRNAME / track_set


def doc_path(match: str, track_set: str = TRACK_SET, root: Path | None = None) -> Path:
    return set_dir(track_set, root) / f"{match}.json"


def dataset_name(track_set: str = TRACK_SET) -> str:
    return track_set.replace("-", "_")


def marks_dir(track_set: str = TRACK_SET, root: Path | None = None) -> Path:
    return P.panel_root(root) / f"ball_gt_marks_{dataset_name(track_set)}"


def clips_dir(track_set: str = TRACK_SET, root: Path | None = None) -> Path:
    return set_dir(track_set, root) / "clips"


def frames_of(window: dict) -> list[int]:
    return list(
        range(
            int(window["frame_start"]),
            int(window["frame_end"]) + 1,
            int(window["step"]),
        )
    )


def read_doc(path: Path) -> dict:
    doc = json.loads(Path(path).read_text())
    if not isinstance(doc, dict) or doc.get("schema") != SET_SCHEMA:
        raise TrackWindowError(f"{path}: not a {SET_SCHEMA} document")
    return doc


def all_docs(root: Path | None = None) -> list[dict]:
    base = P.panel_root(root) / DIRNAME
    return [read_doc(p) for p in sorted(base.glob("*/*.json"))] if base.is_dir() else []


def panel_frames(root: Path | None = None) -> dict[str, set[int]]:
    """``{canonical clip: frames}`` sampled by any ball evaluation panel."""
    out: dict[str, set[int]] = {}
    for path in sorted((P.panel_root(root) / P.PANEL_DIRNAME).glob("*/*.json")):
        try:
            doc = json.loads(path.read_text())
        except ValueError:
            continue
        if not isinstance(doc, dict) or doc.get("schema") != P.SCHEMA:
            continue
        for w in doc["windows"]:
            if not w["clip"].endswith(P.QA_SUFFIX):
                out.setdefault(canonical_clip_id(w["clip"]), set()).update(
                    int(f) for f in w["frames"]
                )
    return out


def require_heldout(match: str, clips: set[str]) -> None:
    P.require_heldout(match)
    for clip in sorted(clips):
        if splits.match_key_of(clip) != match:
            raise TrackWindowError(
                f"clip {clip!r} is not a clip of {match!r} ({splits.match_key_of(clip)!r})"
            )
        if (split := splits.split_of_name(clip)) != splits.EVAL_HELDOUT:
            raise TrackWindowError(
                f"clip {clip!r} of {match!r} is not heldout ({split!r})"
            )


def probe(video: Path) -> dict:
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise TrackWindowError(f"cannot open video {video}")
        return {
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        }
    finally:
        cap.release()


def _check_window(w: dict, i: int) -> dict:
    try:
        out = {
            "window_id": str(w["window_id"]),
            "clip": str(w["clip"]),
            "video": str(w["video"]),
            "frame_start": int(w["frame_start"]),
            "frame_end": int(w["frame_end"]),
            "step": int(w.get("step") or 1),
            "pi_window": float(w["pi_window"]),
        }
    except (KeyError, TypeError, ValueError) as e:
        raise TrackWindowError(f"windows[{i}]: missing or bad field {e}") from None
    if out["step"] < 1 or not 0 <= out["frame_start"] <= out["frame_end"]:
        raise TrackWindowError(
            f"windows[{i}]: need 0 <= frame_start <= frame_end and step >= 1"
        )
    if not 0 < out["pi_window"] <= 1:
        raise TrackWindowError(
            f"windows[{i}]: pi_window {out['pi_window']} is not in (0, 1]"
        )
    out["frame_end"] = frames_of(out)[-1]  # the last frame on the stride grid
    out["n_frames"] = len(frames_of(out))
    if out["n_frames"] > MAX_WINDOW_FRAMES:
        raise TrackWindowError(
            f"windows[{i}]: {out['n_frames']} frames, at most {MAX_WINDOW_FRAMES}"
        )
    return out


def _check_disjoint(
    match: str, track_set: str, windows: list[dict], root: Path | None
) -> None:
    taken: dict[str, set[int]] = {c: set(f) for c, f in panel_frames(root).items()}
    ids = set()
    for doc in all_docs(root):
        if (doc["set"], doc["match"]) == (track_set, match):
            continue
        for w in doc["windows"]:
            taken.setdefault(canonical_clip_id(w["clip"]), set()).update(frames_of(w))
            if doc["set"] == track_set:
                ids.add(w["window_id"])
    for w in windows:
        clip, frames = canonical_clip_id(w["clip"]), set(frames_of(w))
        if w["window_id"] in ids:
            raise TrackWindowError(
                f"window_id {w['window_id']!r} is already used in {track_set}"
            )
        ids.add(w["window_id"])
        if both := taken.get(clip, set()) & frames:
            raise TrackWindowError(
                f"{w['window_id']}: frames {sorted(both)[:5]} of {w['clip']} are already sampled "
                "(another track window or the ball evaluation panel)"
            )
        taken.setdefault(clip, set()).update(frames)


def _link_clips(windows: list[dict], dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for w in windows:
        src = Path(w["video"]).resolve()
        P._link(src, dst / f"{w['clip']}{src.suffix.lower()}")  # noqa: SLF001


def register_dataset(track_set: str = TRACK_SET, root: Path | None = None) -> bool:
    reg = Path(
        os.environ.get("FOOTY_LABELLER_DATASETS")
        or P.panel_root(root) / "labeller_datasets.json"
    )
    marks_dir(track_set, root).mkdir(parents=True, exist_ok=True)
    return datasets.register(
        dataset_name(track_set),
        {
            "label": f"Track ids {track_set} (heldout matches)",
            "clips_dir": str(clips_dir(track_set, root)),
            "marks_dir": str(marks_dir(track_set, root)),
            "ingest": INGEST_MODE,
        },
        path=reg,
    )


def _sidecar_lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.is_file() else []


def create(
    spec: dict, *, root: Path | None = None, blind_frac: float = R.BLIND_FRAC
) -> dict:
    """Store the window set of ``spec`` (once) and make it labellable. The same spec again is a no-op."""
    if not isinstance(spec, dict) or spec.get("schema") != SPEC_SCHEMA:
        raise TrackWindowError(f"the spec must have schema {SPEC_SCHEMA!r}")
    track_set, match = str(spec.get("set") or ""), str(spec.get("match") or "")
    if not track_set or not match or not spec.get("windows"):
        raise TrackWindowError("the spec needs set, match and at least one window")
    if not 0.0 <= blind_frac <= 1.0:
        raise TrackWindowError(f"blind fraction {blind_frac} is not within 0..1")
    windows = [_check_window(w, i) for i, w in enumerate(spec["windows"])]
    require_heldout(match, {w["clip"] for w in windows})
    path = doc_path(match, track_set, root)
    if path.is_file():
        old = read_doc(path)
        if [[w[k] for k in _CORE] for w in old["windows"]] != [
            [w[k] for k in _CORE] for w in windows
        ]:
            raise TrackWindowError(
                f"{path} already holds a different window set (append-only: use a new set name)"
            )
        _link_clips(old["windows"], clips_dir(track_set, root))
        register_dataset(track_set, root)
        return old
    _check_disjoint(match, track_set, windows, root)
    for w in windows:
        info = probe(Path(w["video"]))
        if w["frame_end"] >= info["frames"]:
            raise TrackWindowError(
                f"{w['window_id']}: frame {w['frame_end']} is past the video ({info['frames']})"
            )
        w.update(width=info["width"], height=info["height"], fps=round(info["fps"], 3))
    blind = R.draw(
        {"panel_version": track_set, "match": match, "windows": windows}, blind_frac
    )
    marks = marks_dir(track_set, root)
    for w in windows:
        machine = R.has_machine_boxes(
            _sidecar_lines(marks / f"{w['clip']}.jsonl"), set(frames_of(w))
        )
        w["prefill"] = R.BLIND if w["window_id"] in blind and not machine else R.SHOWN
        w["prefill_source"] = None
    doc = {
        "schema": SET_SCHEMA,
        "set": track_set,
        "match": match,
        "n_windows": len(windows),
        "windows": windows,
        "sampler": spec.get("sampler"),
        "blind_frac": blind_frac,
        "seed": R.seed(track_set, match),
        "created_at": P.now_iso(),
        "code_sha": P.code_sha(),
    }
    _link_clips(windows, clips_dir(track_set, root))
    P._atomic_write(path, doc, exclusive=True)  # noqa: SLF001
    register_dataset(track_set, root)
    return read_doc(path)


# --------------------------------------------------------------------------------------------
# pre-fill
# --------------------------------------------------------------------------------------------
Proposals = dict[
    int, list[tuple[int, str, tuple[float, float, float, float]]]
]  # frame -> (id, label, xywh)


def pipeline_proposals(run_dir: Path, window: dict) -> tuple[Proposals, dict]:
    """The stored tracks of one pipeline run (``datasets.pipeline_run``) at the window's frames."""
    from footy_track.datasets.pipeline_eval import PipelineRun  # noqa: PLC0415

    run_dir = Path(run_dir)
    run = PipelineRun(run_dir, f"{run_dir.parent.name}-{run_dir.name}")
    clip = canonical_clip_id(window["clip"])
    frames = frames_of(window)
    if missing := sorted(set(frames) - run.processed(clip)):
        raise TrackWindowError(
            f"{run_dir}: {clip} frames {missing[:5]} were not processed"
        )
    rows = run.tracks(clip)
    out = {
        f: [
            (int(r["track_id"]), r["tags"][0], tuple(r["bbox"][k] for k in "xywh"))
            for r in rows.get(f, ())
            if r["tags"][0] in track_gt.ID_LABELS
        ]
        for f in frames
    }
    return out, {"kind": "pipeline", "path": str(run_dir), "version": run.version}


def lap_proposals(
    dets_dir: Path, window: dict, conf: float = PREFILL_CONF
) -> tuple[Proposals, dict]:
    """``LapTracker`` over the stored detections of EVERY video frame of the window, read at its frames."""
    from footy_track.datasets.detector_eval import ClipDetections  # noqa: PLC0415
    from footy_track.schema import FrameDetections, ObjectDetection  # noqa: PLC0415
    from footy_track.trackers.lap import LapTracker  # noqa: PLC0415

    clip = canonical_clip_id(window["clip"])
    path = Path(dets_dir) / f"{clip}.npz"
    if not path.is_file():
        raise TrackWindowError(f"no stored detections {path}")
    stored = ClipDetections.load(path)
    wanted = set(frames_of(window))
    tracker, out = LapTracker(), {}
    for f in range(window["frame_start"], window["frame_end"] + 1):
        if not stored.has_frame(f):
            raise TrackWindowError(f"{path}: no detections for frame {f}")
        labels, boxes, scores = stored.frame(f)
        dets = [
            ObjectDetection(
                label=label,
                confidence=float(c),
                x=float(b[0]),
                y=float(b[1]),
                w=float(b[2]),
                h=float(b[3]),
            )
            for label, b, c in zip(labels, boxes, scores, strict=True)
            if label in track_gt.ID_LABELS and c >= conf
        ]
        frame = FrameDetections(
            uri=Path(f"frame_{f}"),
            width=stored.size[0],
            height=stored.size[1],
            detections=dets,
        )
        tracked = tracker.update(frame, f / (window.get("fps") or 25.0))
        if f in wanted:
            out[f] = [(t.track_id, t.label, (t.x, t.y, t.w, t.h)) for t in tracked]
    return out, {"kind": "lap", "path": str(path), "conf": conf}


def renumber(proposals: Proposals) -> Proposals:
    """Window-scoped ids 1..N in order of first appearance (left to right within a frame): short ids to type."""
    ids: dict[int, int] = {}
    out: Proposals = {}
    for f in sorted(proposals):
        rows = sorted(proposals[f], key=lambda r: r[2][0])
        out[f] = [
            (ids.setdefault(t, len(ids) + 1), label, box) for t, label, box in rows
        ]
    return out


def _worked_on(lines: list[str], frames: set[int]) -> bool:
    return any(
        s["complete"] or s["not_broadcast"]
        or any(track_gt.confirmed(b["provenance"], b["markers"]) for b in s["boxes"])
        for s in track_gt.parse_frames(lines, frames).values()
    )  # fmt: skip


def prefill(
    match: str,
    *,
    track_set: str = TRACK_SET,
    root: Path | None = None,
    runs: Path | None = None,
    dets: Path | None = None,
    conf: float = PREFILL_CONF,
    marks: Path | None = None,
) -> dict:
    """Write proposals for every non-blind window nobody has worked on. Re-running replaces untouched proposals."""
    from footy_track.labeller.review import _write_text_atomic  # noqa: PLC0415

    if (runs is None) == (dets is None):
        raise TrackWindowError(
            "give exactly one of runs (pipeline outputs) and dets (stored detections)"
        )
    path = doc_path(match, track_set, root)
    doc = read_doc(path)
    marks = Path(marks or marks_dir(track_set, root))
    marks.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "match": match,
        "filled": [],
        "blind": [],
        "worked_on": [],
        "boxes": 0,
    }
    for w in doc["windows"]:
        if w["prefill"] == R.BLIND:
            report["blind"].append(w["window_id"])
            continue
        sidecar = marks / f"{w['clip']}.jsonl"
        lines = _sidecar_lines(sidecar)
        frames = frames_of(w)
        if _worked_on(lines, set(frames)):
            report["worked_on"].append(w["window_id"])
            continue
        found, source = (
            pipeline_proposals(runs, w)
            if runs is not None
            else lap_proposals(dets, w, conf)
        )
        tag = PREFILL_PIPELINE if runs is not None else PREFILL_LAP
        updates = {}
        for f, rows in renumber(found).items():
            updates[f] = track_gt.empty_frame()
            updates[f]["boxes"] = [
                {"label": label, "provenance": "yolo", "markers": [tag], "track_id": tid,
                 **dict(zip("xywh", (round(float(v), 6) for v in box), strict=True))}
                for tid, label, box in rows
            ]  # fmt: skip
            report["boxes"] += len(rows)
        if _sidecar_lines(sidecar) != lines:
            raise TrackWindowError(f"{sidecar} changed while pre-filling; run again")
        _write_text_atomic(
            sidecar,
            "".join(f"{ln}\n" for ln in track_gt.rewrite_frames(lines, updates)),
        )
        w["prefill_source"] = {**source, "at": P.now_iso()}
        report["filled"].append(w["window_id"])
    P._atomic_write(path, doc, exclusive=False)  # noqa: SLF001
    return report


# --------------------------------------------------------------------------------------------
# job
# --------------------------------------------------------------------------------------------
def job_body(doc: dict) -> dict:
    items = [
        {
            "clip": w["clip"],
            "frame_start": w["frame_start"],
            "frame_end": w["frame_end"],
            "step": w["step"],
            "stratum": doc["match"],
            "sampling": {
                "regime": "eval", "track_set": doc["set"], "match": doc["match"], "window_id": w["window_id"],
                "player_prefill": w["prefill"],
            },
        }
        for w in doc["windows"]
    ]  # fmt: skip
    n_frames = sum(w["n_frames"] for w in doc["windows"])
    n_blind = sum(w["prefill"] == R.BLIND for w in doc["windows"])
    blind = (
        f" {n_blind} window(s) have NO proposals on purpose (blind control): draw every player and referee there."
        if n_blind
        else ""
    )
    return {
        "title": f"Player track ids (eval): {doc['match']}",
        "kind": "track_label",
        "dataset": dataset_name(doc["set"]),
        "items": items,
        "why": (
            f"{len(items)} windows, {n_frames} frames of {doc['match']}: every player and referee boxed, one id per "
            "person within a window. Fix the proposals, Space accepts a frame. Eval data: never training."
            + blind
        ),
        "device": "laptop",
        "priority": 2,
        "key": f"track-label/{doc['set']}/{doc['match']}",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m footy_track.ball_eval.track_windows",
        description=__doc__.split("\n")[0],
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("create", "prefill", "job"):
        sp = sub.add_parser(name)
        sp.add_argument(
            "--root",
            type=Path,
            default=None,
            help="footy data dir (default $FOOTY_DATA)",
        )
        if name == "create":
            sp.add_argument("--spec", type=Path, required=True)
            sp.add_argument("--blind-frac", type=float, default=R.BLIND_FRAC)
            continue
        sp.add_argument("--match", required=True)
        sp.add_argument("--set", dest="track_set", default=TRACK_SET)
        if name == "prefill":
            src = sp.add_mutually_exclusive_group(required=True)
            src.add_argument(
                "--runs", type=Path, help="<pipeline out>/<weights sha12>/<config hash>"
            )
            src.add_argument(
                "--dets",
                type=Path,
                help="detector_run dets/ directory (LapTracker over it)",
            )
            sp.add_argument("--conf", type=float, default=PREFILL_CONF)
        else:
            sp.add_argument(
                "--url", default=None, help="labeller URL (default $FOOTY_LABELLER_URL)"
            )
            sp.add_argument(
                "--dry-run",
                action="store_true",
                help="print the job instead of submitting it",
            )
    a = ap.parse_args(argv)
    try:
        if a.cmd == "create":
            doc = create(
                json.loads(a.spec.read_text()), root=a.root, blind_frac=a.blind_frac
            )
            print(json.dumps({"match": doc["match"], "set": doc["set"], "windows": doc["n_windows"],
                              "blind": sum(w["prefill"] == R.BLIND for w in doc["windows"])}))  # fmt: skip
        elif a.cmd == "prefill":
            print(
                json.dumps(
                    prefill(
                        a.match,
                        track_set=a.track_set,
                        root=a.root,
                        runs=a.runs,
                        dets=a.dets,
                        conf=a.conf,
                    )
                )
            )
        else:
            body = job_body(read_doc(doc_path(a.match, a.track_set, a.root)))
            if a.dry_run:
                print(json.dumps(body, indent=2))
                return 0
            from footy_track.labeller import jobs_client  # noqa: PLC0415

            if a.url:
                os.environ["FOOTY_LABELLER_URL"] = a.url
                jobs_client.DEFAULT_URL = a.url
            job = jobs_client.submit(
                body["title"], body["kind"], body["items"], dataset=body["dataset"], why=body["why"],
                device=body["device"], priority=body["priority"], key=body["key"],
            )  # fmt: skip
            print(
                json.dumps(
                    {
                        "id": job.get("id"),
                        "status": job.get("status"),
                        "url": job.get("url"),
                    }
                )
            )
    except (P.PanelError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
