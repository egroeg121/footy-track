"""Camera calibration as a stage of inference: the PTZ temporal solver ("PTZ V3") on one clip.

``calibrate_clip`` runs :func:`footy_track.scripts.ptz_temporal_segment.run` (the production per-segment driver of
``reports/ptz_v3.md``: shots and main-camera classification, anchors from a lines-only search every ~100 frames,
rotation + zoom motion between frames, one joint solve with the ground's camera rig fixed) and turns its output into a
per-frame camera: pan / tilt / focal length, the homography, and a **quality** that says how far to trust it.

Quality (per frame)
    The solver reports, for every fifth frame, how well the pitch lines of the *solved* camera sit on the white-line mask
    of the image (``F1``, no human labels involved). A frame's quality ``q`` is the smaller ``F1`` of the evidence
    frames on either side, the solver's own acceptance rule. States:

    ``accepted``          ``q >= 0.5``: lines confirm the camera on both sides (0.25 m median pitch error where it
                          was scored against hand labels, ``reports/ptz_v3.md``)
    ``unconfirmed``       ``H_QUALITY_THRESHOLD <= q < 0.5``: a camera was solved but the lines only weakly agree
    ``low_quality``       ``q < H_QUALITY_THRESHOLD``: do not project
    ``not_main_camera``   the frame is outside a main-camera shot (close-up, replay, crowd, a cut sliver)
    ``no_calibration``    a main-camera frame the solver could not anchor

Rigs (the fixed camera centre, roll and lens of a ground)
    ``camera_rigs/<ground>.json`` exist for **Emirates** and **Vitality** only (fitted from hand-labelled frames, so
    ``label_derived``), chosen by ground name, never guessed. For any other ground there are two degraded modes, both
    reported as ``confidence: "low"``:

    * ``estimated``: ``estimate_rig`` fits the rig from the job's own clips (the label-free multi-start shared fit of
      ``scripts/ptz_rig_search``: one confident frame per clip, needs >= ``rig_search.MIN_UNITS`` anchored clips), or
      ``estimate_rig_from_video`` does the same from frames sampled across one video;
    * ``generic_prior``: ``camera_rigs/generic_gantry_prior_v2.json`` (a guessed gantry), used when the estimate is
      switched off or gives no rig. Its fit is checked only by the line F1 above.

    The per-frame quality is the same in every mode, so a rig that does not fit the ground shows up as low ``q``, but a
    wrong rig with a lucky fit can still look fine: that is why the summary carries the rig source next to the numbers.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from footy_track.calibration import ptz, rig_search
from footy_track.calibration.centre_fit import GROUNDS, RIG_DIR, rig_for_clip
from footy_track.projection.projector import H_QUALITY_THRESHOLD

ACCEPTED, UNCONFIRMED, LOW_QUALITY = "accepted", "unconfirmed", "low_quality"
NOT_MAIN, NO_CALIBRATION = "not_main_camera", "no_calibration"
PROJECTABLE = (ACCEPTED, UNCONFIRMED)
ACCEPT_F1 = 0.5  # the solver's acceptance threshold for an evidence frame (ptz_temporal_segment.F1_ACCEPT)

OK, LOW_CONFIDENCE, NOT_CALIBRATED, FAILED, OFF = (
    "ok",
    "low_confidence",
    "not_calibrated",
    "failed",
    "off",
)
KNOWN, ESTIMATED, GENERIC, GIVEN = "known", "estimated", "generic_prior", "given"
GENERIC_PRIOR = rig_search.GENERIC_PRIOR
MIN_ACCEPTED_FRAC = 0.5  # below this a clip is "low confidence" even with a known rig
MIN_CALIBRATED_FRAC = 0.2  # below this a clip is "not calibrated"

_solver_lock = threading.Lock()  # the driver keeps its settings in module globals


@dataclass
class RigChoice:
    """Which rig a clip is solved with, and what that says about trust."""

    path: Path
    source: str  # KNOWN | ESTIMATED | GENERIC | GIVEN
    ground: str | None
    label_derived: bool
    note: str

    @property
    def confidence(self) -> str:
        return "normal" if self.source in (KNOWN, GIVEN) else "low"

    def brief(self) -> dict:
        rig = ptz.Rig.from_json(self.path)
        return {
            "source": self.source,
            "ground": self.ground,
            "file": self.path.name,
            "label_derived": self.label_derived,
            "C": [round(float(c), 3) for c in rig.C],
            "roll_deg": round(float(np.degrees(rig.roll)), 3),
            "k1": round(float(rig.k1), 4),
            "confidence": self.confidence,
            "note": self.note,
        }


def known_grounds() -> list[str]:
    return sorted(GROUNDS)


#: held-out / download names are ``<home>-vs-<away>-<season>``; the home team decides the ground. Only for grounds with a
#: rig (the older ``arsenal_<away>`` names are covered by ``centre_fit.GROUNDS``). Anything else stays unknown.
HOME_TEAM_PREFIXES: dict[str, tuple[str, ...]] = {
    "emirates": ("arsenal-vs-", "arsenal_vs_"),
    "vitality": ("bournemouth-vs-", "bournemouth_vs_"),
}


def _ground_of_name(name: str) -> str | None:
    """The known ground a clip / match name belongs to (by prefix), else ``None``; never guessed from the video."""
    r = rig_for_clip(name)
    if r is not None:
        return r.ground
    low = name.lower()
    return next(
        (g for g, prefixes in HOME_TEAM_PREFIXES.items() if low.startswith(prefixes)),
        None,
    )


def resolve_rig(
    ground: str | None = None,
    *,
    clip_hint: str | None = None,
    rig_json: Path | None = None,
) -> RigChoice:
    """The rig for a ground. ``rig_json`` (explicit file) wins; then a known ``ground`` name; then the ground of
    ``clip_hint`` (a clip / match name by its prefix, as the rest of the calibration code does); otherwise the generic
    gantry prior, flagged low confidence. Nothing is guessed from the video."""
    if rig_json is not None:
        return RigChoice(
            Path(rig_json),
            GIVEN,
            None,
            False,
            f"rig file {Path(rig_json).name} given explicitly",
        )
    g = (ground or "").strip().lower()
    if g in GROUNDS:
        return RigChoice(
            RIG_DIR / f"{g}.json",
            KNOWN,
            g,
            True,
            f"rig of {g}, fitted from hand-labelled frames of that ground",
        )
    if g in ("", "auto") and clip_hint:
        ground_of = _ground_of_name(clip_hint)
        if ground_of is not None:
            return RigChoice(
                RIG_DIR / f"{ground_of}.json",
                KNOWN,
                ground_of,
                True,
                f"rig of {ground_of} (from the name {clip_hint!r}), fitted from hand-labelled frames of that ground",
            )
    return RigChoice(
        GENERIC_PRIOR,
        GENERIC,
        None,
        False,
        "no camera rig for this ground: generic gantry prior (a guess); positions are lower confidence",
    )


def estimate_rig(
    clips: list[tuple[str, Path, int]],
    work_dir: Path,
    *,
    name: str = "job",
    max_clips: int = 40,
    grid: str = "emirates",
    cancel: threading.Event | None = None,
    log=print,
    min_units: int | None = None,
) -> tuple[RigChoice | None, dict]:
    """Fit a rig from the job's own clips (label-free multi-start shared fit, ``scripts/ptz_rig_search`` in a subprocess).

    ``clips``: ``(file name, path, frame_count)`` of every clip (all in the same directory). Samples at most
    ``max_clips`` of them evenly. Returns ``(RigChoice, report)``, or ``(None, report)`` when the search aborts (too few
    clips gave a confident anchor, or the finalist rigs disagree: ``report["reasons"]``).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    n = len(clips)
    pick = (
        sorted({int(round(i)) for i in np.linspace(0, n - 1, min(n, max_clips))})
        if n
        else []
    )
    segs = [{"index": i, "file": clips[i][0], "frame_count": clips[i][2]} for i in pick]
    (work_dir / "segments.json").write_text(json.dumps({"segments": segs}))
    folders = {clips[i][1].parent for i in pick}
    if len(folders) != 1:
        return None, {"status": "aborted", "reasons": ["clips are not in one folder"]}
    out = work_dir / "out"
    stem = f"{name}_ms"
    cmd = [
        sys.executable,
        "-m",
        "footy_track.scripts.ptz_rig_search",
        "--match",
        name,
        "--video-dir",
        str(folders.pop()),
        "--segments-json",
        str(work_dir / "segments.json"),
        "--work-dir",
        str(work_dir / "cache"),
        "--out-dir",
        str(out),
        "--stem",
        stem,
        "--grid",
        grid,
    ]
    if min_units is not None:
        cmd += ["--min-units", str(min_units)]
    t0 = time.time()
    log(f"rig search over {len(segs)} of {n} clips")
    with (work_dir / "rig_search.log").open("wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if cancel is not None and cancel.is_set():
                proc.terminate()
                proc.wait(timeout=30)
                raise RuntimeError("cancelled")
            time.sleep(0.5)
    rep_path = out / "rig_search.json"
    rep = (
        json.loads(rep_path.read_text())
        if rep_path.exists()
        else {"status": "aborted", "reasons": ["no report written"]}
    )
    summary = {
        "status": rep.get("status"),
        "reasons": rep.get("reasons"),
        "n_units": rep.get("n_units"),
        "n_clips_sampled": len(segs),
        "n_clips": n,
        "finalist_spread_m": rep.get("finalist_spread_m"),
        "seconds": round(time.time() - t0, 1),
        "cpu_s": rep.get("cpu_s"),
    }
    if (
        proc.returncode != 0
        or rep.get("status") != "ok"
        or not (out / f"{stem}.json").exists()
    ):
        return None, summary
    note = (
        f"rig estimated from {rep.get('n_units')} confident frames of this footage (label-free); "
        f"finalist spread {rep.get('finalist_spread_m', float('nan')):.1f} m"
    )
    return RigChoice(out / f"{stem}.json", ESTIMATED, None, False, note), summary


def estimate_rig_from_video(
    video: Path,
    work_dir: Path,
    *,
    n_samples: int = 40,
    start: int = 0,
    cancel: threading.Event | None = None,
    log=print,
) -> tuple[RigChoice | None, dict]:
    """Fit a rig from one video's own frames (no ground needed).

    Samples up to ``n_samples`` frames evenly across the whole video, writes each as a 3-frame mini clip (the rig search
    anchors the middle frame of a "segment") and runs the same label-free search as :func:`estimate_rig`, with the lower
    ``rig_search.MIN_UNITS_SINGLE_VIDEO`` floor because the views come from one shot sequence. Returns ``(None, report)``
    when the search aborts (the caller falls back to the generic prior)."""
    import cv2  # noqa: PLC0415

    from footy_track.calibration import rig_search  # noqa: PLC0415

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    if total < 6:
        cap.release()
        return None, {"status": "aborted", "reasons": ["video too short"]}
    ts = sorted(
        {
            int(round(t))
            for t in np.linspace(
                start + 1, total - 2, min(n_samples, max(total - start - 2, 1))
            )
        }
    )
    # start clean: samples and cached anchors left by an earlier video in the same folder would be silently reused
    shutil.rmtree(work_dir, ignore_errors=True)
    clips_dir = work_dir / "samples"
    clips_dir.mkdir(parents=True)
    clips = []
    for i, t in enumerate(ts):
        path = clips_dir / f"s{i:03d}.mp4"
        cap.set(cv2.CAP_PROP_POS_FRAMES, t - 1)
        frames = [f for f in (cap.read()[1] for _ in range(3)) if f is not None]
        if len(frames) < 3:
            continue
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in frames:
            vw.write(f)
        vw.release()
        clips.append((path.name, path, 3))
    cap.release()
    return estimate_rig(
        clips,
        work_dir,
        name=video.stem,
        max_clips=n_samples,
        cancel=cancel,
        log=log,
        min_units=min(rig_search.MIN_UNITS_SINGLE_VIDEO, max(len(clips) // 4, 3)),
    )


@dataclass
class ClipCalibration:
    """Per-frame camera of a clip. Frame numbers are source-video frame indices; ``offset`` is the index of the first
    calibrated frame (the clip is calibrated from ``start`` so that ``--start`` runs line up)."""

    offset: int
    n: int
    state: list[str]
    quality: np.ndarray  # (n,) q in [0, 1], NaN where no camera
    states: np.ndarray  # (n, 3) pan, tilt, logf (NaN = none)
    H: (
        np.ndarray
    )  # (n, 3, 3) undistorted normalised image -> pitch metres, NaN where none
    rig_vec: np.ndarray  # (Cx, Cy, Cz, roll, k1)
    rig: RigChoice | None
    summary: dict = field(default_factory=dict)

    def index(self, frame: int) -> int | None:
        k = frame - self.offset
        return k if 0 <= k < self.n else None

    def frame_state(self, frame: int) -> str:
        k = self.index(frame)
        return NO_CALIBRATION if k is None else self.state[k]

    def camera(self, frame: int) -> ptz.Camera | None:
        """The solved camera of a frame, or None when it has none or is ``low_quality``."""
        k = self.index(frame)
        if k is None or self.state[k] not in PROJECTABLE:
            return None
        s = self.states[k]
        return ptz.Camera(
            float(s[0]),
            float(s[1]),
            float(s[2]),
            float(self.rig_vec[3]),
            np.asarray(self.rig_vec[:3], float),
            float(self.rig_vec[4]),
        )

    def quality_of(self, frame: int) -> float | None:
        k = self.index(frame)
        return (
            None
            if k is None or not np.isfinite(self.quality[k])
            else float(self.quality[k])
        )


def disabled_summary(reason: str) -> dict:
    return {"status": OFF, "reason": reason}


def _trim(video: Path, dst: Path, start: int, count: int) -> int:
    """Copy frames ``[start, start + count)`` of ``video`` to ``dst`` (mp4v, same size). Returns frames written."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    while n < count:
        ok, f = cap.read()
        if not ok:
            break
        wr.write(f)
        n += 1
    wr.release()
    cap.release()
    return n


def _frame_quality(f1: dict[int, float], n: int, solved: np.ndarray) -> np.ndarray:
    """``q`` per frame: the smaller line-F1 of the evidence frames on each side (the solver's acceptance rule); one side
    only at the clip ends. NaN where no camera was solved or no evidence frame exists."""
    ev = sorted(f1)
    q = np.full(n, np.nan)
    if not ev:
        return q
    evs = np.array(ev)
    for t in range(n):
        if not solved[t]:
            continue
        i = int(np.searchsorted(evs, t))
        cands = []
        if i < len(evs) and evs[i] == t:
            cands = [f1[ev[i]]]
        else:
            if i > 0:
                cands.append(f1[ev[i - 1]])
            if i < len(evs):
                cands.append(f1[ev[i]])
        q[t] = min(cands)
    return q


def _states_from(q: np.ndarray, solved: np.ndarray, runs: list[list[int]]) -> list[str]:
    in_main = np.zeros(len(q), bool)
    for a, b in runs:
        in_main[a : b + 1] = True
    out = []
    for t in range(len(q)):
        if solved[t] and np.isfinite(q[t]):
            out.append(
                ACCEPTED
                if q[t] >= ACCEPT_F1
                else UNCONFIRMED
                if q[t] >= H_QUALITY_THRESHOLD
                else LOW_QUALITY
            )
        elif not in_main[t]:
            out.append(NOT_MAIN)
        else:
            out.append(NO_CALIBRATION)
    return out


def calibrate_clip(
    video: Path,
    work_dir: Path,
    rig: RigChoice,
    *,
    start: int = 0,
    max_frames: int | None = None,
    stride: int = 1,
    recover: bool = False,
    keep_cache: bool = False,
) -> ClipCalibration:
    """Solve the camera of every frame of ``video`` from ``start`` (``max_frames`` processed frames at ``stride`` set the
    end) and judge each. Raises on a solver crash; an uncalibratable clip comes back with every frame ``not_main_camera``
    / ``no_calibration`` and ``summary["status"] == "not_calibrated"``.

    The solver needs consecutive frames, so ``stride`` only sets how far the calibrated range reaches. ``work_dir`` holds
    the solver's caches (about 0.6 MB per frame) and is deleted unless ``keep_cache``.
    """
    # imported here: the solver pulls in scipy; the rest of the web app does not need it
    from footy_track.scripts import ptz_temporal as pte  # noqa: PLC0415
    from footy_track.scripts import ptz_temporal_segment as seg  # noqa: PLC0415

    t0, cpu0 = time.time(), time.process_time()
    work_dir.mkdir(parents=True, exist_ok=True)
    src, offset = video, 0
    count = None if max_frames is None else max_frames * stride
    if start or count is not None:
        src = work_dir / "calib_input.mp4"
        offset = start
        n_in = _trim(video, src, start, count if count is not None else 10**9)
        if n_in < 8:
            raise RuntimeError(f"only {n_in} frames to calibrate")
    clip = "clip"
    saved = (
        pte.ROOT,
        pte.VIDEO_PATH,
        pte.RIG_PATH,
        pte.WORK_SUFFIX,
        pte.clip_gt,
        pte.ANCHOR_STEP,
    )
    with _solver_lock:
        try:
            meta = seg.run(src, clip, rig.path, work_dir / "solver", recover=recover)
        finally:
            (
                pte.ROOT,
                pte.VIDEO_PATH,
                pte.RIG_PATH,
                pte.WORK_SUFFIX,
                pte.clip_gt,
                pte.ANCHOR_STEP,
            ) = saved
    sdir = work_dir / "solver" / f"{clip}@{rig.path.stem}"
    npz = np.load(sdir / "calib_full.npz")
    f1rep = json.loads((sdir / "line_f1_full.json").read_text())
    n = int(len(npz["frame"]))
    states = np.stack([npz["pan"], npz["tilt"], npz["logf"]], axis=1)
    solved = np.isfinite(states).all(axis=1)
    f1 = {int(t): float(v) for t, v in f1rep["evidence_f1"].items()}
    q = _frame_quality(f1, n, solved)
    st = _states_from(q, solved, f1rep.get("main_camera_runs", []))
    cal = ClipCalibration(
        offset, n, st, q, states, npz["H"], np.asarray(npz["rig"], float), rig
    )
    cal.summary = summarise(
        cal,
        rig,
        meta=meta,
        f1rep=f1rep,
        seconds=time.time() - t0,
        cpu=time.process_time() - cpu0,
    )
    if not keep_cache:
        shutil.rmtree(work_dir, ignore_errors=True)
    return cal


def summarise(
    cal: ClipCalibration,
    rig: RigChoice,
    *,
    meta: dict | None = None,
    f1rep: dict | None = None,
    seconds: float = 0.0,
    cpu: float = 0.0,
) -> dict:
    """The per-clip calibration summary written to ``calibration.json`` (and kept in the job record)."""
    n = max(cal.n, 1)
    counts = {
        s: cal.state.count(s)
        for s in (ACCEPTED, UNCONFIRMED, LOW_QUALITY, NOT_MAIN, NO_CALIBRATION)
    }
    projectable = counts[ACCEPTED] + counts[UNCONFIRMED]
    q = cal.quality[np.isfinite(cal.quality)]
    accepted_frac = counts[ACCEPTED] / n
    reasons = []
    if rig.confidence == "low":
        reasons.append(rig.note)
    if projectable / n < MIN_CALIBRATED_FRAC:
        status = NOT_CALIBRATED
        reasons.append(
            f"only {100 * projectable / n:.0f}% of frames have a camera the lines agree with "
            f"({counts[NOT_MAIN]} not main camera, {counts[NO_CALIBRATION]} could not be anchored, "
            f"{counts[LOW_QUALITY]} low quality)"
        )
    elif accepted_frac < MIN_ACCEPTED_FRAC or rig.confidence == "low":
        status = LOW_CONFIDENCE
        if accepted_frac < MIN_ACCEPTED_FRAC:
            reasons.append(
                f"only {100 * accepted_frac:.0f}% of frames confirmed by the pitch lines (< {100 * MIN_ACCEPTED_FRAC:.0f}%)"
            )
    else:
        status = OK
    out = {
        "status": status,
        "confidence": "none"
        if status == NOT_CALIBRATED
        else ("low" if status == LOW_CONFIDENCE else "normal"),
        "reasons": reasons,
        "rig": rig.brief(),
        "frames": {
            "total": cal.n,
            "first_frame": cal.offset,
            **counts,
            "projectable": projectable,
            "accepted_frac": round(accepted_frac, 4),
            "projectable_frac": round(projectable / n, 4),
        },
        "quality": {
            "median_q": None if not len(q) else round(float(np.median(q)), 3),
            "median_evidence_f1": None
            if f1rep is None
            else f1rep.get("median_evidence_f1"),
            "accept_f1": ACCEPT_F1,
            "h_quality_threshold": H_QUALITY_THRESHOLD,
        },
        "seconds": round(seconds, 1),
        "cpu_seconds": round(cpu, 1),
    }
    if meta:
        out["solver"] = {
            k: meta.get(k)
            for k in (
                "anchors_ok",
                "anchors_tried",
                "anchor_step",
                "runs",
                "rig_variant",
            )
        } | {
            "recovery_used": bool((meta.get("recovery") or {}).get("used")),
            "code_sha": meta.get("code_sha"),
        }
    return out


def failed_summary(rig: RigChoice | None, error: str) -> dict:
    return {
        "status": FAILED,
        "confidence": "none",
        "reasons": [error],
        "rig": None if rig is None else rig.brief(),
    }
