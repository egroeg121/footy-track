"""The match kit model (``identity/match_kits.py``) over 20 random fit samples, scored clip by clip. CPU only.

    python match_stable.py --cache <match_fit.py extract cache> --features <extract_colour.py dir> --out ../results_match_stable.json

Each sample is 30 clips x 4 frames picked by ``match_kits.pick_frames`` from the cached frames of ``match_fit.py``
(read by ``match_kits.read_people``). Its model is saved, loaded and applied by ``kit_roles.assign_kit_roles`` to
the 41 held-out odd clips (the colour samples of each clip are cached, so the video is not read again), then
``inference/teams.py`` names the teams of the rows left ``player``, with the first clip as reference, as the job
runner does. Truth and metrics are those of ``score_v2.py``.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "src")]
import match_fit as F  # noqa: E402
import score_v2 as S  # noqa: E402

from footy_track.identity import kit_classes as C  # noqa: E402
from footy_track.identity import kit_roles as K  # noqa: E402
from footy_track.identity import match_kits as MK  # noqa: E402
from footy_track.inference import teams as T  # noqa: E402

SEEDS = 20
CODE = {"referee": C.REF, "goalkeeper": C.GK0, "player": 0}
TARGETS = {"ref_R": 0.70, "ref_P": 0.90, "gk_recall": 0.75, "gk_precision": 0.95, "team_acc": 0.98}  # fmt: skip


def fit_models(cache):
    data = {p.stem: dict(np.load(p)) for p in sorted((cache / "fit").glob("*.npz"))}
    frames = {c: np.unique(z["frame"]).tolist() for c, z in data.items()}
    boxes = {}
    for clip in data:
        for r in F.rows_of(clip):
            boxes.setdefault((clip, r["frame_index"]), []).append(r["bbox"])
    models = []
    for seed in range(SEEDS):
        people = []
        for clip, f in MK.pick_frames(frames, seed=seed):
            m = data[clip]["frame"] == f
            people.append(
                tuple(data[clip][k][m] for k in ("feat", "offset", "det_ref"))
            )
        model = MK.fit_match_model(MK.stack_samples(people), seed=seed)
        with tempfile.TemporaryDirectory() as d:
            model.save(Path(d) / "kits.json")
            models.append(MK.MatchKitModel.load(Path(d) / "kits.json"))
        print("fit", seed, model.reliable, model.summary, flush=True)
    return models


def apply_clip(cache, clip, models):
    """Per model: the role rows of one clip, through ``assign_kit_roles``."""
    z = dict(np.load(cache / "apply" / f"{clip}.npz"))
    samples = {
        int(n[1:]): (z[f"f{n[1:]}"], z[f"x{n[1:]}"], z[f"o{n[1:]}"])
        for n in z
        if n[0] == "x"
    }
    K.sample_track_features = lambda *_a, **_k: samples  # read once, by match_fit
    rows = F.rows_of(clip)
    det = {(r["track_id"], r["frame_index"]) for r in rows if r["tags"][0] == "referee"}
    return [
        K.assign_kit_roles(None, [dict(r) for r in rows], model=m, detector_referees=det)[0]
        for m in models
    ]  # fmt: skip


def team_colours(clip, per_model):
    """``teams.track_colours`` of every model's rows, reading the video once."""
    sampled = [T.sample_rows(rows) for rows in per_model]
    wanted = collections.defaultdict(dict)
    for s in sampled:
        for tid, rows in s.items():
            for r in rows:
                wanted[r["frame_index"]][tid] = r["bbox"]
    cap = cv2.VideoCapture(str(F.VIDEOS / f"{clip}.mp4"))
    pixels, index, last = {}, 0, max(wanted, default=-1)
    while index <= last and cap.grab():
        if index in wanted:
            ok, frame = cap.retrieve()
            if ok:
                grass = T.grass_colour(frame)
                for tid, box in wanted[index].items():
                    pix = T.kit_pixels(T.torso(frame, box), grass)
                    if len(pix) >= T.MIN_CROP_PX:
                        pixels[index, tid] = (T.colour_feature(pix), pix)
        index += 1
    cap.release()
    out = []
    for s, rows in zip(sampled, per_model, strict=True):
        lengths = collections.Counter(r["track_id"] for r in rows)
        colours = {}
        for tid, picked in s.items():
            got = [pixels[r["frame_index"], tid] for r in picked if (r["frame_index"], tid) in pixels]  # fmt: skip
            if len(got) >= T.MIN_SAMPLES:
                colours[tid] = {
                    "feature": np.median([f for f, _ in got], axis=0),
                    "pixels": np.concatenate([p for _, p in got]),
                    "frames": lengths[tid],
                }
        out.append(colours)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cv2.setNumThreads(2)
    os.nice(10)
    tracks = {k: t for k, t in S.load(a.features).items() if not S.is_even(k[0])}
    ai, gk, nongk, team, _extra = S.load_truth(tracks)
    # without the tracklets that are only coaches: the pipeline drops detector coaches before tracking
    ai_nc = {k: v for k, v in ai.items() if set(v[0]) != {"coach"}}
    models = fit_models(a.cache)
    labels = [{} for _ in models]
    named = [{} for _ in models]
    reference = [None] * len(models)
    for clip in sorted({k[0] for k in tracks}):
        per_model = apply_clip(a.cache, clip, models)
        for i, colours in enumerate(team_colours(clip, per_model)):
            result = T.assign(colours, reference[i])
            reference[i] = reference[i] or result
            role = {(r["track_id"], r["frame_index"]): r["tags"][0] for r in per_model[i]}  # fmt: skip
            for k, t in tracks.items():
                if k[0] == clip:
                    roles = [role[k[1], int(f)] for f in t.frames]
                    labels[i][k] = np.array([CODE[x] for x in roles])
                    name = result["tracks"].get(str(k[1])) if result else None
                    named[i][k] = [name if x == "player" else None for x in roles]
        print("applied", clip, flush=True)

    runs = []
    for i, model in enumerate(models):
        m = S.metrics(tracks, labels[i], ai, gk, nongk, team)
        m_nc = S.metrics(tracks, labels[i], ai_nc, gk, nongk, team)
        conf = collections.Counter()
        for k, lst in team.items():
            for name, mask in lst:
                conf.update((name, x) for x, on in zip(named[i][k], mask, strict=True) if on)  # fmt: skip
        names = sorted({n for n, _ in conf})
        assigned = sum(c for (_n, x), c in conf.items() if x)
        right = max(conf[names[0], p] + conf[names[1], q] for p, q in (("A", "B"), ("B", "A")))  # fmt: skip
        runs.append(
            {
                "seed": i,
                "reliable": model.reliable,
                **model.summary,
                "ref_P": m["referee"]["precision"] or 0.0,
                "ref_R": m["referee"]["recall"] or 0.0,
                "ref_P_no_coach_tracklets": m_nc["referee"]["precision"] or 0.0,
                "gk_recall": m["goalkeeper"]["recall"],
                "gk_precision": m["goalkeeper"]["precision_on_known"],
                "gk_unknown_truth": m["goalkeeper"][
                    "predicted_keeper_detections_unknown_truth"
                ],
                "team_acc": right / max(assigned, 1),
                "team_share_assigned": assigned / max(sum(conf.values()), 1),
            }
        )
    keys = [*TARGETS, "ref_P_no_coach_tracklets", "team_share_assigned"]
    summary = {
        k: {
            "min": min(r[k] for r in runs),
            "median": float(np.median([r[k] for r in runs])),
            "target": TARGETS.get(k),
            "seeds_meeting": sum(r[k] >= TARGETS[k] for r in runs) if k in TARGETS else None,
        }
        for k in keys
    }  # fmt: skip
    a.out.write_text(
        json.dumps({"summary": summary, "runs": runs}, indent=1, default=float)
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
