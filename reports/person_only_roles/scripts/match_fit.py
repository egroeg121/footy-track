"""Trial (T-50): learn the kits once per match from a few frames, apply clip by clip. CPU only; inputs read-only.

    python match_fit.py extract --cache <dir>                     # sampled frames of every clip, and the apply samples
    python match_fit.py score --cache <dir> --features <dir> --out ../results_match_fit.json

``extract`` reads, for the fit, the people in a few seeked frames of every clip and, for scoring, the shipped
per-clip samples (``kit_roles.sample_track_features``) of the held-out odd clips. Both are resumable. ``score``
fits ``fit_auto`` on subsets of the fit frames and scores each model on the held-out clips with the truth and
metrics of ``score_v2.py`` (``--features``: its ``extract_colour.py`` output, which also fixes the scored tracklets).
Label-free checks of each fit are computed from the fit frames alone.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "src")]
import score_v2 as S  # noqa: E402

from footy_track.identity import kit_classes as C  # noqa: E402
from footy_track.identity import kit_roles as K  # noqa: E402

VIDEOS = S.DATA / "arsenal_mancity" / "split_video_broadcast_frames"
FRAMES_PER_CLIP = 16  # extracted; a fit uses a random subset of them
SEEDS = (
    20  # per config; check thresholds were read off seeds 0-9, seeds 10-19 test them
)


def rows_of(clip):
    return [
        json.loads(x)
        for x in (S.DATA / "tracklets" / f"{clip}.jsonl").read_text().splitlines()
    ]


def save(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def extract_fit_frames(clip, out):
    start = time.time()
    rows = rows_of(clip)
    offsets = K.frame_offsets(rows)
    by_frame = {}
    for r in rows:
        by_frame.setdefault(r["frame_index"], []).append(r)
    frames = sorted(by_frame)
    pick = sorted(
        {frames[int((i + 0.5) * len(frames) / FRAMES_PER_CLIP)] for i in range(FRAMES_PER_CLIP)}
    )  # fmt: skip
    cap = cv2.VideoCapture(str(VIDEOS / f"{clip}.mp4"))
    frame_no, lab, off, det_ref = [], [], [], []
    for f in pick:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)  # frame exact on these clips (checked)
        ok, image = cap.read()
        if not ok:
            continue
        for r in by_frame[f]:
            frame_no.append(f)
            lab.append([K._band_lab(image, r["bbox"], b) for b in K.BANDS])
            off.append(offsets.get((r["track_id"], f), 0.5))
            det_ref.append(r["tags"][0] == "referee")
    cap.release()
    feat = (
        C.kit_features(*np.asarray(lab).transpose(1, 0, 2), parts=3)
        if lab
        else np.empty((0, 9))
    )
    save(out, frame=np.asarray(frame_no), feat=feat, offset=np.asarray(off),
         det_ref=np.asarray(det_ref), seconds=time.time() - start, n_frames=len(pick))  # fmt: skip


def extract_apply(clip, out):
    start = time.time()
    samples = K.sample_track_features(VIDEOS / f"{clip}.mp4", rows_of(clip))
    arrays = {"seconds": time.time() - start}
    for tid, (f, x, o) in samples.items():
        arrays[f"f{tid}"], arrays[f"x{tid}"], arrays[f"o{tid}"] = f, x, o
    save(out, **arrays)


def extract(cache):
    clips = sorted(p.stem for p in (S.DATA / "tracklets").glob("*.jsonl"))
    for kind, fn, todo in (
        ("fit", extract_fit_frames, clips),
        ("apply", extract_apply, [c for c in clips if not S.is_even(c)]),
    ):
        (cache / kind).mkdir(parents=True, exist_ok=True)
        for c in todo:
            out = cache / kind / f"{c}.npz"
            if not out.exists() and (VIDEOS / f"{c}.mp4").exists():
                fn(c, out)
                print(kind, c, flush=True)


# ---------------------------------------------------------------------------
# Fits and checks
# ---------------------------------------------------------------------------


def draw_sample(fit_data, n_clips, per_clip, rng):
    """``n_clips`` clips evenly spaced through the match (random phase), ``per_clip`` random frames of each."""
    names = sorted(fit_data)
    n_clips = min(n_clips, len(names))
    step = len(names) / n_clips
    phase = rng.random() * step
    out = []
    for i in range(n_clips):
        z = fit_data[names[int(phase + i * step) % len(names)]]
        frames = np.unique(z["frame"])
        pick = rng.choice(frames, min(per_clip, len(frames)), replace=False)
        for f in pick:
            m = z["frame"] == f
            out.append((z["feat"][m], z["offset"][m], z["det_ref"][m]))
    return out


def checks(model, sample):
    """Label-free: everything here comes from the fit frames and the model."""
    labels = [model.label(x) for x, _o, _d in sample]
    all_labels = np.concatenate(labels)
    ref = all_labels == C.REF
    det = np.concatenate([d for _x, _o, d in sample])
    per_frame = [int((v == C.REF).sum()) for v in labels]
    modes = model.modes[model.mode_class == C.REF]
    return {
        "ref_share": float(ref.mean()),
        "ref_per_frame_mean": float(np.mean(per_frame)),
        "ref_per_frame_p90": float(np.percentile(per_frame, 90)),
        "ref_mode_to_nearest_kit": float(
            np.linalg.norm(modes[:, None] - model.centres[None], axis=2).min()
        )
        if len(modes)
        else 0.0,
        # agreement with the detector's referee class (also label-free at run time)
        "detector_agrees_with_kit_ref": float(det[ref].mean()) if ref.any() else 0.0,
        "kit_agrees_with_detector_ref": float(ref[det].mean()) if det.any() else 0.0,
        "gk_share": float(np.isin(all_labels, C.GK).mean()),
        "gk_kits": len(set(model.mode_class.tolist()) & set(C.GK)),  # a match has two
    }


def apply(model, tracks, samples):
    out = {}
    for k, t in tracks.items():
        frames, feat = samples[k]
        out[k], _ = C.segment_labels(frames, feat, t.frames, model, min_gap=K.MIN_GAP)
    return out


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------


def score(cache, features, out_path):
    tracks = {k: t for k, t in S.load(features).items() if not S.is_even(k[0])}
    ai, gk, nongk, team, _extra = S.load_truth(tracks)
    fit_data = {p.stem: dict(np.load(p)) for p in sorted((cache / "fit").glob("*.npz"))}
    scored = sorted({k[0] for k in tracks})
    apply_data = {c: dict(np.load(cache / "apply" / f"{c}.npz")) for c in scored}
    samples = {
        k: (apply_data[k[0]][f"f{k[1]}"], apply_data[k[0]][f"x{k[1]}"]) for k in tracks
    }

    def evaluate(labels):
        m = S.metrics(tracks, labels, ai, gk, nongk, team)
        landing = m["landing_by_ai_role"].get("player", {})
        return {
            "ref_P": m["referee"]["precision"] or 0.0,  # None: no referee predicted
            "ref_R": m["referee"]["recall"] or 0.0,
            "gk_recall": m["goalkeeper"]["recall"],
            "gk_precision": m["goalkeeper"]["precision_on_known"],
            "player_called_ref": landing.get("referee", 0)
            / max(sum(landing.values()), 1),
        }

    res = {
        "held_out_clips": len({k[0] for k in tracks}),
        "tracklets": len(tracks),
        "clips_available": len(fit_data),
        "extract_seconds_per_fit_frame": sum(
            float(z["seconds"]) for z in fit_data.values()
        )
        / sum(int(z["n_frames"]) for z in fit_data.values()),
        "extract_seconds_apply_total": sum(
            float(z["seconds"]) for z in apply_data.values()
        ),
    }

    # baselines: the pooled fit of score_v2 and the shipped per-clip fit, both through the same apply samples
    pooled_tracks = S.load(features)
    f, o = S.all_feat(pooled_tracks, 3)
    res["baseline_pooled_82"] = evaluate(apply(C.fit_auto(f, o), tracks, samples))
    print("pooled", res["baseline_pooled_82"], flush=True)

    per_clip_models, per_clip_labels, per_clip = {}, {}, []
    for clip, z in apply_data.items():
        tids = [n[1:] for n in z if n[0] == "x"]
        x = np.concatenate([z[f"x{t}"] for t in tids])
        model = C.fit_auto(x, np.concatenate([z[f"o{t}"] for t in tids]))
        per_clip_models[clip] = model
        sample = draw_sample({clip: fit_data[clip]}, 1, FRAMES_PER_CLIP, np.random.default_rng(0))  # fmt: skip
        mine = {k: t for k, t in tracks.items() if k[0] == clip}
        labels = apply(model, mine, samples)
        per_clip_labels.update(labels)
        # truth for this clip alone: AI-verified player detections called referee, and referees found
        counts = {"player": [0, 0], "referee": [0, 0]}
        for k in mine:
            if k in ai:
                for truth, v in zip(ai[k][0], labels[k], strict=True):
                    if truth in counts:
                        counts[truth][0] += int(v == C.REF)
                        counts[truth][1] += 1
        per_clip.append({"clip": clip, **checks(model, sample), "truth": counts})
    res["baseline_per_clip"] = evaluate(per_clip_labels)
    res["per_clip_fits"] = per_clip
    print("per clip", res["baseline_per_clip"], flush=True)

    res["match_fits"] = []
    n_all = len(fit_data)
    configs = [(10, 1), (10, 4), (10, 8), (30, 1), (30, 4), (30, 8), (82, 1), (82, 4), (82, 8), (n_all, 1), (n_all, 4), (n_all, 16)]  # fmt: skip
    for n_clips, per in configs:
        for seed in range(SEEDS):
            sample = draw_sample(fit_data, n_clips, per, np.random.default_rng(seed))
            x = np.concatenate([s[0] for s in sample])
            model = C.fit_auto(x, np.concatenate([s[1] for s in sample]), seed=seed)
            run = {
                "clips": n_clips, "frames_per_clip": per, "seed": seed, "people": len(x),
                **checks(model, sample), **evaluate(apply(model, tracks, samples)),
            }  # fmt: skip
            res["match_fits"].append(run)
        runs = res["match_fits"][-SEEDS:]
        print(
            n_clips,
            per,
            " ".join(
                f"{m} med {np.median([r[m] for r in runs]):.2f} "
                f"[{min(r[m] for r in runs):.2f},{max(r[m] for r in runs):.2f}]"
                for m in ("ref_P", "ref_R", "gk_recall", "ref_share")
            ),
            flush=True,
        )
    out_path.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "score"])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--features", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    cv2.setNumThreads(2)
    os.nice(10)
    if a.step == "extract":
        extract(a.cache)
    else:
        score(a.cache, a.features, a.out)
