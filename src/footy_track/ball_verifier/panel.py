"""The verifier on the ball benchmark (:mod:`footy_track.ball_eval.bench`), one half of the panel.

``bench``'s own command scores both halves; choosing experiments must only see the dev half,
so this loads just that half's panels, caches and baseline predictions.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from footy_track.ball_eval import bench
from footy_track.ball_eval import panel_score as PS  # noqa: N812
from footy_track.ball_verifier.apply import with_probabilities
from footy_track.scripts import ball_bench


def tracker_spec(model_dir: Path, tracker: str) -> str:
    if tracker != "tuned":
        return tracker
    params = json.loads((model_dir / "tracker.json").read_text())["viterbi"]
    params = {**params, "cand_min_conf": 0.02}
    return "viterbi:" + ",".join(f"{k}={v}" for k, v in params.items())


def run(
    scored: Path,
    model_dir: Path,
    variant: str,
    tracker: str,
    baseline: str,
    half: str,
    name: str | None,
) -> dict:
    import joblib  # noqa: PLC0415

    weight = fusion = None
    if variant.startswith("conf+"):
        weight = float(variant[5:])
    elif variant == "tuned":
        weight = json.loads((model_dir / "tracker.json").read_text())["weight"]
    if weight is None and variant != "cnn":
        fusion = joblib.load(model_dir / "fusion.joblib")
    panels = [p for p in bench.load_panels() if bench.half_of(p["match"]) == half]
    human = bench.load_human(panels)
    caches = bench.load_caches(scored, panels)
    for clip, cache in caches.items():
        with np.load(scored / f"{clip}.npz") as z:
            caches[clip] = with_probabilities(cache, z["table"], fusion, weight)
    out = ball_bench.bench_dir()
    runs = ball_bench.read_runs(out / "runs.jsonl")
    base = PS.load_predictions(Path(runs[baseline]["predictions"]))
    spec = tracker_spec(model_dir, tracker)
    points, path = bench.run_tracker(bench.make_tracker(spec), caches)
    preds = bench.panel_predictions(points, panels)
    record = {
        "name": name or "unrecorded",
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cache": str(scored),
        "tracker": f"verifier {variant} {model_dir.name}: {spec}",
        "baseline": baseline,
        "halves": bench.score_run(panels, human, caches, preds, path, baseline=base),
    }
    if name:
        record["predictions"] = str(out / "preds" / f"{name}.jsonl")
        ball_bench._write_lines(  # noqa: SLF001
            Path(record["predictions"]),
            [
                {"clip": c, "frame": f, "x": x, "y": y, "score": s}
                for (c, f), (x, y, s) in preds.items()
            ],
        )
        with (out / "runs.jsonl").open("a") as fh:
            fh.write(json.dumps(record) + "\n")
    print("\n".join([ball_bench.TABLE_HEAD, *ball_bench.table_rows(record)]))
    return record
