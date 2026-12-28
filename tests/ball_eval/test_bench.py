"""The ball benchmark: does it score the right thing?"""

import json

import pytest

from footy_track.ball_eval import bench
from footy_track.ball_eval import detection_replay as dr
from footy_track.ball_eval import panel_score as PS
from footy_track.ball_trackers.detection_tracker import BallCandidate
from footy_track.scripts import ball_bench as cli

W, H = 1920, 1080
MATCH_DEV, MATCH_CONFIRM = "arsenal_nottinghamforest", "marseille-vs-psg-2026-27"
FRAMES = [200, 205, 210, 215, 220]


def _cand(x_px, y_px, conf=0.9):
    return BallCandidate((x_px - 5) / W, (y_px - 5) / H, 10 / W, 10 / H, conf)


def _setup(offset_px=0.0, decoy=False):
    """One window per half; the ball moves 4 px a frame; the detector is ``offset_px`` off."""
    panels, human, caches = [], {}, {}
    for match in (MATCH_DEV, MATCH_CONFIRM):
        clip = f"{match}_seg000"
        win = {"clip": clip, "window_id": f"{match}:w0", "frames": FRAMES, "pi_frame": 0.5}
        panels.append(
            {"match": match, "width": W, "height": H, "panel_version": "ball-eval-v1", "windows": [win], "qa": []}
        )
        rows = []
        for f in range(190, 231):
            x = 500 + 4 * (f - 190)
            cands = [_cand(x + offset_px, 500)]
            if decoy:
                cands.append(_cand(x, 500, 0.3))  # the right place, at a low score
                cands[0] = _cand(x + 300, 500, 0.9)
            rows.append((f, cands))
            if f in FRAMES:
                human[(clip, f)] = PS.Human(PS.BALL, [(x / W, 500 / H)])
        caches[clip] = dr.CandidateCache(clip, (W, H), rows, {"fps": 25.0})
    return panels, human, caches


def _score(panels, human, caches, spec, **kw):
    points, path = bench.run_tracker(bench.make_tracker(spec), caches)
    preds = bench.panel_predictions(points, panels)
    return bench.score_run(panels, human, caches, preds, path, draws=50, **kw), preds


@pytest.mark.parametrize("spec", ["top1:conf=0.5", "online", "bidirectional", "viterbi", "consensus"])
def test_a_perfect_detector_scores_one(tmp_path, spec):
    res, _ = _score(*_setup(), spec, root=tmp_path)
    for half in ("dev", "confirm"):
        assert res[half]["r10"]["f1"]["est"] == 1.0
        assert res[half]["coverage"] == 1.0
        assert res[half]["jumps_per_min"] == 0.0


def test_a_prediction_50px_off_is_not_a_hit(tmp_path):
    res, _ = _score(*_setup(offset_px=50), "top1:conf=0.5", root=tmp_path)
    for r in ("r10", "r25"):
        assert res["dev"][r]["recall"]["est"] == 0.0
        assert res["dev"][r]["precision"]["est"] == 0.0
        assert res["dev"][r]["f1"]["est"] == 0.0
        assert res["dev"][r]["ceiling"] == 0.0


def test_radius_and_ceiling_and_paired_difference(tmp_path):
    panels, human, caches = _setup(offset_px=20)
    res, _ = _score(panels, human, caches, "top1", root=tmp_path)
    assert res["dev"]["r10"]["f1"]["est"] == 0.0
    assert res["dev"]["r25"]["f1"]["est"] == 1.0

    panels, human, caches = _setup(decoy=True)
    res, preds = _score(panels, human, caches, "top1:conf=0.5", root=tmp_path)
    assert res["dev"]["r10"]["f1"]["est"] == 0.0
    assert res["dev"]["r10"]["ceiling"] == 1.0  # the low-score candidate is at the ball
    better, _ = _score(panels, human, caches, "top1:conf=0.1", root=tmp_path, baseline=preds)
    assert better["dev"]["diff_f1"]["r10"]["est"] == 0.0  # conf=0.1 still takes the 0.9 decoy
    perfect = bench.panel_predictions(bench.run_tracker(bench.make_tracker("top1"), _setup()[2])[0], panels)
    res, _ = _score(panels, human, caches, "top1", root=tmp_path, baseline=perfect)
    assert res["dev"]["diff_f1"]["r10"]["est"] == -1.0


def test_trackers_never_link_across_undetected_frames():
    cache = dr.CandidateCache("c", (W, H), [(f, []) for f in (1, 2, 3, 50, 51)], {"fps": 25.0})
    assert [[f for f, _ in s.frames] for s in bench.segments(cache)] == [[1, 2, 3], [50, 51]]


def test_a_cache_missing_panel_frames_is_refused(tmp_path):
    panels, _, caches = _setup()
    for clip, c in caches.items():
        dr.write_cache(tmp_path / f"{clip}.jsonl", c)
    assert set(bench.load_caches(tmp_path, panels)) == set(caches)
    c = caches[f"{MATCH_DEV}_seg000"]
    dr.write_cache(tmp_path / f"{c.clip}.jsonl", dr.CandidateCache(c.clip, (W, H), c.frames[:12], c.meta))
    with pytest.raises(ValueError, match="panel frames not detected"):
        bench.load_caches(tmp_path, panels)


def test_custom_tracker_by_dotted_name():
    assert bench.parse_tracker("viterbi:min_conf=0.05") == ("viterbi", {"min_conf": 0.05})
    assert bench.parse_tracker("a.b:fn:k=2") == ("a.b:fn", {"k": 2})
    _, _, caches = _setup()
    cache = next(iter(caches.values()))
    out = bench.make_tracker("footy_track.ball_eval.bench:top1:conf=0.95")(cache)
    assert all(p.source == "none" for p in out)


def test_manifest_merges_windows_with_context():
    panel = {"windows": [{"clip": "c", "frames": [300, 340]}, {"clip": "c", "frames": [600, 640]},
                         {"clip": "c", "frames": [2000, 2040]}]}  # fmt: skip
    assert cli.panel_manifest([panel]) == {"clips": {"c": [[100, 840], [1800, 2240]]}}
    assert json.dumps(cli.merge_ranges([(0, 5), (6, 9)])) == "[[0, 9]]"
