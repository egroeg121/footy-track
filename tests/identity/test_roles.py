import numpy as np
import pytest

from footy_track.identity import roles as R


def test_detector_vote_is_weighted_by_confidence():
    assert (
        R.detector_vote(["player", "referee", "referee"], [0.9, 0.2, 0.2])[0]
        == "player"
    )
    assert R.detector_vote(["player", "referee", "referee"])[0] == "referee"
    with pytest.raises(ValueError):
        R.detector_vote([])


def test_prt_vote_never_answers_ball():
    logits = np.array([[9.0, 0.0, 0.0, 1.0, 2.0]])
    assert R.prt_vote(logits)[0] == "referee"
    assert R.prt_vote(np.array([[0.0, 0.0, 5.0, 1.0, 1.0]]))[0] == "coach"


def test_gap_cuts_need_enough_missing_frames():
    assert R.gap_cuts([0, 1, 13, 14]) == []  # 11 missing
    assert R.gap_cuts([0, 1, 14, 15]) == [14]


def test_class_cuts_ignore_flicker_and_keep_sustained_changes():
    frames = list(range(100, 160))
    flicker = ["player"] * 30 + ["referee"] * 3 + ["player"] * 27
    assert R.class_cuts(frames, flicker, min_run=10) == []
    change = ["player"] * 30 + ["referee"] * 30
    assert R.class_cuts(frames, change, min_run=10) == [130]
    noisy = ["player"] * 30 + ["referee"] * 14 + ["player"] * 2 + ["referee"] * 14
    assert R.class_cuts(frames, noisy, min_run=10) == [130]


def test_embedding_cuts_find_a_same_role_swap():
    frames = list(range(0, 200, 5))
    emb = np.array([[1.0, 0.0]] * 20 + [[0.0, 1.0]] * 20)
    assert R.embedding_cuts(frames, emb, window=6, threshold=0.5) == [100]
    assert R.embedding_cuts(frames, np.ones((40, 2)), window=6, threshold=0.1) == []


def test_merge_cuts_and_segment_voting():
    assert R.merge_cuts([50], [55, 100]) == [50, 100]
    frames = list(range(10))
    classes = ["player"] * 6 + ["referee"] * 4
    out = R.per_frame_by_segment(
        frames,
        [6],
        lambda m: R.detector_vote([c for c, k in zip(classes, m, strict=True) if k])[0],
    )
    assert out == classes


def test_switch_scores_match_one_to_one():
    s = R.switch_scores(
        {"a": [100, 104, 300], "b": [7]}, {"a": [110], "b": []}, tolerance=15
    )
    assert s == {
        "hit": 1,
        "switches": 1,
        "false_cuts": 3,
        "clean": 1,
        "false_on_clean": 1,
    }


def test_kits_and_combination():
    rng = np.random.default_rng(0)
    red, blue, yellow = (
        np.array([130, 190, 160]),
        np.array([180, 120, 100]),
        np.array([220, 115, 200]),
    )
    players = np.concatenate(
        [red + rng.normal(0, 2, (30, 3)), blue + rng.normal(0, 2, (30, 3))]
    )
    kits = R.fit_kits(players, yellow + rng.normal(0, 2, (10, 3)))
    assert R.combine("player", "referee", yellow, kits) == "referee"
    assert R.combine("referee", "player", red, kits) == "player"
    assert R.combine("player", "goalkeeper", red, kits) == "player"
    assert (
        R.combine("player", "goalkeeper", np.array([200, 60, 200]), kits)
        == "goalkeeper"
    )
    assert R.combine("player", "coach", red, kits) == "coach"


def test_linesman_needs_little_grass_above():
    assert R.is_linesman(np.array([0.0, 0.1, -1.0]))
    assert not R.is_linesman(np.array([0.9, 0.8]))
    assert not R.is_linesman(np.array([-1.0]))


def test_kit_role_picks_the_nearer_colour():
    kits = R.Kits(
        np.array([[50.0, 200.0, 180.0], [80.0, 120.0, 90.0]]),
        np.array([20.0, 128.0, 128.0]),
    )
    assert R.kit_role(np.array([40.0, 128.0, 128.0]), kits) == "referee"
    assert R.kit_role(np.array([100.0, 200.0, 180.0]), kits) == "player"
