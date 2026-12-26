import numpy as np
import pytest

from footy_track.identity import kit_classes as C

RED, BLUE, BLACK, YELLOW = (
    (120, 190, 170),
    (150, 110, 100),
    (70, 128, 130),
    (230, 105, 185),
)  # Lab, 8-bit


def _cloud(centre, n, rng, sd=3.0):
    return np.asarray(centre, float) + rng.normal(0, sd, (n, 3))


def _match(rng):
    lab = np.concatenate(
        [
            _cloud(RED, 450, rng),
            _cloud(BLUE, 420, rng),
            _cloud(BLACK, 100, rng),
            _cloud(YELLOW, 30, rng),
        ]
    )
    off = np.concatenate([rng.uniform(0, 0.8, 970), rng.uniform(1.0, 1.6, 30)])
    return C.kit_features(lab), off


def test_auto_finds_teams_referee_and_keeper_without_labels():
    rng = np.random.default_rng(0)
    feat, off = _match(rng)
    model = C.fit_auto(feat, off, n_modes=6)
    got = model.label(C.kit_features(np.array([RED, BLUE, BLACK, YELLOW], float)))
    assert {got[0], got[1]} == {0, 1}
    assert got[2] == C.REF
    assert got[3] in C.GK
    assert [C.role_of(int(v)) for v in got] == [
        "player",
        "player",
        "referee",
        "goalkeeper",
    ]


def test_seeded_classes_follow_the_seeds():
    rng = np.random.default_rng(1)
    feat, _ = _match(rng)
    seeds = {
        C.REF: [C.kit_features(_cloud(BLACK, 30, rng))],
        C.GK0: [C.kit_features(_cloud(YELLOW, 30, rng))],
    }
    model = C.fit_seeded(feat, seeds, n_modes=6)
    got = model.label(C.kit_features(np.array([RED, BLUE, BLACK, YELLOW], float)))
    assert got[2] == C.REF and got[3] == C.GK0 and {got[0], got[1]} == {0, 1}


def test_segments_split_at_a_kit_change_and_ignore_flicker():
    rng = np.random.default_rng(2)
    feat, off = _match(rng)
    model = C.fit_auto(feat, off, n_modes=6)
    frames = np.arange(0, 100, 2)
    x = np.concatenate([_cloud(RED, 30, rng), _cloud(BLACK, 20, rng)])
    labels, cuts = C.segment_labels(frames, C.kit_features(x), np.arange(100), model)
    assert len(cuts) == 1 and 55 <= cuts[0] <= 65
    assert (
        C.role_of(int(labels[10])) == "player"
        and C.role_of(int(labels[90])) == "referee"
    )
    y = _cloud(RED, 40, rng)
    y[17] = BLACK  # one odd sample is flicker, not a cut
    labels, cuts = C.segment_labels(
        np.arange(40) * 2, C.kit_features(y), np.arange(80), model
    )
    assert cuts == [] and len(set(labels.tolist())) == 1


def test_a_segment_without_samples_inherits_its_neighbour_and_is_not_referee():
    rng = np.random.default_rng(3)
    feat, off = _match(rng)
    model = C.fit_auto(feat, off, n_modes=6)
    red = C.kit_features(_cloud(RED, 6, rng))
    det = [
        *range(30),
        *range(60, 63),
        *range(100, 130),
    ]  # three runs; only the first and last are sampled
    labels, _ = C.segment_labels([0, 5, 10, 105, 110, 115], red, det, model)
    assert {C.role_of(int(v)) for v in labels} == {"player"}
    labels, _ = C.segment_labels(
        [61], red[:1], [60, 61, 62], model
    )  # nothing long enough: the track's colour
    assert {C.role_of(int(v)) for v in labels} == {"player"}


def test_more_parts_need_shorts_and_socks():
    with pytest.raises(ValueError):
        C.kit_features(np.zeros((2, 3)), parts=3)
    assert C.kit_features(
        np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 3)), parts=3
    ).shape == (2, 9)
