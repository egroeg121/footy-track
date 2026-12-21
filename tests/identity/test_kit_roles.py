import numpy as np

from footy_track.identity import kit_roles as K

RED, BLUE, YELLOW = (120, 190, 170), (80, 130, 80), (200, 130, 190)  # Lab, OpenCV 8-bit


def _cloud(centre, n, rng, sd=3.0):
    return np.asarray(centre, float) + rng.normal(0, sd, (n, 3))


def _match(rng):
    return np.concatenate(
        [_cloud(RED, 400, rng), _cloud(BLUE, 380, rng), _cloud(YELLOW, 90, rng)]
    )


def test_two_kits_by_majority_and_referee_is_other():
    rng = np.random.default_rng(0)
    kits = K.fit_team_kits(_match(rng))
    found = np.sort(kits.centres / K.LAB_WEIGHT, axis=0)
    want = np.sort(np.array([RED, BLUE], float), axis=0)
    assert np.abs(found - want).max() <= 4
    lab = np.array([RED, BLUE, YELLOW], float)
    labels = K.label_colours(lab, kits)
    assert labels[0] != labels[1] and {labels[0], labels[1]} == {0, 1}
    assert labels[2] == K.OTHER


def test_segments_follow_a_switch_not_the_tracklet_majority():
    rng = np.random.default_rng(1)
    kits = K.fit_team_kits(_match(rng))
    frames = np.arange(0, 100, 2)
    lab = np.concatenate([_cloud(RED, 30, rng), _cloud(YELLOW, 20, rng)])  # player, then referee
    sample_labels = K.label_colours(lab, kits)
    out, cuts = K.segment_kit_labels(frames, sample_labels, np.arange(100))
    assert len(cuts) == 1 and 55 <= cuts[0] <= 65
    assert out[10] in (0, 1) and out[90] == K.OTHER
    assert K.role_of(int(out[10])) == "player" and K.role_of(int(out[90])) == "referee"


def test_gap_cuts_a_segment_and_flicker_is_ignored():
    rng = np.random.default_rng(2)
    kits = K.fit_team_kits(_match(rng))
    lab = _cloud(RED, 40, rng)
    lab[17] = YELLOW  # one off sample: flicker
    out, cuts = K.segment_kit_labels(np.arange(40) * 2, K.label_colours(lab, kits), np.arange(80))
    assert cuts == [] and len(set(out.tolist())) == 1


def test_optional_split_of_others():
    names = K.split_others(
        [
            {"median_cx": 0.5, "grass_above": 0.8},
            {"median_cx": 0.5, "grass_above": 0.05},
            {"median_cx": 0.05, "grass_above": 0.8},
        ]
    )
    assert names == ["referee", "linesman", "goalkeeper"]
