"""One kit model per match: the fit sample, the vote, its check, save/load and applying it to a clip."""

from dataclasses import replace

import numpy as np
import pytest

from footy_track.identity import kit_classes as C
from footy_track.identity import kit_roles as K
from footy_track.identity import match_kits as MK
from tests.identity.test_kit_classes import BLACK, BLUE, RED, YELLOW, _cloud
from tests.identity.test_kit_roles_stage import _scene

PROBE = C.kit_features(np.array([RED, BLUE, BLACK, YELLOW], float))
ROLES = ["player", "player", "referee", "goalkeeper"]


def _samples(rng, det_colour=BLACK, frames=40):
    """``frames`` frames of 20 outfield players, 2 officials and (every other frame) a keeper."""
    feat, off, det, frame = [], [], [], []
    for f in range(frames):
        people = [(RED, 10), (BLUE, 10), (BLACK, 2), (YELLOW, f % 2)]
        for colour, n in people:
            feat.append(C.kit_features(_cloud(colour, n, rng)))
            off.append(np.full(n, 1.4 if colour == YELLOW else 0.4))
            det.append(np.full(n, colour == det_colour))
            frame.append(np.full(n, f))
    return MK.FitSamples(*(np.concatenate(x) for x in (feat, off, det, frame)))


def _roles(model):
    return [C.role_of(int(v)) for v in model.label(PROBE)]


def test_pick_frames_spreads_over_the_match():
    clips = {f"seg{i:03d}": range(100) for i in range(60)}
    picks = MK.pick_frames(clips, n_clips=30, frames_per_clip=4, seed=1)
    names = sorted({c for c, _ in picks})
    assert len(picks) == 120 and len(set(picks)) == 120 and len(names) == 30
    assert names[0] <= "seg001" and names[-1] >= "seg058"
    assert picks == MK.pick_frames(clips, n_clips=30, frames_per_clip=4, seed=1)
    assert MK.pick_frames({"a": [], "b": [3]}) == [("b", 3)]
    assert MK.pick_frames({}) == []


def test_the_fit_reads_people_cut_off_by_the_frame_edge(tmp_path):
    """Keepers are few: without those at the edge of the picture some fits found no keeper kit."""
    video, rows, _ = _scene(tmp_path, n=5)
    frame = [dict(r) for r in rows if r["frame_index"] == 0]
    frame[0]["bbox"] = {**frame[0]["bbox"], "y": 0.0}
    assert K.cut_off(frame[0]["bbox"])
    feat, offset, det_referee = MK.read_people(video, 0, frame)
    assert len(feat) == len(offset) == len(det_referee) == len(frame)


def test_fit_labels_kits_and_survives_save_and_load(tmp_path):
    model = MK.fit_match_model(_samples(np.random.default_rng(0)), members=7)
    assert model.reliable is True and _roles(model) == ROLES
    assert model.summary["detector_agreement"] > 0.9
    model.save(tmp_path / "kits.json")
    loaded = MK.MatchKitModel.load(tmp_path / "kits.json")
    assert loaded.reliable is True and loaded.summary == model.summary
    x = _samples(np.random.default_rng(1)).feat
    np.testing.assert_array_equal(loaded.label(x), model.label(x))


def test_one_odd_fit_is_outvoted():
    model = MK.fit_match_model(_samples(np.random.default_rng(0)), members=5)
    m = model.members[0]
    # a collapsed fit: its referee is the red team
    red = int(np.linalg.norm(m.modes - PROBE[0], axis=1).argmin())
    cls = np.where(m.mode_class == C.REF, 0, m.mode_class)
    cls[red] = C.REF
    bad = replace(m, mode_class=cls)
    assert _roles(replace(model, members=(bad, *model.members[1:]))) == ROLES


def test_check_marks_a_bad_or_uncheckable_fit():
    rng = np.random.default_rng(0)
    # the detector's referees are a colour the kits call a team: the fit missed them
    bad = MK.fit_match_model(_samples(rng, det_colour=RED), members=5)
    assert bad.reliable is False and "miss" in bad.summary["reason"]
    unknown = MK.fit_match_model(_samples(rng, det_colour=None), members=5)
    assert unknown.reliable is None and unknown.summary["detector_agreement"] is None


@pytest.mark.parametrize(
    ("referees", "colour", "reliable"),
    [(9, RED, False), (3, RED, False), (2, RED, None), (9, BLACK, None)],
)
def test_few_detector_referees_can_fail_a_fit_but_not_pass_it(
    referees, colour, reliable
):
    """A collapsed fit must not slip through because the detector saw only a handful of referees."""
    samples = _samples(np.random.default_rng(0), det_colour=None)
    model = MK.fit_match_model(samples, members=5)
    det = np.zeros(len(samples.feat), bool)
    kit = C.kit_features(np.array([colour], float))
    nearest = np.argsort(np.linalg.norm(samples.feat - kit, axis=1))
    det[nearest[:referees]] = True
    checked = MK.check_fit(model, replace(samples, det_referee=det))
    assert checked.reliable is reliable
    assert checked.summary["detector_referees"] == referees


def test_too_few_people_is_an_error():
    with pytest.raises(ValueError, match="Too few"):
        MK.fit_match_model(MK.stack_samples([]))


def _match_scene(tmp_path):
    """A match model learnt on a clip with officials, and a clip with a single referee and no keeper."""
    video, rows, kinds = _scene(tmp_path, n=40, name="fit")
    for r in rows:
        if kinds[r["track_id"]] == "black":
            r["tags"] = ["referee", "lap"]
    samples = MK.sample_match_frames({"c0": (video, rows)}, frames_per_clip=12)
    model = MK.fit_match_model(samples, members=7)
    lonely = ["red"] * 49 + ["blue"] * 50 + ["black"]
    video, rows, _ = _scene(tmp_path, kinds=lonely, name="clip")
    return model, video, rows, lonely


def _right(rows, kinds):
    want = {"red": "player", "blue": "player", "black": "referee"}
    by_track = {r["track_id"]: r["tags"][0] for r in rows}
    return [by_track[i] == want[k] for i, k in enumerate(kinds)]


def test_match_model_labels_a_clip_too_small_to_learn_its_own(tmp_path):
    model, video, rows, kinds = _match_scene(tmp_path)
    assert model.reliable is True
    out, summary = K.assign_kit_roles(video, [dict(r) for r in rows], model=model)
    assert summary["kits"] == "match" and summary["referee_from"] == "kit"
    assert _right(out, kinds)[-1] and sum(_right(out, kinds)) >= 98
    # the same clip on its own gets it wrong: this is what the match model is for
    own = MK.fit_match_model(
        MK.sample_match_frames({"c0": (video, rows)}, frames_per_clip=12), members=7
    )
    alone, _ = K.assign_kit_roles(video, [dict(r) for r in rows], model=own)
    assert sum(_right(alone, kinds)) < 95


def test_without_a_model_the_referee_comes_from_the_detector(tmp_path):
    video, rows, _ = _scene(tmp_path, kinds=["red", "blue", "black"])
    det = {(r["track_id"], r["frame_index"]) for r in rows if r["track_id"] == 2}
    out, summary = K.assign_kit_roles(video, rows, model=None, detector_referees=det)
    assert summary["status"] == "skipped" and summary["referee_from"] == "detector"
    assert [r["tags"][0] for r in out[:3]] == ["player", "player", "referee"]
    assert summary["tracks"] == {
        "player": 2,
        "referee": 1,
        "goalkeeper": 0,
        "unread": 0,
    }


def test_an_unreliable_model_takes_the_referee_from_the_detector(tmp_path):
    model, video, rows, kinds = _match_scene(tmp_path)
    det = {(r["track_id"], r["frame_index"]) for r in rows if r["track_id"] == 0}
    out, summary = K.assign_kit_roles(
        video, rows, model=replace(model, reliable=False), detector_referees=det
    )
    assert summary["referee_from"] == "detector" and summary["reliable"] is False
    assert {r["track_id"] for r in out if r["tags"][0] == "referee"} == {0}
    assert summary["tracks"]["referee"] == 1
