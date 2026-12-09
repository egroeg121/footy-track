"""Confirmed Ball Check verdicts that match no stored box keep their box from the log."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from footy_track import splits
from footy_track.feature_store import FeatureStore
from footy_track.feature_store.ball_checks import import_ball_checks
from footy_track.feature_store.ingest_all import ingest_all
from footy_track.feature_store.ingest_gt import ingest_gt_jsonl
from footy_track.scripts import export_training_dataset as etd

# Canonical clip ids of a train-pool match; the register below fixes their tier.
CLIP = "arsenal_mancity_seg001"
EVAL_CLIP = "arsenal_mancity_seg002"
ALIAS = "mancity_seg001"
HELDOUT = "arsenal_nottinghamforest_seg001"


@pytest.fixture(autouse=True)
def _clip_register(tmp_path, monkeypatch):
    reg = tmp_path / "clip_splits.json"
    reg.write_text(
        json.dumps(
            {
                "version": 1,
                "rule": {"modulus": 5, "eval_remainder": 0},
                "clips": {CLIP: {"split": "train"}, EVAL_CLIP: {"split": "eval"}},
            }
        )
    )
    monkeypatch.setenv("FOOTY_CLIP_SPLITS", str(reg))
    splits.clear_cache()
    yield
    splits.clear_cache()


def _box(x: float, y: float = 0.5) -> dict:
    return {"x": x, "y": y, "w": 0.02, "h": 0.03}


def _v(verdict, x=0.3, *, frame=0, box_index=1, source="list", ts=1.0, **kw):
    return {
        "frame_index": frame,
        "box_index": box_index,
        "source": source,
        "verdict": verdict,
        "bbox": _box(x),
        "label": "in_play_ball",
        "corrected_bbox": None,
        "ts": ts,
        **kw,
    }


def _write(marks, recs, clip=CLIP):
    (marks / "ball_checks").mkdir(parents=True, exist_ok=True)
    (marks / "ball_checks" / f"{clip}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in recs)
    )


def _sidecar(store, tmp_path, lines, clip=CLIP):
    path = tmp_path / f"{clip}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    ingest_gt_jsonl(store, path, video_dir=tmp_path)


def _run(store, marks, **kw):
    return import_ball_checks(store, marks / "ball_checks", **kw)


def _boxes(store):
    return store.query(
        "SELECT game_id, frame_index, round(CAST(bbox_x AS DOUBLE), 3) AS x, reviewed FROM detection "
        "WHERE source = 'ball_check' ORDER BY ALL"
    ).values.tolist()


def _complete(store):
    return store.query(
        "SELECT game_id, frame_index FROM frame_label_state "
        "WHERE cls_group = 'ball' AND state = 'complete' ORDER BY ALL"
    ).values.tolist()


@pytest.fixture
def store():
    s = FeatureStore.open(":memory:")
    yield s
    s.close()


@pytest.mark.parametrize("source", ["list", "cand"])
def test_unmatched_ball_keeps_box_and_completes_frame(store, tmp_path, source) -> None:
    _write(tmp_path, [_v("ball", source=source)])
    rep = _run(store, tmp_path)
    assert _boxes(store) == [[CLIP, 0, 0.3, True]]
    assert _complete(store) == [[CLIP, 0]]
    assert (rep.recovered_frames, rep.recovered_boxes) == (1, 1)
    assert dict(rep.recovered_by_split) == {"train": 1}
    # no video, no sidecar: the frame row the exporter joins on is created; no game row (it
    # would change where calibration is copied)
    assert store.count("game") == 0 and store.count("frame") == 1


def test_corrected_uses_the_dragged_box(store, tmp_path) -> None:
    _write(tmp_path, [_v("corrected", 0.3, corrected_bbox=_box(0.6))])
    _run(store, tmp_path)
    assert _boxes(store) == [[CLIP, 0, 0.6, True]]


@pytest.mark.parametrize("verdict", ["not_ball", "unsure", "box_off", "corrected"])
def test_no_state_without_a_confirmed_box(store, tmp_path, verdict) -> None:
    # "corrected" without its dragged box confirms nothing either
    _write(tmp_path, [_v(verdict)])
    _run(store, tmp_path)
    assert _boxes(store) == [] and _complete(store) == []
    assert store.count("frame") == 0


def test_reingest_is_idempotent_and_undo_retracts(store, tmp_path) -> None:
    _write(tmp_path, [_v("ball")])
    _run(store, tmp_path)
    first = (_boxes(store), _complete(store), store.count("detection"))
    rep = _run(store, tmp_path)
    assert (_boxes(store), _complete(store), store.count("detection")) == first
    assert rep.recovered_frames == 1

    _write(tmp_path, [_v("ball"), _v(None, ts=2.0)])
    _run(store, tmp_path)
    assert _boxes(store) == [] and _complete(store) == []


@pytest.mark.parametrize(
    ("ball_ts", "other_ts", "kept"), [(1.0, 2.0, False), (2.0, 1.0, True)]
)
def test_latest_verdict_on_the_same_box_wins(
    store, tmp_path, ball_ts, other_ts, kept
) -> None:
    _write(
        tmp_path,
        [_v("ball", ts=ball_ts), _v("not_ball", box_index=2, ts=other_ts)],
    )
    rep = _run(store, tmp_path)
    assert bool(_boxes(store)) is kept and bool(_complete(store)) is kept
    assert dict(rep.not_recovered) == ({} if kept else {"rejudged_later": 1})


def test_overlapping_confirmations_give_one_box(store, tmp_path) -> None:
    _write(
        tmp_path,
        [
            _v("ball", 0.3, box_index=1, ts=3.0),
            _v("corrected", 0.3, box_index=2, ts=1.0, corrected_bbox=_box(0.305)),
            _v("ball", 0.31, box_index=3, ts=2.0),
            _v("ball", 0.8, box_index=4),  # elsewhere: a second ball
        ],
    )
    _run(store, tmp_path)
    assert [b[2] for b in _boxes(store)] == [0.305, 0.8]


def test_sidecar_card_ball_is_not_resurrected(store, tmp_path) -> None:
    _write(tmp_path, [_v("ball", source="sidecar")])
    rep = _run(store, tmp_path)
    assert _boxes(store) == [] and dict(rep.not_recovered) == {"sidecar_box_gone": 1}


def test_heldout_match_is_not_recovered(store, tmp_path) -> None:
    _write(tmp_path, [_v("ball")], clip=HELDOUT)
    rep = _run(store, tmp_path)
    assert _boxes(store) == [] and _complete(store) == []
    assert dict(rep.not_recovered) == {"split_eval_heldout_match": 1}


def test_missing_register_fails_closed(store, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FOOTY_CLIP_SPLITS", str(tmp_path / "absent.json"))
    monkeypatch.delenv("FOOTY_MATCH_SPLITS_ALLOW_SEED")
    splits.clear_cache()
    _write(tmp_path, [_v("ball")])
    rep = _run(store, tmp_path)
    assert _boxes(store) == [] and dict(rep.not_recovered) == {"split_unknown": 1}


@pytest.mark.parametrize("marker", ["no_ball", "not_broadcast"])
def test_sidecar_marker_blocks_recovery(store, tmp_path, marker) -> None:
    _sidecar(store, tmp_path, [{"frame_index": 0, "bbox": None, "tags": [marker]}])
    # ingest_all records the marker in gt_frame; ingest_gt alone only writes ball absent
    store.query("INSERT INTO gt_frame VALUES (?, 0, ?)", [CLIP, marker])
    _write(tmp_path, [_v("ball")])
    rep = _run(store, tmp_path)
    assert _boxes(store) == [] and _complete(store) == []
    assert dict(rep.not_recovered) == {"sidecar_marker_or_state": 1}


@pytest.mark.parametrize("clip", [CLIP, ALIAS])
def test_ball_never_added_beside_a_hand_box(store, tmp_path, clip) -> None:
    """E.g. an over-accepted shifted-GT control card, under the same or another clip name."""
    _sidecar(
        store,
        tmp_path,
        [{"frame_index": 0, "bbox": _box(0.7), "tags": ["in_play_ball", "labeller"]}],
        clip=clip,
    )
    _write(tmp_path, [_v("ball", 0.3)])
    _run(store, tmp_path)
    assert _boxes(store) == []
    # same name: the frame stays complete through the hand box; alias: nothing new
    assert _complete(store) == [[clip, 0]]


def test_aliases_confirming_one_frame_give_one_image(store, tmp_path) -> None:
    _write(tmp_path, [_v("ball", ts=1.0)])
    _write(tmp_path, [_v("ball", ts=2.0)], clip=ALIAS)
    _run(store, tmp_path)
    assert _boxes(store) == [[ALIAS, 0, 0.3, True]]
    assert _complete(store) == [[ALIAS, 0]]


def test_recovered_box_does_not_demote_stored_rows(store, tmp_path) -> None:
    """Player rows from the sidecar stay canonical next to the recovered ball box."""
    _sidecar(
        store,
        tmp_path,
        [{"frame_index": 0, "bbox": _box(0.9), "tags": ["player", "labeller"]}],
    )
    _write(tmp_path, [_v("ball")])
    _run(store, tmp_path)
    got = store.query(
        "SELECT source, canonical FROM detections_enriched ORDER BY source"
    ).values.tolist()
    assert got == [["ball_check", True], ["hand_label", True]]
    # a re-ingest of the sidecar keeps the recovered box
    _sidecar(
        store,
        tmp_path,
        [{"frame_index": 0, "bbox": _box(0.9), "tags": ["player", "labeller"]}],
    )
    assert _boxes(store) == [[CLIP, 0, 0.3, True]]


def test_export_includes_recovered_frames_by_split(store, tmp_path) -> None:
    data_root = tmp_path / "data"
    for clip in (CLIP, EVAL_CLIP, HELDOUT):
        _write(tmp_path, [_v("ball")], clip=clip)
    _run(store, tmp_path)
    for clip in (CLIP, EVAL_CLIP):
        img = tmp_path / f"{clip}.jpg"
        Image.new("RGB", (64, 48)).save(img)
        store.query(
            "UPDATE frame SET frame_uri = ? WHERE game_id = ?", [str(img), clip]
        )

    manifest = etd.export(
        store,
        out_dir=tmp_path / "out",
        video_dir=tmp_path / "none",
        eval_dir=tmp_path / "none",
        extra_exclude=set(),
        tag="t",
        data_root=data_root,
    )
    assert manifest["train_clips"] == [CLIP]
    assert manifest["val_clips"] == [EVAL_CLIP]
    assert manifest["train"]["boxes"] == 1 and manifest["val"]["boxes"] == 1


@pytest.mark.parametrize(
    "sub", ["ball_train/clips", "m-vs-n/split_video_broadcast_frames"]
)
def test_export_finds_videos_of_verdict_only_clips(tmp_path, sub) -> None:
    video = tmp_path / sub / "m-vs-n_seg001.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"x")
    got = etd._resolve_video_path("m-vs-n_seg001", tmp_path / "none", tmp_path)
    assert got == video


def test_ingest_all_skips_eval_panel_marks_and_is_stable(tmp_path, monkeypatch) -> None:
    train, panel = tmp_path / "train", tmp_path / "panel"
    _write(train, [_v("ball")])
    _write(panel, [_v("ball", frame=7)], clip=EVAL_CLIP)
    reg = tmp_path / "datasets.json"
    reg.write_text(
        json.dumps(
            {
                "datasets": {
                    "t": {"marks_dir": str(train)},
                    "p": {"marks_dir": str(panel), "ingest": False},
                }
            }
        )
    )
    monkeypatch.setenv("FOOTY_LABELLER_DATASETS", str(reg))
    store = FeatureStore.open(":memory:")
    first = ingest_all(store, data_root=tmp_path)
    assert first.ball_check_recovered_frames == 1
    assert _boxes(store) == [[CLIP, 0, 0.3, True]]
    assert ingest_all(store, data_root=tmp_path).unchanged
