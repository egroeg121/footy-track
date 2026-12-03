"""The track-window sampler (``ball_eval.track_sampler``), growth of a released set through ingest and scoring, and
the export guard for sampled evaluation frames."""

from __future__ import annotations

import json

import numpy as np
import pytest

from footy_track import splits
from footy_track.ball_eval import panel as P  # noqa: N812
from footy_track.ball_eval import player_regime as R  # noqa: N812
from footy_track.ball_eval import track_sampler as S  # noqa: N812
from footy_track.ball_eval import track_windows as W  # noqa: N812
from footy_track.datasets import snapshot as snap
from footy_track.datasets import track_eval as te
from footy_track.datasets.detector_eval import ClipDetections
from footy_track.feature_store.store import FeatureStore
from footy_track.labeller import jobs, track_gt
from footy_track.scripts import export_training_dataset as export
from tests.datasets.fixtures import skip
from tests.datasets.test_track_ingest import (  # noqa: F401  (fixture)
    ingest_items,
    track_world,
)

CLIPS = (
    "hmatch_seg005",
    "hmatch_seg006",
)  # 401 frames at 25 fps: four 100-frame tiles each
PANEL_TILE = "hmatch:t00001"  # hmatch_seg005 frames 100..199


def video(path, frames: int, size: tuple[int, int] = (64, 36)) -> None:
    cv2 = pytest.importorskip("cv2")
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    for i in range(frames):
        out.write(np.full((size[1], size[0], 3), i % 250, np.uint8))
    out.release()


def panel_doc(clip: str, frames: list[int]) -> dict:
    return {
        "schema": P.SCHEMA,
        "panel_version": P.PANEL_VERSION,
        "match": "hmatch",
        "windows": [{"window_id": "hmatch:w0", "clip": clip, "frames": frames}],
    }


@pytest.fixture
def sampled_world(track_world):  # noqa: F811
    d = track_world.root / "hmatch" / "split_video_broadcast_frames"
    d.mkdir(parents=True)
    segments = []
    for i, clip in enumerate(CLIPS):
        video(d / f"{clip}.mp4", frames=401)
        segments.append({"index": i, "file": f"{clip}.mp4", "frame_count": 401})
    (d / "segments.json").write_text(json.dumps({"fps": 25.0, "segments": segments}))
    panel = P.panel_path("hmatch", root=track_world.root)
    panel.parent.mkdir(parents=True)
    panel.write_text(json.dumps(panel_doc(CLIPS[0], [150, 155, 160, 165, 170])))
    return track_world


def label(doc: dict, only: set[str] | None = None) -> None:
    """A human finishes the windows: one player with id 1 on every frame, frame complete."""
    for w in doc["windows"]:
        if only is not None and w["window_id"] not in only:
            continue
        path = W.marks_dir() / f"{w['clip']}.jsonl"
        lines = path.read_text().splitlines() if path.is_file() else []
        player = {"label": "player", "provenance": "labeller", "markers": [], "track_id": 1,
                  "x": 0.1, "y": 0.2, "w": 0.05, "h": 0.2}  # fmt: skip
        state = {"boxes": [player], "complete": True, "not_broadcast": False}
        path.write_text(
            "".join(
                f"{ln}\n"
                for ln in track_gt.rewrite_frames(
                    lines, dict.fromkeys(W.frames_of(w), state)
                )
            )
        )


def test_tile_shape_is_about_ten_hertz_and_four_seconds():
    assert [S.tile_shape(f)[:2] for f in (25.0, 29.97, 50.0, 60.0)] == [
        (2, 50),
        (3, 40),
        (5, 40),
        (6, 40),
    ]


def test_population_leaves_out_tiles_with_panel_frames_and_pi_is_n_over_the_rest(
    sampled_world,
):
    spec = S.build_spec("hmatch", 7)
    rec = spec["sampler"]
    assert (rec["n_tiles"], rec["excluded_panel"], rec["N_windows"]) == (
        8,
        [PANEL_TILE],
        7,
    )
    assert {w["pi_window"] for w in spec["windows"]} == {1.0}
    assert PANEL_TILE not in {w["window_id"] for w in spec["windows"]}
    assert all(
        (w["frame_end"] - w["frame_start"], w["step"]) == (98, 2)
        for w in spec["windows"]
    )
    assert all(
        w["frame_start"] % 100 == 0 and w["frame_end"] < 400 for w in spec["windows"]
    )
    assert len({(w["clip"], w["frame_start"]) for w in spec["windows"]}) == 7
    assert S.build_spec("hmatch", 2)["windows"][0]["pi_window"] == 2 / 7
    with pytest.raises(W.TrackWindowError, match="1..7"):
        S.build_spec("hmatch", 8)


def test_every_size_is_a_prefix_of_one_permutation(sampled_world):
    ids = [
        [w["window_id"] for w in S.build_spec("hmatch", n)["windows"]]
        for n in range(1, 8)
    ]
    assert all(small == ids[-1][: len(small)] for small in ids)
    assert ids[-1] != sorted(ids[-1])  # it is a random order, not time order
    assert ids[-1] != [
        t["window_id"]
        for t in S.permutation("hmatch", S.build_spec("hmatch", 7)["sampler"], "other")
    ]


def test_refuses_matches_that_are_not_held_out_or_have_no_panel(sampled_world):
    for match in ("tmatch", "nosuchmatch"):
        with pytest.raises(P.PanelError, match="not a heldout match"):
            S.build_spec(match, 1)
    P.panel_path("hmatch", root=sampled_world.root).unlink()
    with pytest.raises(W.TrackWindowError, match="no ball panel"):
        S.build_spec("hmatch", 1)
    assert S.build_spec("hmatch", 1, allow_no_panel=True)["sampler"]["N_windows"] == 8


def test_blind_positions_are_stable_and_one_of_a_pilot_is_blind():
    flags = [R.blind_position(i, 0.25) for i in range(24)]
    assert flags[:2] == [False, True] and sum(flags) == 6
    assert not any(R.blind_position(i, 0.0) for i in range(24)) and all(
        R.blind_position(i, 1.0) for i in range(24)
    )


def test_release_is_explicit_bounded_and_dry_run_writes_nothing(sampled_world):
    root = sampled_world.root
    plan = S.release("hmatch", 2, dry_run=True)
    assert (plan["status"], plan["frames_to_label"], len(plan["added"])) == (
        "dry-run",
        100,
        2,
    )
    assert not (root / W.DIRNAME).exists()
    with pytest.raises(S.OverCap):
        S.release("hmatch", 3, max_pending=2)
    assert not W.doc_path("hmatch").exists()
    out = S.release("hmatch", 2, max_pending=2)
    assert (out["status"], out["release"], len(out["blind"])) == ("released", 1, 1)
    assert S.release("hmatch", 2, max_pending=0)["status"] == "unchanged"
    assert S.pending_windows() == 2
    with pytest.raises(
        S.OverCap
    ):  # the pilot is not labelled: it counts against the cap
        S.release("hmatch", 3, max_pending=2)
    status = S.status()
    assert status["matches"]["hmatch"]["pending"] == 2 and status["new_matches"] == []
    assert (
        len(status["matches"]["hmatch"]["unfilled"]) == 1
    )  # the shown window has no proposals yet
    with pytest.raises(W.TrackWindowError, match="never shrinks"):
        S.release("hmatch", 1)


def test_growth_keeps_the_released_windows_and_updates_their_weights_and_jobs(
    sampled_world,
):
    S.release("hmatch", 2)
    first = W.read_doc(W.doc_path("hmatch"))
    first_job, created = jobs.submit(W.job_body(first, 1), "calib")
    label(first)
    S.release("hmatch", 6, max_pending=4)
    doc = W.read_doc(W.doc_path("hmatch"))
    same = {k: v for k, v in first["windows"][0].items() if k != "pi_window"}
    assert {k: doc["windows"][0][k] for k in same} == same
    assert [w["window_id"] for w in doc["windows"][:2]] == [
        w["window_id"] for w in first["windows"]
    ]
    assert doc["n_windows"] == 6 and {w["pi_window"] for w in doc["windows"]} == {6 / 7}
    assert [w["release"] for w in doc["windows"]] == [1, 1, 2, 2, 2, 2]
    assert [w["prefill"] == "blind" for w in doc["windows"]] == [
        False,
        True,
        False,
        False,
        False,
        True,
    ]
    assert [(r["release"], r["n_windows"], r["added"]) for r in doc["releases"]] == [
        (1, 2, 2),
        (2, 6, 4),
    ]
    one, two = W.job_body(doc, 1), W.job_body(doc)
    assert (len(one["items"]), one["key"]) == (2, "track-label/track-eval-v1/hmatch")
    assert (len(two["items"]), two["key"]) == (4, "track-label/track-eval-v1/hmatch/r2")
    again, created = jobs.submit(one, "calib")
    assert (again["id"], created) == (first_job["id"], False)
    assert jobs.submit(two, "calib")[1]


def test_a_spec_may_only_append(sampled_world):
    S.release("hmatch", 2)
    spec = S.build_spec("hmatch", 2)
    spec["windows"][0]["pi_window"] = 0.9
    with pytest.raises(W.TrackWindowError, match="only when windows are added"):
        W.create(spec)
    spec = S.build_spec("hmatch", 3)
    spec["sampler"]["population_sha"] = "other"
    with pytest.raises(W.TrackWindowError, match="another population"):
        W.create(spec)
    spec = S.build_spec("hmatch", 3)
    spec["windows"] = spec["windows"][1:]
    with pytest.raises(W.TrackWindowError, match="append-only"):
        W.create(spec)


def test_the_population_is_frozen_at_the_first_release(sampled_world):
    S.release("hmatch", 2)
    P.panel_path(
        "hmatch", root=sampled_world.root
    ).unlink()  # a changed panel does not change the population
    assert S.build_spec("hmatch", 3)["sampler"]["N_windows"] == 7
    path = (
        sampled_world.root / "hmatch" / "split_video_broadcast_frames" / "segments.json"
    )
    path.write_text(path.read_text() + " ")
    with pytest.raises(W.TrackWindowError, match="frozen"):
        S.build_spec("hmatch", 3)


def test_a_later_ball_panel_cannot_take_released_frames(sampled_world):
    S.release("hmatch", 1)
    w = W.read_doc(W.doc_path("hmatch"))["windows"][0]
    doc = {**panel_doc(w["clip"], [w["frame_start"]]), "panel_version": "ball-eval-v2"}
    with pytest.raises(P.PanelError, match="already in a track window"):
        P.write_panel(doc, root=sampled_world.root)


def track_payloads(items: dict) -> list[dict]:
    return [
        p["track"] for i in items.values() if "track" in (p := json.loads(i.payload))
    ]


def test_growth_reaches_ingest_and_scoring(sampled_world):
    w = sampled_world
    S.release("hmatch", 2)
    label(W.read_doc(W.doc_path("hmatch")))
    _, items = ingest_items(w)
    assert {p["n_windows"] for p in track_payloads(items)} == {2}
    assert [p["pi_window"] for p in track_payloads(items)] == pytest.approx(
        [2 / 7] * len(track_payloads(items))
    )
    v1 = snap.bump("tracking", w.db, w.ds_root)
    dv1 = snap.load_version("tracking", None, w.ds_root)
    assert len(te.track_data(dv1).matches["hmatch"]) == 2

    S.release("hmatch", 4)
    _, items = ingest_items(w)
    assert {p["n_windows"] for p in track_payloads(items)} == {4}
    pis = [p["pi_window"] for p in track_payloads(items)]  # the old items too
    assert pis == pytest.approx([4 / 7] * len(pis))
    snap.bump("tracking", w.db, w.ds_root)
    dv2 = snap.load_version("tracking", None, w.ds_root)
    assert dv2.version > dv1.version and v1 is not None
    # until the added windows are labelled the match is not a sample of size 4
    assert te.track_data(dv2).incomplete == {"hmatch": (2, 4)}
    adapter = te.TrackAdapter()
    cohort = adapter.data(
        dv2, dv1.version
    )  # the pilot, with the weights it was drawn with
    assert [x.pi for x in cohort.matches["hmatch"]] == pytest.approx([2 / 7] * 2)

    label(W.read_doc(W.doc_path("hmatch")))
    ingest_items(w)
    snap.bump("tracking", w.db, w.ds_root)
    dv3 = snap.load_version("tracking", None, w.ds_root)
    assert [x.pi for x in adapter.data(dv3).matches["hmatch"]] == pytest.approx(
        [4 / 7] * 4
    )
    assert [
        x.pi for x in adapter.data(dv3, dv1.version).matches["hmatch"]
    ] == pytest.approx([2 / 7] * 2)


def run_export(w, tmp_path, name: str) -> tuple[dict, dict[str, set[str]]]:
    (tmp_path / "no-eval").mkdir(exist_ok=True)
    out = tmp_path / name
    store = FeatureStore.open(w.db)
    try:
        manifest = export.export(
            store, out_dir=out, video_dir=W.clips_dir(), eval_dir=tmp_path / "no-eval", extra_exclude=set(),
            tag=name, classes=["player"], heldout_as_test=True,
        )  # fmt: skip
    finally:
        store.close()
    files = {d.name: {p.stem for p in d.iterdir()} for d in (out / "images").iterdir()}
    return manifest, files


def test_heldout_as_test_never_puts_track_window_frames_into_training(
    sampled_world, tmp_path
):
    w = sampled_world
    S.release("hmatch", 2)
    doc = W.read_doc(W.doc_path("hmatch"))
    label(doc)
    for win in doc[
        "windows"
    ]:  # make the frames complete for BOTH groups, so nothing else keeps them out
        path = W.marks_dir() / f"{win['clip']}.jsonl"
        with path.open("a") as f:
            f.writelines(
                json.dumps(skip(i, "no_ball")) + "\n" for i in W.frames_of(win)
            )
    ingest_items(w)
    sampled = {
        f"{win['clip']}_{i:06d}" for win in doc["windows"] for i in W.frames_of(win)
    }

    _, files = run_export(w, tmp_path, "a")
    assert sampled <= files["test"]
    assert not sampled & (files["train"] | files["val"])

    # the registers stop calling the match held out (a hand edit): the sampled frames still never train
    reg = w.root / "match_splits.json"
    matches = json.loads(reg.read_text())
    matches["hmatch"]["split"] = "train"
    reg.write_text(json.dumps(matches))
    clips = w.root / "clip_splits.json"
    doc_c = json.loads(clips.read_text())
    doc_c["clips"].update({c: {"split": "train"} for c in CLIPS})
    clips.write_text(json.dumps(doc_c))
    splits.clear_cache()
    assert splits.split_of_name(CLIPS[0]) == splits.TRAIN
    manifest, files = run_export(w, tmp_path, "b")
    assert not sampled & set().union(*files.values())
    assert manifest["frames"]["skipped_by_reason"]["eval_sampled"] == len(sampled)


def test_cli_output_that_the_jobs_flow_reads(sampled_world, capsys, tmp_path):
    def rows(main, *args) -> tuple[int, dict]:
        rc = main(list(args))
        return rc, json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    rc, st = rows(S.main, "status")
    assert rc == 0 and st["new_matches"] == ["hmatch"] and st["pending"] == 0
    assert (
        S.main(
            [
                "plan",
                "--match",
                "hmatch",
                "--n",
                "2",
                "--out",
                str(tmp_path / "spec.json"),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert len(json.loads((tmp_path / "spec.json").read_text())["windows"]) == 2
    assert not W.doc_path("hmatch").exists()
    rc, out = rows(
        S.main, "release", "--match", "hmatch", "--n", "2", "--max-pending", "1"
    )
    assert (rc, out["status"]) == (3, "over_cap")
    rc, out = rows(S.main, "release", "--match", "hmatch", "--n", "2")
    assert (rc, out["status"]) == (0, "released")
    rc, out = rows(S.main, "release", "--match", "tmatch", "--n", "1")
    assert (rc, out["status"]) == (1, "error")
    assert W.main(["job", "--match", "hmatch", "--dry-run"]) == 0
    assert (
        json.loads(capsys.readouterr().out)["key"] == "track-label/track-eval-v1/hmatch"
    )


def test_only_unfilled_prefill_leaves_earlier_proposals_alone(sampled_world):
    S.release("hmatch", 1)
    clips = {w["clip"] for w in S.build_spec("hmatch", 7)["windows"]}
    dets = sampled_world.root / "dets"
    rows = [(f, "player", (0.1, 0.2, 0.05, 0.2), 0.9) for f in range(400)]
    for clip in clips:
        ClipDetections.from_rows(clip, (64, 36), [], rows, range(400)).save(
            dets / f"{clip}.npz"
        )
    first = W.prefill("hmatch", dets=dets, only_unfilled=True)
    S.release("hmatch", 3)
    second = W.prefill("hmatch", dets=dets, only_unfilled=True)
    assert len(first["filled"]) == 1 and not set(first["filled"]) & set(
        second["filled"]
    )
    # of the two new windows one sits at position 1 of the sample: the blind one
    assert len(second["filled"]) == 1 and len(second["blind"]) == 1
    assert S.status()["matches"]["hmatch"]["unfilled"] == []
