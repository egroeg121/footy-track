"""Inference runs in shared storage: export -> publish -> register -> join with a ground-truth row."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from footy_track import match_splits as ms
from footy_track import splits
from footy_track.feature_store import inference_store, ingest_all
from footy_track.feature_store.store import FeatureStore

MATCH = "arsenal_nottinghamforest"
BOX = {"x": 0.1, "y": 0.2, "w": 0.01, "h": 0.05}
CENTRE = {"x": 0.105, "y": 0.225}


@pytest.fixture(autouse=True)
def registers(tmp_path, monkeypatch):
    path = tmp_path / "match_splits.json"
    path.write_text(
        json.dumps(
            {
                MATCH: {"split": "heldout", "aliases": []},
                "arsenal_mancity": {"split": "train", "aliases": ["mancity"]},
            }
        )
    )
    monkeypatch.setenv("FOOTY_MATCH_SPLITS", str(path))
    monkeypatch.setenv("FOOTY_MATCH_SPLITS_ALLOW_SEED", "1")  # no clip register
    splits.clear_cache()
    yield
    splits.clear_cache()


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _clip_outputs(out: Path, *, calibrated: bool = True) -> None:
    _jsonl(
        out / "detections.jsonl",
        [
            {
                "frame_index": f,
                "bbox": BOX,
                "center": CENTRE,
                "tags": ["player", "rtdetr"],
                "confidence": 0.9,
                "model_id": "rtdetr_v11",
                "run_id": "rtdetr_v11__x",
                "reviewed": False,
            }
            for f in (0, 1, 1)
        ],
    )
    _jsonl(
        out / "tracklets.jsonl",
        [
            {
                "frame_index": 0,
                "track_id": 1,
                "tags": ["player", "lap"],
                "bbox": BOX,
                "confidence": 0.9,
                "is_interpolated": False,
            }
        ],
    )
    _jsonl(
        out / "ball_track.jsonl",
        [
            {
                "frame_index": 0,
                "track_id": None,
                "source": "none",
                "bbox": None,
                "center": None,
                "confidence": None,
            },
            {
                "frame_index": 1,
                "track_id": 2,
                "source": "detection",
                "bbox": BOX,
                "center": CENTRE,
                "confidence": 0.8,
            },
        ],
    )
    if calibrated:
        _jsonl(
            out / "calibration_frames.jsonl",
            [{"frame_index": 0, "state": "accepted", "q": 0.6, "H": [1.0] * 9}],
        )
        _jsonl(
            out / "pitch_positions.jsonl",
            [
                {
                    "frame_index": 0,
                    "t_s": 0.0,
                    "cal": "accepted",
                    "q": 0.6,
                    "ball": None,
                    "objects": [
                        {"id": 1, "kind": "player", "x": 3.0, "y": 4.0, "team": "A"}
                    ],
                }
            ],
        )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "model_id": "rtdetr_v11",
                "git_sha": "abc",
                "checkpoint": "best.pt",
                "config": {"imgsz": 1280},
            }
        )
    )


def _job(
    tmp_path: Path,
    job_id: str = "0123456789ab",
    *,
    precut: bool = True,
    start: float = 352.56,
) -> Path:
    job_dir = tmp_path / "web" / job_id
    source = (
        {"kind": "heldout", "key": MATCH, "input_kind": "clips"}
        if precut
        else {"kind": "upload"}
    )
    clip = {
        "id": "c000",
        "status": "done",
        "start_s": start,
        "end_s": 363.76,
        "frame_count": 280,
    }
    job = {
        "id": job_id,
        "name": MATCH if precut else "holiday.mp4",
        "status": "done",
        "created": 1.8e9,
        "options": {"max_frames": None},
        "clips": [clip],
        "provenance": {
            "source": source,
            "code_version": "f" * 40,
            "weights_id": "best.pt:1:2",
        },
    }
    if precut:
        job["precut"] = {"count": 1}
    _clip_outputs(job_dir / "out" / "c000")
    (job_dir / "job.json").write_text(json.dumps(job))
    return job_dir


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    seg = tmp_path / "data" / MATCH / "split_video_broadcast_frames" / "segments.json"
    seg.parent.mkdir(parents=True)
    seg.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "file": f"{MATCH}_seg001.mp4",
                        "start_s": 352.56,
                        "end_s": 363.76,
                        "frame_count": 280,
                    }
                ]
            }
        )
    )
    return tmp_path / "data"


def _gt_row(store: FeatureStore) -> None:
    store._conn.execute(  # noqa: SLF001
        "INSERT INTO detection (game_id, frame_index, detection_id, source, run_id, label, bbox_x, bbox_y, "
        f"bbox_w, bbox_h) VALUES ('{MATCH}_seg001', 1, 0, 'hand_label', 'gt', 'player', .1, .2, .01, .05)"
    )


def test_end_to_end_job_joins_to_ground_truth(tmp_path, data_root):
    job_dir = _job(tmp_path)
    before = sorted(p.name for p in job_dir.rglob("*"))
    db = tmp_path / "store" / "feature_store.duckdb"
    dest = str(db.parent / "inference")
    with FeatureStore.open(db) as store:
        _gt_row(store)
        fp = ingest_all.fingerprint(store)

    assert inference_store.publish_job(job_dir, dest, data_root=data_root)
    assert not inference_store.publish_job(
        job_dir, dest, data_root=data_root
    )  # idempotent
    assert sorted(p.name for p in job_dir.rglob("*")) == before  # the job is only read
    assert not list((db.parent / "inference" / inference_store.STAGING).iterdir())

    assert inference_store.main(["register", "--db", str(db)]) == 0
    with FeatureStore.open(db) as store:
        con = store._conn  # noqa: SLF001
        joined = con.execute(
            "SELECT d.game_id, d.frame_index, i.split, i.match_key FROM detection d "
            "JOIN inference_detection i USING (game_id, frame_index)"
        ).fetchall()
        assert joined == [(f"{MATCH}_seg001", 1, "eval_heldout_match", MATCH)] * 2
        run = con.execute(
            "SELECT match_key, split, source, model_id, weights, code_version, config FROM inference_run"
        ).fetchone()
        assert run[:6] == (
            MATCH,
            "eval_heldout_match",
            "web_job",
            "rtdetr_v11",
            "best.pt:1:2",
            "f" * 40,
        )
        assert json.loads(run[6])["pipeline"] == {"imgsz": 1280}
        counts = {
            table: con.execute(f"SELECT count(*) FROM {view}").fetchone()[0]
            for table, view in inference_store.VIEWS.items()
            if table != "match_calibration"
        }
        assert counts == {
            "detections": 3,
            "tracklets": 1,
            "ball_track": 2,
            "calibration_frames": 1,
            "pitch_positions": 1,
        }
        assert con.execute(
            "SELECT objects[1].team FROM inference_pitch_position"
        ).fetchone() == ("A",)
        assert ingest_all.fingerprint(store) == fp


def test_ingest_all_registers_published_runs_and_keeps_duplicates(tmp_path, data_root):
    db = tmp_path / "store" / "feature_store.duckdb"
    for job_id in ("0123456789ab", "ba9876543210"):
        inference_store.publish_job(
            _job(tmp_path, job_id), str(db.parent / "inference"), data_root=data_root
        )
    empty = ingest_all.run(
        tmp_path / "other" / "feature_store.duckdb", data_root=data_root
    )
    rep = ingest_all.run(db, data_root=data_root)
    assert (rep.inference_runs, rep.warnings) == (2, [])
    assert rep.fingerprint_after == empty.fingerprint_after  # label content untouched
    assert ingest_all.run(db, data_root=data_root).inference_runs == 2  # idempotent


def test_a_broken_run_is_reported_and_the_others_still_register(tmp_path, data_root):
    dest = tmp_path / "store" / "inference"
    for job_id in ("0123456789ab", "ba9876543210"):
        inference_store.publish_job(
            _job(tmp_path, job_id), str(dest), data_root=data_root
        )
    (dest / "web_ba9876543210" / "detections.parquet").write_bytes(b"not parquet")
    with FeatureStore.open(tmp_path / "store" / "feature_store.duckdb") as store:
        n, warnings = inference_store.register(store, dest)
        assert n == 1
        assert "web_ba9876543210" in warnings[0]
        count = store._conn.execute(
            "SELECT count(*) FROM inference_detection"
        ).fetchone()  # noqa: SLF001
        assert count == (3,)


def test_bad_run_directories_are_skipped_not_fatal(tmp_path, data_root):
    db = tmp_path / "store" / "feature_store.duckdb"
    dest = db.parent / "inference"
    inference_store.publish_job(_job(tmp_path), str(dest), data_root=data_root)
    good = dest / "web_0123456789ab"
    shutil.copytree(good, dest / "web_0123456789ab copy")  # duplicate run id
    for name, change in (
        ("odd_table", {"tables": {"mystery": 1}}),
        (
            "dup_clip",
            {"clips": json.loads((good / "manifest.json").read_text())["clips"] * 2},
        ),
        ("no_model", {"model_id": None}),
    ):
        shutil.copytree(good, dest / name)
        manifest = (
            json.loads((good / "manifest.json").read_text()) | {"run_id": name} | change
        )
        (dest / name / "manifest.json").write_text(json.dumps(manifest))
    (dest / "odd_table" / "mystery.parquet").write_bytes(
        (good / "tracklets.parquet").read_bytes()
    )

    rep = ingest_all.run(db, data_root=data_root)
    assert rep.inference_runs == 1
    skipped = sorted(
        w.split(" not registered")[0].removeprefix("inference run ")
        for w in rep.warnings
    )
    assert skipped == ["dup_clip", "no_model", "odd_table", "web_0123456789ab copy"]


def test_no_register_error_can_fail_ingest_all(tmp_path, data_root, monkeypatch):
    def boom(*_args):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(inference_store, "register", boom)
    rep = ingest_all.run(
        tmp_path / "store" / "feature_store.duckdb", data_root=data_root
    )
    assert rep.warnings == ["inference runs not registered: disk on fire"]


def test_unmapped_heldout_clip_fails_and_leaves_nothing(tmp_path, data_root):
    dest = tmp_path / "inference"
    with pytest.raises(inference_store.ExportError, match="matches no segment"):
        inference_store.publish_job(
            _job(tmp_path, start=1.0), str(dest), data_root=data_root
        )
    assert not dest.exists()


def test_uploaded_video_has_job_scoped_identity_and_unknown_split(tmp_path):
    out = inference_store.export_job(
        _job(tmp_path, precut=False), tmp_path / "x", data_root=tmp_path
    )
    m = json.loads((out / "manifest.json").read_text())
    assert (m["match_key"], m["split"], m["clips"][0]["game_id"]) == (
        None,
        "unknown",
        "0123456789ab_c000",
    )


def test_unknown_field_is_not_silently_dropped(tmp_path, data_root):
    job_dir = _job(tmp_path)
    _jsonl(
        job_dir / "out" / "c000" / "tracklets.jsonl",
        [{"frame_index": 0, "new_field": 1}],
    )
    with pytest.raises(inference_store.ExportError, match="new_field"):
        inference_store.export_job(job_dir, tmp_path / "x", data_root=data_root)


def test_batch_run_takes_only_its_match(tmp_path):
    labels, tracklets = tmp_path / "machine_labels", tmp_path / "tracklets"
    for stem in ("arsenal_mancity_20250925_seg000", f"{MATCH}_seg000"):
        _clip_outputs(tmp_path / "src" / stem, calibrated=False)
        for folder, name in ((labels, "detections"), (tracklets, "tracklets")):
            folder.mkdir(exist_ok=True)
            (folder / f"{stem}.jsonl").write_text(
                (tmp_path / "src" / stem / f"{name}.jsonl").read_text()
            )
    (labels / "_manifest.json").write_text(
        json.dumps(
            {
                "run_id": "rtdetr__1",
                "model_id": "rtdetr",
                "model_sha256_16": "aa",
                "imgsz": 1280,
                "started": "2026-08-28T21:29:38",
                "clips": {"arsenal_mancity_20250925_seg000": {}},
            }
        )
    )
    cal = tmp_path / "arsenal_mancity.parquet"
    pq.write_table(
        pa.table(
            {
                "frame": [500, 501],
                "segment": [0, 0],
                "local_frame": [0, 1],
                "source": ["main", "main"],
                "calibrated": [True, False],
            }
        ),
        cal,
    )
    cal.with_suffix(".manifest.json").write_text(
        json.dumps(
            {
                "version": "ptz_v3",
                "version_id": "ptz_v3+1",
                "code_shas": {"main": ["7d0"]},
                "segments": [
                    {
                        "segment": 0,
                        "file": "arsenal_mancity_20250925_seg000.mp4",
                        "frame_count": 2,
                    }
                ],
            }
        )
    )
    dest = tmp_path / "store" / "inference"
    sources = {
        "match_key": "arsenal_mancity",
        "labels": labels,
        "tracklets": tracklets,
        "calibration": cal,
    }
    assert inference_store.publish_batch(str(dest), **sources)
    assert not inference_store.publish_batch(str(dest), **sources)
    first = inference_store.batch_run_id(**sources)
    for changed in (
        tracklets / "arsenal_mancity_20250925_seg000.jsonl",
        cal,
    ):  # re-track, re-solve
        before, original = inference_store.batch_run_id(**sources), changed.read_bytes()
        if changed == cal:
            pq.write_table(pq.read_table(cal).slice(0, 1), cal)
        else:
            changed.write_bytes(original * 2)
        assert inference_store.batch_run_id(**sources) != before
        changed.write_bytes(original)
    assert inference_store.batch_run_id(**sources) == first
    other = tracklets / f"{MATCH}_seg000.jsonl"  # another match's files do not count
    other.write_bytes(other.read_bytes() * 2)
    assert inference_store.batch_run_id(**sources) == first
    with FeatureStore.open(tmp_path / "store" / "feature_store.duckdb") as store:
        assert inference_store.register(store, dest) == (1, [])
        con = store._conn  # noqa: SLF001
        assert con.execute(
            "SELECT DISTINCT game_id, split FROM inference_detection"
        ).fetchall() == [
            (
                "arsenal_mancity_seg000",
                splits.split_of("arsenal_mancity", "arsenal_mancity_seg000"),
            )
        ]
        assert con.execute("SELECT count(*) FROM inference_tracklet").fetchone()[0] == 1
        assert con.execute(
            "SELECT frame_index, match_frame, solver_pass FROM inference_match_calibration ORDER BY 1"
        ).fetchall() == [(0, 500, "main"), (1, 501, "main")]
        assert con.execute(
            "SELECT source, code_version FROM inference_run"
        ).fetchone() == (
            "batch",
            "unrecorded; calibration 7d0",
        )
    assert ms.split_for_match("arsenal_mancity") == "train"
