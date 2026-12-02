"""Shared helpers for the calibration review judge experiment (read-only on footy_data).

Imports the labeller's own frame loading + projection code (not the live server). The labeller package
__init__ pulls in torch, so a stub package object is installed first (same submodules, no heavy import).
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import types
from pathlib import Path

SCRATCH = Path("/mnt/storage/footy_data/scratch/calib_judge")
ROOTS = {
    "ball_gt_marks": ("calib", Path("/mnt/storage/footy_data/ball_gt_marks")),
    "ball_gt_marks_calib_eval": ("calib_eval", Path("/mnt/storage/footy_data/ball_gt_marks_calib_eval")),
}


def _stub_labeller():
    import footy_track

    if "footy_track.labeller" not in sys.modules:
        pkg = types.ModuleType("footy_track.labeller")
        pkg.__path__ = [str(pathlib.Path(footy_track.__path__[0]) / "labeller")]
        sys.modules["footy_track.labeller"] = pkg


def match_of(clip: str) -> str:
    return re.sub(r"_(seg|part)\d+$", "", clip)


def iter_records():
    """Every proposal frame in both stores: dict(ds_root, dataset, clip, run_id, idx, rec)."""
    for root, (ds, d) in ROOTS.items():
        for f in sorted((d / "calibration_proposals").glob("*.json")):
            j = json.loads(f.read_text())
            for rid, run in j["runs"].items():
                for k, fr in run["frames"].items():
                    yield dict(root=root, dataset=ds, clip=j["clip"], run_id=rid, idx=int(k), rec=fr,
                               source=run.get("source"))


def rid_key(r) -> str:
    return f"{r['root']}|{r['clip']}|{r['run_id']}|{r['idx']}"


def fname(r) -> str:
    return re.sub(r"[^A-Za-z0-9_.@-]", "_", f"{r['root'][-4:]}__{r['clip']}__{r['run_id']}__{r['idx']}")
