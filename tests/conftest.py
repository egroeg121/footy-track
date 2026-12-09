"""Pytest fixtures for object detector tests.

Provides repository root, sample image path, and detector instances. Skips
cleanly if the sample image or optional `transformers` dependency is missing.
"""

import contextlib
import random
import shutil
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

# first: redirects every data location and blocks writes to real data, before any footy_track import reads them
from tests import data_guard  # isort: skip

from footy_track.constants import ROBOFLOW_BROADCAST_PROJECT_TEST_PROJECT
from footy_track.scripts import extract_frames

_LABELLER_ENV = (
    "FOOTY_CLIPS_DIR",
    "FOOTY_GT_MARKS_DIR",
    "FOOTY_BALL_CANDIDATES_DIR",
    "FOOTY_BALL_CHECK_LIST",
    "FOOTY_CALIB_EXTRA_CLIPS_DIRS",
)


@pytest.fixture(autouse=True)
def _data_guard(monkeypatch):
    """No debounced sidecar flush outlives its test, and a refused write to real data fails the test.

    Depending on ``monkeypatch`` makes this teardown run BEFORE the test's env and path overrides are undone."""
    data_guard.redirect_missing()
    seen = len(data_guard.violations)
    yield
    for t in threading.enumerate():
        if isinstance(t, threading.Timer) and getattr(t.function, "__name__", "") == "_do_flush":
            t.cancel()
            t.join(timeout=5)
    if new := data_guard.violations[seen:]:
        pytest.fail(f"test wrote (was refused) under a real data root: {new}")


@pytest.fixture(autouse=True)
def _match_splits_seed(monkeypatch):
    """Tests use the built-in split seed when no register file exists (prod fails closed)."""
    monkeypatch.setenv("FOOTY_MATCH_SPLITS_ALLOW_SEED", "1")


@pytest.fixture(autouse=True)
def _isolated_labeller_datasets(tmp_path, monkeypatch):
    """No test may read the real dataset registry or the shell's FOOTY_* dirs.

    The registry path points at a missing tmp file (-> the single legacy
    ``calib`` dataset, built from the env vars the test itself sets).
    """
    monkeypatch.setenv(
        "FOOTY_LABELLER_DATASETS", str(tmp_path / "no-such-registry.json")
    )
    monkeypatch.setenv("FOOTY_LABELLING_JOBS_DIR", str(tmp_path / "labelling_jobs"))
    monkeypatch.setenv(
        "FOOTY_BALLCHECK_RENDERS_DIR", str(tmp_path / "ballcheck_renders")
    )
    monkeypatch.setenv("FOOTY_BALLCHECK_MIN_FREE_GB", "0")
    monkeypatch.setenv("FOOTY_JOBS_GC_INTERVAL_S", "0")
    for var in _LABELLER_ENV:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def video_path(repo_root: Path) -> Path:
    """Fixture for the video file path."""
    path = (
        repo_root / "tests" / "data" / "video" / "arsenal_mancity_20250925_part192.mp4"
    )
    if not path.exists():
        pytest.skip(f"Video file not found at {path}")
    return path


@pytest.fixture(scope="session")
def frames_path(repo_root: Path) -> Path:
    """Fixture for the frames directory path."""
    path = repo_root / "tests/data/tmp_extracted_frames"
    if not path.exists():
        pytest.skip(f"Frames directory not found at {path}")
    return path


@pytest.fixture(scope="session", autouse=True)
def extracted_frames(repo_root: Path) -> list[Path]:
    """Pre-extract video frames if the source video exists; no-op otherwise."""
    video = (
        repo_root / "tests" / "data" / "video" / "arsenal_mancity_20250925_part192.mp4"
    )
    frames_dir = repo_root / "tests/data/tmp_extracted_frames"

    if not video.exists():
        return []

    if frames_dir.exists() and any(frames_dir.iterdir()):
        return list(frames_dir.glob("*.png"))

    # Several pytest-xdist workers can reach this point at once. Extract into a
    # private directory and rename it into place, so no worker ever sees a
    # half-filled frames directory (which gave 29 instead of 30 frames).
    tmp_dir = Path(tempfile.mkdtemp(prefix="frames_", dir=frames_dir.parent))
    try:
        extract_frames.extract_frames(
            input_path=video,
            output_dir=tmp_dir,
            fps=1,
            img_format="png",
            quality=None,
            start=None,
            duration=None,
            width=None,
            height=None,
            prefix=None,
            start_number=0,
            keyframes_only=False,
            extra_ffmpeg_args=[],
        )
        # If another worker won the race, use its directory.
        with contextlib.suppress(OSError):
            tmp_dir.rename(frames_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return list(frames_dir.glob("*.png"))


@pytest.fixture(scope="session", autouse=True)
def random_seed():
    """Fixture to set a fixed random seed for tests."""
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


@pytest.fixture
def roboflow_test_project_name() -> str:
    """Returns the name of the test roboflow broadcast project."""
    return ROBOFLOW_BROADCAST_PROJECT_TEST_PROJECT
