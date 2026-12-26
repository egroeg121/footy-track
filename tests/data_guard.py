"""Tests can never write under a real data root.

Importing this module (``tests/conftest.py`` does, before any ``footy_track`` import) does two things for the whole
process, so both still hold after a test's ``monkeypatch`` is undone and in background threads:

1. every data-location variable points into a throw-away directory (or is removed, where the code then derives it
   from ``FOOTY_DATA``), and the labeller URL points at a closed port;
2. an audit hook refuses (``PermissionError``) any Python-level write, create, rename or delete under a real data
   root, whatever path the code computed. Refusals are recorded; a test that caused one fails
   (``conftest._data_guard``) even when the error was swallowed or raised on another thread.

Native libraries (DuckDB, OpenCV) bypass audit hooks; for them only (1) applies.
"""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

SANDBOX = Path(tempfile.mkdtemp(prefix="footy-test-data-"))

#: variable -> path inside the sandbox
REDIRECTED = {
    "FOOTY_DATA": "data",
    "FOOTY_DATA_DIR": "data",
    "FOOTY_DATA_ROOT": "data",
    "FOOTY_GT_MARKS_DIR": "data/ball_gt_marks",
    "FOOTY_CLIPS_DIR": "data/clips",
    "FOOTY_BALL_CANDIDATES_DIR": "data/ball_candidates",
    "FOOTY_MACHINE_LABELS_DIR": "data/machine_labels",
    "FOOTY_MATCH_SPLITS": "data/match_splits.json",
    "FOOTY_LABELLER_DATASETS": "data/labeller_datasets.json",
    "FOOTY_LABELLING_JOBS_DIR": "data/labelling_jobs",
    "FOOTY_TASKS_FILE": "data/labelling_tasks.json",
    "FOOTY_FEATURE_STORE": "data/feature_store/feature_store.duckdb",
    "FOOTY_BALLCHECK_RENDERS_DIR": "data/ballcheck_renders",
    "FOOTY_BALL_AUTO_ROOT": "data/ball_auto",
    "FOOTY_BALL_SCORER_ROOT": "models/ball_scorer",
    "FOOTY_CALIBRATION_ROOT": "data/calibration",
    "FOOTY_AUTOLABEL_DIR": "data/autolabel",
    "PTZ_TEMPORAL_DIR": "data/scratch/temporal",
}
#: derived from ``FOOTY_DATA`` when unset; a value inherited from the shell could point at real data
REMOVED = ("FOOTY_DATASETS_ROOT", "FOOTY_CLIP_SPLITS", "FOOTY_FULL_MATCHES_MANIFEST", "FOOTY_INFERENCE_PUBLISH_DEST", "FOOTY_BALL_CHECK_LIST",
           "FOOTY_CALIB_EXTRA_CLIPS_DIRS")  # fmt: skip

_DEFAULT_ROOTS = (
    "/mnt/storage/footy_data",
    "/mnt/storage/models",
    "~/footy/footy_data",
    "~/Library/Mobile Documents/com~apple~CloudDocs/footy_data",
)

_roots: list[str] = []
violations: list[str] = []


def protect(path: str | os.PathLike) -> None:
    root = os.path.realpath(os.path.expanduser(os.fspath(path)))
    if root not in _roots:
        _roots.append(root)


def unprotect(path: str | os.PathLike) -> None:
    root = os.path.realpath(os.path.expanduser(os.fspath(path)))
    if root in _roots:
        _roots.remove(root)


def is_protected(path: str) -> bool:
    return any(path == r or path.startswith(r + os.sep) for r in _roots)


def redirect_missing() -> None:
    """Put back any redirected variable something removed by hand (``os.environ.pop``): unset means live data."""
    for var, rel in REDIRECTED.items():
        os.environ.setdefault(var, str(SANDBOX / rel))


def _resolve(path: object, dir_fd: object, *, follow: bool) -> str | None:
    """The real path an operation touches. ``follow=False``: the name itself (rename / delete of a symlink)."""
    if isinstance(path, int) or path is None:
        return None
    text = os.fsdecode(path)
    if not os.path.isabs(text) and isinstance(dir_fd, int) and dir_fd >= 0:
        text = os.path.join(os.path.realpath(f"/proc/self/fd/{dir_fd}"), text)
    if follow:
        return os.path.realpath(text)
    text = os.path.abspath(text)
    return os.path.join(os.path.realpath(os.path.dirname(text)), os.path.basename(text))


_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND


def _targets(event: str, args: tuple) -> list[tuple[object, object, bool]]:  # noqa: PLR0911
    """``[(path, dir_fd, follow symlinks)]`` an audit event writes to."""
    if event == "open":
        path, mode, flags = args
        writes = (
            any(c in mode for c in "wax+")
            if isinstance(mode, str)
            else bool((flags or 0) & _WRITE_FLAGS)
        )
        return [(path, None, True)] if writes else []
    if event in ("os.mkdir", "os.chmod"):
        return [(args[0], args[2], event == "os.chmod")]
    if event in ("os.remove", "os.rmdir", "shutil.rmtree"):
        return [(args[0], args[1], False)]
    if event == "os.rename":
        return [(args[0], args[2], False), (args[1], args[3], False)]
    if event == "os.link":
        return [(args[0], args[2], True), (args[1], args[3], False)]
    if event == "os.symlink":
        return [(args[1], args[2], False)]
    if event in ("os.truncate", "os.utime", "os.chown"):
        return [(args[0], None, True)]
    return []


def _audit(event: str, args: tuple) -> None:
    for path, dir_fd, follow in _targets(event, args):
        real = _resolve(path, dir_fd, follow=follow)
        if real is not None and is_protected(real):
            violations.append(f"{event} {real}")
            raise PermissionError(
                f"test data guard: refusing {event} under a real data root: {real}"
            )


def _install() -> None:
    for root in _DEFAULT_ROOTS:
        protect(root)
    for var, rel in REDIRECTED.items():
        os.environ[var] = str(SANDBOX / rel)
    for var in REMOVED:
        os.environ.pop(var, None)
    os.environ["FOOTY_LABELLER_URL"] = (
        "http://127.0.0.1:9"  # discard port: no test can submit to a live labeller
    )
    (SANDBOX / "data").mkdir(parents=True, exist_ok=True)
    atexit.register(shutil.rmtree, SANDBOX, ignore_errors=True)
    sys.addaudithook(_audit)


_install()
