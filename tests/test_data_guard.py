"""The guard that keeps tests off real data (``tests/data_guard.py``). Every probe here is harmless even if the
guard were broken: it targets a throw-away "protected" dir, or fails anyway on an existing directory."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from footy_track import match_splits, splits
from footy_track.labeller import datasets
from tests import data_guard


@pytest.fixture
def protected(tmp_path):
    root = tmp_path / "real"
    root.mkdir()
    (root / "marks.jsonl").write_text("kept\n")
    data_guard.protect(root)
    yield root
    data_guard.unprotect(root)
    data_guard.violations.clear()  # these were on purpose


def test_every_write_shape_is_refused_and_reads_are_not(protected, tmp_path):
    f = protected / "marks.jsonl"
    other = tmp_path / "other"
    other.write_text("x")
    link = tmp_path / "link"
    link.symlink_to(protected)
    for op in (
        lambda: f.write_text("lost"),
        lambda: f.open("a"),
        lambda: (link / "new.jsonl").write_text("x"),  # through a symlink
        lambda: os.open(protected / "new", os.O_CREAT | os.O_WRONLY),
        lambda: (protected / "sub").mkdir(),
        lambda: f.unlink(),
        lambda: os.replace(other, f),
        lambda: os.replace(f, tmp_path / "moved"),
        lambda: os.link(f, tmp_path / "hard"),
        lambda: (protected / "ln").symlink_to(other),
    ):
        with pytest.raises(PermissionError, match="test data guard"):
            op()
    assert f.read_text() == "kept\n" and sorted(
        p.name for p in protected.iterdir()
    ) == ["marks.jsonl"]
    link.unlink()  # removing a link that points into the root is not a write under it


def test_a_write_on_another_thread_is_recorded(protected):
    seen = len(data_guard.violations)

    def late_flush() -> None:
        with pytest.raises(PermissionError):
            (protected / "marks.jsonl").write_text("lost")

    t = threading.Thread(target=late_flush)
    t.start()
    t.join()
    assert len(data_guard.violations) == seen + 1


def test_a_variable_removed_by_hand_is_redirected_again(monkeypatch):
    monkeypatch.delenv("FOOTY_FEATURE_STORE")
    data_guard.redirect_missing()
    assert Path(os.environ["FOOTY_FEATURE_STORE"]).is_relative_to(data_guard.SANDBOX)


@pytest.mark.parametrize("root", ["/mnt/storage/footy_data", "/mnt/storage/models"])
def test_the_real_roots_are_protected(root):
    assert data_guard.is_protected(os.path.realpath(root) + "/anything")
    if Path(root).is_dir():  # mkdir of an existing directory changes nothing either way
        with pytest.raises(PermissionError, match="test data guard"):
            os.mkdir(root)
        data_guard.violations.clear()


def test_without_any_per_test_override_every_location_is_in_the_sandbox(monkeypatch):
    """What a thread that outlives its test sees once ``monkeypatch`` is undone."""
    monkeypatch.delenv("FOOTY_LABELLER_DATASETS", raising=False)
    monkeypatch.undo()
    data_guard.redirect_missing()  # as at the start of every test
    for var in data_guard.REDIRECTED:
        assert Path(os.environ[var]).is_relative_to(data_guard.SANDBOX), var
    assert splits.data_root().is_relative_to(data_guard.SANDBOX)
    assert match_splits.register_path().is_relative_to(data_guard.SANDBOX)
    assert datasets.get("calib").marks_dir.is_relative_to(data_guard.SANDBOX)
