"""Cut one tracklet into segments, so a role is decided once per segment instead of once per frame.

Inputs are plain arrays. Frames are clip frame indices, sorted. A *cut* is the first frame of a new segment.
The other rules tried on top of these cuts (detector vote, PRTReID, linesman) are not shipped; they live with their
measurements in ``reports/tracklet_roles/``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def gap_cuts(frames: Sequence[int], min_gap: int = 12) -> list[int]:
    """Cut where at least ``min_gap`` frames have no detection."""
    return [
        int(b)
        for a, b in zip(frames[:-1], frames[1:], strict=False)
        if b - a - 1 >= min_gap
    ]


def _runs(labels: Sequence[str]) -> list[list]:
    runs: list[list] = []
    for i, label in enumerate(labels):
        if runs and runs[-1][0] == label:
            runs[-1][2] += 1
        else:
            runs.append([label, i, 1])  # label, first index, length
    return runs


def class_cuts(
    frames: Sequence[int], classes: Sequence[str], min_run: int = 15
) -> list[int]:
    """Cut where the class changes and stays changed.

    Runs shorter than ``min_run`` detections are flicker: the shortest is repeatedly given to the
    longer of its neighbours, and whatever class changes remain are cuts.
    """
    runs = _runs(classes)
    while len(runs) > 1:
        i = min(range(len(runs)), key=lambda k: runs[k][2])
        if runs[i][2] >= min_run:
            break
        neighbours = [k for k in (i - 1, i + 1) if 0 <= k < len(runs)]
        runs[i][0] = runs[max(neighbours, key=lambda k: runs[k][2])][0]
        merged: list[list] = []
        for label, start, length in runs:
            if merged and merged[-1][0] == label:
                merged[-1][2] += length
            else:
                merged.append([label, start, length])
        runs = merged
    return [int(frames[start]) for _, start, _ in runs[1:]]


def merge_cuts(*cut_lists: Sequence[int], min_separation: int = 15) -> list[int]:
    """Union of cuts; a cut close to one from an earlier list is the same event."""
    out: list[int] = []
    for cuts in cut_lists:
        for c in cuts:
            if all(abs(c - k) >= min_separation for k in out):
                out.append(int(c))
    return sorted(out)


def segment_ids(frames: Sequence[int], cuts: Sequence[int]) -> np.ndarray:
    """Segment number of every frame."""
    return np.searchsorted(np.asarray(sorted(cuts)), np.asarray(frames), side="right")
