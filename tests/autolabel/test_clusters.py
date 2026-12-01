"""Box clustering geometry (autolabel.clusters)."""

from __future__ import annotations

from footy_track.autolabel import clusters as cl


def _person(x, y=0.5, w=0.05, h=0.15):
    return (x, y, w, h)


def test_overlapping_boxes_form_one_cluster_isolated_stay_apart():
    boxes = [_person(0.10), _person(0.12), _person(0.80)]
    groups = {c.indices for c in cl.cluster_boxes(boxes)}
    assert groups == {(0, 1), (2,)}
