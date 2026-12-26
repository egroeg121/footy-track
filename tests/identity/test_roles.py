from footy_track.identity import roles as R


def test_gap_cuts_need_enough_missing_frames():
    assert R.gap_cuts([0, 1, 13, 14]) == []  # 11 missing
    assert R.gap_cuts([0, 1, 14, 15]) == [14]


def test_class_cuts_ignore_flicker_and_keep_sustained_changes():
    frames = list(range(100, 160))
    flicker = ["player"] * 30 + ["referee"] * 3 + ["player"] * 27
    assert R.class_cuts(frames, flicker, min_run=10) == []
    change = ["player"] * 30 + ["referee"] * 30
    assert R.class_cuts(frames, change, min_run=10) == [130]
    noisy = ["player"] * 30 + ["referee"] * 14 + ["player"] * 2 + ["referee"] * 14
    assert R.class_cuts(frames, noisy, min_run=10) == [130]


def test_merge_cuts_and_segment_ids():
    assert R.merge_cuts([50], [55, 100]) == [50, 100]
    assert R.segment_ids([0, 5, 6, 9], [6]).tolist() == [0, 0, 1, 1]
