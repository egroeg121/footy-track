# Ball tracking evaluation

How well does the ball tracker follow the real ball? This page describes the
measurement (`footy_track.ball_eval.detection_replay` and
`scripts/ball_tracking_eval.py`), the ground truth it uses, and the first
results for the three detection-based trackers. It is the first scored ball
measurement of the tracker; it does **not** replace the detector evaluation in
T-10 (see [TODO](todo.md)), which scores the detector itself on the v11 test
split.

## What is measured

The tracker never sees pixels, only the ball candidates the detector produced
(confidence 0.1 or more, nothing filtered). So the measurement splits in two:

1. **`cache`** runs the detector once per clip, on a GPU, and writes every ball
   candidate per frame to `<clip>.jsonl` (one header line with the clip, frame
   size, weights, image size and confidence floor, then `{"f": frame, "c": [[x, y,
   w, h, conf], ...]}` per frame). Same weights and settings as the inference
   pipeline (the `rtdetr_1920_v11` checkpoint at image size 1280, confidence 0.1).
2. **`score`** replays any tracker over the cache on a CPU (about 7 seconds for
   26 clips and three trackers) and compares its output with the human ball
   marks. Change a tracker, rerun `score`; the detector is never rerun.

`review` is a third, proxy-only command for runs without ground truth: it counts
how many frames each tracker changes relative to the first one and how many of
its ball positions are in the stands (normalised y under 0.12).

```bash
python -m footy_track.scripts.ball_tracking_eval cache  --videos <clips> --gt <gt> --out <cache> --weights <best.pt>
python -m footy_track.scripts.ball_tracking_eval score  --cache <cache> --gt <gt> \
    --trackers online,bidirectional,viterbi --radii 10,25 [--per-clip] [--param viterbi.enter_cost=6]
python -m footy_track.scripts.ball_tracking_eval review --runs <dir of run folders>
```

Clips are grouped by the global split authority (`footy_track.splits`: `eval_heldout_match`, `eval_in_match`, `train`, see [Train/eval partitioning](data.md#traineval-partitioning)). `--split split.json` still works as an explicit override: it maps each canonical clip id to `"seen"` or `"held_out"`.

## Ground truth rules

Marks come from the labeller sidecars (`ball_gt_marks/<clip>.jsonl`).

- A **ball mark** is a row whose first tag is `in_play_ball` or `out_of_play_ball`.
- Only marks tagged `labeller` (placed or confirmed by a person in the labeller)
  count as ground truth. This is the headline tier, `human`.
- Marks a machine propagated and a person later checked (`vittrack` plus
  `human_checked`) are scored in a separate `human+propagated` tier. They are not
  independent of the tracking family, so do not headline them.
- `yolo` and `sam3` marks, and rows without a provenance tag, are never ground
  truth.
- A `no_ball` row means the ball is not visible in that frame. `not_broadcast`
  frames and frames with no row at all are not scored.
- Sidecars are merged by canonical clip id (`footy_track.clip_id`), because one
  clip has several names (for example `mancity_seg010` and
  `arsenal_mancity_seg010`). If a frame has several marks, the nearest counts.

The ground truth is small: 646 human ball frames and 37 human no-ball frames over
26 clips. Most clips have between 1 and 60 marks; the huge sidecars (thousands of
rows) are almost entirely player boxes and propagated ball boxes, so only a few
dozen of their rows are human ball marks. Marks are sparse (isolated frames), so
a clip scores only on its marked frames; the tracker still runs over the whole
clip. The marks were mostly made while reviewing detector output, so frames where
the detector found nothing at all are probably under-represented. Treat the
recall figures as optimistic.

## Metrics

On every frame with a ball mark, at pixel radius R (native resolution; R = 10
and 25):

- **HIT**: the prediction centre is within R of a mark.
- **WRONG**: there is a prediction but it is farther than R. This is the
  "following the wrong object" failure and the number to watch.
- **MISS**: no prediction.

On every `no_ball` frame, **FALSE** means a prediction exists.

- precision = HIT / (HIT + WRONG + FALSE)
- recall = HIT / ball-marked frames
- wrong / pred = WRONG / (HIT + WRONG): how often a made prediction is the wrong object
- HIT and WRONG are split into detected (`d`) and interpolated (`i`) predictions.
- **detector any-cand** is the detector upper bound: the ball-marked frames where
  any candidate of confidence 0.1 or more is within R. The gap between this and
  recall is tracker loss (and interpolation can push recall above it).

## Leakage: seen and held-out clips

A clip is **seen** if any frame of it, or of its source footage, is in the
detector training data (Roboflow dataset v11, any split), **held-out** otherwise.
Checked from the dataset image names, plus a check that the whole-match frames in
v11 (named by match frame number, sampled every 5th frame) fall in the clip's
time span; `arsenal_mancity_part093` is seen for that reason.

- **Held-out** (6 clips, 119 human ball frames, 7 no-ball frames):
  `arsenal_mancity_seg031` (53), `arsenal_bournemouth_1st_seg035` (40),
  `arsenal_bournemouth_1st_seg031` (11), `_seg015` (9), `_seg021` (5), `_seg060` (1).
- **Seen** (20 clips, 527 human ball frames, 30 no-ball frames): the rest, among
  them `arsenal_example`, which has 157 images in the v11 validation split, and
  the two large single-clip sources of v11, `astonvilla_seg080` and
  `bournemouth_1st_seg070`.

Seen numbers measure how well the tracker uses detections the model has
effectively memorised, so they overstate real performance. The tracker
parameters below were tuned on the seen clips only. The held-out set is small
(119 ball frames, 78% of them from two clips), so differences of a few
frames are noise.

## Results

Detector: `rtdetr_1920_v11`, image size 1280, confidence floor 0.1. Human tier.
Counts are frames; `d`/`i` are detected/interpolated.

Held-out (headline):

| tracker | R px | HIT | WRONG | MISS | FALSE (of 7 no-ball) | precision | recall | detector any-cand |
|---|---|---|---|---|---|---|---|---|
| online | 10 | 70 (61d/9i) | 33 (18d/15i) | 16 | 5 | 0.648 | 0.588 | 74 of 119 |
| bidirectional | 10 | 70 (63d/7i) | 20 (18d/2i) | 29 | 3 | 0.753 | 0.588 | |
| viterbi | 10 | 59 (56d/3i) | 18 (12d/6i) | 42 | 3 | 0.738 | 0.496 | |
| online | 25 | 73 (61d/12i) | 30 (18d/12i) | 16 | 5 | 0.676 | 0.613 | 74 of 119 |
| bidirectional | 25 | 70 (63d/7i) | 20 (18d/2i) | 29 | 3 | 0.753 | 0.588 | |
| viterbi | 25 | 59 (56d/3i) | 18 (12d/6i) | 42 | 3 | 0.738 | 0.496 | |

Seen (tuned on; 527 ball frames, 30 no-ball frames, detector any-cand 458 at R=10, 460 at R=25):

| tracker | R px | HIT | WRONG | MISS | FALSE | precision | recall |
|---|---|---|---|---|---|---|---|
| online | 10 | 431 (424d/7i) | 48 (30d/18i) | 48 | 16 | 0.871 | 0.818 |
| bidirectional | 10 | 455 (447d/8i) | 28 (23d/5i) | 44 | 10 | 0.923 | 0.863 |
| viterbi | 10 | 438 (419d/19i) | 13 (6d/7i) | 76 | 7 | 0.956 | 0.831 |
| online | 25 | 435 (426d/9i) | 44 (28d/16i) | 48 | 16 | 0.879 | 0.825 |
| bidirectional | 25 | 462 (451d/11i) | 21 (19d/2i) | 44 | 10 | 0.937 | 0.877 |
| viterbi | 25 | 444 (420d/24i) | 7 (5d/2i) | 76 | 7 | 0.969 | 0.843 |

What the numbers say:

- Most of the held-out loss is the detector, not the tracker: only 74 of 119
  ball frames have any candidate within 25 px (62%). No tracker can fix that.
- Held-out WRONG falls from 30 to 20 (bidirectional) or 18 (viterbi) and
  precision rises from 0.68 to 0.74-0.75. Bidirectional keeps online's recall
  within 3 frames; viterbi gives up recall (0.50) for precision.
- On the seen clips both new trackers cut WRONG by half or more (44 to 21 and 7).
- The held-out gain comes mostly from two clips (arsenal_mancity_seg031 and
  arsenal_bournemouth_1st_seg031) and is within what 119 frames can
  distinguish; treat it as encouraging, not proven. The default stays `online`.
- `arsenal_bournemouth_1st_seg035` is bad for every tracker (about 17 of 40
  frames wrong): its ball is often high in the air near the stands, where no
  tracker trusts it and where the detector often finds nothing. This is also why
  a "no ball in the stands" penalty is not safe: real balls go there.

Per-clip and pooled results (including the `human+propagated` tier, where
bidirectional reaches precision 0.97 and recall 0.93 on seen clips) come from
`score --per-clip`.

## The two new trackers

Both are offline (they need the whole clip's candidates), write the same
`ball_track.jsonl` rows, and are selected with `--ball-tracker`
(`InferenceConfig.ball_tracker`). The `--ball-*` threshold
flags configure only the online tracker; the offline ones use the defaults
below. Which one inference runs by default is in [Inference pipeline](inference.md#which-ball-tracker-runs).

### Bidirectional (`ball_trackers/bidirectional.py`)

Runs `DetectionBallTracker` forward and on the time-reversed candidates, then
merges per frame:

- neither pass has a ball: no ball;
- only one pass has a detected ball: take it; a bridge (interpolated frames) that
  only one pass makes is dropped (`fill="agree"`; `fill="any"` keeps it);
- both have a ball within 60 px: agree; keep the detected one (forward if both are);
- they disagree: keep the pass whose track (the run of frames with one track id
  in that pass) has more support. Support is the sum of its detected
  confidences (`support="conf_sum"`; `"strong_count"`, the number of detections at
  or above the start confidence, scored identically here).

Parameters: online defaults except `max_missed` 6 and `growth_px` 15
(`agree_px` 60, `fill` agree, `support` conf_sum).

### Viterbi (`ball_trackers/viterbi.py`)

Picks the single best path through the whole clip. Each frame offers its top 8
candidates (confidence 0.1 or more) or no ball. A path scores:

- per chosen candidate: the log-odds that a candidate of that confidence is the
  ball, interpolated from the Ball Check precision bands (0.04 at 0.1-0.2, 0.42
  at 0.5-0.6, 0.79 at 0.6-0.7, 0.96 at 0.7-0.8, near 1 above), plus a bias of 1.0;
- minus a move cost between consecutive chosen candidates g frames and d px apart:
  3 * (d / (30 + 40 g))^2, capped at 8 (so a camera cut is allowed, never free),
  plus 0.3 per skipped frame;
- minus 4 to start a track and 0.5 to end one.

Candidates more than 12 frames apart are never linked, and gaps inside a track
are filled by linear interpolation only up to that limit. There is an optional
`top_penalty` for candidates in the stands (normalised y under `top_y`, 0.12);
it is off because the grid search gave no consistent gain and the seg035 clip
shows real balls up there. No pitch mask is used. It runs in a fraction of a
second per clip.

### Tuning

Light grid searches on the seen clips only, objective HIT minus twice
(WRONG + FALSE) at 25 px: viterbi `emission_bias` 0.5-3.5, `enter_cost` 2-6,
`jump_cost` 4-8, `gap_cost` 0.1-0.3, `move_weight` 1-3, `max_gap` 8-20,
`speed_px` 25-70, `base_px` 20-50 (the surface is flat; the chosen values are
inside a plateau, not at its best corner); bidirectional `fill`, `agree_px`,
`support`, `start_conf`, `jump_conf`, `max_missed` 3-25, `base_radius_px`,
`growth_px`. Interpolating gaps both passes did not make was the main source of
bidirectional's early WRONG predictions.

## Limits

- Small, hand-selected ground truth; the held-out set is 119 ball frames.
- GT frames are mostly ones a person looked at because the detector proposed
  something; recall is optimistic.
- Pixel distance only; no check of the ball size or the pitch position.
- Clips are scored at native resolution (one 1280x720 source, the rest 1920x1080).
- Whole-match frames in v11 were attributed to clips from the segment time table;
  a clip could still share footage with training in ways this does not detect.

Related: [Inference](inference.md), the research note on
[bidirectional tracking for autolabelling](design/bidirectional_tracking_research.md)
(a different problem: pixel trackers seeded from human marks), [TODO](todo.md) T-10, T-20, T-34.

## Path quality on whole inference runs (T-54, 2026-12-26)

The goal is a ball track that does not jump, stick to shoes or take impossible paths. This section replays trackers
over the saved detections of full inference runs and measures three things together, because each one alone can be
gamed: the bad-path flags per minute (`ball_eval/path_flags.py`), coverage, and accuracy against human marks. The foot
flags counted here are on position only (no video is read), so they include real dribbles; `ball_path_flags find`
also checks what the box looks like (`ball_eval/ball_look.py`).

```bash
S=footy_track.scripts.ball_tracker_compare
python -m $S extract --out <data> --job <runs/web/JOB> ... --mined <ball_mining/MATCH> ...   # where the runs are
python -m $S detect --clips <marked clips> --out <data>   # GPU: replay data for clips that only have marks
python -m $S run --data <data> --gt <marks> --config online --config online:max_missed=25,despike_s=1.5
python -m $S check-frames --gt <marks> --marked-clips <dir> --replayed-clips <dir>
```

### Data

- **Held-out (reported):** the five matches in `match_splits.json` that were run on 2026-12-26, 965 clips (web
  inference jobs `7d9f720afd64`, `c7a95f33ff57`, `2b447dc54fea`, `a7df78b594da`, `48b9f0465d9b`). Marks:
  `ball_gt_marks_ball_eval_v1` (a blind random panel, repeat clips left out) and `ball_gt_marks_nottinghamforest`.
- **Tuning:** only clips of the `train` split. Flags and coverage on 192 clips of five train matches (no marks);
  accuracy on 26 marked clips (537 ball frames), detected again with the same weights. The detector was trained on
  much of the latter, so it flatters every tracker.

### The options tried

- **`despike_s`** (`ball_trackers/despike.py`): after tracking, drop a run of at most this many seconds that borders
  an impossible move. Offline; it can only remove positions.
- **`max_missed=25`** (online default 12): bridge longer gaps, to give back the coverage the drop takes.
- **`foot_penalty`** (Viterbi): a candidate at a player's foot and inside their box loses this much log-odds.

Both new options are off by default, and the inference pipeline does not call `despike`.

What did not work, on the tuning data:

- **Refusing to restart the online track** (`jump_conf=0.9`, `max_missed=25`) cuts flags by two thirds and *raises*
  coverage, but on marked frames wrong positions go from 47 to 81 and recall from 0.85 to 0.78: the track stays on the
  wrong object instead of jumping back. **The flag rate alone rewards a worse tracker.**
- **Viterbi** is the most precise on marked clips, but on unseen train matches it has 14 flags a minute against
  online's 5.6, and coverage 0.76 against 0.89: it ends a track and starts another elsewhere, which costs less than
  one large move. A minimum gap before a restart took the jumps from 9.0 to 5.9 a minute; not enough, so not kept.
- **The foot penalty** barely matters: foot flags are 0.3 of 5.6 a minute for the online tracker. For Viterbi it
  trades a little coverage for a few spikes. Higher confidence floors (`min_conf`) lose coverage and recall.

### Held-out results

Radius 25 px at native resolution. `coverage` is the share of frames with a position; `detected` counts only
positions that are detections (the rest are interpolated). `online` was the inference default at the time;
`online:max_missed=25,despike_s=1.5` is the option picked on the tuning data before this run.

| scope | tracker | min | jump/min | spike/min | foot/min | all/min | coverage | detected | marked | HIT | WRONG | MISS | FALSE | precision | recall | median err px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all five | online | 250.7 | 8.63 | 0.86 | 0.47 | 9.96 | 0.868 | 0.768 | 718 | 532 | 102 | 84 | 30/51 | 0.801 | 0.741 | 1.0 |
| all five | bidirectional | 250.7 | 10.16 | 2.35 | 0.50 | 13.01 | 0.849 | 0.808 | 718 | 545 | 87 | 86 | 21/51 | 0.835 | 0.759 | 0.9 |
| all five | viterbi | 250.7 | 15.29 | 14.65 | 0.16 | 30.11 | 0.781 | 0.709 | 718 | 513 | 75 | 130 | 10/51 | 0.858 | 0.714 | 0.9 |
| all five | viterbi:foot_penalty=2 | 250.7 | 14.58 | 12.55 | 0.04 | 27.17 | 0.760 | 0.681 | 718 | 508 | 71 | 139 | 10/51 | 0.862 | 0.708 | 0.9 |
| all five | online:despike_s=1.5 | 250.7 | 4.14 | 0.29 | 0.47 | 4.90 | 0.829 | 0.735 | 718 | 524 | 83 | 111 | 26/51 | 0.828 | 0.730 | 0.9 |
| all five | online:max_missed=25,despike_s=1.5 | 250.7 | 3.86 | 0.30 | 0.49 | 4.65 | 0.894 | 0.748 | 718 | 552 | 103 | 63 | 30/51 | 0.806 | 0.769 | 1.0 |
| all five | online:max_missed=25,jump_conf=0.9 | 250.7 | 2.19 | 0.33 | 0.70 | 3.21 | 0.926 | 0.738 | 718 | 473 | 207 | 38 | 37/51 | 0.660 | 0.659 | 1.4 |

Per match, default against the pick:

| scope | tracker | min | jump/min | spike/min | foot/min | all/min | coverage | detected | marked | HIT | WRONG | MISS | FALSE | precision | recall | median err px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arsenal_nottinghamforest | online | 17.1 | 1.11 | 0.00 | 0.12 | 1.23 | 0.919 | 0.841 | 275 | 228 | 21 | 26 | 13/21 | 0.870 | 0.829 | 1.3 |
| arsenal_nottinghamforest | online:max_missed=25,despike_s=1.5 | 17.1 | 0.53 | 0.00 | 0.12 | 0.64 | 0.941 | 0.839 | 275 | 237 | 23 | 15 | 11/21 | 0.875 | 0.862 | 1.4 |
| brentford-vs-chelsea-2026-27 | online | 55.1 | 21.05 | 2.54 | 1.14 | 24.74 | 0.979 | 0.885 | 117 | 71 | 43 | 3 | 3/3 | 0.607 | 0.607 | 1.2 |
| brentford-vs-chelsea-2026-27 | online:max_missed=25,despike_s=1.5 | 55.1 | 8.64 | 0.62 | 1.20 | 10.45 | 0.900 | 0.803 | 117 | 69 | 32 | 16 | 3/3 | 0.663 | 0.590 | 0.9 |
| everton-vs-crystal-palace-2026-27 | online | 59.0 | 8.32 | 0.70 | 0.66 | 9.68 | 0.945 | 0.837 | 107 | 69 | 21 | 17 | 13/17 | 0.670 | 0.645 | 0.4 |
| everton-vs-crystal-palace-2026-27 | online:max_missed=25,despike_s=1.5 | 59.0 | 4.66 | 0.44 | 0.61 | 5.71 | 0.947 | 0.815 | 107 | 75 | 30 | 2 | 13/17 | 0.636 | 0.701 | 0.6 |
| manchester-united-vs-manchester-city-2026-27 | online | 56.9 | 3.92 | 0.14 | 0.16 | 4.22 | 0.849 | 0.745 | 113 | 89 | 13 | 11 | 0/2 | 0.873 | 0.788 | 0.8 |
| manchester-united-vs-manchester-city-2026-27 | online:max_missed=25,despike_s=1.5 | 56.9 | 1.65 | 0.04 | 0.19 | 1.88 | 0.928 | 0.753 | 113 | 89 | 16 | 8 | 0/2 | 0.848 | 0.788 | 0.9 |
| marseille-vs-psg-2026-27 | online | 62.6 | 4.31 | 0.43 | 0.08 | 4.82 | 0.690 | 0.592 | 106 | 75 | 4 | 27 | 1/8 | 0.938 | 0.708 | 0.5 |
| marseille-vs-psg-2026-27 | online:max_missed=25,despike_s=1.5 | 62.6 | 1.80 | 0.22 | 0.13 | 2.16 | 0.801 | 0.608 | 106 | 82 | 2 | 22 | 3/8 | 0.943 | 0.774 | 0.5 |

The pick, against the default, on all five matches together:

- Flags per minute 9.96 to 4.65 (-53%): jumps 8.63 to 3.86, spikes 0.86 to 0.30, foot unchanged.
- Coverage 0.868 to 0.894, but **detected coverage 0.768 to 0.748**: the gain is all interpolation.
- Marked frames: HIT 532 to 552, WRONG 102 to 103, FALSE 30 to 30 of 51, recall 0.741 to 0.769, precision 0.801 to
  0.806. These differences in accuracy are small for 718 marked frames: read them as "not worse".
- It is **not** true of every match: Brentford loses coverage (0.979 to 0.900) and a little recall; Everton gains
  recall but loses precision (WRONG 21 to 30); Manchester United loses some precision.
- Without `max_missed=25` the flags fall as much (-51%) but coverage and recall drop (0.829, 0.730): that would be
  winning by dropping the ball.

### Tuning data

Flags and coverage, 192 `train` clips of the train matches (no marks):

| tracker | jump/min | spike/min | foot/min | all/min | coverage |
|---|---|---|---|---|---|
| online | 5.08 | 0.27 | 0.27 | 5.63 | 0.889 |
| online:despike_s=1.5 | 2.70 | 0.09 | 0.27 | 3.07 | 0.869 |
| online:despike_s=3 | 1.95 | 0.09 | 0.27 | 2.31 | 0.846 |
| online:max_missed=25,despike_s=1.5 | 2.43 | 0.11 | 0.30 | 2.84 | 0.932 |
| online:max_missed=25,despike_s=3 | 1.85 | 0.09 | 0.30 | 2.24 | 0.914 |
| online:max_missed=25,jump_conf=0.9 | 1.40 | 0.11 | 0.30 | 1.81 | 0.947 |
| viterbi | 9.04 | 4.90 | 0.16 | 14.10 | 0.761 |
| viterbi:foot_penalty=2 | 8.15 | 4.42 | 0.09 | 12.66 | 0.740 |

Accuracy, the 26 marked `train` clips:

| scope | tracker | min | jump/min | spike/min | foot/min | all/min | coverage | detected | marked | HIT | WRONG | MISS | FALSE | precision | recall | median err px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train marks | online | 8.6 | 1.17 | 0.00 | 0.12 | 1.28 | 0.944 | 0.868 | 537 | 455 | 47 | 35 | 21/34 | 0.870 | 0.847 | 1.4 |
| train marks | online:despike_s=1.5 | 8.6 | 0.70 | 0.00 | 0.12 | 0.82 | 0.938 | 0.864 | 537 | 447 | 45 | 45 | 18/34 | 0.876 | 0.832 | 1.4 |
| train marks | online:despike_s=3 | 8.6 | 0.58 | 0.00 | 0.12 | 0.70 | 0.934 | 0.859 | 537 | 440 | 45 | 52 | 16/34 | 0.878 | 0.819 | 1.5 |
| train marks | online:max_missed=25,despike_s=1.5 | 8.6 | 0.70 | 0.00 | 0.12 | 0.82 | 0.953 | 0.860 | 537 | 461 | 36 | 40 | 27/34 | 0.880 | 0.858 | 1.4 |
| train marks | online:max_missed=25,despike_s=3 | 8.6 | 0.47 | 0.00 | 0.12 | 0.58 | 0.943 | 0.854 | 537 | 447 | 36 | 54 | 21/34 | 0.887 | 0.832 | 1.4 |
| train marks | online:max_missed=25,jump_conf=0.9 | 8.6 | 0.00 | 0.00 | 0.35 | 0.35 | 0.948 | 0.820 | 537 | 419 | 81 | 37 | 28/34 | 0.794 | 0.780 | 1.5 |
| train marks | viterbi | 8.6 | 1.28 | 0.58 | 0.00 | 1.87 | 0.898 | 0.813 | 537 | 451 | 22 | 64 | 10/34 | 0.934 | 0.840 | 1.4 |
| train marks | viterbi:foot_penalty=2 | 8.6 | 1.28 | 0.23 | 0.00 | 1.52 | 0.889 | 0.796 | 537 | 450 | 20 | 67 | 10/34 | 0.938 | 0.838 | 1.4 |

### Looking at the disagreements

Twelve sampled stretches of each kind, from the 99 held-out clips with video on the CPU host (one frame each, judged
by eye, not a labelled measurement):

- **Removed by the pick:** almost all visibly not the ball (boots, a yellow item on the referee, the crowd).
- **Added by the pick** (mostly interpolation over the longer gaps): often wrong too (empty grass, crowd). The added
  coverage should not be read as added ball positions.
- **Moved:** mixed. Several are better, several are still on boards or in the crowd.

### Recommendation

Keep `online` as the inference default for now. `max_missed=25` plus `despike` meets the pooled numbers on held-out
matches and is cheap, but:

- the flag finder is not yet validated (done check 1, labelling job `j-bf43e0c118f9`), and `despike` removes by much
  the same speed rule the finder uses, so the fall in jumps is partly by construction;
- its coverage gain is interpolation of doubtful worth, and four of the five matches get worse on some measure
  (Brentford coverage and recall, Everton precision and detected coverage, Manchester United precision, Marseille
  false positives on no-ball frames); on the train marks, false positives on no-ball frames rise from 21 to 27 of 34;
- the finder does not judge detections more than 1 s apart and `despike` drops runs of up to 1.5 s, so a jump across
  a removed run can go uncounted (not measured how much of the fall this explains);
- it is offline, so the pipeline would have to run it after tracking.

It is worth adopting as a cleanup step once the finder is validated and a path benchmark (T-53) can score the
interpolated frames. No tracker change fixes the source of most flags: Brentford stays at 10 a minute and only 60%
of its marked balls are found, because the detector proposes yellow boots. That needs the detector work (T-56, T-58).

### Limits

- The marks are sparse, isolated frames: they cannot tell whether the path between them is right.
- The marks were placed with detector suggestions on screen, so recall is optimistic for every tracker.
- Frames correspond: `check-frames` on 22 marked clips found the same picture at all 203 marked frames, closer
  than either neighbouring frame; over all marks the median error of hits is about 1 px.
