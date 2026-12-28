# Ball benchmark (`ball_bench`, T-80)

One command that scores a detector plus a tracker on the hand-sampled panel `ball-eval-v1` (9 held-out matches,
24 five-frame windows each). Every model improvement cycle (`docs/todo.md`, T-80..T-83) is judged by it.

## Commands

The detector runs once per weights and image size; scoring is CPU only (about a minute).

```bash
export FOOTY_DATA=/mnt/storage/footy_data    # the default
# 1. which frames to detect: +-200 source frames round each panel window (run where the panel files are)
python -m footy_track.scripts.ball_bench plan --out panel_manifest.json
# 2. detect, on the GPU, through the queue; resumable. Copy clips and manifest to the desktop first.
heavy --gpu --timeout 6h python -m footy_track.scripts.ball_bench detect --weights W.pt --imgsz 1280 \
    --manifest /home/george/ball_bench/panel_manifest.json --clips /home/george/ball_bench/clips \
    --out /home/george/ball_bench/cache
rsync -a george@<desktop>:ball_bench/cache/ /mnt/storage/footy_data/ball_bench/cache/
# 3. score
python -m footy_track.scripts.ball_bench score --cache /mnt/storage/footy_data/ball_bench/cache/<sha8>-<imgsz> \
    --tracker viterbi --name prod1280-viterbi --baseline prod1280-online
python -m footy_track.scripts.ball_bench table [NAME ...]
```

`score` appends one line to `ball_bench/runs.jsonl` and saves the run's panel predictions in `ball_bench/preds/`,
so a later run can name it in `--baseline` (`--no-record` to only print).

## Metric

- **Headline: F1 at 10 px** of the multi-frame track, from the Horvitz-Thompson precision and recall of
  `ball_eval/panel_score.py` (match-averaged), with a 95% window-bootstrap interval. Also at 25 px. Pixels are those of
  the clip frame (720p for some matches, 1080p for others). An interpolated position counts as a prediction.
- **Dev half** (choose experiments on it): Arsenal v Nottingham Forest, Brentford v Chelsea, Everton v Crystal Palace,
  Ipswich v Liverpool, Forest v Leeds. **Confirm half** (read only to accept a winner): the other four.
- **diff F1**: run minus baseline, resampling the same windows for both. An interval that includes 0 is not a gain.
- **ceiling**: recall if the best candidate (confidence >= 0.02, top 30) were always picked. The part of the gap a
  tracker or verifier can close. `runs.jsonl` also has the ceiling at the 0.1 floor inference uses.
- **blind F1**: windows where no labeller was shown a detector suggestion (`panel_score.window_groups`).
- **coverage**: share of all detected frames with a position. **jumps/min**: `path_flags` jumps and spikes over all
  detected frames, without player boxes (no camera compensation, one fixed player height), so compare runs only.

## Trackers

`--tracker` is `top1:conf=0.5` (best candidate per frame, no tracking), `online`, `bidirectional`, `viterbi`,
`consensus`
(each takes `:key=value,...`), or `your.module:function[:key=value]`. Any callable
`(CandidateCache, **params) -> list[BallPoint]` works; it is called once per contiguous stretch of cached frames and
sees every candidate down to 0.02. The built-in trackers get candidates >= 0.1 as in inference
(`cand_min_conf=` changes that).

New weights need only steps 2 and 3. A 4-channel (prior-conditioned) checkpoint runs with the prior channel empty.

## Caches

`ball_bench/cache/<sha8>-<imgsz>/<clip>.jsonl`: the `detection_replay` format, original frame indices, only the
planned ranges. Multi-class detectors also write `boxes/<clip>.jsonl` (`{"f": frame, "p": [[x,y,w,h,conf]]}`, players,
goalkeepers and referees >= 0.5) for camera-motion or foot features. Trackers see a +-200 frame window, not the
whole segment as inference does.

## Results

### T-83: offline tracker cycles (2026-12-27)

Detector `rtdetr_1920_v11` at 1280 (cache `b4ea4b22-1280`), tracker changes only. Ideas were chosen on the dev half;
the confirm half was read once, for the winner. F1@10, dev half, against `viterbi` .775 and `online` .755.

| # | theory and test | dev F1@10 | kept? |
|---|---|---|---|
| 1 | Camera motion (shift and zoom from player boxes, matched frame to frame) in Viterbi's move cost and gap filling. It works as an estimate: median error after 10 frames 8 px against 12, 90th percentile 19 against 53. | .771 | no: the move cost is loose enough already |
| 2 | Lower candidate floor (0.02, 0.05), with its own log-odds | .775 | no: a path never picks them |
| 3 | Constant-velocity term in the move cost (weight 0.3 to 0.9), with and without 1 | .775 | no effect |
| 4 | Penalty for a candidate that stays put (penalty spots) | .772 to .751 | no: worse, real balls stand still at set pieces |
| 5 | Ball size against nearby player height | .786 (.810 with 7) | no: small gain, three more constants |
| 6 | Penalty far from every player / bonus near one | .779 / .770 | no |
| 7 | Stricter Viterbi: `emission_bias` -1, `enter_cost` 7 | .813 (leave-one-match-out .813) | no: see below |
| 8 | Drop tracks with no confident box (0.7) or shorter than 8 detections | .784 / .781 | no: small gain, another constant |
| 9 | **Vote of `online`, `bidirectional`, `viterbi`**: keep a frame when two agree within 60 px (`consensus`) | .798 at 60 px (radius 10 to 60 px: .797 to .800) | **yes** |
| 10 | The vote with the stricter Viterbi of 7 as a member; a fourth member (best box above 0.2 to 0.7); all three must agree | .806; .796 to .802; .783 | no |

Why 9 and not 7, which leads on dev: a second check on the `train`-split marked clips (the T-82 verifier's candidate
cache, same weights and floor; marks sparse and the detector trained on much of it, so it flatters everything).
F1@10, pooled frames:

| tracker | `ball_gt_marks` (27 clips, 631 ball frames) | `ball_train_v1` marks (155 clips, 190 ball frames) |
|---|---|---|
| online | .799 | .789 |
| bidirectional | .852 | .804 |
| viterbi | .838 | .781 |
| viterbi, stricter (7) | .826 | .777 |
| consensus | .855 | .805 |

Winner, `ball_bench score --tracker consensus` (runs `prod1280-consensus`):

| run | half | F1@10 (95% CI) | recall@10 | precision@10 | false-ball | coverage | jumps/min | diff F1@10 vs online | vs viterbi |
|---|---|---|---|---|---|---|---|---|---|
| online | dev | .755 (.693, .813) | .760 | .750 | .953 | .943 | 7.1 | | |
| consensus | dev | .798 (.739, .851) | .757 | .843 | .459 | .865 | 10.6 | +.043 (+.021, +.066) | +.023 (-.003, +.049) |
| online | confirm | .829 (.766, .893) | .783 | .881 | .286 | .853 | 2.7 | | |
| consensus | confirm | .835 (.778, .891) | .759 | .928 | .119 | .774 | 5.0 | +.006 (-.013, +.024) | +.021 (-.013, +.055) |

- On the confirm half the gain over `online` is **not** shown: F1 is level, traded as higher precision and fewer false
  balls for 2 points less recall.
- The vote gives fewer positions than `online` and more path jumps a minute (without camera compensation), so it is
  not a fix for bad paths (T-54).
- Cost: the three trackers together take about 0.23 ms a frame on one CPU core (`online` 0.01), nothing next to the
  detector. It is offline.
- Most of what is left is the detector: on dev, for `online` and `viterbi`, a third or more of the wrong positions are frames where no candidate is
  within 10 px, and the tracker ceiling is recall .867.

### T-90: 1920 + consensus on the panel (2026-12-28)

F1@10 dev / confirm: 1280 `online` .755 / .829; 1920 `online` .738 / .898; 1920 `viterbi` .812 / .874; 1920
`consensus` .809 / .891. On confirm the gain is the resolution; on dev it needs the offline tracker too.
Players and referees on the detector's Roboflow valid and test splits (not shown to be unseen matches): recall,
precision and AP50 are no worse at 1920 than at 1280 (player recall .93 to .98).

### T-90: 1920 + consensus on whole stretches (2026-12-28)

What the metric does not show. One whole broadcast segment from each of three held-out matches (Arsenal v Forest,
Brentford v Chelsea, Forest v Leeds; 10,312 frames), old setting (1280, `online`) against new (1920, `consensus`),
with `ball_tracker_compare` (flags are camera-compensated, per minute; no marks, so nothing here is accuracy).

| setting | coverage | jumps/min | spikes/min | foot/min |
|---|---|---|---|---|
| 1280 online | .979 | 6.4 | 2.1 | 1.0 |
| 1280 consensus | .921 | 5.1 | 2.8 | 0.8 |
| 1920 online | .965 | 6.2 | 4.1 | 0.8 |
| 1920 consensus | .915 | 5.7 | 4.9 | 0.8 |

Crops of frames where old and new differ, looked at by eye (20 per sheet, so rough):

- Brentford (759 frames more than 60 px apart): the new position is on the ball in most; the old one is mostly on a
  yellow sock. The extra spikes there are largely a track that now follows the ball and briefly leaves for a boot.
- Forest v Leeds has the largest coverage drop (.966 to .837, 667 frames lost, 82 gained). Most lost positions were
  false (crowd, hoardings, boots, empty grass), but about a third had a real ball at the old position.

### Baselines, production detector `rtdetr_1920_v11` (2026-12-27/28)

- **Inference today (1280, online): F1@10 0.755 dev / 0.829 confirm.** Every later run is compared with `prod1280-online`.
- **The same weights at 1920 are better.** viterbi +0.057 dev (interval excludes 0) and +0.045 confirm; bidirectional
  +0.043 / +0.059. The online tracker gains on confirm only (0.898) and not on dev (0.738).
- At 1280 no tracker is clearly better than online.
- Candidate ceiling (recall@10) is 0.87 / 0.86 at 1280, 0.86 / 0.90 at 1920.
- The false-ball rate rests on few empty frames (about 40 on dev, 13 on confirm): treat it as noise.
- 1280 was detected +-200 frames round each window, 1920 +-100 (to free the GPU). On the 1280 cache cut to +-100,
  viterbi is identical and online moves by at most 0.005.

| run | half | F1@10 (95% CI) | F1@25 | recall@10 | precision@10 | false-ball | ceiling@10 / @25 | coverage | jumps/min | blind F1@10 | diff F1@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod1280-online | dev | 0.755 (0.693, 0.813) | 0.768 | 0.760 | 0.750 | 0.953 | 0.867 / 0.878 | 0.943 | 7.1 | 0.747 |  |
| prod1280-online | confirm | 0.829 (0.766, 0.893) | 0.836 | 0.783 | 0.881 | 0.286 | 0.859 / 0.869 | 0.853 | 2.7 | 0.893 |  |
| prod1280-top1-0.2 | dev | 0.696 (0.639, 0.750) | 0.699 | 0.705 | 0.686 | 0.910 | 0.867 / 0.878 | 0.968 | 184.9 | 0.667 | -0.060 (-0.094, -0.024) vs prod1280-online |
| prod1280-top1-0.2 | confirm | 0.704 (0.638, 0.769) | 0.704 | 0.680 | 0.729 | 0.607 | 0.859 / 0.869 | 0.906 | 152.1 | 0.743 | -0.126 (-0.173, -0.074) vs prod1280-online |
| prod1280-top1-0.35 | dev | 0.716 (0.660, 0.768) | 0.720 | 0.700 | 0.733 | 0.578 | 0.867 / 0.878 | 0.901 | 158.2 | 0.688 | -0.039 (-0.074, -0.006) vs prod1280-online |
| prod1280-top1-0.35 | confirm | 0.729 (0.669, 0.790) | 0.729 | 0.651 | 0.829 | 0.167 | 0.859 / 0.869 | 0.764 | 94.2 | 0.793 | -0.100 (-0.145, -0.050) vs prod1280-online |
| prod1280-top1-0.5 | dev | 0.728 (0.674, 0.779) | 0.732 | 0.681 | 0.782 | 0.418 | 0.867 / 0.878 | 0.810 | 118.5 | 0.701 | -0.027 (-0.062, 0.008) vs prod1280-online |
| prod1280-top1-0.5 | confirm | 0.735 (0.676, 0.795) | 0.735 | 0.618 | 0.909 | 0.083 | 0.859 / 0.869 | 0.642 | 45.1 | 0.777 | -0.094 (-0.139, -0.048) vs prod1280-online |
| prod1280-top1-0.6 | dev | 0.744 (0.689, 0.794) | 0.746 | 0.659 | 0.853 | 0.297 | 0.867 / 0.878 | 0.734 | 86.1 | 0.727 | -0.012 (-0.047, 0.023) vs prod1280-online |
| prod1280-top1-0.6 | confirm | 0.725 (0.668, 0.783) | 0.725 | 0.587 | 0.950 | 0.083 | 0.859 / 0.869 | 0.569 | 21.9 | 0.741 | -0.104 (-0.153, -0.056) vs prod1280-online |
| prod1280-top1-0.7 | dev | 0.736 (0.681, 0.786) | 0.736 | 0.613 | 0.921 | 0.149 | 0.867 / 0.878 | 0.632 | 46.5 | 0.726 | -0.019 (-0.058, 0.019) vs prod1280-online |
| prod1280-top1-0.7 | confirm | 0.653 (0.585, 0.718) | 0.653 | 0.492 | 0.972 | 0.083 | 0.859 / 0.869 | 0.472 | 8.3 | 0.681 | -0.176 (-0.238, -0.115) vs prod1280-online |
| prod1280-bidirectional | dev | 0.762 (0.700, 0.822) | 0.772 | 0.745 | 0.780 | 0.750 | 0.867 / 0.878 | 0.913 | 10.4 | 0.707 | 0.007 (-0.031, 0.045) vs prod1280-online |
| prod1280-bidirectional | confirm | 0.824 (0.762, 0.885) | 0.826 | 0.766 | 0.891 | 0.119 | 0.859 / 0.869 | 0.808 | 6.8 | 0.865 | -0.006 (-0.041, 0.031) vs prod1280-online |
| prod1280-viterbi | dev | 0.775 (0.721, 0.825) | 0.783 | 0.740 | 0.813 | 0.640 | 0.867 / 0.878 | 0.862 | 26.3 | 0.769 | 0.019 (-0.008, 0.047) vs prod1280-online |
| prod1280-viterbi | confirm | 0.814 (0.762, 0.865) | 0.821 | 0.725 | 0.929 | 0.119 | 0.859 / 0.869 | 0.710 | 9.5 | 0.837 | -0.015 (-0.056, 0.023) vs prod1280-online |
| prod1920-online | dev | 0.738 (0.673, 0.797) | 0.761 | 0.736 | 0.741 | 0.750 | 0.859 / 0.873 | 0.915 | 10.8 | 0.693 | -0.017 (-0.045, 0.011) vs prod1280-online |
| prod1920-online | confirm | 0.898 (0.856, 0.936) | 0.905 | 0.853 | 0.947 | 0.274 | 0.901 / 0.908 | 0.858 | 2.8 | 0.922 | 0.068 (0.028, 0.110) vs prod1280-online |
| prod1920-top1-0.2 | dev | 0.731 (0.671, 0.787) | 0.737 | 0.738 | 0.725 | 0.761 | 0.859 / 0.873 | 0.945 | 155.8 | 0.669 | -0.024 (-0.062, 0.016) vs prod1280-online |
| prod1920-top1-0.2 | confirm | 0.765 (0.706, 0.822) | 0.767 | 0.746 | 0.785 | 0.595 | 0.901 / 0.908 | 0.909 | 129.5 | 0.786 | -0.065 (-0.113, -0.013) vs prod1280-online |
| prod1920-top1-0.35 | dev | 0.755 (0.698, 0.810) | 0.759 | 0.721 | 0.792 | 0.407 | 0.859 / 0.873 | 0.859 | 119.8 | 0.693 | -0.000 (-0.038, 0.040) vs prod1280-online |
| prod1920-top1-0.35 | confirm | 0.805 (0.754, 0.852) | 0.807 | 0.738 | 0.885 | 0.155 | 0.901 / 0.908 | 0.781 | 73.5 | 0.832 | -0.025 (-0.072, 0.027) vs prod1280-online |
| prod1920-top1-0.5 | dev | 0.772 (0.716, 0.821) | 0.777 | 0.701 | 0.860 | 0.280 | 0.859 / 0.873 | 0.784 | 83.1 | 0.721 | 0.017 (-0.020, 0.057) vs prod1280-online |
| prod1920-top1-0.5 | confirm | 0.816 (0.768, 0.861) | 0.816 | 0.712 | 0.955 | 0.119 | 0.901 / 0.908 | 0.700 | 36.4 | 0.853 | -0.014 (-0.062, 0.038) vs prod1280-online |
| prod1920-top1-0.6 | dev | 0.779 (0.724, 0.829) | 0.781 | 0.686 | 0.900 | 0.215 | 0.859 / 0.873 | 0.734 | 62.2 | 0.736 | 0.024 (-0.013, 0.063) vs prod1280-online |
| prod1920-top1-0.6 | confirm | 0.803 (0.751, 0.852) | 0.803 | 0.685 | 0.970 | 0.000 | 0.901 / 0.908 | 0.655 | 20.4 | 0.843 | -0.026 (-0.075, 0.022) vs prod1280-online |
| prod1920-top1-0.7 | dev | 0.757 (0.701, 0.806) | 0.759 | 0.642 | 0.922 | 0.082 | 0.859 / 0.873 | 0.676 | 38.3 | 0.723 | 0.002 (-0.039, 0.045) vs prod1280-online |
| prod1920-top1-0.7 | confirm | 0.793 (0.742, 0.844) | 0.793 | 0.663 | 0.987 | 0.000 | 0.901 / 0.908 | 0.606 | 8.1 | 0.819 | -0.036 (-0.083, 0.013) vs prod1280-online |
| prod1920-bidirectional | dev | 0.798 (0.742, 0.851) | 0.818 | 0.774 | 0.825 | 0.522 | 0.859 / 0.873 | 0.892 | 13.8 | 0.755 | 0.043 (0.006, 0.082) vs prod1280-online |
| prod1920-bidirectional | confirm | 0.888 (0.845, 0.929) | 0.895 | 0.839 | 0.943 | 0.226 | 0.901 / 0.908 | 0.833 | 6.2 | 0.903 | 0.059 (0.012, 0.108) vs prod1280-online |
| prod1920-viterbi | dev | 0.812 (0.759, 0.862) | 0.824 | 0.780 | 0.848 | 0.535 | 0.859 / 0.873 | 0.843 | 20.2 | 0.801 | 0.057 (0.021, 0.096) vs prod1280-online |
| prod1920-viterbi | confirm | 0.874 (0.832, 0.914) | 0.881 | 0.803 | 0.960 | 0.119 | 0.901 / 0.908 | 0.774 | 8.4 | 0.900 | 0.045 (-0.002, 0.097) vs prod1280-online |

F1@25, per-run settings and the other columns are in `ball_bench/runs.jsonl` / `ball_bench table`. 214 windows were
scored: 2 Arsenal and 10 Forest v Coventry windows have unlabelled frames and are dropped.

### T-71 candidate `r1_yolov8s_p2` (2026-12-28): not adopted on these figures

sha8 `2f31bf69`, trained on 960 px tiles of train-split frames, run at 1920 (+-100 frames, as prod1920).

| tracker | F1@10 dev / confirm | diff vs prod1280-online | diff vs prod1920-online |
|---|---|---|---|
| online | 0.822 / 0.825 | +0.066 / -0.004 | +0.083 / **-0.072** |
| bidirectional | 0.823 / 0.826 | +0.067 / -0.003 | +0.084 / **-0.071** |
| viterbi | 0.822 / 0.835 | +0.067 / +0.006 | +0.084 / **-0.062** |

Better on dev, no gain over inference today on confirm, and worse than production at 1920 on confirm (those
intervals exclude 0). About 31 frames/s detecting, against 9 for production at 1920. Its training data was not checked
here for panel matches.

### Not yet scored

- `ball_v4_2026-12-09` and `rtdetr_prior_v11_ball_only2`: deferred so the candidate and 1920 went first.

### Weights and leakage

| weights | sha8 | trained at | training data | panel matches in it |
|---|---|---|---|---|
| `rtdetr_1920_v11` (production) | `b4ea4b22` | 1920 | Roboflow v11: Aston Villa, Man City, Bournemouth, `arsenal_example` | none |
| `ball_v4_2026-12-09` | `3ea7ca9f` | 1920, from production | `ball_v4` = v11 + Ball Check / export frames of train matches | none (0 `provenance.jsonl` rows name a panel match) |
| `rtdetr_prior_v11_ball_only2` | not run | 640, from production | Roboflow v11, ball only | none |

`ball_v4` train also holds `nottingham-forest-vs-arsenal-2026-27`, `brentford-vs-liverpool` and similar: different
fixtures from the panel's. In-match eval clips are not part of the panel.

### T-92: union of two detectors (2026-12-28): not adopted

Track the candidates of production at 1920 and `r1_yolov8s_p2` at 1920 together. Boxes within 10 px are one candidate
whose confidence is its mean over the two detectors (a detector with nothing there counts as 0). About 60 forms were
compared on the dev half: this mean with `consensus` (or the mean of log-odds) led; max, noisy-OR and an agreement bonus
were no better than one detector; confidence calibration fitted on 115 held-back train-split frames tied it (.867);
adding the 1280 pass did not help. The mean, `consensus` was fixed there; confirm was then read once for it and for the
same union with `viterbi` (runs `union-prod1920-r1p2-*`).

| F1@10 (95% CI) | dev | diff | confirm | diff |
|---|---|---|---|---|
| union, `consensus` | 0.866 (0.817, 0.908) | +0.057 (+0.022, +0.093) vs prod1920 | 0.882 (0.832, 0.926) | -0.009 (-0.042, +0.018) vs prod1920 |
| union, `viterbi` | 0.858 (0.812, 0.897) | +0.045 (+0.020, +0.072) vs prod1920 | 0.853 (0.803, 0.900) | -0.021 (-0.039, -0.007) vs prod1920 |

- With `consensus` on confirm: recall .815 against .834, precision .962 against .957, false-ball .119 against .155.
  The dev gain (fewer false balls, precision .847 to .944) did not carry to matches where production is already precise.
- The union does raise the candidate ceiling (recall@10: dev .859 to .899, confirm .901 to .921), and path jumps fall
  (12.3 to 0.3 a minute on dev, 4.3 to 1.5 on confirm). A learned candidate scorer (T-82) could use both.
- Cost had it won: a second detector pass, about 29% more detector time (31 frames/s beside 9 for production at 1920).
- No code was kept. Worth repeating with a much better second detector (T-81 rung 2).
