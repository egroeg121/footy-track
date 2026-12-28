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
