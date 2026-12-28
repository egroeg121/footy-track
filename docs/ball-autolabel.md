# Automatic ball labels from human ones (T-75)

The aim is more training frames for the ball detector without more labelling: follow every human-confirmed ball
into the frames around it.

**None of the three "done" checks of T-75 is met** ([status](#status-of-the-done-checks)).

## How a label is made

1. **Anchors**: every ball a person drew or confirmed (sidecar tags `labeller` / `human_checked`, Ball Check `ball` /
   `corrected`) on a `train` clip of a registered match. Held-out matches and in-match eval clips are never read.
2. Two methods follow the ball up to 4 s forwards and backwards from each anchor, sharing only the anchor box:
   RT-DETR candidate linking with camera-motion compensation, and SAM2.1 small on a 512 px crop.
3. A frame is kept only where both agree. A direction stops at the first disagreement, a camera cut, a human
   "no ball" frame, the next human label or a human-rejected position. Where two anchors disagree the frame is dropped.
4. People have the last word, also after tracking: a ball later answered `not_ball` (within 15 px on that frame) is
   not an anchor and the rejection still applies; `labels` reads what people say *now*, so a human ball or "no ball"
   frame added since `plan` ends the direction there, and a moved or withdrawn anchor's tracks are ignored.

The label box is the detector's. `distinct` marks frames that add a picture: at least 0.2 s from every other counted
or human-labelled frame, and either at least 1 s away or with the ball 16 px or more elsewhere on screen. The rest are
near-duplicates and should not be counted as new information.

## Commands

See the docstring of `footy_track/scripts/ball_propagate.py`: `plan`, `track` (GPU, through `heavy`), `labels`,
`render`, `audit`, `score`. All steps can be rerun. `labels` replaces its earlier output.

`labels` compares the raw results it is given with the anchors that `plan` would choose today. If any are missing it
lists them and writes nothing; `--allow-partial` writes anyway and records `missing_anchors` / `missing_clips` in
`summary.json`.

## Where the labels are, and how to leave them out

| | |
|---|---|
| Files | `/mnt/storage/footy_data/ball_auto/anchor_prop_v1/<clip>.jsonl` |
| Row | `frame_index`, `bbox` {x, y, w, h normalised, top-left}, `tags` [`in_play_ball`, `ball_auto_prop`], `clip`, `match`, `det_conf`, `agree_px`, `anchor_frame`, `distinct`, `method` |

These files are the only output. Automatic labels are **not** written to the feature store: an unreviewed row there
could later take a human verdict and pass as human-confirmed, or be exported or become the canonical run. Nothing
reads the files by default; a trainer opts in.

## Audit

`audit` submits a blind Ball Check job of `--n` cards (default 100) in its own dataset `ball_spot_check`
(`ingest: false`, so its answers never become training data):

- `--controls` (10) human-confirmed balls, as many human-rejected (`not_ball`) boxes, and the rest (80) drawn
  uniformly at random from the `distinct` rows only, which are the ones a trainer uses;
- shuffled, with the same fields shown for every kind; title, text and dataset name do not say the boxes are automatic.
  The kind is the hidden item key `audit_kind`.

`score --job <id>` counts, per kind:

| Answer | Counts as |
|---|---|
| `ball`, `box_off` | on the ball |
| `corrected`, new box overlapping the card's | on the ball |
| `corrected`, box dragged elsewhere | not on the ball |
| `not_ball` | not on the ball |
| `unsure` | undecided, left out of the precision |
| no answer | unanswered |

`precision` = on / (on + not on) over the random sample. It passes only with every sample card answered and precision
>= 0.95 (with 80 cards: at most 4 wrong if none is `unsure`; more than 8 `unsure` fails the audit). The control counts are reported beside it: poor control
answers mean the audit should not be trusted.

The first job (`j-9ac41566f172`) sampled near-duplicates too and named itself automatic; it was cancelled with no
answers.

## Claude check of mining cards (removed)

A separate script asked Claude about unanswered training mining cards whose box was on a tracker track, after scoring
the same rule on cards a person already answered. Measured 2026-12-27 on 100 such cards: 53 accepted, 50 right
(94.3%), against 77% for the tracker alone. The bar is 95%, so nothing was accepted and it produced no labels; the
script is removed.

## Results so far (2026-12-28, trial only)

40 anchors, one per clip, spread over 38 train matches (1,030 anchors in 474 clips are not yet tracked):

| | |
|---|---|
| Automatic labels | 2,097 |
| Distinct | 314 (near-duplicate share 85%) |
| Distinct per tracked anchor | mean 7.8, median 6; 21 of 40 reach 5, 9 give none |
| Distinct per human label, all 1,702 on train clips | 0.18 |
| Accuracy | not yet measured by a person; samples checked by eye by Claude were all on the ball |
| Audit job | [Ball spot check, 100 cards](http://merlin:8011/ball_check?dataset=ball_spot_check&source=list&job=j-8b350c8742d9) (`j-8b350c8742d9`): 80 automatic, 10 + 10 controls |

Many of the human labels are densely packed, where there is nothing left to label around them. Five distinct frames
for *each* label is therefore out of reach for those; the check is not changed by this.

## Status of the done checks

| Check | State |
|---|---|
| 1. Automatic labels >=95% right on a random human audit | **Not met**: not measured; audit job `j-8b350c8742d9` has no answers yet |
| 2. Each human label yields >=5 usable training frames | **Not met**: see the trial numbers above |
| 3. A model retrained with them beats human labels alone on the untouched eval matches | **Not met**: not started |

## Finishing the full run

`plan --max-mb 600 --shard I/21` (`heavy` copies at most 1 GB per job). Only shards 0 to 10, the ones with the most
frames to gain, were queued on 2026-12-27; 11 to 20 never were. Their job ids are in `data/shard_jobs.txt` of the
`ball-auto` worktree. When they have run:

    while read i id; do heavy wait $id; done < data/shard_jobs.txt     # brings data/ball_auto_raw$i back
    python -m footy_track.scripts.ball_propagate labels --raw data/ball_auto_trial_raw data/ball_auto_raw*

`labels` rebuilds the files from the raw tracks given to it, so always pass all of them. It will list what is missing:
the shards never queued, and any clips a shard did not reach. A shard may be cut off at the 1 h limit, so give `track`
`--time-limit 3000` (seconds; it stops between clips and exits cleanly, keeping the finished ones).

To run only what is missing, make new shards under new names (`track` skips clips that already have a file in `--out`,
and `plan` empties its `--stage` folder). Count the shards, stage **all** of them, then queue them: staging uses the
raw results present at that moment, so more arriving in between changes the shard numbers.

    RAW="data/ball_auto_trial_raw $(ls -d data/ball_auto_raw*)"
    python -m footy_track.scripts.ball_propagate plan --stage data/ball_auto_rerun --skip-tracked $RAW \
        --max-mb 600 --count-shards                                                              # prints K
    python -m footy_track.scripts.ball_propagate plan --stage data/ball_auto_rerun$I --skip-tracked $RAW \
        --max-mb 600 --shard $I/$K                                                               # for I in 0..K-1
    heavy --gpu --with data/ball_auto_rerun$I --out data/ball_auto_raw_rerun$I <gpu python> \
        -m footy_track.scripts.ball_propagate track --stage data/ball_auto_rerun$I \
        --out data/ball_auto_raw_rerun$I --time-limit 3000

Delete a stage folder once its raw results are back.

## For the trainer

`ball_detector external --data-root /mnt/storage/footy_data --labels /mnt/storage/footy_data/ball_auto/anchor_prop_v1
--name auto_prop` (branch `feat/ball-train2`) reads the files and keeps `distinct` rows; leave that item directory out
of `tiles --items` to train without them.
