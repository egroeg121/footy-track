# Automatic ball labels from human ones (T-75)

The aim is more training frames for the ball detector without more labelling: follow every human-confirmed ball
into the frames around it.

## How a label is made

1. **Anchors**: every ball a person drew or confirmed (sidecar tags `labeller` / `human_checked`, Ball Check `ball` /
   `corrected`) on a `train` clip of a registered match. Held-out matches and in-match eval clips are never read.
2. Two methods follow the ball up to 4 s forwards and backwards from each anchor, sharing only the anchor box:
   RT-DETR candidate linking with camera-motion compensation, and SAM2.1 small on a 512 px crop.
3. A frame is kept only where both agree. A direction stops at the first disagreement, a camera cut, a human
   "no ball" frame, the next human label or a human-rejected position. Where two anchors disagree the frame is dropped.

The label box is the detector's. `distinct` marks frames that add a picture: at least 0.2 s from every other counted
or human-labelled frame, and either at least 1 s away or with the ball 16 px or more elsewhere on screen. The rest are
near-duplicates and should not be counted as new information.

## Commands

See the docstring of `footy_track/scripts/ball_propagate.py`: `plan`, `track` (GPU, through `heavy`), `labels`,
`render`, `store`, `audit`. All steps can be rerun. `store` and `labels` replace their earlier output.

## Where the labels are, and how to leave them out

| | |
|---|---|
| Files | `/mnt/storage/footy_data/ball_auto/anchor_prop_v1/<clip>.jsonl` |
| Row | `frame_index`, `bbox` {x, y, w, h normalised, top-left}, `tags` [`in_play_ball`, `ball_auto_prop`], `clip`, `match`, `det_conf`, `agree_px`, `anchor_frame`, `distinct`, `method` |
| Feature store | `detection` rows, source `ball_auto_prop`, run `ball_auto_prop_v1`, `reviewed = false`, no `frame_label_state` |

Nothing reads them by default: the training export takes `hand_label` and reviewed boxes of complete frames only,
and the dataset snapshots take sidecar imports only. A trainer opts in by reading the files.

## Claude check of mining cards

`footy_track/scripts/ball_auto_verify.py` asks Claude about unanswered training mining cards whose box is on a
tracker track, after scoring the same rule on cards a person already answered. Measured 2026-12-27 on 100 such cards:
53 accepted, 50 right (94.3%), against 77% for the tracker alone. The bar is 95%, so **nothing was accepted**.

## Results so far (2026-12-28, trial only)

40 anchors, one per clip, spread over 38 train matches:

| | |
|---|---|
| Automatic labels | 2,097 |
| Distinct | 314 (near-duplicate share 85%) |
| Distinct per anchor | mean 7.8, median 6; 21 of 40 reach 5, 9 give none |
| Accuracy | not yet measured by a person (job "Ball auto-label audit", 100 cards); samples checked by eye by Claude were all on the ball |

There are 1,706 human labels on train clips, many of them densely packed, where there is nothing left to label around
them. Five distinct frames for *each* label is therefore out of reach for those; it has to be judged on isolated ones.

## Finishing the full run

`plan --max-mb 600 --shard I/21` (`heavy` copies at most 1 GB per job). Shards 0 to 10, the ones with the most frames
to gain, were queued on 2026-12-27; their job ids are in `data/shard_jobs.txt` of the `ball-auto` worktree. When they
have run:

    while read i id; do heavy wait $id; done < data/shard_jobs.txt     # brings data/ball_auto_raw$i back
    python -m footy_track.scripts.ball_propagate labels --raw data/ball_auto_trial_raw data/ball_auto_raw*
    python -m footy_track.scripts.ball_propagate store --db <feature store> --backup

`labels` rebuilds the files from the raw tracks given to it, so always pass all of them. A shard that hits its 1 h
limit returns the clips it finished. Delete `data/ball_auto_stage$i` once `data/ball_auto_raw$i` is back.

## For the trainer

`ball_detector external --data-root /mnt/storage/footy_data --labels /mnt/storage/footy_data/ball_auto/anchor_prop_v1
--name auto_prop` (branch `feat/ball-train2`) reads the files and keeps `distinct` rows; leave that item directory out
of `tiles --items` to train without them.
