# Ball-only detector (T-71)

Goal: a clearly better ball detector for offline multi-frame tracking. It is judged by the ball track's F1@10px on the held-out panel (`ball_bench`, T-70). Model and settings are picked on train-side validation only, never on the panel.

## Method

Code: `src/footy_track/ball_detector/`, CLI `python -m footy_track.scripts.ball_detector`.

- One class, `in_play_ball` (the production name, so inference and `ball_bench` read the weights unchanged). There are no players, so unlabelled players cannot become background.
- Training images are 960 px tiles cut from 1920x1080 frames, with the ball at a random position. The model sees the ball at its full-frame size and runs on whole frames at `imgsz=1920`.
- Ball-free tiles come from boxes a person or the track rejected, "no ball" frames and random background.
- A frame with only a "not ball" verdict has no known ball position, so only a 384 px area round the rejected box is used, padded with grey.

### Label sources (each can be switched with `tiles --sources`)

| switch | what |
|---|---|
| `hand_sampled` | `ball_gt_marks_ball_train_v1`: marks and Ball Check verdicts on randomly sampled training frames |
| `human` | dense hand marks, other Ball Check verdicts, Ball mining verdicts, the `ball_v2` and recovered Ball Check part of `ball_v4` |
| `v11` | the Roboflow v11 part of `ball_v4` |
| `pseudo` | track-agreement auto-labels (below) |
| `external` | another producer's sidecar labels, imported with `external --labels <dir> --name <name>` and added with `--items` |

Validation is the same whatever is switched on, so runs with and without a source are comparable.

### Auto-labels

From the whole-clip detector output on train matches (`ball_mining_infer`, production RT-DETR). Candidates are linked forwards and backwards at constant velocity, after removing the camera motion measured from tracked players. A frame is labelled when one detection lies on an accepted chain in both directions. An accepted chain has at least 12 detections, one confident one and real movement, which drops parked spare balls. Low-confidence detections inside a chain are kept as hard positives, and the other confident boxes of those frames become rejected boxes. Crowd and close-up shots, very large boxes and the top band of the frame are dropped. At most 30 frames per clip.

In a first 128-crop visual sample most boxes were on the ball. The errors were crowd shots, a ball boy holding spare balls and a referee's shirt, which led to the size, height and player-count filters. The filtered set has not been re-sampled by eye yet.

### Leakage guard

`ball_detector.items.check` runs on every write and every read of a label store. A held-out match is refused everywhere, and an eval or held-back clip is refused for training. One train clip in four is held back to validate on. Roboflow v11 names are mapped to clips by the `ball_v4` provenance file, and their split is re-derived from today's registers. Tests: `tests/ball_detector/`.

## Why earlier ball retrains did not help

`ball_v2` to `ball_v4` fine-tuned the production RT-DETR-L on whole 1920 frames at batch 1. `ball_v4` had 1,499 training images, 1,266 of them from older seasons and only 233 from 2026-27. Panel recall and precision for `ball_v3` were within noise of production (knowledge base, ball-only vs joint). The first pilots were also broken by `warmup_bias_lr=0.1` with an explicit optimizer.

## Sweep plan

Successive halving, cheap to expensive, each GPU job under 2 hours. Selection is on validation frames at 10 px.

1. Model size and family, 4 epochs: YOLO11 s/m/l, YOLOv8s-P2 (small-object head), RT-DETR-L from COCO and from production (`sweeps/rung1a.json`, `rung1b.json`).
2. Settings on the best one or two: training `imgsz`, `lr0`, scale, motion blur, mosaic, freeze, share of ball-free tiles, label sources. Inference at 1920 and 2560.
3. One long run of the winner.

`scripts/optuna_sweep_object_detector.py` is not used: it searches 10 to 5,000 epochs on a multi-class Roboflow version and scores mAP on the training layout.

## Data built

`tiles_v1` (desktop `~/ball_train2/tiles_v1`): 9,430 training tiles (7,633 with a ball, 1,797 without) and 846 validation tiles.

Full frames by source (desktop `~/ball_train2/human_v1`, `pseudo_v1`):

| switch | training frames | validation frames |
|---|---|---|
| `hand_sampled` | 510 | 169 |
| `human` | 1,052 | 246 |
| `v11` | 253 | 296 |
| `pseudo` | 2,499 (842 of them hard positives, from 109 train clips of 5 matches) | none, never validates |
| `external` | none yet | none, never validates |

The validation `v11` frames include clips production was trained on, so compare with production on `hand_sampled` first.

## Runs

GPU limits found on 2026-12-27: the live inference web server holds 2.4 GB of the 8 GB, and a heavy job on the desktop has 6 GB of system memory. RT-DETR-L and YOLO11l at batch 4 ran out of GPU memory, and 4 dataloader workers ran over the system memory limit.

### Rung 1, validation frames (10 px, best F1 threshold, inference at 1920)

The `all` column is mostly `ball_v4` frames, some of which production was trained on. `hand-sampled` (112 full frames with a ball) is the unbiased column.

| model | epochs, batch | train time | frames/s | hand-sampled F1 / P / R / any-candidate | all F1 |
|---|---|---|---|---|---|
| production RT-DETR-L (multi-class) | - | - | 7.6 | 0.670 / 0.810 / 0.571 / 0.696 | 0.912 |
| `r1_yolov8s_p2` | 4, 5 | 27 min | 26.3 | 0.707 / 0.814 / 0.625 / 0.732 | 0.859 |

Frames/s includes JPEG decode, measured while the inference server shared the GPU. On 112 frames the 0.04 difference is about 4 frames, so it is not yet established.

Still queued on 2026-12-27: `r1_yolo11s`, `r1_yolo11m` (job `20261227-212004-1424`), `r1_yolo11l`, `r1_rtdetr_l_prod` (`20261227-212005-d032`). Results append to desktop `~/ball_train2/runs/rung1/results.jsonl`. To re-submit a rung (finished configs are skipped), from this checkout:

```sh
D=/home/george/ball_train2
heavy --gpu --timeout 2h --env FOOTY_DATA=$D/data --env FOOTY_MATCH_SPLITS=$D/registers/match_splits.json \
  --env FOOTY_CLIP_SPLITS=$D/registers/clip_splits.json --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/george/code/jobs-cache/footy-venv/bin/python -m footy_track.scripts.ball_detector sweep \
  --configs src/footy_track/ball_detector/sweeps/rung1a.json --data $D/tiles_v1/data.yaml --items $D/human_v1 --project $D/runs/rung1
```

The split registers in `~/ball_train2/registers` are copies of 2026-12-27; copy them again from `/mnt/storage/footy_data` before building new data.

### Panel

Not scored yet. A ball-only model has no player boxes, so in `ball_bench` any tracker feature that uses players needs them from the production detections.
