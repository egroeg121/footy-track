# Ball benchmark (`ball_bench`, T-70)

One command that scores a detector plus a tracker on the hand-sampled panel `ball-eval-v1` (9 held-out matches,
24 five-frame windows each). Every model improvement cycle (`docs/todo.md`, T-70..T-73) is judged by it.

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

`--tracker` is `top1:conf=0.5` (best candidate per frame, no tracking), `online`, `bidirectional`, `viterbi`
(each takes `:key=value,...`), or `your.module:function[:key=value]`. Any callable
`(CandidateCache, **params) -> list[BallPoint]` works; it is called once per contiguous stretch of cached frames and
sees every candidate down to 0.02. The three built-in trackers get candidates >= 0.1 as in inference
(`cand_min_conf=` changes that).

New weights need only steps 2 and 3. A 4-channel (prior-conditioned) checkpoint runs with the prior channel empty.

## Caches

`ball_bench/cache/<sha8>-<imgsz>/<clip>.jsonl`: the `detection_replay` format, original frame indices, only the
planned ranges. Multi-class detectors also write `boxes/<clip>.jsonl` (`{"f": frame, "p": [[x,y,w,h,conf]]}`, players,
goalkeepers and referees >= 0.5) for camera-motion or foot features. Trackers see a +-200 frame window, not the
whole segment as inference does.

## Results
