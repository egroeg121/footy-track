# Multi-frame ball verifier (T-72)

Goal: pick the ball among the detector's candidates by looking at pixels across neighbouring
frames, so the offline path stops choosing boots, spare balls, heads and line marks.

## What it is

For every detector candidate (RT-DETR `rtdetr_1920_v11` at 1280, confidence >= 0.02):

1. **Crop stack**: 96 px crops at frames t-4, t-2, t, t+2, t+4, centred on the same pitch spot
   (camera motion from LK optical flow, partial affine). A parked ball or a line mark stays
   still in the stack; a ball in play does not.
2. **CNN**: ResNet-18 with a stride-1 stem over the 15 channels, pooled over the whole crop
   and its centre.
3. **Fusion**: a small gradient-boosted model over the CNN logit and trajectory features
   (camera-compensated staticness, nearest candidate at t±1, 2, 4, box size, confidence).
4. **Path**: `p_ball` rides on `BallCandidate`, and `ViterbiBallTracker` uses its log-odds as
   the emission in place of the confidence bands.

Labels: human marks, human-checked VitTrack marks and Ball Check verdicts of clips whose
`splits.split_of_name` is `train`. `arsenal_example` is train by the register but is the
project's clean dense test clip, so it is scored and never learned from. Folds are whole
matches; every number below comes from a model that did not see the match.

## How to run

```bash
# where the labels and split registers are (merlin); clips/ is a folder of symlinks to copy to the GPU box
python -m footy_track.scripts.ball_verifier manifest --out D/manifest.json
# GPU box
python -m footy_track.scripts.ball_verifier extract --manifest D/manifest.json --clips D/clips --work D/work \
    --weights model_saves/detector/rtdetr_1920_v11/best.pt
python -m footy_track.scripts.ball_verifier train --manifest D/manifest.json --clips D/clips --work D/work --model M
# CPU: fusion features and Viterbi weights
python -m footy_track.scripts.ball_verifier tune --manifest D/manifest.json --work D/work --model M --out M/tune.json
# score any candidate cache (e.g. ball_bench's), then replay it with the tuned Viterbi
python -m footy_track.scripts.ball_verifier score --model M --cache CACHE --videos CLIPS --out SCORED
```

Optional: `allow` + `autolabel` make pseudo-labels from mined train-match video (`train --extra`);
`sweep-crops` + `sweep` search the crop model's inputs and training (`train --config`).
