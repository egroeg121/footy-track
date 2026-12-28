# Multi-frame ball verifier (T-82)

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

## Results on TRAIN-side held-back matches

v1 (2026-12-27): 230 clips, 9015 labelled candidates, four folds by match. F1 at 10 px of the
tracked path on the labelled frames. "Dense" is the few fully labelled clips, "sparse" one-off
frames from about 30 matches; the score is their mean.

| run | score | F1 | precision | recall | dense F1 | sparse F1 | sparse wrong |
|---|---|---|---|---|---|---|---|
| online (production tracker) | .849 | .868 | .887 | .849 | .888 | .811 | 53 |
| viterbi, detector confidence | .867 | .882 | .935 | .834 | .897 | .836 | 40 |
| viterbi, confidence, tuned | .872 | .886 | .937 | .840 | .901 | .842 | 38 |
| consensus, detector confidence | .881 | .893 | .933 | .856 | .907 | .854 | 36 |
| viterbi, verifier `p_ball` alone (CNN), tuned | .766 | .797 | .790 | .805 | .831 | .700 | 96 |
| viterbi, fused `p_ball` alone, tuned | .790 | .818 | .812 | .823 | .847 | .732 | 83 |
| consensus, confidence + 0.5 CNN (untuned) | .890 | .902 | .940 | .867 | .915 | .864 | 29 |
| consensus, confidence + 0.8 CNN (untuned) | .890 | .902 | .939 | .867 | .914 | .866 | 28 |
| viterbi, confidence + 0.3 CNN, tuned | .890 | .900 | .943 | .861 | .910 | .869 | 24 |

What this showed:

- **Candidate AP is not the goal.** The fused model has AP .94 against .52 for confidence, yet
  as the emission it tracks far worse. It never saw low-ranked candidates as negatives, and
  loose boxes of the ball (10 to 30 px off) were left out of training, so it scores them high.
- **As a correction it helps**: `p = sigmoid(confidence log-odds + w * CNN logit)`
  (`apply.corrected`), flat for w from 0.3 to 0.8 under consensus.
- The gain on TRAIN-side data is small (about one F1 point over consensus); most of it is fewer
  wrong picks on the many-match frames.

## Panel, dev half (`ball-eval-v1`, held-out matches)

2026-12-28, model v1 (trained on 1280 candidates of TRAIN clips), F1 at 10 px, difference paired
against the same detector's `consensus`. "Default" and "tuned" are the Viterbi weights; tuned means
tuned on TRAIN data. The weight-0 control gives the baseline back (1920: .809, difference .000).

| run | F1@10 | diff (95% CI) | recall | precision | false-ball |
|---|---|---|---|---|---|
| 1920 consensus (baseline) | .809 | | .774 | .847 | .480 |
| 1920 consensus, conf + 0.5 CNN | .813 | +.004 (-.007, +.015) | .766 | .866 | .352 |
| 1920 viterbi, conf + 0.3 CNN, default | **.836** | **+.027 (+.002, +.051)** | .784 | .895 | .294 |
| 1920 viterbi, conf + 0.3 CNN, tuned | .834 | +.025 (-.000, +.051) | .787 | .887 | .309 |
| 1920 viterbi, confidence, its own tuned weights | .816 | +.007 (-.014, +.028) | .789 | .845 | .547 |
| 1920 viterbi, confidence, the verifier's weights | .808 | -.001 (-.023, +.019) | .787 | .831 | .593 |
| 1280 consensus (baseline) | .798 | | | | .459 |
| 1280 consensus, conf + 0.5 CNN | .823 | +.026 (+.009, +.043) | .768 | .887 | .280 |
| 1280 viterbi, conf + 0.3 CNN, tuned | .828 | +.031 (-.000, +.066) | .783 | .879 | .422 |

The gain is the verifier's, not the weight tuning's: confidence gains nothing from either set of
tuned weights. At 1920 the recall ceiling of the candidates is .836 at 10 px, so what is left is
mostly the detector's.
