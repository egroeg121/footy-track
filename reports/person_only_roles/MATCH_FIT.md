# Trial: learn the kits once per match, apply clip by clip (T-50)

One match (Arsenal v Man City), 41 held-out odd clips, 2,051 tracklets, truth and metrics of `score_v2.py`. Code:
`scripts/match_fit.py`; numbers: `results_match_fit.json` (240 fits: 12 sample sizes, 20 seeds each). Nothing in
`src/` changed. `fit_auto` is used with its defaults.

## Answer

**Yes, the referee reaches about the pooled numbers from a small sample; the typical fit does, not every fit.**
The model is fitted on N clips spread through the match, a few frames each (all people in them), and applied through
the shipped per-clip sampling and `segment_labels`.

| clips x frames | people (median) | ref P median [min, max] | ref R median [min, max] | GK recall median [min, max] | bad referee fits | GK collapses |
|---|---|---|---|---|---|---|
| shipped, per clip | | .31 | .29 | .57 | | |
| pooled, 82 clips | | .95 | .70 | .84 | | |
| 10 x 1 | 166 | .83 [0, .95] | .73 [0, .87] | .69 [0, .97] | 8/20 | 7/20 |
| 10 x 4 | 665 | .84 [.51, 1] | .73 [.03, .83] | .79 [0, .95] | 5/20 | 5/20 |
| 10 x 8 | 1320 | .87 [.51, .95] | .70 [.50, .79] | .79 [0, .97] | 2/20 | 4/20 |
| 30 x 1 | 505 | .86 [.81, .98] | .69 [.09, .83] | .83 [0, .94] | 1/20 | 4/20 |
| **30 x 4** | 1994 | **.94 [.72, .95]** | **.72 [.59, .78]** | **.85 [.65, .95]** | 0/20 | 0/20 |
| 30 x 8 | 3976 | .87 [.82, .95] | .72 [.59, .77] | .84 [0, .90] | 0/20 | 2/20 |
| 82 x 4 | 5438 | .91 [.71, .95] | .71 [.65, .75] | .81 [.75, .91] | 0/20 | 0/20 |
| 162 x 4 | 10806 | .91 [.68, .95] | .72 [.64, .76] | .81 [.71, .90] | 1/20 | 0/20 |
| 162 x 16 | 43167 | .94 [.83, .95] | .70 [.62, .79] | .82 [.72, .90] | 0/20 | 0/20 |

Bad referee fit: P < .7 or R < .5. GK collapse: recall < .6. The other rows are in the JSON. The pooled baseline is
rescored here through the shipped apply sampling, hence .70/.84 where the README has .71/.80. Medians meet the
.95/.71/.80 target on recall and keeper; precision is .83 to .94 by config and often short of .95. The detector's
referee class (.96/1.00) is still far better on recall.

## A label-free check for a bad fit

Computed from the fit frames only.

- **Share classed referee does not work.** The bad match fits sit inside the good range
  (bad .04 to .12, good .05 to .13): a weak fit tends to miss referees, not to take a team. It flags 0 of 17 at .15. It does not separate the bad per-clip fits either
  (.04 to .15, good ones up to .18), including `seg000` with its sunlit City kit picked (.12).
- **Agreement with the detector's referee class works for collapses only.** `kit_agrees_with_detector_ref` = of
  the people the detector calls referee, the share the kit model also calls referee. Below .6: catches all 5
  collapsed fits (P < .5 or R < .4) of 240 and flags none of the 223 good ones. Over all 17 bad fits it catches
  only 8: it does not see a mildly weak fit (agreement .7 to .94). The threshold was read off seeds 0-9 (which looked
  better: 6 of 7); on seeds 10-19 it caught 2 of 10, including both collapses, with no false alarm at .6.
  It costs nothing (the detector class is already there) but leans on the detector, and was chosen on this match.
- **Keepers:** a fit with no goalkeeper mode (`gk_share == 0`) is a sure failure (14 of 24 collapses, 0 false
  alarms). The other 10 are not caught. Counting two keeper kits is useless (most good fits have one class).

## Cost

Fit frames are read by seeking (checked frame exact on 4 frames of one clip): 30 x 4 = 120 frames took **53 s**
wall (one process, machine load 25 to 33 on 16 cores, so a quiet machine should be faster). Over all 2,592 frames
it was 0.64 s a frame at load 20 to 60, i.e. about 14 min for 162 x 4 at that rate. The fit itself is a few seconds
at most (not timed separately). Applying needs the per-clip colour reading the pipeline already does.

## Not checked

- One match, referee truth AI-verified, goalkeeper truth partly chosen by colour (see README).
- The job stage itself (two passes) is not built; teams.py was not rerun.
- "Held out" clips' frames are in the fit sample (unlabelled), as a real match-wide pass would have them.
- Sample-size choice (30 x 4) is read off the held-out scores, so it is mildly optimistic. 30 x 4 beating 30 x 8
  is likely noise.
- Apply samples were extracted for the 41 scored clips only; sampled clips are evenly spaced, frames random among
  16 evenly spaced per clip.

## Reproduce

```
python scripts/match_fit.py extract --cache <dir>   # about 40 min on a loaded machine
python scripts/match_fit.py score --cache <dir> --features <extract_colour.py output> --out results_match_fit.json  # about 20 min
```

## The match model in `src/footy_track/identity`

`match_kits.py`: 30 clips x 4 frames, then 15 `fit_auto` fits on bootstrap samples of those frames that vote
(referee at half the votes, goalkeeper at 0.6), referee and goalkeeper modes favoured (distance x 0.85 and x 0.75).
Boxes touching the top or bottom of the frame are not read. Scored by `scripts/match_stable.py`, 20 random samples,
41 held-out odd clips, `results_match_stable.json`.

| held-out, over 20 samples | min | median | target | samples meeting it |
|---|---|---|---|---|
| referee precision | .961 | .964 | .90 | 20 |
| referee recall | .711 | .786 | .70 | 20 |
| goalkeeper recall | .832 | .928 | .75 | 20 |
| goalkeeper precision (known) | **.869** | .973 | .95 | **14** |
| team right where assigned | .988 | .989 | .98 | 20 |

**Goalkeeper precision misses the target in 6 of 20 samples.** All 20 fits passed the fit check.

How held-out data was used. Votes and scales were chosen on the even clips and then scored on the odd ones: referee
precision was .80 to .81, short of .90 in every sample. Looking at the held-out errors showed one heavily weighted
City player cut off by the bottom of the frame, whose "torso" was his hair. Cut-off boxes were then dropped, a
change found on held-out data (on even clips it changes almost nothing), and the clips scored again: that is the
table. Referee precision therefore rests on this second look. Keeper figures did not change with it.

Limits:
- One match. The weighted referee precision can hinge on one tracklet (that one weighed 149 of the sample).
- Keeper precision counts only labelled tracklets. About 4,000 to 6,000 detections called goalkeeper have no truth
  (the earlier pooled and per-clip fits had about 4,500).
- On even clips referee precision is about .62, from one coach tracklet of weight 149; without coach-only tracklets
  (the pipeline drops the detector's coaches before tracking) it is .91 or better.
- The detector-agreement check was not seen to fire here; it is tested on synthetic data only.
- Cost, one run on a loaded machine (load about 25 on 16 cores): reading 120 frames 77 s, the 15 fits 36 s, a 26 KB
  model file.
