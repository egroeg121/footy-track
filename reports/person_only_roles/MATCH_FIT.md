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
python scripts/match_stable.py --cache <dir> --features <extract_colour.py output> --out results_match_stable.json  # the match model in src/, below
```

`extract` skips every cache file that already exists, whatever code wrote it: after a change to how people are read
(`match_kits.read_people`, `kit_roles.sample_track_features`), use an empty `--cache` folder.

## The match model in `src/footy_track/identity`

`match_kits.py`: 30 clips x 4 frames, then 15 `fit_auto` fits on bootstrap samples of those frames that vote
(referee at half the votes, goalkeeper at 0.6), referee and goalkeeper modes favoured (distance x 0.85 and x 0.75).
When a clip is labelled, boxes touching the top or bottom of the frame are not read; the fit reads everybody (see
below). Scored by `scripts/match_stable.py`, 20 random samples,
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

## Keeper precision: what the false keepers are, and a fix that did not transfer

**The target (.95 in all 20 samples) is still not met: 14 of 20, as in the table above.**

**The code now matches the table.** The table was measured with a fit sample that read every person. The committed
code also dropped cut-off boxes from the fit, which had not been measured. On the even clips, with the same
labelling step for both, dropping them left one fit in 20 with keeper recall .50 (worst .73 when read), and dropping
boxes on the side edges too left 5 of 20 fits with no keeper at all. `read_people` reads everybody again.

**False keepers on the even clips**, by eye: the referee in black in low sun (by far the most detections), and short
spells of outfield players. Among predicted keepers with no truth label, 49 of 60 random detections were keepers
(82%). The other 11 were substitutes in bibs (4), outfield players or blurred fragments at the frame edge (6) and one
other (a person by the hoardings). There are about 6,000 unlabelled keeper detections per sample against 3,012
labelled ones, so **precision over everything called keeper is lower than the "known" figure**: with all 137 such
even tracklets judged by eye (`gk_unlabelled_even.json`), median .91, worst .87, .95 or better in 1 of 20 samples.

**Candidate, chosen on the even clips only:** (1) not a keeper if shorts and socks are nearer a team's mode than
0.6 times their distance to any keeper mode; (2) keeper distance factor .75 to .70; (3) when labelling, skip boxes
cut off by the side edges as well as top and bottom.

| 20 samples, min / median (samples meeting) | even, before | even, candidate | held-out, table above | held-out, candidate |
|---|---|---|---|---|
| goalkeeper precision (known) | .948 / .981 (18) | .961 / .993 (20) | .869 / .973 (14) | **.819 / .958 (11)** |
| goalkeeper recall | .749 / .784 (19) | .749 / .800 (19) | .832 / .928 (20) | .829 / .907 (20) |
| referee precision | .857 / .913 (13) | .864 / .929 (14) | .961 / .964 (20) | .953 / .958 (20) |
| referee recall | .735 / .770 (20) | .740 / .773 (20) | .711 / .786 (20) | **.684 / .777 (19)** |
| team right where assigned | | | .988 / .989 (20) | .989 / .989 (20) |
| keeper precision, unlabelled judged by eye | .871 / .909 (1) | .917 / .957 (12) | | |

It was scored on the held-out clips once, was worse, and was **not shipped**
(`results_match_stable_keeper_candidate.json`).

**Held-out looks made for this work:** that one scoring run, then crops of the candidate's false keepers (36 random
detections) and of 60 random predicted keepers with no truth. Nothing was changed because of the crops. Not shipping
the candidate is a decision made on the held-out score. The false keepers there were all officials: one referee in
black in low sun (called keeper in all 20 samples, up to 125 detections), other officials and linesmen with yellow
flags. Of the 60 unlabelled ones, 56 were keepers and 4 officials. These were the candidate's predictions, not the
shipped model's.

**Why it is hard here.** There are 1,793 labelled keeper detections on the held-out clips, so about 95 false ones fail a
sample, and one referee tracklet alone can supply more than that. Not tried: rejecting a keeper whose shorts and
socks look like the referee's (suggested by the even clips as well as the held-out crops, so it could be chosen on
even; but a third held-out score on this match would not be a clean test, and a second match would).

## Real detector, job runner, 30 held-out clips (T-50 done item 5)

Run 2026-12-26 through `JobRunner` as one match (pre-cut job, `person_only`, scratch jobs directory, RTX 2070):
30 odd clips spread evenly over `arsenal_mancity_20250925` (seg 001, 005, 011, ... 157), stride 1, imgsz 1280,
`rtdetr_1920_v11/best.pt` (the production weights). Teams by `inference/teams.py --job-dir` (a job without
calibration gets no teams on its own). Nothing crashed and the wiring needed no fix.

**The fit passed its own check** (`reliable: true`): 1,922 people sampled, the kits agree with 149 of the detector's
167 referees (.89), referee share .094, goalkeeper share .027. All 30 clips took the referee from the kits.

**Timings:** 18,970 frames; job 1,504 s (detection, fit, roles, overlays), of which the kit fit 57 s; median
detection 22 fps; team backfill 64 s.

**Output:** 265,566 player, 25,680 referee and 6,505 goalkeeper boxes (detected, not interpolated). 1,696
tracklets could not be read (no usable crop) and stay `player`. 9% of player boxes have no team.

**Judged by eye** by an AI agent on upscaled crops (wider context for doubtful ones). Uniform random samples,
seed 50. One fit and one match, so this does not replace the 20-sample table above, and it is not scored the same
way: it counts boxes, and it includes people off the pitch.

| what | right / judged | |
|---|---|---|
| referee precision, 80 random referee boxes | 69 / 80 | .86 |
| referee precision, everybody in 40 random frames | 43 / 51 | .84 |
| referee recall, same frames | 43 / 53 | .81 |
| goalkeeper precision, 80 random keeper boxes (4 unreadable slivers left out) | 68 / 76 | .89 |
| goalkeeper precision, random frames | 11 / 12 | .92 |
| goalkeeper recall, random frames | 11 / 16 | .69 |
| team right, random player boxes that have a team (120 drawn) | 105 / 106 | .99 |
| team right, 60 random boxes of team A (Arsenal) | 57 / 59 | .97 |
| team right, 60 random boxes of team B (City) | 53 / 59 | .90 |

"Referee" includes assistant referees. The frame sample is 610 people; its referee and keeper counts are small.

What goes wrong:

- **Referee, false:** in the 80 boxes, 7 are people off the pitch (manager, coach, stewards or photographers, a
  spectator), 3 a player or keeper, 1 an unreadable sliver. In the random frames, 7 of the 8 are Arsenal players
  in deep shade and 1 a tangle of players.
- **Referee, missed (10):** 7 assistant referees on the far touchline, 3 the referee in bright sun.
- **Keeper, false (8 of 76):** 3 officials, 1 assistant's flag, 3 outfield players, 1 steward.
- **Keeper, missed:** all 5 are City's keeper in green, labelled `player` (some then get a team).
- **Team:** nearly every error seen is an Arsenal player called City.

The referee and keeper figures here are **below the levels of check 2** (precision .90 / .95, recall .70 / .75),
apart from referee recall. The frame-sample recall for keepers and the shaded-player errors are worse than the
earlier scoring suggested. No model, threshold or target was changed.

Contact sheets (not committed, public repository): `reports/person_only_roles/real_run/` in the worktree,
with `manifest.json` naming every crop.
