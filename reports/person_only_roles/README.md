# Person-only roles from kit colour, v2: team, referee and goalkeeper

> The crop sheets (`*.png`) are cut from broadcast footage, so they are not committed to this public repository.

The detector's person classes are collapsed to `person`, and the referee **and the goalkeepers** come from kit colour
alone (teams come from `inference/teams.py`, as they do without this option). v1
([`README_v1_torso_only.md`](README_v1_torso_only.md): one torso median, "outlier = referee") reached referee P/R .72/.76
and found no goalkeepers. This version fits explicit kit classes: team 0, team 1, referee, goalkeeper kit 0 / 1. Code:
`src/footy_track/identity/kit_classes.py` (model), `kit_roles.py` (video stage). No model was trained; no tracklet
or label file was changed.

**Scope.** Arsenal v Man City, one match. Colour features were extracted for 82 of its 162 clips (clip number mod 4 is
0 or 1; 4,335 tracklets of at least 25 detections). Tuning and seeds used the 41 even-numbered clips; "held out" means
the other **41 odd-numbered clips** (2,051 tracklets).

## Answer

**What the pipeline ships (a kit fit per clip) does not work for the referee.** The good numbers come from one fit
pooled over all 82 clips, which the pipeline cannot do.

| held-out odd clips | **shipped: fit per clip** | not shipped: one fit pooled over 82 clips | detector (segment vote) |
|---|---|---|---|
| referee P / R (linesman counted as referee) | **.31** [.13,.88] / **.29** [.12,.54] | .95 [.88,1.0] / .71 [.55,.89] | .96 / 1.00 |
| referee proper found / linesman found | 39% / 13% | 84% / 51% | |
| goalkeeper recall (1,793 known keeper detections) | **.57** | .80 | no keeper class |
| goalkeeper precision on known tracklets (false keeper rate of known others) | .97 (0.2%) | .99 (0.12%) | |
| AI-verified player detections called referee | 7% | 0.1% | |

Team (`teams.py` on the rows left `player`, per clip with the first clip as reference, on human jersey labels):
**.989** where a team is assigned, 99.9% of labelled outfield detections get one. The labelled tracklets are tall and
readable ones, so this is optimistic.

Why per clip is so much worse: a clip holds few officials, often under the 4% of people a mode needs to be picked as
the referee, and the mode farthest from both kits is then a team's kit in some other light. On clip `seg000` (checked
by eye) a **sunlit City kit is picked as the referee mode** (77 tracklets of at least 10 detections, almost all City
players) while the black referee and linesmen stay `player` with no team. 12 modes instead of 8 does not fix that clip
(56 referee tracks against 65). Nothing was tuned on the held-out clips to improve these numbers.

Real runs on `seg000` (tuning clip), crops checked by eye: over the whole clip (frozen tracklets, all frames)
`teams.py` separates the two teams with a few stray tracklets and the kit referee is wrong as above; goalkeepers are
right (3 of 3). A real-detector `--person-only --stride 5 --max-frames 120` run gets the officials right (5 of 5
tracklets called referee, some other official segments missed) but `teams.py` there splits sunlit from shaded players
and mixes the teams. It does the same with the option off, on the same detections.

The pooled fit by eye: `predicted_ref_gk.png` (random held-out tracklets): 38 of 40 predicted goalkeepers are
goalkeepers, about 32 of 40 predicted referees are officials, the other 8 staff in dark jackets. That sheet says
nothing about the per-clip fit.

## Method

Features per crop: median Lab of the non-grass pixels of three horizontal bands of the box: torso (18-48% of the
height), shorts (50-66%) and socks (80-95%), lightness weighted 0.3, shorts 0.6 and socks 0.4 (every 5th detection of
every gap-free run and its last one, tracklets of at least 5 detections; the pooled measurement,
`scripts/extract_colour.py`, used tracklets of at least 25 only). No class labels. Shorts and socks are what tell a black referee in
sun from a shaded player and the green keeper from a black referee in shade; adding them lifted referee precision
from .79 to .95 and goalkeeper recall from .69 to .80.

**Automatic (`fit_auto`, default).** (1) The two kits by majority: densest colour, densest colour away from it,
trimmed 2-means. (2) 8 colour modes by k-means (a kit in sun, shade, floodlight). (3) The referee is the big
mode (at least 4% of people) farthest from both kits, the "last person". (4) Goalkeeper kits are small modes (0.2% to
4% of people) far from both kits and standing at the edge of play; goalkeeper modes close to each other merge into at
most two kits. (5) Every other mode joins the nearer team, growing outwards from the anchors. A person's class is
the class of the nearest mode; a segment is decided by its median feature; segments are cut at detection gaps and
sustained kit changes (`roles.py` cuts). A segment with fewer than 5 detections takes the class of the nearest longer
segment of its tracklet. A tracklet shorter than 5 detections stays `player`.

**Seeded (`fit_seeded`, measured only; the pipeline does not use it).** The same teams, plus a few example tracklets per referee / goalkeeper kit (what a person
could click once per match) whose colours give those classes their modes.

Truth: referee / linesman from the AI-verified roles (208 tracklets, weighted as before); teams from the 148 human
jersey labels; goalkeepers from the human labels (**only Donnarumma's 7 spans: there are no labelled Arsenal
keeper spans and the human `goalkeeper` flag is never set**) plus [`gk_truth.json`](gk_truth.json): 52 tracklets I
read off contact sheets (`cand_yellow.png`, `cand_green.png`), 34 City keeper
(neon yellow) and 18 Arsenal keeper (green). That is AI-verified, not human.

## Variants of the pooled fit (odd clips)

None of these is the shipped per-clip path. `team` here is the kit classes' own team split, which the pipeline no
longer uses (it gave wrong teams on `seg000`).

| variant | ref P | ref R | GK recall | GK precision (known) | team |
|---|---|---|---|---|---|
| auto, torso only | .785 | .686 | .695 | .975 | .996 |
| **auto, torso+shorts+socks (default)** | **.952** | **.705** | **.798** | **.986** | **.996** |
| auto, whole tracklet (no segments) | .858 | .726 | .915 | 1.00 | .989 |
| auto, no position cue for keepers | .952 | .705 | .798 | .986 | .996 |
| seeded, 1 seed per kit | .880 | .736 | .937 | .726 | .996 |
| seeded, 3 seeds per kit | .856 | .798 | .932 | .754 | .996 |
| seeded, 5 seeds per kit | .856 | .786 | .935 | .762 | .995 |
| seeded, 3 seeds, torso only | .821 | .852 | .922 | .395 | .995 |

- **Seeds buy recall, not precision.** Referee recall rises from .71 to about .80 and goalkeeper recall from .80
  to .93, but the false-keeper rate on known non-keepers rises from 0.1% to 3-4%. The spread between random draws of
  seeds is large (3 seeds: referee recall .71 to .92, keeper precision .66 to .93).
- **Segments:** for the referee they help precision (.95 vs .86) and cost a little recall; for keepers whole-tracklet
  is better (.92 vs .80 recall). Segments are kept because a whole-tracklet vote overwrites identity switches.
- **Position cue** (distance from the middle of the people in the frame, in spreads): no effect on this match.
- **Plain medians without grass masking** were worse for the automatic model ([`first_sweep.log`](first_sweep.log),
  an earlier run: referee .33/.14) and are not used.

## Fragility in the number of modes: not fixed, shown

Pooled fit, referee P / R and keeper recall by number of modes:

| modes | 6 | **8** | 10 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|
| referee P | .708 | .952 | .946 | .943 | .938 | .887 |
| referee R | .803 | .705 | .624 | .590 | .537 | .272 |
| keeper recall | .840 | .798 | .709 | .773 | .523 | .901 |

8 was chosen on even clips and is the pipeline's default. A production fit should check the picked referee mode and
fall back to the detector's referee class if it looks wrong.

## Failure cases (pooled fit; the per-clip fit adds the one above)

- **Linesmen** (51% found): shot against advertising boards and the crowd, the shorts and socks bands are mostly
  background. Coaches and staff in dark jackets are called referee 61% of the time; they share the "last person"
  colour. Neither was separated here.
- **Referee in sun:** washed-out black on a bright pitch.
- **Keepers:** the segment cut loses short pieces of a keeper track; keepers at the far end, small and blurred, drift
  to the nearer team.
- The same match, one referee kit (black), two vivid keeper kits (neon yellow, green): easy keeper kits. A keeper in a
  team-coloured kit, or a referee in yellow, would break the "far from both kits" rule; no other match was tried.

## Reproduce

```
python scripts/extract_colour.py --out <dir> [--shard i/n]      # a few hours on a loaded machine: stops after the first 82 clips here
python scripts/score_per_clip.py --features <dir> --out results_per_clip.json   # the shipped path, about 4 minutes
python scripts/score_v2.py --features <dir> --out results_v2.json               # pooled fit and variants
python scripts/final_sheet.py --features <dir> --out predicted_ref_gk.png
```
Any Python with numpy and OpenCV; the repo `src` is added to the path.

## Caveats

- One match; referee truth is AI-verified, not human; goalkeeper recall is measured against truth that is partly
  defined by colour (the candidate pools were chosen by torso colour), so it is optimistic for colours the pools missed.
  The human labels alone (Donnarumma, 7 spans) cover only the City keeper.
- Teams are assigned only on calibrated runs (or by the `inference/teams.py` backfill), as without this option.
