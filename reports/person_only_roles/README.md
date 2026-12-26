# Person-only roles from kit colour, v2: team, referee and goalkeeper

> The crop sheets (`*.png`) are cut from broadcast footage, so they are not committed to this public repository.

George's decision (2026-12-21, repeated 2026-12-23): the detector's classes are collapsed to `person`, and the
team, the referee **and the goalkeepers** come from kit colour alone. v1 ([`README_v1_torso_only.md`](README_v1_torso_only.md):
one torso median, "outlier = referee") reached referee P/R .72/.76 and found no goalkeepers. This version fits
explicit kit classes per match: team 0, team 1, referee, goalkeeper kit 0 / 1. Code:
`src/footy_track/identity/kit_classes.py` (model), `kit_roles.py` (video stage). No model was trained; no tracklet
or label file was changed.

**Scope.** Arsenal v Man City, **82 of 162 clips** (clips whose number mod 4 is 0 or 1, even and odd alike; colour
extraction was the slow part on a loaded machine): 4,335 tracklets of at least 25 detections. Every number below is on the
**held-out odd-numbered clips** unless it says "all"; tuning and seeds used even clips only.

## Answer

| default model (fully automatic, no clicks) | held-out odd clips | all 82 clips |
|---|---|---|
| referee P / R (linesman counted as referee) | **.953** [.88,1.0] / **.705** [.56,.89] | .799 / .715 |
| referee only: found / linesman found / coach called referee | 84% / 51% / 61% | |
| goalkeeper recall (1,793 known keeper detections) | **.796** | .775 |
| goalkeeper precision on known tracklets (false keeper rate of known others) | .985 (0.12%) | .992 |
| team accuracy where a team is assigned (human jersey labels) | **.995** | .996 |
| outfield players called referee / called keeper | 0.5% / 0% | |

Baselines for the referee: detector per frame .961 / .995, segment vote .964 / .998 (earlier report; the detector has
**no goalkeeper class**, so a goalkeeper score does not exist for it). So colour does **not beat the detector on the referee**:
precision is level with the detector, recall is 30 points lower, almost all of it linesmen (51% found) and coaches
(who are called referee 61% of the time, which an AI-label precision counts against it). The referee proper is found
84% of the time. Goalkeepers, which the detector cannot give at all, are found about 80% of the time with
about 1-in-100 false alarms.

Fresh eyes: `predicted_ref_gk.png` (top 5 rows predicted goalkeeper, bottom 5 predicted
referee, random held-out tracklets, 40 each; yellow border = no truth label, green = known right). By eye, **38 of 40
predicted goalkeepers are goalkeepers** (the two errors are one City and one Arsenal outfield player), and about **32
of 40 predicted referees are officials** (referee or linesman with flag); the other 8 are staff in dark jackets (a
coach, steward and others), none are players.

## Method

Features per crop: median Lab of the non-grass pixels of three horizontal bands of the box: torso (18-48% of the
height), shorts (50-66%) and socks (80-95%), lightness weighted 0.3, shorts 0.6 and socks 0.4
(`scripts/extract_colour.py`, every 5th detection, no class labels). Shorts and socks are what tell a black referee in
sun from a shaded player and the green keeper from a black referee in shade; adding them lifted referee precision
from .79 to .95 and goalkeeper recall from .69 to .80.

**Automatic (`fit_auto`, default).** (1) The two kits by majority: densest colour, densest colour away from it,
trimmed 2-means. (2) `n_modes` colour modes by k-means (a kit in sun, shade, floodlight). (3) The referee is the big
mode (at least 4% of people) farthest from both kits, the "last person". (4) Goalkeeper kits are small modes (0.2% to
4% of people) far from both kits and standing at the edge of play; goalkeeper modes close to each other merge into at
most two kits. (5) Every other mode joins the nearer team, growing outwards from the anchors. A person's class is
the class of the nearest mode; a segment is decided by its median feature; segments are cut at detection gaps and
sustained kit changes (`roles.py` cuts).

**Seeded (`fit_seeded`).** The same teams, plus a few example tracklets per referee / goalkeeper kit (what a person
could click once per match) whose colours give those classes their modes.

Truth: referee / linesman from the AI-verified roles (208 tracklets, weighted as before); teams from the 148 human
jersey labels; goalkeepers from the human labels (**only Donnarumma's 7 spans: there are no labelled Arsenal
keeper spans and the human `goalkeeper` flag is never set**) plus [`gk_truth.json`](gk_truth.json): 52 tracklets I
read off contact sheets (`cand_yellow.png`, `cand_green.png`), 34 City keeper
(neon yellow) and 18 Arsenal keeper (green). That is AI-verified, not human.

## Variants (odd clips)

| variant | ref P | ref R | GK recall | GK precision (known) | team |
|---|---|---|---|---|---|
| auto, torso only | .786 | .687 | .693 | .975 | .995 |
| **auto, torso+shorts+socks (default)** | **.953** | **.705** | **.796** | **.985** | **.995** |
| auto, whole tracklet (no segments) | .858 | .726 | .915 | 1.00 | .989 |
| auto, no position cue for keepers | .953 | .705 | .796 | .985 | .995 |
| seeded, 1 seed per kit | .880 | .737 | .935 | .725 | .996 |
| seeded, 3 seeds per kit | .858 | .799 | .930 | .754 | .995 |
| seeded, 5 seeds per kit | .857 | .787 | .933 | .761 | .995 |
| seeded, 3 seeds, torso only | .822 | .852 | .922 | .395 | .995 |

- **Seeds buy recall, not precision.** Referee recall rises from .71 to about .80 and goalkeeper recall from .80
  to .93, but the false-keeper rate on known non-keepers rises from 0.1% to 3-4% (precision on known keepers .75),
  and one seed is as good as five on average. The spread between random draws of seeds is large (3 seeds: referee
  recall .71 to .92, keeper precision .66 to .93): which tracklet you click matters more than how many.
- **Segments:** for the referee and team they help precision (.953 vs .858) and cost recall slightly; for keepers
  whole-tracklet is better (.915 vs .796 recall), because a short flicker segment on a keeper loses it. Not adopted:
  segments are what George asked for, and the whole-tracklet vote overwrites identity switches.
- **Position cue** (distance from the middle of the people in the frame, in spreads): no effect on this match,
  keeper colours are isolated enough. It stays as an optional guard for kits that are not.
- **Plain medians without grass masking** (green keeper kit has the hue of grass, so masking could remove it) were
  worse for the automatic model ([`first_sweep.log`](first_sweep.log): referee .33/.14) and are not used.

## Fragility in the number of modes: not fixed, shown

`n_modes` changes the answer, though precision stays high. Referee P / R and keeper recall by number of modes:

| modes | 6 | **8** | 10 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|
| referee P | .709 | .953 | .947 | .944 | .939 | .887 |
| referee R | .803 | .705 | .625 | .591 | .537 | .272 |
| keeper recall | .838 | .796 | .707 | .771 | .521 | .898 |

Growing the kits from anchors (so a kit split into more modes still joins its team) removes none of this: the
lost referee recall is sunlit referee modes that sit nearer a team than to the referee mode. 8 was chosen on even
clips. A production fit should check the picked referee mode (dark, small, mid-pitch) and fall back to the
detector's referee class if it looks wrong.

## Failure cases

- **Linesmen** (51% found): shot against advertising boards and the crowd, the shorts and socks bands are mostly
  background. Coaches and staff in dark jackets are called referee 61% of the time; they share the "last person"
  colour, as George expected. Neither was separated here.
- **Referee in sun** (14% of referee detections called player): washed-out black on a bright pitch.
- **Keepers:** the segment cut loses short pieces of a keeper track; keepers at the far end, small and blurred, drift
  to the nearer team. The 4,639 predicted-keeper detections with no truth label are mostly true keepers
  (38 of 40 sampled tracklets are).
- The same match, one referee kit (black), two vivid keeper kits (neon yellow, green): easy keeper kits. A keeper in a
  team-coloured kit, or a referee in yellow, would break the "far from both kits" rule; no other match was tried.

## Reproduce

```
python scripts/extract_colour.py --out <dir> [--shard i/n]      # a few hours on a loaded machine: stops after the first 82 clips here
python scripts/score_v2.py --features <dir> --out results_v2.json
python scripts/final_sheet.py --features <dir> --out predicted_ref_gk.png
```
(`score.py`, `error_sheet.py` and `results.json` are the v1 scripts.) Any Python with numpy and OpenCV; the repo `src`
is added to the path.

## Caveats

- 82 of 162 clips; one match; goalkeeper recall is measured against truth that is partly defined by colour
  (the candidate pools were chosen by torso colour), so it is optimistic for colours the pools missed. The human
  labels alone (Donnarumma, 7 spans) cover only the City keeper.
- The pipeline option (`person_only`) uses the automatic model fit on the **single clip** it is run on unless a
  match model is passed; per-clip fits were not evaluated, and a clip without a keeper in shot finds none.
- Tested in the repo only on synthetic video; not run with the real detector.
