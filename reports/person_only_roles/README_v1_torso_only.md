> First attempt (torso median only, ref = outlier). Superseded by [README.md](README.md); kept as history. Its code
> (the v1 half of `kit_roles.py`, `score.py`, `error_sheet.py`, `results.json`) has since been removed: see commit
> `00fe48e` to run it. The file names below refer to that commit.

> The crop sheets (`*.png`) are cut from broadcast footage, so they are not committed to this public repository.

# Person-only roles from kit colour

Arsenal v Man City, 162 clips, the 8,973 tracklets with at least 25 detections. The detector's classes are ignored:
every tracklet is a `person`, and the role comes only from kit colour (the two teams are the majority colours; who is
left is the referee). No model was trained, no tracklet or label file was
changed. Numbers: `results.json` (removed). Code: `src/footy_track/identity/kit_roles.py`; scripts in
`scripts/`. The ground truth is the same **AI-verified** 208 tracklets as
[`../tracklet_roles/`](../tracklet_roles/README.md) (not human), weighted back to the population.

## Answer

- **Colour alone does not reach the detector.** Referee precision / recall (linesman counted as referee, as in the
  earlier report): **.72 / .76 on all clips, .69 / .72 on held-out odd clips**, against the per-frame detector
  .961 / .995 and the segment vote .964 / .998. The 95% intervals are wide (precision [.54, .91], recall
  [.64, .88] on all clips; only 96 referee tracklets).
- **Team split is good.** Of the outfield players with human jersey labels (44,481 detections), 4.4% are called
  `other`; of the rest, **96.6%** get the right team (Arsenal vs Man City).
- Player precision / recall .98 / .98. The referee side pays: 14% of referee detections and 44% of linesman
  detections are called players, and 2% of players are called referees, which is 28% of everything called referee
  because players are so numerous.
- Segmenting barely matters here (below); colour noise, not identity switches, limits it.
- Goalkeepers and linesmen are colour outliers but do **not** all land in `other`; the optional rule does not
  separate them (below). The ref rule is fragile in `n_modes` (see Caveats).

## Method

1. Colour per crop: median Lab of the non-grass torso (18-48% of the box height, 25-75% of the width), on every 5th
   detection of each tracklet (`scripts/extract_colour.py`, CPU, a few minutes, no class labels).
2. Match kits by majority (`fit_team_kits`): lightness is down-weighted (x0.3; sun and shade move it more than hue).
   Two kits: densest colour, then densest colour far from it, trimmed 2-means. Then 6 k-means colour modes (the same
   shirt in sun and shade); each joins the nearer kit, except that the big mode (at least 5% of people) farthest from
   both kits is the referee mode. A colour more than the outlier radius (30, tuned on even clips) from every mode is
   also `other`.
3. Segments: cut at detection gaps of 12 frames or more and where the kit label changes and stays changed (3
   samples; `roles.class_cuts`). Each segment takes the label of its median colour.
4. `other` = referee. Optional (off): `split_others` names an `other` segment linesman (no grass above the head),
   goalkeeper (box centre within 20% of either image edge) or referee.

Parameters were tuned on even-numbered clips; the held-out column is the odd clips.

## Referee against player (coarse; linesman as referee, goalkeeper as player)

| method | referee P | referee R | player P | player R | held-out ref P / R |
|---|---|---|---|---|---|
| detector per frame (earlier report) | .961 | .995 | .994 | .999 | |
| vote, gap+class segments (earlier report) | .964 | .998 | .995 | .999 | |
| **colour, segments (gap + kit change)** | .719 [.54,.91] | .759 [.64,.88] | .981 | .984 | .693 / .719 |
| colour, whole tracklet | .704 | .712 | .978 | .984 | .683 / .720 |
| colour, gap segments only | .727 | .726 | .979 | .986 | .733 / .738 |
| colour, segments, per-sample vote | .725 | .761 | .981 | .985 | .702 / .722 |
| colour + optional GK/linesman rule | .755 | .525 | .959 | .989 | .718 / .585 |

All variants are within noise of each other; whole-tracklet colour is not clearly worse than segments.
Team accuracy is not in the AI labels (they have no team); it comes from the human jersey labels instead (above).

## Goalkeepers, linesmen, coaches (measured, detections)

Where AI-labelled roles land under the default rule (referee column = `other`):

| true role | -> player | -> referee (`other`) |
|---|---|---|
| player | 20,410 | 401 |
| referee | 910 | 5,606 |
| linesman | 1,609 | 2,086 |
| coach | 64 | 427 |
| goalkeeper (only 2 tracklets) | 51 | 88 |

Human-labelled goalkeepers (1,208 detections, Raya / Donnarumma): only 121 (10%) land in `other`; 1,068 are given
a team kit (the nearest mode), so with this rule goalkeepers are **not** called referees, and not found either.
Linesmen are called referee 56% of the time and player 44%: they are not reliably a colour outlier.

Optional rule (flagged, weak): linesman by "no grass above the head" finds 1,630 of 3,695 linesman detections
(precision about .90: 6 players, 88 goalkeepers, 80 coaches), but the image-x "goalkeeper" rule is wrong: it takes 2,056 referee detections
and 247 player detections for goalkeepers, because a panning broadcast camera makes image x a poor stand-in for
pitch x. A proper goalkeeper rule needs calibrated pitch x (own penalty area), which this report did not try.
One referee per frame is **not** true of the output: 60% of frames with any `other` have 2 or more
(`other_per_frame_hist` in `results.json`), from linesmen, coaches and false officials.

## Failure cases

Crops: `missed_officials.png` (true official called player) and
`false_officials.png` (true player called referee); each tile is labelled
truth -> predicted and the segment's median Lab.

- **Black referee kit in sun:** Lab lightness 170-185 (washed out) and the grass leaks into the torso crop, so it sits
  in a player mode.
- **Linesmen on the touchline:** the torso crop is dominated by advertising boards or crowd, not the shirt.
- **False referees:** occlusion and tackles (the torso crop contains another player's kit), motion blur, tiny boxes,
  and dark-green shaded grass pulling the colour towards the dark mode.
- **Coaches** (in a dark jacket) become referees by construction; the detector dropped them, the colour rule does
  not, if `person_labels` is widened.

## Caveats

- One match, one referee kit (dark). The referee-mode rule ("the big mode farthest from both kits") was never tested
  on another match; with a distinctive yellow or pink kit it would be easier, with the home / away kit clash harder.
- It is fragile in the number of colour modes: 6 to 10 give .72 / .75; 4, 5 and 12 pick the wrong mode (down to
  .08 / .29). A production version should fit on the whole match, check the picked mode, and fall back to the
  detector's referee class when it looks wrong.
- Only the torso crop is used. A better colour (body parts, segmentation, feet-and-shorts) was not tried.
- The AI labels' linesman and coach segments are counted with the referee, which depresses precision of any
  referee-only rule; the detector had the same advantage.
- Pipeline option: tested with the fake detector only (no weights, no GPU); the per-clip fit used when no
  match-wide kits are given is not evaluated.

## Reproduce

```
python scripts/extract_colour.py --out <dir>
python scripts/score.py --features <dir> --out results.json
python scripts/error_sheet.py --features <dir> --out <dir>
```
(any Python with numpy and OpenCV; the repo `src` is added to the path by the scripts.)
