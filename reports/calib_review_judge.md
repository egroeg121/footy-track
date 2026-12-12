# Claude reviewer for calibration proposals (experiment)

Branch `exp/calib-review-judge`. Code in `experiments/calib_judge/`, run with `./run.sh experiments.calib_judge.<module>` (ephemeral `uv run --no-project` env, own worktree, never the shared venv). Nothing was written to live review data: all outputs are in `/mnt/storage/footy_data/scratch/calib_judge/` and this branch.

## TL;DR

- Final judge: prompt **v2**, view **zoom** (camera overlay + cropped 20 px/m bird's-eye warp), Opus, effort medium, 8 few-shots, verdict `accept|fix|reject|unsure` with confidence.
- **Test (Man City, scored once): accept-precision 35/36 = 97.2%** (95% Wilson CI about 86-99.5%), accept-recall 35/47 = 74.5%, 4-class-collapsed agreement 81.9%, kappa 0.64, unsure rate 2.8%.
- **Dev (Bournemouth, Nottingham Forest, small 2026-27 matches) was much worse: precision about 50%, kappa 0.38.** 11 of the 12 dev false accepts are from the `calib-eval-20261117` run, where the judge sees a good-looking fit that George rejected. The test number is therefore optimistic for other matches or runs. No confidence threshold reaches 95% precision on dev, so **auto-accept is not justified yet; pre-sort / spot-check is**.
- 969 Claude calls (942 successful), notional cost about $156, all via the claude.ai subscription login; one 5-hour usage limit was hit.

## How Claude is called, auth and billing

Reused `ClaudeCLIIdentifier._run_once` from `calibration/prelabel/identifier.py` (the `claude-cli` backend of the prelabel pipeline): `claude -p --input-format stream-json --json-schema ... --tools "" --no-session-persistence --setting-sources "" --strict-mcp-config`, run from a scratch cwd, structured output from `structured_output`. Defaults of that pipeline: model alias `opus` (served as `claude-opus-5-5`), effort `medium`. **Auth is the machine's claude.ai subscription login (no API key); calls are not billed per token.** The `cost_usd` the CLI reports is notional (about $155 for this experiment, cache read/creation dominated: each call carries about 16k tokens of few-shot images). Cost that matters is quota: the run hit "5-hour limit, resets 4am" once (27 calls of the effort=high comparison failed and the work paused until the reset). This consumed George's subscription window, so a production use should budget for that (about 3 s of wall clock per call at 3 workers, roughly 20 calls a minute).

The pipeline already has a "reviewer" role (`verify`, prompts r1/r2, match yes/no on a single overlay). Mine differs: 4-way verdict, few-shots with George's verdicts, zoomed warp, explicit doubled-line / edge-drift / 1 m rules. I did not run r1/r2 as a baseline (stored `verify` fields do not exist in the labelled records).

## Data

Sources: `ball_gt_marks/calibration_proposals` and `ball_gt_marks_calib_eval/calibration_proposals`, 755 proposal frames in total. Excluded from scoring: `failed`, `not_broadcast`, `too_few_points`, the whole `ptz_v3@8a99a53f` run, and **41 `rejected` records that have no H** (rejected failed proposals; nothing is drawn).

| Class (scored) | Count |
|---|---|
| accepted | 84 |
| edited | 8 |
| rejected (with H) | 195 (plus 41 without H, excluded) |

(Totals over all runs incl. `ptz_v3`: 85 accepted, 8 edited, 204 rejected.) **There are no `reject_reason` fields anywhere** in the stores, so failure modes come from my own reading and the judge's `failure_mode`, not George's reasons. 25 frames appear in more than one run with different proposals; they are separate items.

**Edited**: scored as **not accept** (George had to adjust the points, so putting the proposal into GT unedited would be the error). The judge has a `fix` verdict for this. Edited items are only in dev (5) and the few-shot pool (3).

**Splits are by match** (no clip or match overlap):

| Split | Matches | accepted | edited | rejected | n |
|---|---|---|---|---|---|
| few-shot pool | Aston Villa | 16 | 3 | 33 | 52 (8 few-shots taken: 5 from AV, 3 from the new ptz_v3 Man City run, see below) |
| dev | Bournemouth, Forest (two fixtures), Chelsea/Everton/Leeds/Liverpool/Spurs 2026-27 | 21 | 5 | 65 (stratified subsample of 96 by match x run, seed 0) | 91 |
| test | Man City | 47 | 0 | 25 | 72 |

Test has 36% negatives, dev 77%. The three ptz_v3 few-shot frames (clips seg082, seg143, seg155) are from clips that are not in the test set. The test set is Man City old runs (batch1, pilot1, ptz_bmth*, pinhole1, calib-eval).

## Judge design and views

Few-shot examples are images with George's verdict and a short rationale. George's guidance was built in: no score is shown to the judge and occlusion is declared fine; doubled line is the main near-miss sign; check edges (goal line, touchlines, halfway line); about 1 m visible offset anywhere is not accept; require positive evidence (several distinct markings) and answer unsure when paint is washed out; camera view and warp both given.

Few-shots (8): clean tight accept (AV), the same view as `fix` (AV edited), low-score wide accept (AV, page score 0.36), low-score good accept with players and an advert (ptz_v3 seg143/93, score 0.34), near-miss with doubled lines (ptz_v3 seg082/356, 13/13 inliers, 0.34), edge-drift reject (ptz_v3 seg155/631), lines-on-wrong-features reject (AV), circle doubled/offset reject (AV). No mirrored / wrong-half few-shot existed in the pool (the judge's prompt names them in words only).

Views tried on dev:
- `cam`: camera overlay only.
- `combo`: camera overlay on top, warp (10 px/m, the page's default raster) below, both with pitch lines as the page draws them (server-side code: `geometry.project_pitch_model`, `geometry.warp_to_pitch`, `PitchModel.polylines`, via the labeller's `_find_video`/`_read_frame` imported with the torch-heavy package `__init__` stubbed).
- `zoom`: camera overlay plus the warp rendered at 20 px/m and cropped to the visible region (so a 1 m offset is about 20 px before downscale). **Best by far.**

## Prompt iterations (dev, n=91: 21 accept, 70 not accept)

Accept-precision counts `unsure`, `fix`, `reject` as not accept.

| Round | Prompt / view | Precision | Recall | Agree | Kappa | Unsure | TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|
| 0 | v0 combo (baseline + George's rules + strict positive-evidence rule) | 0.17 | 0.05 | 0.73 | -0.03 | 46% | 1/5/20/65 |
| 0 | v0 cam | 0.00 | 0.00 | 0.76 | -0.02 | 46% | 0/1/21/69 |
| 1 | v1 combo (relaxed evidence rule: 2 distinct markings, faint circle OK; hunt doubled lines) | 0.55 | 0.29 | 0.78 | 0.26 | 40% | 6/5/15/65 |
| 1 | v1 zoom | 0.48 | 0.57 | 0.76 | 0.36 | 16% | 12/13/9/57 |
| 2 | **v2 zoom** (+ measurement fields: markings_verified, worst_offset_m; confidence rubric) | **0.50** | **0.57** | 0.77 | **0.38** | 18% | 12/12/9/58 |
| 3 | v3 zoom (+ base-rate sentence, one more circle few-shot) | 0.45 | 0.43 | 0.75 | 0.28 | 21% | 9/11/12/59 |
| cmp | v2 zoom, effort high (partial: 64/91, 27 calls hit the quota limit) | 0.67 | 0.44 | 0.78 | 0.40 | 17% | 8/4/10/42 |

The matched 64-item subset for the medium run is precision 0.71 / recall 0.56 / kappa 0.50, so high effort is not better (one comparison run, as budgeted; no Sonnet comparison).

What the errors said:
- v0: the "positive evidence" rule made the judge answer `unsure` on 15 of 21 George accepts (faint paint on dark Bournemouth pitches, centre circle not visible). Round 1 relaxed it.
- v0 vs v1: with the 10 px/m page-resolution warp it still could not see sub-metre offsets (recall 0.29). Zooming the warp roughly doubled recall at similar precision.
- v2/v3: precision stuck near 50% on dev. 11 of 12 v2 false accepts are `calib-eval-20261117` rejects (sunny penalty-area views, fits that look good to me too, e.g. Liverpool/Fulham seg104 f149). I cannot see what George rejected them for (no reasons are stored; the judge measured 0.25-0.4 m offsets). Either George's bar on that run was stricter than the 1 m he describes, or the labels differ in nature. **Worth asking George.** On the non-calib-eval dev items the v2 judge accepted 7 and all 7 were accepted by George.
- v3's extra instructions did not help; kept v2.

`confidence` is poorly spread (nearly all accepts are 0.60-0.85), so it ranks badly on dev: precision/recall by threshold on dev (v2): thr 0.70 -> 0.50/0.57, 0.72 -> 0.44/0.38, 0.75 -> 0.40/0.19, 0.80 -> 0.25/0.05. **No auto-accept threshold reaches 95% precision on dev**, so the requested threshold does not exist on dev. (On test, accept at confidence >= 0.64 has 34/34 and >= 0.62 has 35/36, but that is post-hoc on test and n is small.)

## Final test (scored once, v2 zoom, n=72)

Confusion (rows: George, columns: judge verdict):

| George \ judge | accept | fix | reject | unsure |
|---|---|---|---|---|
| accepted (47) | **35** | 9 | 3 | 0 |
| rejected (25) | **1** | 14 | 8 | 2 |

Accept-precision 35/36 = 0.972, recall 35/47 = 0.745, agreement (accept vs not accept) 59/72 = 0.819, kappa 0.639, unsure 2/72. No edited items in test, so fix-versus-accept separation on edited is only from dev: of 5 edited dev items the judge said fix x2, reject x3, accept x0 (never accepted a George edit). On rejected items the judge used `fix` for 14 of 25 (near misses) and `reject` for 8: it separates near-miss from accept well here (1 false accept in 25).

By page score band (test): <0.5: n=3, 1 accepted, judge accepted 0; 0.5-0.8: n=38, 27 accepted, judge TP 19 / FP 1, agreement 0.76; >0.8: n=31, 19 accepted, TP 16 / FP 0, agreement 0.90. On dev: <0.5 agreement 0.91 (22 items, 3 accepted, judge TP 1), 0.5-0.8 0.73 (TP 8, FP 6), >0.8 0.72 (TP 3, FP 6). So the judge adds something at low and mid scores (it correctly accepts low-score fits occluded by players, and rejects high-score near misses it can see), but at scores >0.8 on dev the score alone is not better than the judge either (6 false accepts there).

The one test false accept (`arsenal_mancity_seg120` f159, George rejected, score 0.75): the judge noticed the far touchline is 1-1.5 m off at the extreme left and right but argued lens distortion. The same pattern is what George accepted in several of the 12 false rejects below, i.e. the judge is not consistent with George on lens-bow at the far touchline.

False rejects (George accepted, judge not accept): 12 of 47 (9 `fix`, 3 `reject`), all with failure mode `scale_or_far_side_diverges` (11) or `rotated_or_skewed` (1): the judge flags far-touchline curvature/edge drift of about 1 m that George tolerated (likely lens distortion). The judge is stricter than George on that point; this costs recall, not precision.

### Failure-mode breakdown of test errors (13 errors)
11 false rejects labelled `scale_or_far_side_diverges`, 1 false reject `rotated_or_skewed`, and the 1 false accept (`none`: the judge saw the far-touchline bow but excused it as lens distortion).

### Live check on the new run (`ptz_v3@8a99a53f`, George's reviews so far)

I ran the final judge on all ptz_v3 frames George had reviewed so far, excluding the 3 used as few-shots (19 frames: 2 accepted, 17 rejected). Not part of test. Results: **0 false accepts**; all 17 rejects came back `fix` (9) or `reject` (8); 1 of George's 2 accepts came back `accept`, the other (seg143 f9, score 0.32) `fix`. Both of George's "low score but fine" and "close but off" cases are separated the way he described.

## Man City `ptz_v3@8a99a53f` pre-sort (not scored)

237 `proposed` frames with an H (of 259 in the run; the rest are failed, reviewed, or have no H), judged with the final prompt.

| Verdict | Count |
|---|---|
| accept | 94 (confidence 0.64-0.86) |
| fix | 123 |
| reject | 20 |
| unsure | 0 |

By page score: <0.5: 31 frames (accept 5, fix 17, reject 9); 0.5-0.8: 206 (accept 89, fix 106, reject 11).

Files (scratch only): `/mnt/storage/footy_data/scratch/calib_judge/mc_presort_verdicts.json` (clip, frame, verdict, confidence, failure mode, reason, worst offset, markings verified, page score), `mc_presort_contact_accepts.jpg` and `mc_presort_contact_rejects.jpg` (top 20 most confident each, camera overlay tiles). Expect accept precision between the test number (97%, Man City) and the dev number (50%); eyeball the accept sheet.

## Examples (test set, final prompt)

**1. TP clean accept** - `arsenal_mancity_seg100` frame 1242, George: accepted (page score 0.99), judge: accept (0.93), mode `none`

![ex1](calib_review_judge_assets/ex_1_tp.jpg)

> The goal line, far touchline, penalty box sides and front, six-yard box and D all sit on the painted markings in both the camera view and the warp. White paint only peeks out at the edge of the drawn lines by a few pixels (box front, far touchline), about 0.2-0.25 m. No separate parallel line is visible and there is no drift at the corner or the near box corner.

**2. TP accept (low score)** - `arsenal_mancity_seg010` frame 575, George: accepted (page score 0.57), judge: accept (0.74), mode `none`

![ex2](calib_review_judge_assets/ex_2_tp.jpg)

> The painted halfway line runs under or directly against the drawn line along its full visible length. The far touchline sits at the drawn line, with a pale band just below it in the warp, within about 0.4 m. The centre circle shows only faint paint hugging the yellow curve at its right edge, and no second ring is visible. Shadows limit the check, but no separate white line runs beside any drawn one.

**3. FP false accept** - `arsenal_mancity_seg120` frame 159, George: rejected (page score 0.75), judge: accept (0.62), mode `none`

![ex3](calib_review_judge_assets/ex_3_fp.jpg)

> The centre circle sits on the painted ring all round, and the halfway line is on the paint to within a few pixels along its length. The painted far touchline is curved in the warp by lens distortion. It runs about 0.5 m inside the drawn line at the centre and about 1-1.5 m outside it at the extreme left and right edges. In the camera view this is only a few pixels. The pattern is symmetric, with no shift, rotation or scale error, and closely matches accepted Example 3. The near touchline paint cannot be checked. Confidence is limited by the touchline bow at the edges.

**4. FN accepted -> fix** - `arsenal_mancity_seg000` frame 1901, George: accepted (page score 0.9), judge: fix (0.66), mode `scale_or_far_side_diverges`

![ex4](calib_review_judge_assets/ex_4_fn.jpg)

> The goal line, six-yard box and penalty box sit close to the paint. The far touchline does not: in the warp the painted line rises away from the drawn one, from near zero at the corner to about 20 px (about 1 m) at the right edge of the view. The far box side and the far six-yard side also show a small tilt, with white paint visible beside the pink by about 5-8 px. The fit is good in the middle but drifts at the far edge, so the points need nudging.

**5. FN accepted -> reject** - `arsenal_mancity_seg031` frame 328, George: accepted (page score 0.77), judge: reject (0.85), mode `scale_or_far_side_diverges`

![ex5](calib_review_judge_assets/ex_5_fn.jpg)

> The painted halfway line runs clearly beside the drawn one. It is about 10-18 px to the right in the camera view and about 10-15 px (about 1 m) off and tilted in the warp. The painted far touchline curves away above the drawn line towards the halfway line, reaching about 30-35 px (about 2 m) at the right edge. The box, D and left side of the centre circle fit well, but the right and far edges drift.

**6. TN near miss -> fix** - `arsenal_mancity_seg010` frame 200, George: rejected (page score 0.71), judge: fix (0.58), mode `scale_or_far_side_diverges`

![ex6](calib_review_judge_assets/ex_6_tn.jpg)

> The centre circle sits on its paint and the halfway line is close, with a thin white line visible just left of it near the bottom of the camera view. The far touchline matches only around the middle. In the warp, the pale painted line bows away from the drawn one towards both sides. It sits about 20 px above at the left edge and about 30-35 px above at the right edge, roughly 1-2 m. The fit is good in the middle but drifts at the far edges, so it needs nudging.

**7. TN reject** - `arsenal_mancity_part093` frame 156, George: rejected (page score 0.6), judge: reject (0.7), mode `scale_or_far_side_diverges`

![ex7](calib_review_judge_assets/ex_7_tn.jpg)

> The halfway line and the centre circle look roughly right, though a white ring hugs the yellow circle and may be slightly off. At the far edge things go wrong. In the warp, a painted white line near the top of the penalty area runs at about x=783, while the drawn box line is at about x=732. That is a gap of roughly 50 px, or about 2.5 m, so it is a doubled line. The camera view agrees: the real box line in the top-right corner sits to the right of the drawn pink box line. Strong sun and shadow also make the touchline hard to check. The fit drifts at the edge of the visible pitch, so it can't be accepted.


## Recommendation

1. **Do not auto-accept yet.** On the held-out Man City set the accept precision is 97% but with only 36 judge accepts the lower bound is about 86%, and on dev (other matches / the calib-eval run) the same prompt accepts a lot of things George rejected. There is no dev threshold that reaches 95%.
2. **Use it as a pre-sort on the review page**: order the queue by judge verdict (judge `accept` first so George can swipe through quickly, `fix` next with the judge's worst-offset note as a hint, `reject` last or auto-collapsed), show the judge's `reason` and `failure_mode` next to the picture. The `fix` verdict and its reason ("far touchline 1 m off at right edge") are useful even when wrong.
3. **Optionally auto-accept with spot checks** only for Man City-like ptz proposals after George spot-checks the contact sheet of the 94 pre-sort accepts (say 20 random plus the lowest-confidence ones). If at most one in 20 is wrong, accepting the rest at about 95% and sampling 1 in 10 afterwards is reasonable.
4. Ask George about the `calib-eval-20261117` rejects: where the judge sees a good fit he rejected, either the bar was different or the labels need a second look. Store a `reject_reason` (the store has none) so the next iteration can learn from reasons. 41 rejected records have no H.
5. Do not tune this further on 91 dev items; the effect sizes between v1/v2/v3 are within noise. The big wins were the view (zoomed warp) and George's doubled-line / edge-drift rules.

## Accounting

969 Claude calls (942 successful, 27 failed on the usage limit), about 117 min of summed API time, wall clock about 4-5 s per call at 3 workers (about 5 min per 91-item round). Notional cost $156 (subscription login, not billed per token). By stage: dev rounds 0-3 and the effort comparison 637 calls, test 72, Man City pre-sort 237, ptz_v3 live check 19 (+4 smoke-test calls discarded).

## Final prompt (v2, zoom view) verbatim

The image for each example is the `zoom` rendering of that proposal. The user turn is: INTRO, then for each few-shot `Example n:`, the image, `George's verdict: X. <rationale>`, then `Now judge this proposal. Respond with the JSON only.` and the target image. The system prompt is passed with `--system-prompt`.

```
### SYSTEM (zoom view)

You are a strict reviewer of machine pitch-calibration proposals for broadcast football footage. You see what the human reviewer sees on the calibration review page: the camera frame with the projected pitch lines drawn on it (top), and underneath it the bird's-eye warp: the same frame warped into a top-down pitch raster with the pitch diagram drawn over it (bottom). Pink = straight markings, yellow = circles and arcs. The warp is cropped to the part of the pitch that is visible and shown at 20 px per metre before any downscaling (so 1 m is roughly 15-20 px); black areas have no picture.

The question: do the drawn lines sit ON the real painted white markings everywhere on the visible pitch? If yes the proposal can go straight into the ground truth (accept). A wrong calibration silently poisons the ground truth, so a false accept is far worse than a false reject.


### INTRO (user turn preamble)

For each example you get the image and George's verdict. Verdicts: ACCEPT = lines on the real markings everywhere visible; FIX = close but visibly off, it would need its points nudged by hand; REJECT = clearly wrong.

How George judges:
- Check the lines at the EDGES of the visible area (goal line, touchlines, halfway line, far side of the box) as well as where the points cluster. A fit that is perfect in the middle but drifts at the edges is NOT accepted.
- Bar: a visible offset of about 1 m (about 10 px on the 10 px/m bird's-eye warp, about 10-20 px in the camera view) anywhere on the visible pitch means not accept.
- The main sign of a near miss is a DOUBLED LINE: a real white painted line running right beside a drawn line instead of under it. If you can see the real white line next to a drawn one, it is not on it.
- Players, adverts and graphics covering parts of the lines are normal and are fine: judge the lines you can see. No automatic fit score is given to you; do not guess one. Occluded lines alone are no reason to reject.
- Also reject: wrong end of the pitch, mirrored or flipped, lines on the wrong features, or a grid rotated or scaled away from the markings.
- Require POSITIVE evidence, but a modest amount is enough. Accept when at least two distinct markings in different parts of the visible pitch (for example the far touchline plus the halfway line, or a box edge plus the goal line) are visibly ON their drawn lines and you can see NO doubled line anywhere. Painted markings are often faint (dark pitch, stripes, sunlight): a centre circle or arc you cannot make out does not by itself block an accept if the clearer lines agree. "Nothing contradicts it" with fewer than two checkable markings is not enough: answer unsure. If strong shadows or sunlight wash out the paint and only one line can be checked, answer unsure. Look at both the camera view and the warp: washed-out lines are often easier to see in one of them.
- Look hard for doubled lines before accepting: scan every drawn line (touchlines, goal line, box sides, six-yard box, D, halfway line, circle) for a white painted line running beside it. Sunny penalty-area views are often off by 1-2 m even though the box looks roughly right.
Before the verdict, fill in the measurements honestly: list the markings you could actually verify, estimate the WORST offset between a drawn line and its painted line in metres (on the warp 1 m is roughly 15-20 px), and whether a doubled line was seen. Confidence rules: 0.9 or more only if at least four distinct markings including an edge line (touchline or goal line) are verified with every offset below about 0.3 m; 0.7-0.85 if two or three markings are verified, offsets below about 0.5 m; anything where the worst offset could be 0.5-1 m is FIX; a worst offset of about 1 m or more anywhere is not accept. A drawn D or centre circle with no white arc visible under it and none beside it is not evidence either way; a white arc beside it is a doubled line. Do not accept because the box looks right: the box being right while the goal line, touchline or D drift is the most common mistake.


### FEW-SHOTS (image, verdict, rationale)

1. [arks__arsenal_astonvilla_seg020__batch1__78] ACCEPT: Tight view of the left penalty area. Touchline, box edges, goal area and arc end sit on the painted lines in the camera view and in the warp. No white line runs beside a drawn one.

2. [arks__arsenal_astonvilla_seg020__pinhole1__5] FIX: Same view moments later, but the whole grid sits slightly off the markings (touchline and box edges a little to one side). George had to edit the points: close but not accurate enough.

3. [arks__arsenal_astonvilla_seg140__batch1__123] ACCEPT: Wide view with halfway line, centre circle and top touchline on the real markings even though the fit looks sparse. Few lines is fine when every visible line is on its marking.

4. [arks__arsenal_mancity_seg143__ptz_v3@8a99a53f__93] ACCEPT: Penalty box, six-yard box, penalty spot area and D sit on the warped markings. Players and a large advert cover part of the lines; that is fine. Good fit despite the occlusion.

5. [arks__arsenal_mancity_seg082__ptz_v3@8a99a53f__356] REJECT: Near miss. The painted white lines run parallel to the drawn pink lines about 10-15 px (about 1 m) away: goal line, box side, six-yard side, and the D outside the yellow arc. Doubled lines. The offset grows away from the goal (slight scale error). Not accept.

6. [arks__arsenal_mancity_seg155__ptz_v3@8a99a53f__631] REJECT: Edge drift. Penalty box, six-yard box, D and top touchline match, but the painted goal line sits about 20 px (1.5 m) right of the drawn one, the near touchline about 12-15 px (1 m) lower and the halfway line is slightly tilted. Good in the middle, off at the edges: not accurate enough.

7. [arks__arsenal_astonvilla_seg140__pinhole1__535] REJECT: The drawn grid is on the wrong features: the real white circle, box and touchline are clearly visible beside the drawn ones and the whole grid is shifted and rotated away from them.

8. [arks__arsenal_astonvilla_seg080__batch1__403] REJECT: Centre-circle view: the drawn circle is bigger and offset from the real faint white circle, which shows as a second ring beside it. Doubled line; halfway line also off.

### OUTPUT SCHEMA

{
 "type": "object",
 "properties": {
  "markings_verified": {
   "type": "array",
   "items": {
    "type": "string"
   }
  },
  "worst_offset_m": {
   "type": "number"
  },
  "doubled_line_seen": {
   "type": "boolean"
  },
  "reason": {
   "type": "string"
  },
  "failure_mode": {
   "type": "string",
   "enum": [
    "none",
    "wrong_end_or_half",
    "mirrored_or_flipped",
    "offset_near_miss",
    "scale_or_far_side_diverges",
    "rotated_or_skewed",
    "lines_on_wrong_features",
    "too_little_pitch_visible",
    "other"
   ]
  },
  "verdict": {
   "type": "string",
   "enum": [
    "accept",
    "fix",
    "reject",
    "unsure"
   ]
  },
  "confidence": {
   "type": "number"
  }
 },
 "required": [
  "markings_verified",
  "worst_offset_m",
  "doubled_line_seen",
  "reason",
  "failure_mode",
  "verdict",
  "confidence"
 ],
 "additionalProperties": false
}

```
