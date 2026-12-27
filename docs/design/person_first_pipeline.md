# Person-first detection: segment, then role, then identity

Status: draft, 2026-12-20. Code read at `origin/main` 03d3b49. Paths are under `src/footy_track/` unless they start
with `docs/` or `reports/`.

## Summary

- Goal: role and identity decided once per **segment** of a tracklet, not per frame. A whole-tracklet majority vote is
  **rejected**: measured, it is slightly worse than the raw detector, because many mixed tracklets are identity switches.
- **Keep the detector's referee class.** Cut into segments, vote the detector class per segment, add a linesman rule.
  The proposed person-only retrain is **deferred** until a role classifier trained on this footage beats that class.
- Identity of players looks workable where tracklets are readable (PRTReID, 86.5% on human labels). Goalkeeper and
  coach roles are unsolved, and identity switches are common.
- **Labelling:** box labelling does not need to change. What is new is role and switch labels per segment (section 6)
  and a written rule for who counts as a person.

## 1. Current pipeline

```
video -> detect (all classes) -> keep player/referee -> IoU track -> [calibrate -> pitch positions -> team colours]
                              -> ball tracker
```

- The detector is `rtdetr_1920_v11`, served at 1280 (`detectors/ultralytics.py:39`, `:75`): seven classes including
  ball, player, referee and coach (`multiframe/frames.py:15`). There is no goalkeeper or linesman class.
- Tracking keeps only `player` and `referee` above 0.5 (`inference/pipeline.py:490`, `scripts/track_detections.py:49`),
  so coaches and substitutes are dropped there.
- `LapTracker` matches on box IoU only and ignores class (`trackers/lap.py:16`). Each row carries that frame's detector
  class (`trackers/lap.py:185`), so one track can flip between player and referee. Max age is 90 frames
  (`scripts/track_detections.py:160`), so a track can bridge a 3.6 s hole at 25 fps.
- Pitch projection maps `referee` to referee and **everything else to player** (`inference/pitch_track.py:115`, `:130`).
- Team colour is one vote per whole tracklet, from rows tagged `player` (`inference/teams.py:9`, `:109`), and runs only
  for calibrated runs (`inference/pipeline.py:561`).
- There is no segment, role or identity stage. `TrackMeta` has `team_id`, `jersey_number` and `player_id` fields
  (`trackers/base.py:32-34`), which this path does not fill.

### Measurements

Supplied by the author of this request from `arsenal_mancity` (not re-run for this doc):

- Of 8,973 tracklets with at least 25 detections, 778 mix player and referee.
- About 17% of frames inside tracklet spans have no detection; about 40% of tracklets have a gap over 12 frames.
- 9 of 21 user-marked switch points had a gap of 12 frames or more nearby, against 9% of random moments.

From the repo and local reports:

- Referee AP is 0.936 on frames the detector never trained on; kit colour alone separates referee from player at AUROC
  0.976, but rescoring detections by colour made AP worse, mainly by turning linesmen into players
  (`reports/colour_prior_experiment/README.md`, main checkout, untracked). One match only.
- Cross-clip same-team AUC is 0.84 for PRTReID and 0.80 for CLIP L/14, on AI-checked labels
  (branch `worktree-agent-a65a6cf0da6707394`, `reports/xclip_embedding_baseline/README.md`).

### Evaluation results (2026-12-20, one match)

- **Roles and segmentation** (`reports/tracklet_roles/README.md`, in the worktree `agent-a7964418b22badc15`). "The
  ground truth is AI-verified, not human": 210 sampled tracklets. About 31% of long tracklets (weighted estimate) hold
  at least one identity switch; 65% of 80 sampled mixed tracklets do.
- **Identity** (`reports/xclip_embedding_baseline/HUMAN_EVAL.md`, in the worktree `agent-a65a6cf0da6707394`), on 148
  human-identified tracklets, matched only against other clips (details in section 2).

| role method (per detection) | referee P / R | linesman P / R | weighted accuracy, all / held-out |
|---|---|---|---|
| detector per frame | .61 / .99 | - / 0 | .952 / .955 |
| vote, whole tracklet | .55 / .92 | - / 0 | .944 / .948 |
| vote, gap+class segments | .61 / 1.00 | - / 0 | .952 / .955 |
| detector+PRTReID+colour, gap+class | .89 / .85 | .98 / .55 | .960 / .973 |
| **vote + linesman rule, gap+class** | .89 / 1.00 | .99 / .88 | .976 / .984 |

Linesman counts as its own class here, so the low referee precision of the first three rows is mostly linesmen.

## 2. Target pipeline

```
detect -> track (class-blind) -> segment -> role per segment -> re-join -> identity (player, GK) -> cross-clip
                                                 team kits  -^
```

| Stage | Input | Output | Notes |
|---|---|---|---|
| Detect | frames | boxes, `det_class`, confidence | Today's multi-class model. |
| Track | person boxes | `track_id` | Keep-list becomes player, referee, coach, player_sub, person. Add class-agnostic NMS: today one person can have a box per class. |
| Segment | one tracklet | segments | Cut at detection gaps >= 12 frames (about 0.5 s), sustained class change (15 detections) and appearance change. |
| Team kits | all person crops | two kit centres | Fit on everyone; `teams.py` already trims outliers. No longer depends on `player` tags or on calibration. |
| Role | one segment | role, confidence, evidence | Detector class vote plus linesman rule. goalkeeper, coach, substitute and other stay unsolved. |
| Re-join | gap-cut segments of one track | identity units | Undo cuts with no sign of a switch, before identity. Not yet built or measured. |
| Identity | player and GK units | number, name, `person_id` | ReID embedding, number reads, roster, subs windows, no two co-visible units sharing an identity. |
| Cross-clip | all units of a match | clusters | As in `research_notes/Cross-clip player identification/synthesis.md`. |

**Segmentation.** A false cut is cheap for roles but not for identity; a missed switch gives two people one role and
one name. Recall on odd clips (cut within 15 frames of a true switch):

| cuts | all switches | same-role swaps (AI, all clips) | human `switch_frame` (all clips) |
|---|---|---|---|
| gap | 34 / 54 | 23 / 48 | 4 / 21 |
| gap+class | 36 / 54 | 23 / 48 | 4 / 21 |
| gap+class+appearance | 41 / 54 | 29 / 48 | 12 / 21 |

Gap and class cuts alone catch few of the human-marked switches, so the appearance cut is required (it uses PRTReID
embeddings, see the licence risk). The report judges the human rows the better guide, and there are only 21. (The 4 / 21
here is not the same measure as the 9 of 21 above.) With all three signals there are about
0.35 false cuts per clean tracklet; lower thresholds reach 46 / 54 at about double the false cuts. Gap cuts alone split
3,600 of the 8,973 tracklets: "Do not reuse these cuts for identity linking without a re-join step".

**Role.** Vote the detector's class within each segment. That alone "costs nothing against the raw detector and removes
its flicker". Then the linesman rule: an official with no grass above the head is on the far touchline (grass share
below 0.05; the default of `is_linesman` in `reports/tracklet_roles/scripts/role_rules.py` is 0.35, so pass the tuned value). Caveats: the rule was
added **after** seeing the first results, is **camera and stadium specific**, and was tuned on even clips of the same
match. A pitch-calibration position would be the sounder rule; it is untested, and calibration is a separate later job
stage, so a calibrated rule would have to re-run roles and redraw the overlay.

- **PRTReID's role head is not used:** it "calls 92% of referee crops `player`".
- **Kit colour** stays for team assignment, not role: alone it reaches referee precision .69, recall .77.
- **Goalkeeper and coach are not solved** by any method tried (goalkeeper has only 2 sampled tracklets, coach 13).
  Until they are, goalkeepers come out as `player` and coaches as whatever the detector says.

**Identity.** PRTReID global embedding, tracklet = mean of up to 16 crops, nearest neighbour, 32 candidates:

- 83.8% [77, 91] plain; **86.5% [81, 93] (128/148)** with kit-colour team, substitution windows and co-visibility
  exclusivity. 22 of 24 errors are team-mates; team is right for 146/148. Colour histogram control: 48.6%.
- With a confidence threshold and substitution windows: 95.6% [92, 99] precision at 76.4% coverage, **on the labelled
  set only**. These are tall, readable, hand-picked tracklets; no precision is verified for the unlabelled ones. The
  neutral-ish `spot_check` subset is 30/34 (88%) without constraints.
- Accuracy falls to 68% when the only references are 15 minutes or more away (part of that is a smaller gallery).
- Most of the gain is in the first 4 labels per player. Five roster players have no label and can never be predicted.

Jersey-number reading was not part of this evaluation and remains soft evidence. The Koshkina weights are
non-commercial and are **not** used. PRTReID is loaded with `weights_only=True` only; its licence is possibly
Hippocratic (HL3).

### Decisions

| Decision | Result | Still open |
|---|---|---|
| Role per tracklet or per segment | Segment. Whole-tracklet vote rejected. | Confirm on human role labels. |
| Cut signals | Gap, class and appearance. | False-cut rate after re-join; recall on more human switch points. |
| Role inputs | Detector class vote + linesman rule. No PRTReID role head, no colour. | Position rule from calibration; goalkeeper and coach; a second match. |
| Identity embedding | PRTReID, nearest neighbour, match constraints. | Precision on a random sample of about 60 auto-labelled tracklets; licence. |

## 3. Data schema and compatibility

**Rule: `tags[0]` keeps its current meaning** (a legacy class name). After the role stage it is derived from the
segment role, so most consumers keep working. `detections.jsonl` keeps the model's raw output.

| role | `tags[0]` written |
|---|---|
| player, goalkeeper | `player` |
| referee, linesman | `referee` |
| coach | `coach` |
| substitute | `player_sub` |
| other | `person` |
| unknown | the detector class if it has one, else `player` |

`tracklets.jsonl` gains optional `det_class`, `segment_id` and `role`. New `segments.jsonl`, one row per segment:

```json
{"segment_id":"27@241","track_id":27,"start_frame":241,"end_frame":389,"split_reason":"gap",
 "role":"player","role_conf":0.93,"role_evidence":{"detector_vote":0.97,"grass_above":0.62,"position":null},
 "team":"A","identity":{"number":14,"name":"...","person_id":"m1_p07","conf":0.8,"source":"model"},
 "model_versions":{"detector":"...","role":"...","embed":"..."}}
```

- **Stable IDs.** `track_id` is never renumbered. `segment_id` is `track_id@start_frame`, the key the number labeller
  already uses for the part after a switch (`identity/jersey.py`, branch `worktree-agent-a49e982847d44d9eb`).
  Cross-clip `person_id` lives in a match-level file, so re-clustering never rewrites clip files.
- **IDs do not survive a new detector or tracker run.** Human labels point at clip, track id and frame range of a
  particular tracklet file. Freeze those files (`<data root>/tracklets/`); to move labels to a new run,
  match by frame overlap and box IoU against the frozen file, and drop ambiguous matches instead of guessing.
- **Box IDs.** `stable_detection_id` hashes the label (`identity/stable_id.py:66`), so never rewrite labels in stored
  ground truth. The importers still use row ordinals (`feature_store/importers.py:228`).
- **Feature store.** Add a `track_segment` table (game, source, run, track, start, end, role, team, person, number,
  confidence, provenance). Do not overload `TrackMetaRow`, which is one row per track.
- **Old runs** without `segments.jsonl` or `role` render as today.

## 4. Consumers that depend on class names

| Consumer | Today | Change |
|---|---|---|
| `inference/pipeline.py:490`, `scripts/track_detections.py:49` | keep player, referee | **A person model would yield zero tracks.** Add the person-side labels. |
| `inference/pitch_track.py:115,130`; `web/viewing.py:71`; `web/pitch.js:121-326`; overlay `pipeline.py:260` | not `referee` means player | Coach, substitute and other need their own kind (or are hidden); optionally mark linesman and GK. |
| `inference/teams.py:109,277` | `player` only | Fit kits before roles; assign team to player and GK. |
| `datasets/detector_eval.py:337,376` | scores detections named player / referee | A person model scores zero. Add a class-agnostic person metric. |
| `datasets/panel_players_eval.py:57`, `track_eval.py:78,249`, `pipeline_eval.py:28` | filter by player/referee(/coach) | Fine on role-derived tags; detector-only panel eval needs the person metric. |
| `ball_eval/panel_players.py:65,200` (box pre-fill) | keeps player, referee | Pre-fill would be empty. Keep the multi-class model here, or run the role stage first. |
| `autolabel/propose.py:340`, `inference/jobs.py:407` | model names go straight into stored rows | Do not let `person` model output into the store as a fine label. Keep the multi-class model for auto-labelling. |
| `scripts/calibrate_clip.py:239`, `projection_eval.py:158,196`, `score_links.py:51` | filter `player` | Fine on role-derived files; empty on raw person detections. |
| Number labeller queue (branch, `identity/jersey.py`) | queues only `tags[0] == "player"` | Role labelling must queue every person segment. |
| Labellers: `labeller/track_gt.py:30`, `web/track_ops.js:6`, `web/track_label.html:437`, `web/index.html:168`, `web/review.html:194` | fine classes | Unchanged: ground truth stays fine-grained. |

`projection/players.py:37`, `multiframe/frames.py:72` and `export_training_dataset.py:109` already accept `person`. The
ball path reads ball classes only (`inference/pipeline.py:81`) and is unaffected as long as the model still outputs
them. `experiments/` scripts hard-code v11 class ids and are not being maintained for this.

## 5. Training changes

**Deferred.** The role evaluation "does not show that role can be recovered without the detector's classes" and says to
keep the referee class "until a role classifier trained on this kind of footage beats it". So the order is: human role
labels, then such a classifier, then (only if it wins) the person-only A/B below. No training change is needed for
segmentation, roles or identity.

**Class remap at export, never in the labels.**

- Source of truth stays as is: the feature store, sidecars and Roboflow v11 keep their fine classes. The frozen ids
  (`constants.py:20-32`) are not reordered.
- Add a collapse option that writes a **copy** of a dataset with player, referee, coach, player_sub and person mapped to
  `person`, and its own `data.yaml`; record the mapping in the manifest.
- First model: two classes, `person` and `in_play_ball`, so the single inference pass keeps its ball candidates. This
  is an interim step; the standing decision is a separate ball detector (`docs/design/full_frame_labelling.md`), at
  which point the player model drops the ball class.
- A store export also needs the player-only mode that is still a TODO (frames gated on player completeness only).

**Recipe.** Match the production run's `args.yaml` (`<models>/rtdetr_1920_v11/`): `rtdetr-l.pt`, imgsz 1920
rect, 50 epochs, batch 4, `optimizer: auto`, seed 0. The producing command is not in the repo (`docs/todo.md` T-09),
and `scripts/train_object_detector.py` has no `rect` flag and defaults to freezing 9 layers, so commit a recipe first.

**Fair A/B.** Do not compare with the production checkpoint. Train two models with the same images, splits, code, seed
and recipe, differing only in the class mapping (control: v11 classes). Compare on held-out matches:

1. Person AP and recall, class-agnostic. For the control, collapse its classes and apply class-agnostic NMS.
2. End-to-end role accuracy after the pipeline (the control may use its class scores; that is the point).
3. Track eval (HOTA, IDF1, AssA) on the same pipeline.
4. Ball metrics, as a guard.
5. Sideline and crowd false positives per frame.

v11's own val/test splits are weak for this (v11 val is 74% one clip for ball, `docs/data.md` /
`detectors/ultralytics.py:41`); use the held-out player panel and track-eval windows. I did not check how many of them
are labelled.

### Crowd and sideline negatives (main training risk)

- The labelling spec says complete means "all visible people are boxed" (`docs/design/full_frame_labelling.md:37`),
  which does not say whether that includes crowd, stewards or photographers.
- Non-player sideline labels are rare. v11 train (1,035 images): 15,501 player, 1,726 referee, 67 coach, 14
  player_sub, 20 person. Current sidecars: 81 coach, 32 person, 13 player_sub (`docs/data.md:119`).
- Unboxed people are background in training. If coaches and warming-up substitutes are boxed in some frames and not in
  others, one `person` class is trained on contradictory examples. What `person` was used for is not defined in the
  docs I read.
- The `referee` class in existing ground truth includes linesmen (`reports/colour_prior_experiment/README.md`).

Gate before training: audit about 100 random broadcast frames from the training set, count unboxed involved people and
boxed uninvolved people, and fix or drop frames that break the rule.

## 6. Do we need to change labelling?

**Box labelling: no.** Keep drawing the fine classes. They cost about nothing extra, collapse losslessly to `person`,
train the control model, give role ground truth for player against referee, and keep the option to go back. Add only
the written rule: box players, officials, and team staff and substitutes; not crowd, stewards, photographers, ball
kids (open question 1).

**Role labels: yes, per segment.** Extend the number labeller (branch `worktree-agent-a49e982847d44d9eb`, not on main):

- It already has team, Referee (`r`), Goalkeeper (`g`), Can't read, Not a player and "Switches player here" (`x`).
- Add **Linesman**, **Coach**, **Substitute**, **Other / not involved**, and a **box is not a person** answer.
  "Not a player" currently lumps these together.
- Queue every person segment, not only `player` tracklets, and over-sample likely non-players (colour matching neither
  team, off-pitch position), or linesmen and coaches will be too rare to evaluate.
- Keep the append-only log and add a `role` field. Switch points stay as `switch_frame`, the ground truth for
  segmentation. Allow "switch, but I cannot tell when" instead of forcing a frame.

**What is reusable.** `jersey_numbers_human.jsonl` (in `identity_labels/`): after undo and latest-verdict rules, 158
verdicts of which 148 are identified players (snapshot 2026-12-20, `HUMAN_EVAL.md`), with 21 switch points. An identified player with a team is a role label; goalkeeper can be derived
from the roster number. It has no goalkeeper-flagged, referee, linesman or coach records, so **those roles need new
labels**. The older `identity_reviews.jsonl` splits (`identity/labels.py:89`) also count as switch points.

## 7. Phases, gates, rollback

The evaluations are done; gate numbers are proposals.

| Phase | Work | Gate to next | Rollback |
|---|---|---|---|
| 0 | Role and switch labels from a human (section 6) | Enough human segments of each role to score (suggest 30+) | none needed |
| 1 | Segmenter (gap+class+appearance) writes `segments.jsonl` in shadow | Human switch recall at least the measured 12/21, on more switch points | turn the stage off |
| 2 | Per-segment detector vote + linesman rule rewrites `tags[0]`; update consumers | On human labels: accuracy at least the per-frame detector, linesman rule holds on unseen cameras (else drop the rule, keep the vote) | `role_source=detector` config flag |
| 3 | Re-join step, then identity per unit, then cross-clip | Verified precision on a random auto-labelled sample (target 95%); abstain below it | drop identity fields |
| 4 (deferred) | Role classifier trained on this footage, including goalkeeper and coach | Beats the detector's referee class, and the phase 2 result, on held-out matches | keep phase 2 |
| 5 (only after 4) | Sideline audit, person-model A/B | Person AP not below control; role and HOTA not below phase 2; ball unchanged; no more sideline false positives | point `FOOTY_DETECTOR_WEIGHTS` back to v11 (`detectors/ultralytics.py:54`) |

## 8. Risks

- **Role truth is AI-verified**, from 12 crops per tracklet; short swaps were probably missed. One match, and even/odd
  clips share kits and lighting, so held-out figures are optimistic.
- **Linesman rule** is post-hoc and tied to this camera and stadium.
- **Goalkeeper and coach** stay wrong or missing on the pitch view.
- **Missed switches**: even with all three cuts, 9 of 21 human-marked ones were missed. They poison role and identity.
- **False cuts and over-splitting**: more short units with less evidence; an unproven re-join step sits before identity.
- **Identity numbers are optimistic** for typical tracklets (smaller, less readable, some not players at all).
- **Licences:** appearance cuts and identity both depend on PRTReID (possibly HL3).
- **Person model** (if ever built) loses the best referee signal.

## 9. Open questions

1. Who is "involved in the match"? Proposed: players, officials including the fourth official, coaches and staff,
   substitutes (also warming up). Not ball kids, stewards, photographers or crowd. Should substitutes and coaches be
   shown on the pitch view, or hidden?
2. Is a Hippocratic-licensed model (PRTReID) acceptable here? Appearance cuts and identity now both rest on it.
3. Is the retrain still wanted if phase 2 already removes the flicker?

## Person-only now, colour roles (decision 2026-12-21, goalkeepers added 2026-12-23)

Decision: try the person-only route. Referee **and goalkeeper** come from kit colour alone; no retrain, the detector's
role classes are not used. Code: `identity/kit_classes.py` (model) and `identity/kit_roles.py` (video stage); option
`InferenceConfig.person_only` / `run_inference --person-only` / job option `person_only` (default **off**, default
behaviour unchanged). Method, numbers: `reports/person_only_roles/README.md`.

- **Collapse.** With the option on, the pipeline keeps `person_labels` (player, referee, goalkeeper, linesman;
  coaches and subs stay dropped, as today) as one `person` class and tracks that.
- **Features.** Median Lab of the non-grass torso, shorts and socks bands, every 5th detection of each gap-free run.
- **Kits.** Fitted once per match (`identity/match_kits.py`): two teams by majority; the referee is the big colour
  mode farthest from both kits; goalkeeper kits are small far-away modes at the edge of play. The detector's referee
  class only checks the fit, and stands in when the fit fails ([how it runs](../inference.md)).
- **Per segment.** Gap and kit-change cuts (`roles.py`); `tags[0]` is rewritten to `player`, `referee` or
  `goalkeeper`; projection treats anything not `referee` as a player, so downstream is unchanged.
- **Teams.** Only from `inference/teams.py` (calibrated runs or its backfill), which reads `player` rows, so predicted
  referees and goalkeepers get no team and do not shape the two team colours.
- **Measured (one match, 41 held-out clips).** A fit per clip was not good enough (referee P/R .31/.29). The match
  model reaches referee .96 to .97 / .71 to .82 and goalkeeper recall .83 to .96 over 20 samples; goalkeeper precision
  meets .95 in 14 of 20 ([result](../../reports/person_only_roles/MATCH_FIT.md)). Untested on a second match.
  The referee precision relies on a change found on held-out data (boxes cut off by the top or bottom of the frame
  are not read when a clip is labelled), so it is not a clean held-out figure. A real-detector run on 30 held-out
  clips, judged by eye, was below target: referee precision .84 to .86, goalkeeper recall .69.
