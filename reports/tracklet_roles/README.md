# One role per tracklet (or segment), measured

Arsenal v Man City, 162 clips, the 8,973 tracklets with at least 25 detections (1,530,130
detections). 778 of them mix `player` and `referee`. No detector was trained and no tracklet file
was changed. Full numbers: [`results.json`](results.json). Code:
the segment cuts in
`src/footy_track/identity/roles.py`, the other rules in [`scripts/role_rules.py`](scripts/role_rules.py).

**The ground truth is AI-verified, not human.** I labelled 210 sampled tracklets from crops and
whole-frame views ([`ai_labels.csv`](ai_labels.csv)).

## Answer

- **Do not use a whole-tracklet majority vote.** It is slightly worse than the raw detector,
  because many mixed tracklets are ID switches and the vote overwrites one of the two people.
- **Cut first, then vote.** Cutting at gaps of 12 frames or more and at sustained class changes
  (15 detections), then voting per segment, costs nothing against the raw detector and removes its
  flicker.
- **The best combination is that vote plus a position rule for linesmen** (`line/gap+class`): an
  official with no grass above the head is on the far touchline.
- **PRTReID's role head is not usable here.** It calls 92% of referee crops `player`.
- **Goalkeeper and coach are not solved by any method tried.**
- **Identity switches are a bigger problem than role flicker.** About 31% of long tracklets
  (weighted estimate) hold at least one, and the cuts find only some of them.

## Per-class results

Precision / recall per detection, weighted back to the 8,973 tracklets, with 95% intervals from a
stratified bootstrap over tracklets. All 208 scorable tracklets (2 excluded as unreadable).
`n` is the number of sampled tracklets that truly contain the class. An interval of [1.00, 1.00]
means no error was seen in the sample, not that there are none.

Player against official (linesman counted as referee, goalkeeper as player):

| method | player P | player R | referee P | referee R |
|---|---|---|---|---|
| detector per frame | .994 [.98,1.00] | .999 [1.00,1.00] | .961 [.93,.98] | .995 [.99,1.00] |
| vote, whole tracklet | .991 [.98,1.00] | .993 [.99,1.00] | .891 [.84,.94] | .947 [.89,.99] |
| vote, gap+class segments | .995 [.98,1.00] | .999 [1.00,1.00] | .964 [.93,.98] | .998 [.99,1.00] |
| PRTReID, whole | .927 [.89,.95] | .990 [.96,1.00] | .360 [.12,1.00] | .070 [.03,.12] |
| detector+PRTReID+colour, gap+class | .978 [.96,.99] | 1.000 [1.00,1.00] | .970 [.94,.99] | .781 [.64,.91] |
| kit colour alone, gap+class | .982 [.96,.99] | .980 [.94,1.00] | .694 [.46,.95] | .771 [.63,.90] |
| **vote + linesman rule, gap+class** | .995 [.98,1.00] | .999 [1.00,1.00] | .964 [.93,.98] | .998 [.99,1.00] |

n: player 145, referee 96.

All five roles:

| method | player P / R | referee P / R | linesman P / R | goalkeeper, coach | weighted accuracy (all / held-out) |
|---|---|---|---|---|---|
| detector per frame | .98 / 1.00 | .61 [.46,.75] / .99 | - / 0 | 0 | .952 / .955 |
| vote, whole | .98 / .99 | .55 [.42,.68] / .92 | - / 0 | 0 | .944 / .948 |
| vote, gap+class | .98 / 1.00 | .61 [.46,.75] / 1.00 | - / 0 | 0 | .952 / .955 |
| PRTReID, whole | .93 / .99 | .00 / .00 | - / 0 | GK P 0; coach R .09 | .898 / .916 |
| detector+PRTReID+colour, gap+class | .96 / 1.00 | .89 [.82,.95] / .85 [.71,.96] | .98 [.93,1.00] / .55 [.32,.81] | 0 | .960 / .973 |
| **vote + linesman rule, whole** | .98 / .99 | .81 [.73,.88] / .92 | .95 [.85,1.00] / .87 [.73,.95] | 0 | .966 / .977 |
| **vote + linesman rule, gap+class** | .98 / 1.00 | .89 [.82,.94] / 1.00 [.99,1.00] | .99 [.96,1.00] / .88 [.75,.96] | 0 | .976 / .984 |

n: player 144, referee 56, linesman 40, goalkeeper 2, coach 13. The detector has no goalkeeper,
linesman or coach class in these files, hence recall 0.

`vote + linesman rule` and `kit colour alone` were added after seeing the first results. Their one
parameter was tuned on even-numbered clips like the others; the held-out column is odd clips.

## Other ground truth

**Human jersey labels** (read-only; 44,481 player and 1,208 goalkeeper detections in identified
spans). These only contain people with shirt numbers, so they test false officials.

| method | player called referee | goalkeeper found |
|---|---|---|
| detector per frame | 578 | 0 / 1,208 |
| vote, whole | 872 | 0 |
| vote, gap | 493 | 0 |
| vote, gap+class | 573 | 0 |
| detector+PRTReID+colour, gap+class | 493 | 56 |
| kit colour alone, whole | 4,140 | 0 (37 called referee) |

**Roboflow boxes** (dataset v11, this match; 3,055 player/referee/coach boxes matched at IoU 0.6,
369 tracklets). **2,761 of them are from the detector's training split**, so they flatter the
detector. On the 294 others (274 player, 19 referee matched to these tracklets), the per-frame
detector and the whole vote make no error; both gap+class methods call one player box referee.
That is too small to rank anything. Referee precision on all matched boxes: detector 1.00, whole
vote .93, vote+linesman gap+class .99, kit alone .46.

## How many tracklets change

Against the detector's per-frame class, out of 8,973:

| method | any frame changed | player/official changed | majority role changed | tracklets cut |
|---|---|---|---|---|
| vote, whole | 778 | 778 (17,783 detections) | 0 | 0 |
| vote, gap | 492 | 492 (8,180) | 8 | 3,600 |
| vote, gap+class | 448 | 448 (1,399) | 7 | 3,646 |
| PRTReID, whole | 1,509 | 1,324 | 868 | 0 |
| detector+PRTReID+colour, gap+class | 984 | 670 | 182 | 3,646 |
| vote + linesman, whole | 1,111 | 778 | 0 | 0 |
| vote + linesman, gap+class | 845 | 448 | 7 | 3,646 |

With `vote + linesman, gap+class` the majority role is player 8,056, referee 512, linesman 405.
All variants are in `results.json` under `changed`.

## Are mixed tracklets ID switches?

Mostly yes. Of 80 sampled mixed tracklets:

- 52 (65%) hold an identity switch; 46 of those change role.
- 15 are one player throughout: detector flicker.
- 12 are one official throughout (5 referee, 4 coach, 3 linesman), 1 unreadable.

Switches are not confined to mixed tracklets: 15 of 50 player-only and 4 of 30 rare-role
tracklets switch (player to player), and 0 of 50 referee-only. By weight, only 18% of the
tracklets that switch are mixed.

## Switch detection

A cut counts if it is within 15 frames of a true switch. Parameters tuned on even clips
(`min_run` 15, embedding window 10, threshold 0.3); table is odd clips. Human `switch_frame` rows
replace my labels where both exist. "False cuts" are cuts on scored spans that match no switch;
"clean" are tracklets known not to switch.

| cuts | recall | false cuts, all scored | false cuts on the 133 clean tracklets |
|---|---|---|---|
| gap | 34 / 54 | 66 | 45 |
| gap+class | 36 / 54 | 70 | 47 |
| gap+class+embedding | 41 / 54 | 71 | 48 |

The last column counts cuts, not tracklets: about 0.35 false cuts per clean tracklet.

By source and type:

| | gap | gap+class | gap+class+embedding |
|---|---|---|---|
| role-changing switches, my labels, all clips | 46 / 57 | 52 / 57 | 52 / 57 |
| same-role switches, my labels, all clips | 23 / 48 | 23 / 48 | 29 / 48 |
| human `switch_frame`, all clips | 4 / 21 | 4 / 21 | 12 / 21 |

- Class change-points catch role-changing switches. Only the embedding helps with same-role swaps.
- The human rows are much harder than mine. My contact sheets show 12 crops per tracklet, so I
  probably missed short swaps; the human rows are the better guide, and there are only 21.
- Some false cuts may therefore be real switches I missed.
- A false cut is cheap for roles (both halves vote the same) but not for identity: cutting at
  every 12-frame gap splits 3,600 tracklets. Do not reuse these cuts for identity linking without
  a re-join step.
- Lower embedding thresholds raise recall to 46 / 54 at about double the false cuts
  (`embedding_curve` in `results.json`).

## PRTReID role head

- The checkpoint has 5-class role heads (`global_/background_/foreground_/concat_parts_/parts_Role_classifier`,
  global weight 5 x 256). The global head is the one scored.
- Class order `ball, goalkeeper, other, player, referee` is `role_mapping` in
  SoccerNet/sn-gamestate `sn_gamestate/reid/prtreid_api.py`, the upstream inference wrapper. The
  local PRTReID clone does not define it.
- This footage does not corroborate the order: referee crops argmax `player` (1,244 of 1,346),
  and the two keeper tracklets split between index 4 (18 crops) and `player` (11). Under any
  permutation, referees and players mostly land on the same index, so the conclusion stands.
- `other` was mapped to coach. There is no linesman class.
- Loaded with `torch.load(weights_only=True)` and a `safe_globals` allow-list. The script drops
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` and first checks that an arbitrary object is refused; the
  log confirmed it. Strict `state_dict` load. No downloads.

## Limits

- One match. Even/odd clips share kits and lighting, so held-out figures are optimistic.
- AI labels from 12 crops per tracklet plus zoomed strips around switches. Within a detection gap
  the switch frame is the first frame the new person is visible.
- Linesman against referee rests on flags and touchline position.
- The linesman threshold (grass share above the head < 0.05) is camera and stadium specific. A
  pitch-calibration position would be the sounder rule.
- Kit colours are fitted from tracklets where detector and PRTReID agree, using no labels.

## For a `person`-only detector

This experiment does not show that role can be recovered without the detector's classes. Kit
colour alone reaches referee precision .69 and recall .77, and the role head fails. Keep the
detector's referee class until a role classifier trained on this kind of footage beats it.

## Reproduce

```bash
# desktop, PRTReID venv (GPU; Prefect run 21977b4d-b244-40cc-b5e1-ce38185d947b, peak 2,228 MiB)
python extract_prt.py
python sheets.py && python match_gt.py          # CPU
# merlin, CPU, about 90 s
PYTHONPATH=src python reports/tracklet_roles/scripts/evaluate.py --features <npz dir>
```
