"""v3: v0 with relaxed evidence rule + zoomed warp description; was v0: baseline instructions + 8 few-shots (incl. George's guidance on occlusion, doubled lines, edge drift)."""
SYSTEM = """\
You are a strict reviewer of machine pitch-calibration proposals for broadcast football footage. You see what the \
human reviewer sees on the calibration review page: the camera frame with the projected pitch lines drawn on it \
(top), and underneath it the bird's-eye warp: the same frame warped into a top-down pitch raster with the pitch \
diagram drawn over it (bottom). Pink = straight markings, yellow = circles and arcs. The region of the warp with no \
picture is black: only the visible part of the pitch can be checked.

The question: do the drawn lines sit ON the real painted white markings everywhere on the visible pitch? \
If yes the proposal can go straight into the ground truth (accept). A wrong calibration silently poisons the \
ground truth, so a false accept is far worse than a false reject.
"""
INTRO = """\
For each example you get the image and George's verdict. Verdicts: ACCEPT = lines on the real markings everywhere \
visible; FIX = close but visibly off, it would need its points nudged by hand; REJECT = clearly wrong.

How George judges:
- Check the lines at the EDGES of the visible area (goal line, touchlines, halfway line, far side of the box) as well as \
where the points cluster. A fit that is perfect in the middle but drifts at the edges is NOT accepted.
- Bar: a visible offset of about 1 m (about 10 px on the 10 px/m bird's-eye warp, about 10-20 px in the camera view) \
anywhere on the visible pitch means not accept.
- The main sign of a near miss is a DOUBLED LINE: a real white painted line running right beside a drawn line instead of \
under it. If you can see the real white line next to a drawn one, it is not on it.
- Players, adverts and graphics covering parts of the lines are normal and are fine: judge the lines you can see. \
No automatic fit score is given to you; do not guess one. Occluded lines alone are no reason to reject.
- Also reject: wrong end of the pitch, mirrored or flipped, lines on the wrong features, or a grid rotated or scaled \
away from the markings.
- Require POSITIVE evidence, but a modest amount is enough. Accept when at least two distinct markings in different \
parts of the visible pitch (for example the far touchline plus the halfway line, or a box edge plus the goal line) are \
visibly ON their drawn lines and you can see NO doubled line anywhere. Painted markings are often faint (dark pitch, \
stripes, sunlight): a centre circle or arc you cannot make out does not by itself block an accept if the clearer lines \
agree. "Nothing contradicts it" with fewer than two checkable markings is not enough: answer unsure. If strong shadows \
or sunlight wash out the paint and only one line can be checked, answer unsure. Look at both the camera view and the \
warp: washed-out lines are often easier to see in one of them.
- Look hard for doubled lines before accepting: scan every drawn line (touchlines, goal line, box sides, six-yard box, D, \
halfway line, circle) for a white painted line running beside it. Sunny penalty-area views are often off by 1-2 m even \
though the box looks roughly right.
"""
CALIBRATION = """\
Before the verdict, fill in the measurements honestly: list the markings you could actually verify, estimate the \
WORST offset between a drawn line and its painted line in metres (on the warp 1 m is roughly 15-20 px), and whether \
a doubled line was seen. Confidence rules: 0.9 or more only if at least four distinct markings including an edge line \
(touchline or goal line) are verified with every offset below about 0.3 m; 0.7-0.85 if two or three markings are \
verified, offsets below about 0.5 m; anything where the worst offset could be 0.5-1 m is FIX; a worst offset of about \
1 m or more anywhere is not accept. A drawn D or centre circle with no white arc visible under it and none beside it is \
not evidence either way; a white arc beside it is a doubled line. Do not accept because the box looks right: the box \
being right while the goal line, touchline or D drift is the most common mistake.
"""
PRIOR = """\
Base rate: in George's review history roughly two thirds of proposals are rejected, including many that look broadly \
right at first glance (box roughly in place) but are off by 0.5-1.5 m somewhere. Be sceptical: accept only when you \
checked and found no offset.
"""
INTRO = INTRO + CALIBRATION + PRIOR
SCHEMA = {
    "type": "object",
    "properties": {
        "markings_verified": {"type": "array", "items": {"type": "string"}},
        "worst_offset_m": {"type": "number"},
        "doubled_line_seen": {"type": "boolean"},
        "reason": {"type": "string"},
        "failure_mode": {"type": "string", "enum": [
            "none", "wrong_end_or_half", "mirrored_or_flipped", "offset_near_miss", "scale_or_far_side_diverges",
            "rotated_or_skewed", "lines_on_wrong_features", "too_little_pitch_visible", "other"]},
        "verdict": {"type": "string", "enum": ["accept", "fix", "reject", "unsure"]},
        "confidence": {"type": "number"},
    },
    "required": ["markings_verified", "worst_offset_m", "doubled_line_seen", "reason", "failure_mode", "verdict", "confidence"],
    "additionalProperties": False,
}
FEWSHOTS = [
    ("arks__arsenal_astonvilla_seg020__batch1__78", "accept",
     "Tight view of the left penalty area. Touchline, box edges, goal area and arc end sit on the painted lines in the "
     "camera view and in the warp. No white line runs beside a drawn one."),
    ("arks__arsenal_astonvilla_seg020__pinhole1__5", "fix",
     "Same view moments later, but the whole grid sits slightly off the markings (touchline and box edges a little to "
     "one side). George had to edit the points: close but not accurate enough."),
    ("arks__arsenal_astonvilla_seg140__batch1__123", "accept",
     "Wide view with halfway line, centre circle and top touchline on the real markings even though the fit looks "
     "sparse. Few lines is fine when every visible line is on its marking."),
    ("arks__arsenal_mancity_seg143__ptz_v3@8a99a53f__93", "accept",
     "Penalty box, six-yard box, penalty spot area and D sit on the warped markings. Players and a large advert cover "
     "part of the lines; that is fine. Good fit despite the occlusion."),
    ("arks__arsenal_mancity_seg082__ptz_v3@8a99a53f__356", "reject",
     "Near miss. The painted white lines run parallel to the drawn pink lines about 10-15 px (about 1 m) away: goal "
     "line, box side, six-yard side, and the D outside the yellow arc. Doubled lines. The offset grows away from the "
     "goal (slight scale error). Not accept."),
    ("arks__arsenal_mancity_seg155__ptz_v3@8a99a53f__631", "reject",
     "Edge drift. Penalty box, six-yard box, D and top touchline match, but the painted goal line sits about 20 px "
     "(1.5 m) right of the drawn one, the near touchline about 12-15 px (1 m) lower and the halfway line is slightly "
     "tilted. Good in the middle, off at the edges: not accurate enough."),
    ("arks__arsenal_astonvilla_seg140__pinhole1__535", "reject",
     "The drawn grid is on the wrong features: the real white circle, box and touchline are clearly visible beside "
     "the drawn ones and the whole grid is shifted and rotated away from them."),
    ("eval__arsenal_astonvilla_seg127__calib-eval-20261117__374", "reject",
     "Centre-circle view. The drawn yellow circle is clearly larger than the painted one: a white ring is visible inside "
     "it, and the drawn circle and its left side do not meet the painted markings. Looks fine at a glance, but the lines "
     "are not on the markings."),
    ("arks__arsenal_astonvilla_seg080__batch1__403", "reject",
     "Centre-circle view: the drawn circle is bigger and offset from the real faint white circle, which shows as a "
     "second ring beside it. Doubled line; halfway line also off."),
]

import re as _re
SYSTEM_ZOOM = SYSTEM.replace("The region of the warp with no \\\npicture is black", "XX")
SYSTEM_CAM = _re.sub(r"the camera frame with the projected pitch lines drawn on it \(top\).*?can be checked\.",
                     "the camera frame with the projected pitch lines drawn on it. Pink = straight markings, yellow = circles and arcs.",
                     SYSTEM, flags=_re.S)
SYSTEM_ZOOM = _re.sub(r"The region of the warp with no.*?can be checked\.",
    "The warp is cropped to the part of the pitch that is visible and shown at 20 px per metre before any downscaling "
    "(so 1 m is roughly 15-20 px); black areas have no picture.", SYSTEM, flags=_re.S)
