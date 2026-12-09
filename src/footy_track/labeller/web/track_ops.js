// Pure window operations of the /track_label page (no DOM): tests/labeller/test_track_label.py runs them under node.
// A window is {frames: [video frame numbers], data: {frame: {boxes, complete, not_broadcast}}}.
// A box is {label, x, y, w, h, track_id, provenance, markers}. Operations mutate the window in place.
(function (root) {
  "use strict";
  const ID_LABELS = ["player", "referee"];
  const hasId = (b) => ID_LABELS.includes(b.label);
  const confirmed = (b) => b.provenance === "labeller" || b.markers.includes("human_checked");

  // Same rules as track_gt.frame_problems / frame_done (the server's word is the one that counts).
  function problems(state) {
    const out = [];
    const un = state.boxes.filter((b) => !confirmed(b)).length;
    if (un) out.push(`${un} unconfirmed box(es)`);
    const seen = new Set(), twice = new Set();
    let missing = 0;
    state.boxes.filter(hasId).forEach((b) => {
      if (!(b.track_id >= 1)) missing++;
      else if (seen.has(b.track_id)) twice.add(b.track_id);
      else seen.add(b.track_id);
    });
    if (missing) out.push(`${missing} player/referee box(es) without an id`);
    [...twice].sort((a, b) => a - b).forEach((t) => out.push(`id ${t} used twice`));
    return out;
  }
  const done = (state) => state.not_broadcast || (state.complete && problems(state).length === 0);

  const idsOn = (state) => new Set(state.boxes.filter((b) => hasId(b) && b.track_id).map((b) => b.track_id));
  function nextId(win) {
    let max = 0;
    win.frames.forEach((f) => win.data[f].boxes.forEach((b) => { if (b.track_id > max) max = b.track_id; }));
    return max + 1;
  }
  const find = (state, id) => state.boxes.find((b) => hasId(b) && b.track_id === id);

  // The user accepts the box as it is.
  function confirmBox(b) {
    if (confirmed(b)) return;
    const proposed = b.markers.some((m) => m.startsWith("prefill:"));
    b.provenance = "labeller";
    if (proposed && !b.markers.includes("accepted_suggestion")) b.markers = b.markers.concat("accepted_suggestion");
  }
  // The user moved / resized / drew the box: a human box, no longer "as proposed".
  function editBox(b) { b.provenance = "labeller"; b.markers = []; }

  // Give `box` (on frame `at`) the id `id`. Whoever holds `id` gets the box's old id (an exchange), so two people
  // never share one. onward: on every frame from `at` the two ids are exchanged.
  function assignId(win, at, box, id, onward) {
    if (!hasId(box) || !(id >= 1) || box.track_id === id) return;
    const old = box.track_id || null;
    const frames = onward && old ? win.frames.filter((f) => f >= at) : [at];
    frames.forEach((f) => {
      const state = win.data[f];
      const mine = f === at ? box : find(state, old);
      const theirs = state.boxes.find((b) => b !== mine && hasId(b) && b.track_id === id);
      if (mine) mine.track_id = id;
      if (theirs) theirs.track_id = old;
    });
  }

  // Every box of track `from` in the window becomes `into`. Refused (nothing changes) if a frame holds both.
  function merge(win, from, into) {
    if (from === into) return { error: "same id" };
    const both = win.frames.filter((f) => find(win.data[f], from) && find(win.data[f], into));
    if (both.length) return { error: `ids ${from} and ${into} are both on frame(s) ${both.slice(0, 5).join(", ")}` };
    win.frames.forEach((f) => win.data[f].boxes.forEach((b) => { if (hasId(b) && b.track_id === from) b.track_id = into; }));
    return {};
  }

  // Track `id` from frame `at` onward is somebody else: give it an unused id.
  function split(win, id, at) {
    const fresh = nextId(win);
    win.frames.filter((f) => f >= at).forEach((f) => {
      win.data[f].boxes.forEach((b) => { if (hasId(b) && b.track_id === id) b.track_id = fresh; });
    });
    return fresh;
  }

  function deleteTrack(win, id, at) {
    win.frames.filter((f) => f >= at).forEach((f) => {
      win.data[f].boxes = win.data[f].boxes.filter((b) => !(hasId(b) && b.track_id === id));
    });
  }

  const isKey = (b) => b && !(b.markers.includes("interpolated") && !confirmed(b));

  // Linear boxes for track `id` on the frames of one gap between keyframes: the gap around `at`, else the one that
  // ends at `at`, else the one that starts there. Boxes from an earlier interpolation are recomputed.
  function interpolate(win, id, at) {
    const keys = win.frames.filter((f) => isKey(find(win.data[f], id)));
    const gaps = [];
    for (let i = 0; i + 1 < keys.length; i++) {
      if (win.frames.indexOf(keys[i + 1]) - win.frames.indexOf(keys[i]) > 1) gaps.push([keys[i], keys[i + 1]]);
    }
    const gap = gaps.find(([a, b]) => a < at && at < b) || gaps.find(([, b]) => b === at) || gaps.find(([a]) => a === at);
    if (!gap) return { error: `no gap to fill for id ${id} here (box it on two frames first)`, filled: 0 };
    const [a, b] = gap, from = find(win.data[a], id), to = find(win.data[b], id);
    let filled = 0;
    win.frames.filter((f) => f > a && f < b).forEach((f) => {
      const state = win.data[f];
      if (state.not_broadcast) return;
      const t = (f - a) / (b - a);
      const lerp = (k) => from[k] + (to[k] - from[k]) * t;
      const made = { label: from.label, x: lerp("x"), y: lerp("y"), w: lerp("w"), h: lerp("h"), track_id: id,
        provenance: "vittrack", markers: ["interpolated"] };
      const old = find(state, id);
      if (!old) state.boxes.push(made);
      else if (!isKey(old)) Object.assign(old, made);
      filled++;
    });
    return { filled };
  }

  // Copy onto `at` the boxes of the previous frame whose id is not there yet (blind windows).
  function copyPrevious(win, at) {
    const i = win.frames.indexOf(at);
    if (i <= 0) return 0;
    const state = win.data[at], have = idsOn(state);
    const extra = win.data[win.frames[i - 1]].boxes.filter((b) => hasId(b) && b.track_id && !have.has(b.track_id));
    extra.forEach((b) => state.boxes.push({ ...b, provenance: "vittrack", markers: ["copied"] }));
    return extra.length;
  }

  function iou(a, b) {
    const w = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
    const h = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
    const inter = w * h;
    return inter / (a.w * a.h + b.w * b.h - inter || 1);
  }

  // The id for a newly drawn box: the best-overlapping box of the nearest earlier frames (then later ones) whose id
  // is free on this frame; else an unused id.
  function carryId(win, at, box) {
    const i = win.frames.indexOf(at), have = idsOn(win.data[at]);
    const near = [];
    for (let k = 1; k <= 5; k++) if (i - k >= 0) near.push(win.frames[i - k]);
    for (let k = 1; k <= 5; k++) if (i + k < win.frames.length) near.push(win.frames[i + k]);
    for (const f of near) {
      let best = null, score = 0.2;
      win.data[f].boxes.forEach((b) => {
        if (!hasId(b) || !b.track_id || have.has(b.track_id)) return;
        const v = iou(box, b);
        if (v > score) { score = v; best = b.track_id; }
      });
      if (best) return best;
    }
    return nextId(win);
  }

  // Ids on the previous frame that are gone here, and ids never seen before this frame.
  function changes(win, at) {
    const i = win.frames.indexOf(at), here = idsOn(win.data[at]);
    if (i <= 0) return { missing: [], fresh: [] };
    const prev = idsOn(win.data[win.frames[i - 1]]), before = new Set();
    win.frames.slice(0, i).forEach((f) => idsOn(win.data[f]).forEach((t) => before.add(t)));
    const sorted = (a) => a.sort((x, y) => x - y);
    return { missing: sorted([...prev].filter((t) => !here.has(t))), fresh: sorted([...here].filter((t) => !before.has(t))) };
  }

  const api = { ID_LABELS, hasId, confirmed, problems, done, idsOn, nextId, find, confirmBox, editBox, assignId, merge,
    split, deleteTrack, interpolate, copyPrevious, carryId, changes, iou };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.TrackOps = api;
})(this);
