# Cells of build_report_2026_12_07_week5.py, part 2 (the memory in 3D, the kill test G1): run in order by that builder,
# with md() and code() in scope.

md(r"""
## 3. What the memory stores, in 3D (C1)

One simulated kitchen (RoboCasa, stage-1a pair 85) at its first visit, built from the 120 depth frames of the walk
with the ladder's own loader. It is the example the notebook follows: section 5 shows its second visit and section 6
its AR readout. The coloured points are only context. What the ladder reasons about is the layer on top
of them:
- every **door** with its hinge axis and how far it can swing (orange);
- every **drawer** with its slide direction and range (blue);
- every **object** as a rigid body that may move in 6 degrees of freedom (purple).

Hover over an axis to see the part's state θ now and its range. θ is a number, not a word ("open"), so the memory can
draw the part in any state and check that state against what a later visit sees. That check is what the ladder does
in section 5. In this test the axes and θ come from the simulator; estimating them is stage 3.
""")

code(r"""
VIEW_85 = W3.load_view(ROOT, "pair_0085")
fig = W3.memory_figure(VIEW_85, "Visit 1 of pair 85 as the memory holds it: points for context, parts as axes, ranges and θ")
fig.show()
n_doors = sum(1 for u in VIEW_85.pair.units if u.joint_type == "revolute")
n_drawers = sum(1 for u in VIEW_85.pair.units if u.joint_type == "prismatic")
print(f"pair 85: {len(VIEW_85.pair.memory.xyz):,} memory points at 1 cm (drawn: a thinned 4 cm copy); "
      f"{n_doors} doors and {n_drawers} drawers in the kitchen (the figure shows those visit 1 saw)")
""")

md(r"""
## 4. Kill test G1: can affordance explain what changed? (stage 2a, AFFO-30)

**The question.** Between two visits some doors opened or closed, drawers slid, objects moved, appeared or vanished.
Nobody saw it happen. Can the memory say what happened to each thing?

**Data.** 200 pairs of visits to RoboCasa kitchens (stage 1a v2). The changes:
- 135 changed parts: 98 doors and 37 drawers;
- objects: 68 moved, 68 added, 67 removed;
- 30 pairs have no change at all.

**Methods.** All of them get the first visit as a segmented point cloud (the memory), the second visit as raw depth
and colour, and the true camera poses.
- *Explanation ladder (ours)*: tries the simplest story first. **L1** the part moved along its own joint (one number,
  θ); **L2** the thing moved rigidly (6 numbers); **L3** something was added or removed. Each story pays a penalty
  for its degrees of freedom. Here it is also given the true axis and range of each part.
- *Appearance three-way split* (GEMS-style, reproduced): render the memory, compare, and call each difference added,
  removed or modified.
- *SceneDiff rule* (reproduced on CPU): pairs a vanished thing with a similar-looking appeared one and calls it
  moved.
- *Latest frame wins*: keep only what the second visit shows.
- *Upper bound* (not a method): the ladder plus the true grouping of second-visit points.

**Metrics.**
- *Attribution*: the share of the 135 changed parts that a method labels "this part moved on its joint". The
  **generous** reading, chosen before the run, also accepts "modified" and "moved" for a part; that only helps the
  baselines. The **strict** reading takes labels as given.
- *State error*: how far the memory's θ is from the truth after the update. A part a method leaves alone keeps its
  old θ; a deleted part has none.
- *G1 passes* if the ladder beats the three-way split by at least 15 points and its median state error is at most
  10° for doors and 3 cm for drawers.

Everything above was written into `configs/stage2/ladder_gt_v1.yaml` and pushed (commit `a7088b2`) before the two
visits were compared once. The full write-up is `docs/mem/stage2a_results_ladder_gt_v1_2026-12-11.md`.
""")

code(r"""
pairs_no_change = sum(1 for p in RUN.pairs if all(u["gt"] == "unchanged" for u in p["methods"]["ladder"]["units"]))
n = S["ladder"]["attribution"]["generous"]["n"]
assert (n["moved"], n["addition"], n["removal"], pairs_no_change) == (68, 68, 67, 30)
assert RUN.commit == "a7088b2"
WR.g1_figure(RUN).show()
""")

md(r"""
**Reading it.** The three-way split cannot tell "a door opened" from "a door vanished and a new one appeared". It
called all 98 doors removed or added, and most drawers "modified". The SceneDiff rule pairs a door with itself after
it swung, but an opened drawer leaves nothing vanished to pair with. The ladder explains all 135, the same as the
upper bound. So with true axes the inference itself loses nothing to registration.
""")

code(r"""
WR.state_figure(RUN).show()
print("Errors below 0.01 are drawn at 0.01 (log scale). Grey: the error every baseline leaves, since none gives a θ.")
""")

md(r"""
**Reading it.** 90% of doors are within 3.0° and 90% of drawers within 1.7 cm. The error does not grow with how far
the part moved (bottom row). The worst door is off by 12°. A baseline that leaves the memory alone is off by the
whole motion, a median of 54° and 30 cm.
""")

code(r"""
q = S["ladder"]["state_error"]
assert round(q["revolute_memory"]["p90"], 1) == 3.0 and round(q["prismatic_memory"]["p90"], 1) == 1.7
assert round(q["revolute_memory"]["max"]) == 12
assert round(q["revolute_not_updated"]["median"]) == 54 and round(q["prismatic_not_updated"]["median"]) == 30
WR.confusion_figure(RUN).show()
WR.recall_figure(RUN).show()
""")

md(r"""
**Reading it.** Each row is one kind of truth. The baselines send most changed parts and moved objects to "removed",
which is the worst outcome for a memory: the part is still there, only open. Latest frame wins and the three-way split
delete 74.1% of the parts that changed, and the SceneDiff rule 46.7%; the ladder deletes none. Unchanged parts are
almost never deleted (1 of 8,883, by the SceneDiff rule). Additions and removals are about equal for everyone, so the gain is all in the parts and the moved
objects.

**Predictions written before the run** (in the config):

| | prediction | result | held |
|---|---|---|---|
| P1 | ladder ≥ 85% of changed parts; three-way ≤ 30% | 100.0%; 18.5% | ✓ |
| P2 | G1 passes; medians ≤ 3° and ≤ 1 cm | +81.5 points; 0.5°, 0.6 cm | ✓ |
| P3 | SceneDiff rule between the two; strict ≤ 10% | 47.4%; strict 0.0% | ✓ |
| P4 | latest frame wins deletes ≥ 50% of changed parts, the ladder ≤ 5% | 74.1%; 0.0% | ✓ |
| P5 | moved objects: ladder ≥ 70% and ≥ 10 points below the upper bound | 83.8%, only 2.9 points below 86.8% | ✗ registration was not the weak step |
| P6 | under 5 min per pair | median 97 s per pair (32 at once), 11.7 min in all | ✓ |
""")

code(r"""
d = {k: pct(S[k]["deletions"]["changed_parts"]) for k in ("latest", "triad", "scenediff", "ladder")}
assert d == {"latest": 74.1, "triad": 74.1, "scenediff": 46.7, "ladder": 0.0}
n_unchanged_parts = S["ladder"]["deletions"]["parts_n"] - n_changed
deleted_unchanged = {k: round(S[k]["deletions"]["unchanged_parts"] * n_unchanged_parts) for k in WR.METHODS}
assert n_unchanged_parts == 8883 and deleted_unchanged == {"ladder": 0, "triad": 0, "scenediff": 1, "latest": 0, "oracle": 0}
rec = {k: S[k]["attribution"]["generous"]["recall"]["moved"] for k in ("ladder", "oracle")}
assert (pct(rec["ladder"]), pct(rec["oracle"])) == (83.8, 86.8)
assert pct(S["scenediff"]["attribution"]["generous"]["changed_parts"]) == 47.4
assert pct(S["scenediff"]["attribution"]["strict"]["changed_parts"]) == 0.0
WR.error_figure(RUN).show()
""")

md(r"""
**Where the ladder is still wrong.**
- **Parts:** 5 false alarms among 10,236 unchanged units, and no deletions. In 3 of the 5 a neighbour moved: the
  other leaf of a double door, or the drawer next to the one that slid. The points along the shared edge left with
  the neighbour.
- **Objects, wrong even with true registration (17):** thin or low objects lie within the depth tolerance of the
  surface under them, so their change is mostly colour. The rule fixed before the run counts only depth. So 4
  removals are kept, 4 additions are missed, and 8 moved objects stay at their old place, with the new place
  reported as an addition.
- **Objects, the ladder's own (5):** 2 moved objects were registered wrongly. 3 removals were explained as a move
  onto a similar-sized thing that appeared elsewhere in the same room (pair 85 in section 5 shows one).

**What this means.** C2's mechanism works as designed. Given the true axes, explaining by affordance is the right
order of questions, and it removes the "vanished + appeared" failure that every appearance-based method has. The test
is saturated, though, so it cannot rank design choices. The open risks are elsewhere: real depth noise and real
rescans (MultiScan, next), and estimated axes (stage 3). Whether to adopt the run's three follow-ups (section 8) is
one of the AFFO-31 decisions.
""")
