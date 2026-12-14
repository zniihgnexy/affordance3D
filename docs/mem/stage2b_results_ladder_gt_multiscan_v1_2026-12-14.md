# Stage 2b results: the explanation ladder on MultiScan rescans (`ladder_gt_multiscan_v1`)

Issue AFFO-74. Run on 11 December 2026 (UTC); written up on 14 December, after a server outage of about 62 hours.
**Results use ground-truth parts and axes, and the depth is rendered from each scan's mesh, not the sensor's.** This
is not a result on real sensor data. Real sensor noise is left for stage 3b.

- **Pre-registration:** commit `dcfec7a`, pushed to `main` before any scan-a vs scan-b comparison ran. It holds:
  - the input (rendered depth; pixels without a surface are unknown);
  - the noise check and its rule;
  - the misaligned-pair rule and its list of 7 pairs;
  - stage 2a's lambda, noise line and G1 line, unchanged;
  - predictions P1 to P6.

  All five stages (fetch, noise, run, aggregate, figures) logged `dcfec7a` with no tracked file changed (`stages.log` in
  the run folder). Nothing in the code or the settings changed after it.
- **Command:** `python scripts/explain_changes_multiscan.py --config configs/stage2/ladder_gt_multiscan_v1.yaml --stage all`.
  The fetch stage needs a Hugging Face login on the server that can read MultiScan. Output goes to
  `runs/stage2/ladder_gt_multiscan_v1/` (not versioned).
- **Running cost:** CPU only. The noise stage took 15 minutes and the run stage 72 minutes, with 32 workers. A pair
  took a median of 640 s (p90 2004 s, max 2916 s) with 32 workers running at once. Downloads for stages 1b and 2b
  total 3.34 GB, within the approved 45 GB.
- **Data:** the 110 scan pairs of stage 1b that have at least one part whose state changed (70 scenes).
  - A part counts as **changed** when its annotated state differs by at least 10 deg or 3 cm.
  - A part is scored only when stage 1b matched it across the two scans without ambiguity. It is scored as changed or
    unchanged.
  - Unmatched or ambiguous parts, and all objects, stay in the memory but are not scored. MultiScan has no truth for
    them, so object deletions and reported additions are only counted.
- **Input:** each scan's own mesh is rendered at its own recorded camera poses, every 30th frame, in the LiDAR image
  geometry (192 x 256), up to 5 m away.
  - A pixel with no surface is unknown to the see-through test.
  - Scan b is placed in scan a's frame by the dataset's alignment only. No other registration is applied.
- **What uses ground truth.** Every method gets:
  - the recorded camera poses;
  - scan a segmented into parts and objects by the annotation (the memory).

  The ladder also gets, for each part, the annotated joint type, axis, origin, range and scan-a state. The truth of a
  change is the annotated state difference.
  - The **upper-bound row** adds ground-truth registration: scan-b points grouped by their true unit. It is not a method
    result.
- **Baselines** are as in stage 2a: latest frame wins; an appearance three-way split (GEMS-style, reproduced); and
  SceneDiff's classification rule (reproduced).
- **Readings** are as in stage 2a. "Generous" is the G1 reading: it also counts "modified" as a part-state change on
  parts. This only helps the baselines.
- **Misaligned pairs** (the project lead's rule): a pair is left out when more than 40% of the articulations of both
  scans together have no match. 7 of the 110 pairs are left out of the main result:
  - `scene_00048_00__scene_00048_01`
  - `scene_00053_00__scene_00053_01`
  - `scene_00069_00__scene_00069_01`
  - `scene_00097_01__scene_00097_02`
  - `scene_00099_00__scene_00099_01`
  - `scene_00101_02__scene_00101_03`
  - `scene_00111_01__scene_00111_02`

  A second version keeps them (bottom of this page).
- **Example figures** (4 successes, 4 failures) are attached to the issue. They are drawn from MultiScan (CC BY-NC
  4.0), so they are not committed.

## Counts (main version, misaligned pairs left out)

| | Main version | All pairs |
|---|---|---|
| Scan pairs (scenes) | 103 (66) | 110 (70) |
| Pairs with a scored changed part | 102 | 108 |
| Changed parts scored | **376: 266 rotation, 110 translation** | 382: 271 rotation, 111 translation |
| Unchanged parts scored | 1115 | 1121 |
| In the memory but not scored | 179 parts, 2529 objects | 205 parts, 2665 objects |

## G1 verdict (pre-written reading: generous, point estimates): **FAIL on MultiScan**

| Check | Needed | Result |
|---|---|---|
| Changed-part attribution, ladder minus appearance three-way | >= 15 points | 71.0% vs 18.4% = **+52.7 points** (pair bootstrap 95% interval +45.7 to +59.3, reported only): met |
| Median state error, revolute (266 parts) | <= 10 deg | **8.2 deg**: met |
| Median state error, prismatic (110 parts) | <= 3 cm | **5.1 cm: not met** |

G1 failed on the prismatic state error, not on attribution, as P2 predicted. With the 7 misaligned pairs included,
the verdict is the same: fail, margin +53.1 points (+46.1 to +59.4), revolute 8.3 deg, prismatic 4.9 cm. Stage 2a
passed G1 on RoboCasa, so the two halves of G1 now disagree. What follows from that is the project lead's decision
(see the last section).

## Table 1: change attribution (accuracy %, scored parts)

| Method | Changed parts, generous (G1) | strict | Unchanged parts left unchanged, generous | strict | Objects deleted (no truth) | Additions reported (no truth) |
|---|---|---|---|---|---|---|
| Explanation ladder (GT parts, GT axes) | 71.0 | 67.3 | 43.9 | 43.9 | 159 of 2529 | 8967 |
| Latest frame wins | 0.0 | 0.0 | 45.5 | 45.5 | 445 of 2529 | 8035 |
| Appearance three-way (GEMS-style, reproduced) | 18.4 | 0.0 | 35.2 | 35.2 | 445 of 2529 | 8035 |
| SceneDiff classification rule (reproduced) | 19.1 | 0.0 | 35.2 | 35.2 | 1278 of 2529 | 7627 |
| UPPER BOUND, not a method: ladder + GT registration | 70.2 | 62.8 | 45.4 | 45.4 | 445 of 2529 | 8759 |

## Table 2: part state error (changed parts, annotated truth)

The primary reading is the memory's state after the update:

- A part the method left alone keeps its old state, so its error is its whole change.
- A deleted part has no state (infinite error).

| Method | Revolute: median deg [p25, p75], p90 (n) | attributed only: median | Prismatic: median cm [p25, p75], p90 (n) | attributed only: median |
|---|---|---|---|---|
| Explanation ladder (GT parts, GT axes) | 8.2 [2.5, 87.8], inf (266) | 3.8 (179) | 5.1 [1.3, 25.2], inf (110) | 2.4 (71) |
| UPPER BOUND, not a method: ladder + GT registration | 9.4 [2.6, 90.0], inf (266) | 4.1 (170) | 5.1 [1.4, 22.7], inf (110) | 1.7 (66) |
| Reference: memory not updated (= the baselines, which give no state) | 80.0 [56.2, 90.0], 101.0 (266) | – | 20.3 [14.0, 28.2], 32.6 (110) | – |

### Table 2b: state error against the change measured on the two meshes (reported only, not G1)

Stage 1b found that the annotation disagrees with the meshes by a median of 7.4 deg (rotation) and 2.4 cm
(translation, at the front face). This table measures each part's change on the meshes instead.

| Method | Revolute: median deg [p25, p75], p90 (n) | attributed only: median | Prismatic: median cm [p25, p75], p90 (n) | attributed only: median |
|---|---|---|---|---|
| Explanation ladder (GT parts, GT axes) | 7.3 [2.6, 68.3], inf (260) | 4.9 (178) | 1.6 [0.8, 16.7], inf (110) | 1.1 (71) |
| UPPER BOUND, not a method: ladder + GT registration | 7.2 [2.9, 87.9], inf (260) | 4.2 (169) | 1.6 [0.9, 20.3], inf (110) | 1.1 (66) |
| Reference: memory not updated (= the baselines, which give no state) | 71.2 [46.8, 87.2], 100.6 (260) | – | 19.4 [11.5, 26.4], 33.6 (110) | – |

## Table 3: false deletions (scored parts)

| Method | Parts deleted, all scored parts (%) | changed parts (%) | unchanged parts (%) |
|---|---|---|---|
| Explanation ladder (GT parts, GT axes) | 12.1 (181 of 1491) | 16.8 | 10.6 |
| Latest frame wins | 28.4 (424 of 1491) | 76.6 | 12.2 |
| Appearance three-way (GEMS-style, reproduced) | 28.4 (424 of 1491) | 76.6 | 12.2 |
| SceneDiff classification rule (reproduced) | 43.3 (645 of 1491) | 76.1 | 32.2 |
| UPPER BOUND, not a method: ladder + GT registration | 11.9 (177 of 1491) | 15.7 | 10.6 |

## Confusion matrices (generous reading, main version)

Only parts are scored, so the moved, addition and removal rows are empty and left out. "add" on a part means the
method kept the part in memory but reported the part's own scan-b points as a new addition. "rem" means it deleted
the part.

| Method | truth | unch | part | add | rem | mod |
|---|---|---|---|---|---|---|
| Explanation ladder (GT parts, GT axes) | unch | 489 | 220 | 288 | 118 | 0 |
| | part | 11 | 267 | 35 | 63 | 0 |
| Latest frame wins | unch | 507 | 0 | 472 | 136 | 0 |
| | part | 12 | 0 | 76 | 288 | 0 |
| Appearance three-way (GEMS-style, reproduced) | unch | 392 | 283 | 304 | 136 | 0 |
| | part | 5 | 69 | 14 | 288 | 0 |
| SceneDiff classification rule (reproduced) | unch | 392 | 83 | 281 | 359 | 0 |
| | part | 5 | 72 | 13 | 286 | 0 |
| UPPER BOUND, not a method: ladder + GT registration | unch | 506 | 197 | 294 | 118 | 0 |
| | part | 11 | 264 | 42 | 59 | 0 |

The full five-class matrices, strict and generous, are in `tables.md` in the run folder.

## Predictions written before the run

| | Prediction | Result | Held |
|---|---|---|---|
| P1 | Ladder 50 to 85% on changed parts (generous); triad <= 35% | 71.0%; 18.4% | yes |
| P2 | The attribution margin is met. The revolute median is above 10 deg and the prismatic median above 3 cm, so G1 fails on state error, not on attribution | +52.7 points; 8.2 deg; 5.1 cm | in part: G1 fails on state error as predicted, but only on the prismatic check. The revolute median is under 10 deg |
| P3 | Against the change measured on the meshes, the ladder's medians on the parts it attributes are lower: <= 6 deg and <= 2 cm | 4.9 deg and 1.1 cm (against the annotation: 3.8 deg and 2.4 cm) | in part: both bounds hold, but the revolute median is higher against the meshes, not lower |
| P4 | Latest frame wins deletes >= 30% of changed parts and the ladder <= 10%. On unchanged parts the ladder deletes <= 5% and leaves >= 80% unchanged | 76.6%; 16.8%; 10.6%; 43.9% | no: only the first held |
| P5 | With the 7 misaligned pairs, ladder accuracy on changed parts is within 5 points of the main result (8 more changed parts), with more false changes on unchanged parts | 71.2% vs 71.0%. There are 6 more scored changed parts, not 8; the gap was not traced. All 6 added unchanged parts got a false label | yes |
| P6 | About 2 minutes per pair on one core; the run stage under 30 minutes with 32 workers | median 640 s per pair with 32 workers at once; run stage 72 minutes | no |

2 of 6 held, 2 held in part, and 2 did not.

## Where the errors are

### Changed parts: 109 of 376 missed

The ladder attributes 267 of 376 changed parts (71.0%). The 109 it misses split as follows:

| What the ladder did | Revolute | Prismatic | Total |
|---|---|---|---|
| Deleted the part | 48 | 15 | 63 |
| Kept the part, but reported its scan-b points as an addition | 20 | 15 | 35 |
| Left it unchanged | 4 | 7 | 11 |

- **Registration is not the weak step.** The upper bound, with ground-truth registration, misses about as many
  (70.2%). The misses come earlier, in the evidence.
- **Missed parts are not smaller changes.** Annotated median change:
  - revolute: 82.5 deg missed vs 80.0 deg attributed;
  - prismatic: 19.2 cm missed vs 22.7 cm attributed.
- **Some "changed" parts may not have changed.** On the meshes, some missed parts moved less than the changed threshold:
  - 11 of the 67 measurable missed revolute parts;
  - 8 of the 37 missed prismatic parts, 6 of which the ladder left unchanged.

  For these parts the annotation and the geometry disagree. The other missed parts did move on the meshes and are real
  misses. They were not traced one by one.

### Why the prismatic check fails

37 of the 110 changed drawers are missed:

- 15 are deleted, which counts as infinite error.
- The rest keep their old state, which counts as their whole change.

That third of the parts pulls the median up to 5.1 cm. On the 71 drawers the ladder attributes, the median error is
2.4 cm against the annotation and 1.1 cm against the meshes. Over all 110 drawers, the median against the meshes is
1.6 cm (Table 2b, not G1).

### Unchanged parts: the main problem on real rescans

The ladder leaves only 489 of 1115 unchanged parts (43.9%) unchanged:

- **220 are given a false part-state change:** 134 by L1, 54 by L2, 30 kept after L3, and 2 at L0.
  - The estimated change has a median of 10.1 deg (86 revolute parts) and 4.5 cm (48 prismatic parts).
- **288 are kept, but their own scan-b points are reported as an addition.**
- **118 are deleted (10.6%).**

Per pair:

- In the median pair, 53% of the unchanged parts are wrong.
- 8 of 98 pairs have none wrong; 19 have all of them wrong.

**This is not the ladder's registration, and not something one method does.**

- The upper bound gives nearly the same row: 506 unchanged, 197 part-state, 294 addition, 118 deleted.
- Latest frame wins also reports 472 of the unchanged parts as additions.

So the scan-b surface of an unchanged part often does not land within the tolerance (2 cm + 1% of range) of scan a's
surface. The pre-registration noted this risk: the noise check runs within one scan and cannot measure the difference
between two reconstructions or the dataset's alignment error, which "show up, if at all, in the unchanged rows". They
do, and they are large. Stage 1b measured the alignment of unchanged parts' axis lines at a median of 3.4 cm (p90
8.5 cm), above the tolerance.

A second, untraced source: "unchanged" means an annotated change under 10 deg or 3 cm. The ladder's smallest reported
change is 2 deg or 1 cm, so some "false" changes may be small real ones.

The same cross-scan mismatch likely drives the ~9000 reported additions per method and most of the deletions in
Table 3. That was not checked unit by unit.

### Figures

**Successes.** Three doors and a drawer are explained with the right state. In all four, every baseline says
"removal".

**Failures.**

- Two unchanged parts are deleted by the ladder and the upper bound. One is also deleted by every baseline; for the
  other, SceneDiff says "moved". In one of them, scan b's mesh has large holes where the part is.
- Two changed parts (a window and a lid) are kept by the ladder and the upper bound, with their new points reported
  as an addition. Here the appearance three-way split is right under the generous reading ("modified").

## Not done here; for the project lead to decide

Each of these would be a new config, not a change to this one.

1. **Calibrate the tolerance across two scans, not within one.** Stage 1b has 46 pairs with no changed part (156 in
   all, 110 used here). Their unchanged parts could set the depth tolerance and noise line for two reconstructions.
   No pair of this test would be used for it. This targets the unchanged rows.
2. **Refine the dataset's alignment per pair** on the static surroundings before comparing (for example ICP on what is
   not a part or object). This is a method change. The upper-bound row only fixes grouping, not alignment, so its
   effect is unknown.
3. **Trace the 63 deleted changed parts.** Why does the new state not explain the vanished points? Candidates are
   visibility of the new state and the tolerance above. Not traced here.
4. **Read G1 as a whole.** G1 passed on RoboCasa (simulated, noise-free) and fails on MultiScan rendered depth. The
   prismatic fail comes from missed parts, while the attribution margin is large. Whether G1 counts as failed, or the
   next config (1 or 2) is run first, is the lead's call.

## Limits

- **Rendered depth.** Each scan's depth is rendered from its own mesh. This removes the per-frame sensor noise (depth
  noise, flying pixels at edges) but keeps what differs between the two scans: two separate reconstructions, the
  dataset's alignment and the real change. Real sensor noise is left for stage 3b. **This is not a result on real
  sensor data.**
- **Ground-truth parts and axes.** The truth of a change is the annotation, which disagrees with the meshes by a
  median of 7.4 deg / 2.4 cm (stage 1b). Table 2b uses the meshes instead and is reported only.
- **Noise line calibrated within one scan only.** Noise across two scans is not calibrated, and the unchanged rows
  show it is large.
- **Only matched, unambiguous parts are scored.** Objects and additions have no truth here and are only counted.
- **Baselines are reproductions.** The appearance three-way split and the SceneDiff rule reproduce decision rules,
  not the original systems.
- **Pair bootstrap.** The bootstrap resamples pairs, not scenes; 103 pairs come from 66 scenes.
- **Misaligned pairs.** 7 pairs are left out of the main result by the pre-written rule. The version including them is
  given below.

## All pairs (misaligned pairs included), reported only

| Method | Changed parts, generous | strict | Unchanged left unchanged | Parts deleted: all / changed / unchanged (%) |
|---|---|---|---|---|
| Explanation ladder (GT parts, GT axes) | 71.2 | 67.5 | 43.6 | 12.2 / 16.8 / 10.7 |
| Latest frame wins | 0.0 | 0.0 | 45.2 | 28.7 / 76.7 / 12.4 |
| Appearance three-way (GEMS-style, reproduced) | 18.1 | 0.0 | 35.0 | 28.7 / 76.7 / 12.4 |
| SceneDiff classification rule (reproduced) | 19.1 | 0.0 | 35.0 | 43.5 / 75.9 / 32.5 |
| UPPER BOUND, not a method: ladder + GT registration | 70.4 | 62.8 | 45.1 | 12.0 / 15.7 / 10.7 |

State error over all pairs:

- **Ladder:** revolute 8.3 deg (attributed only 3.8), prismatic 4.9 cm (attributed only 2.3).
- **Upper bound:** 9.5 deg and 5.1 cm.
- **Against the meshes (ladder):** 7.3 deg and 1.6 cm.

G1 reading on all pairs: fail, margin +53.1 points (+46.1 to +59.4).
