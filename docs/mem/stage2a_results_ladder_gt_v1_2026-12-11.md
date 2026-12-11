# Stage 2a results: the explanation ladder with ground-truth parts and axes (`ladder_gt_v1`)

Issue AFFO-30, run on 11 December 2026. **RoboCasa only (the 200 pairs of stage 1a v2); MultiScan (AFFO-29) is
pending, and G1 is judged again when it is in.**

- **Pre-registration:** commit `a7088b2` (settings, lambda 0.05, noise line 20 cm², G1 line, predictions P1 to P6 in
  `configs/stage2/ladder_gt_v1.yaml`), pushed to `main` before any visit-1 vs visit-2 comparison ran. The run used that
  same commit with a clean tree (`stages.log` in the run folder). Nothing in the code or the settings changed after
  it.
- **Command:** `python scripts/explain_changes.py --config configs/stage2/ladder_gt_v1.yaml --stage all`; output in
  `runs/stage2/ladder_gt_v1/` (not versioned). CPU only: the run stage took 11.7 minutes with 32 workers, a median
  of 97 s per pair.
- **What uses ground truth.** Every method: ground-truth camera poses of both visits, and visit 1 segmented into
  parts and objects by ground truth (the memory). The ladder also gets each part's joint type, axis, pivot, range and
  visit-1 joint value. It does not see which visit-2 points belong to which unit, nor where an object went. The
  **upper-bound row** adds ground-truth registration (visit-2 points grouped by their true unit, true object motions).
  It is not a method result.
- **Baselines.** "Latest frame wins" keeps only what visit 2 shows. "Appearance three-way" follows the GEMS paper:
  render and compare, then split by depth into added, removed and modified. The GEMS code is not released, so this is
  a reproduction. "SceneDiff classification rule" is a reproduction too: the original needs Pi3, SAM ViT-H and
  DINOv3 on a GPU. Here a colour-histogram intersection (threshold 0.7) stands in for its DINOv3 similarity of 0.7
  when it pairs a vanished object with an appeared one.
- **Readings.** "Strict" scores the five classes as they are. "Generous" (the G1 reading, chosen before the run)
  also counts "modified" as a part-state change on parts and as moved on objects, and counts "moved" on a part as a
  part-state change. This only helps the baselines.
- **Example figures** (4 successes, 4 failures) are attached to the issue. They are RoboCasa renders, so they are not
  committed.

## G1 verdict (pre-written reading: generous, point estimates): **PASS on RoboCasa**

| Check | Needed | Result |
|---|---|---|
| Changed-part attribution, ladder minus appearance three-way | >= 15 points | 100.0% vs 18.5% = **+81.5 points** (pair bootstrap 95% interval +75.0 to +87.4) |
| Median state error, revolute (98 parts) | <= 10 deg | **0.5 deg** |
| Median state error, prismatic (37 parts) | <= 3 cm | **0.6 cm** |

Only RoboCasa so far; MultiScan is pending.

## Table 1: change attribution (accuracy %, five classes)

| Method | Changed parts, generous (G1) | strict | All changed units, generous | strict | Recall gen.: part / moved / add / rem / unch (%) | Additions reported (spurious) |
|---|---|---|---|---|---|---|
| Explanation ladder (GT parts, GT axes) | 100.0 | 100.0 | 93.5 | 93.5 | 100.0 / 83.8 / 94.1 / 89.6 / 100.0 | 137 (73) |
| Latest frame wins | 0.0 | 0.0 | 37.6 | 37.6 | 0.0 / 0.0 / 94.1 / 94.0 / 100.0 | 342 (278) |
| Appearance three-way (GEMS-style, reproduced) | 18.5 | 0.0 | 47.3 | 37.6 | 18.5 / 11.8 / 94.1 / 94.0 / 100.0 | 342 (278) |
| SceneDiff classification rule (reproduced) | 47.4 | 0.0 | 72.8 | 53.8 | 47.4 / 75.0 / 94.1 / 100.0 / 100.0 | 229 (165) |
| UPPER BOUND, not a method: ladder + GT registration | 100.0 | 100.0 | 95.0 | 95.0 | 100.0 / 86.8 / 94.1 / 94.0 / 100.0 | 132 (68) |

## Table 2: part state error (changed parts)

| Method | Revolute: median deg [p25, p75], p90 (n) | attributed only: median | Prismatic: median cm [p25, p75], p90 (n) | attributed only: median |
|---|---|---|---|---|
| Explanation ladder (GT parts, GT axes) | 0.5 [0.2, 1.5], 3.0 (98) | 0.5 (98) | 0.6 [0.2, 1.3], 1.7 (37) | 0.6 (37) |
| UPPER BOUND, not a method: ladder + GT registration | 0.5 [0.2, 1.5], 3.0 (98) | 0.5 (98) | 0.6 [0.2, 1.3], 1.7 (37) | 0.6 (37) |
| Reference: memory not updated (= the baselines, which give no theta) | 54.1 [34.0, 67.9], 76.5 (98) | – | 30.0 [23.8, 44.2], 53.2 (37) | – |

## Table 3: false deletions

| Method | Parts deleted, all parts (%) | changed parts (%) | unchanged parts (%) | Objects still there but deleted (%) |
|---|---|---|---|---|
| Explanation ladder (GT parts, GT axes) | 0.0 (0 of 9018) | 0.0 | 0.0 | 0.2 |
| Latest frame wins | 1.1 (100 of 9018) | 74.1 | 0.0 | 4.2 |
| Appearance three-way (GEMS-style, reproduced) | 1.1 (100 of 9018) | 74.1 | 0.0 | 4.2 |
| SceneDiff classification rule (reproduced) | 0.7 (64 of 9018) | 46.7 | 0.0 | 1.3 |
| UPPER BOUND, not a method: ladder + GT registration | 0.0 (0 of 9018) | 0.0 | 0.0 | 0.1 |

## Confusion matrices (generous reading)

**Explanation ladder (GT parts, GT axes)** (generous; rows truth, columns prediction)

| truth \ pred | unch | part | moved | add | rem | mod |
|---|---|---|---|---|---|---|
| unch | 10231 | 5 | 0 | 0 | 0 | 0 |
| part | 0 | 135 | 0 | 0 | 0 | 0 |
| moved | 0 | 0 | 57 | 8 | 3 | 0 |
| add | 4 | 0 | 0 | 64 | 0 | 0 |
| rem | 4 | 0 | 3 | 0 | 60 | 0 |

**Latest frame wins** (generous; rows truth, columns prediction)

| truth \ pred | unch | part | moved | add | rem | mod |
|---|---|---|---|---|---|---|
| unch | 10236 | 0 | 0 | 0 | 0 | 0 |
| part | 0 | 0 | 0 | 35 | 100 | 0 |
| moved | 0 | 0 | 0 | 8 | 60 | 0 |
| add | 4 | 0 | 0 | 64 | 0 | 0 |
| rem | 4 | 0 | 0 | 0 | 63 | 0 |

**Appearance three-way (GEMS-style, reproduced)** (generous; rows truth, columns prediction)

| truth \ pred | unch | part | moved | add | rem | mod |
|---|---|---|---|---|---|---|
| unch | 10233 | 1 | 2 | 0 | 0 | 0 |
| part | 0 | 25 | 0 | 10 | 100 | 0 |
| moved | 0 | 0 | 8 | 0 | 60 | 0 |
| add | 4 | 0 | 0 | 64 | 0 | 0 |
| rem | 0 | 0 | 4 | 0 | 63 | 0 |

**SceneDiff classification rule (reproduced)** (generous; rows truth, columns prediction)

| truth \ pred | unch | part | moved | add | rem | mod |
|---|---|---|---|---|---|---|
| unch | 10233 | 0 | 0 | 0 | 3 | 0 |
| part | 0 | 64 | 0 | 8 | 63 | 0 |
| moved | 0 | 0 | 51 | 0 | 17 | 0 |
| add | 4 | 0 | 0 | 64 | 0 | 0 |
| rem | 0 | 0 | 0 | 0 | 67 | 0 |

**UPPER BOUND, not a method: ladder + GT registration** (generous; rows truth, columns prediction)

| truth \ pred | unch | part | moved | add | rem | mod |
|---|---|---|---|---|---|---|
| unch | 10236 | 0 | 0 | 0 | 0 | 0 |
| part | 0 | 135 | 0 | 0 | 0 | 0 |
| moved | 0 | 0 | 59 | 8 | 1 | 0 |
| add | 4 | 0 | 0 | 64 | 0 | 0 |
| rem | 4 | 0 | 0 | 0 | 63 | 0 |

## Confusion matrices (strict reading)

**Explanation ladder (GT parts, GT axes)** (strict; rows truth, columns prediction)

| truth \ pred | unch | part | moved | add | rem | mod |
|---|---|---|---|---|---|---|
| unch | 10231 | 2 | 3 | 0 | 0 | 0 |
| part | 0 | 135 | 0 | 0 | 0 | 0 |
| moved | 0 | 0 | 57 | 8 | 3 | 0 |
| add | 4 | 0 | 0 | 64 | 0 | 0 |
| rem | 4 | 0 | 3 | 0 | 60 | 0 |

**Latest frame wins** (strict; rows truth, columns prediction)

| truth \ pred | unch | part | moved | add | rem | mod |
|---|---|---|---|---|---|---|
| unch | 10236 | 0 | 0 | 0 | 0 | 0 |
| part | 0 | 0 | 0 | 35 | 100 | 0 |
| moved | 0 | 0 | 0 | 8 | 60 | 0 |
| add | 4 | 0 | 0 | 64 | 0 | 0 |
| rem | 4 | 0 | 0 | 0 | 63 | 0 |

**Appearance three-way (GEMS-style, reproduced)** (strict; rows truth, columns prediction)

| truth \ pred | unch | part | moved | add | rem | mod |
|---|---|---|---|---|---|---|
| unch | 10233 | 0 | 0 | 0 | 0 | 3 |
| part | 0 | 0 | 0 | 10 | 100 | 25 |
| moved | 0 | 0 | 0 | 0 | 60 | 8 |
| add | 4 | 0 | 0 | 64 | 0 | 0 |
| rem | 0 | 0 | 0 | 0 | 63 | 4 |

**SceneDiff classification rule (reproduced)** (strict; rows truth, columns prediction)

| truth \ pred | unch | part | moved | add | rem | mod |
|---|---|---|---|---|---|---|
| unch | 10233 | 0 | 0 | 0 | 3 | 0 |
| part | 0 | 0 | 64 | 8 | 63 | 0 |
| moved | 0 | 0 | 51 | 0 | 17 | 0 |
| add | 4 | 0 | 0 | 64 | 0 | 0 |
| rem | 0 | 0 | 0 | 0 | 67 | 0 |

**UPPER BOUND, not a method: ladder + GT registration** (strict; rows truth, columns prediction)

| truth \ pred | unch | part | moved | add | rem | mod |
|---|---|---|---|---|---|---|
| unch | 10236 | 0 | 0 | 0 | 0 | 0 |
| part | 0 | 135 | 0 | 0 | 0 | 0 |
| moved | 0 | 0 | 59 | 8 | 1 | 0 |
| add | 4 | 0 | 0 | 64 | 0 | 0 |
| rem | 4 | 0 | 0 | 0 | 63 | 0 |

## Predictions written before the run

| | Prediction | Result | Held |
|---|---|---|---|
| P1 | Ladder >= 85% on changed parts (generous); triad <= 30% | 100.0%; 18.5%. The triad called 81 of the 98 revolute parts "removed", 10 "modified" and 7 "added"; of the 37 prismatic parts, 19 "removed", 15 "modified" and 3 "added" | yes (the side remark "drawers become added" did not hold: 3 of 37) |
| P2 | G1 passes; medians <= 3 deg and <= 1 cm | +81.5 points; 0.5 deg, 0.6 cm | yes |
| P3 | SceneDiff rule between triad and ladder (generous); strict <= 10% | 47.4%; strict 0.0% | yes |
| P4 | Latest frame wins deletes >= 50% of changed parts; ladder <= 5%; all methods <= 1% of unchanged parts | 74.1%; 0.0%; 0.0% for all | yes |
| P5 | Ladder moved-object recall >= 70% and at least 10 points below the upper bound; additions and removals >= 85% | 83.8%, but only 2.9 points below the upper bound (86.8%); additions 94.1%, removals 89.6% | no: registration was not the weak step (see below) |
| P6 | Under 5 min per pair on one core; about 20 min with 32 workers | median 97 s (max 162 s) per pair with 32 workers running at once; 11.7 min | yes |

## Where the errors are

**Changed parts: none wrong.** The ladder explains 135 of 135 changed parts, the same as the upper bound, with 90%
of the state errors under 3.0 deg (revolute) and 1.7 cm (prismatic). With ground-truth axes and noise-free simulated
depth this step is saturated on RoboCasa. It does not yet tell us anything about estimated axes or real scans.

**Unchanged parts: 5 false alarms out of 10,236, no deletions.** Two were read as a part-state change (L1) and three
as a 6-DoF move (L2). In 3 of the 5, a sibling part changed: the left door of a double door whose right door opened,
and the drawer next to one that moved. The voxels along the shared edge carry the unchanged part's label, so they
vanish with the moving neighbour. The other two were not traced.

**Objects: 17 of the ladder's 22 object errors are shared with the upper bound.** In 16 of them, depth contradicts
the object's place only in part. A low or thin object lies within the depth tolerance (2 cm + 1% of range) of the
surface under it, so much of the change is colour-only, or depth and colour both agree:

- 4 removals are kept by the ladder, the upper bound and latest frame wins. For the 3 that were checked, the vanished
  share was 0%, 26% and 24% of what visit 2 observed, and the recoloured share 64%, 65% and 19%. The pre-registered
  removal rule needs vanished >= 50% and does not count colour-only change. The SceneDiff rule found all 67
  removals. The triad flags 4 removals as "modified" (generous reading: moved, still wrong).
- 4 additions are missed by every method. They were not traced one by one; the one in the failure figure is a thin
  stick lying on the counter.
- 8 moved objects become "unchanged + an addition" under every method. The objects moved 45 to 550 cm, so these are
  not small moves. Their old place vanished only in part: 46% and 49% of the observed area in two of them; a third
  was 0% vanished and 57% recoloured. That is under the 50% removal share, so the object stays at its old place in
  memory and its new place is reported as an addition.
- The 17th: a moved object whose new place visit 2 sees in only 11 frames. Even the true motion is not supported, so
  both the ladder and the upper bound say removal + addition.

The ladder's own object errors (5):

- 2 moved objects were registered wrongly and came out as removal + addition. The upper bound gets both right with
  the true motion.
- 3 removals were explained as a move onto something that appeared elsewhere in the same pair. A removal next to an
  addition of similar size looks like a move.

**Spurious additions** (reported additions whose points are mostly not an added object), over 200 pairs:

- Ladder: 73 (0.37 per pair, median 45 cm²). 54 are leftover points of parts it explained correctly, that is
  visit-2 points of the moved part that the accepted motion did not claim (the upper bound has 57 of these). 17 are
  the new places of moved objects it did not pair, and 2 are background.
- Triad and latest frame wins: 278 each. SceneDiff rule: 165. Median about 0.07 m² for all three.

## Not done here; for the project lead to decide (each would be a new config, not a change to this one)

1. Count colour-only change (recoloured area) towards the removal share, as the triad and SceneDiff rules already
   do. It would likely recover part of the 16 shared object errors where depth contradicts only in part; how many
   is unknown. It needs a new noise check, because colour
   noise across visits is not calibrated.
2. Let an accepted part motion also claim the small leftover appeared points next to the part. This targets the 54
   leftover "additions".
3. Repeat this run on MultiScan when AFFO-29 is in (the second half of G1).

## Limits

- Simulated depth without sensor noise and ground-truth camera poses. The noise line was checked within visit 1
  only. Cross-visit noise (visit 2 walks a route offset by up to 8 cm) is not calibrated, but the unchanged rows
  (0 deletions, 5 false alarms in 10,236) suggest it is small on RoboCasa.
- The appearance three-way split and the SceneDiff rule are reproductions of their decision rules, not the original
  systems.
- 15% of the pairs (30) have no change. All 200 pairs are scored, and nothing was tuned on them.
