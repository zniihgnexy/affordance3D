# Stage 2c results: the one G1 re-judgment on MultiScan (`ladder_gt_multiscan_v2`)

Issue AFFO-77. Calibration run on 15 December 2026 (UTC); written up on 16 December, after a server outage of about
32 hours.

**v1 failed G1 on MultiScan, and this is the only re-judgment.** v1 (`ladder_gt_multiscan_v1`, AFFO-74, results
`docs/mem/stage2b_results_ladder_gt_multiscan_v1_2026-12-14.md`) failed on the prismatic state error: the median was
5.1 cm, against a 3 cm line. It also left only 43.9% of unchanged parts unchanged. The project lead approved one
re-judgment on 15 December (AFFO-78, option b). If it fails too, direction A stops. v1's failure stands.

**Outcome: the pre-registered calibration found no setting, so no test pair ran. G1 and the 80% line were not judged,
and the decision goes to the project lead.** The calibration rule needed at least 95% of the unchanged calibration
parts to stay under the noise line. No pair of depth tolerance and vanished-area fraction on the pre-registered grids
gets there. The best is 71.7%, at 15 cm and 50%. The config states the consequence (header, "CALIBRATION RULE"): "If
no (t, f) on the grids meets 95%, nothing is chosen, no test pair runs, and the project lead decides."

**These numbers use ground truth.** Stage 1b's part pairs and annotated states define which parts are unchanged.
The depth is rendered from each scan's mesh, not the sensor's.

## Run facts

- **Pre-registration:** commit `106ff2f`, pushed to `main` before any calibration pair was read. It holds:
  - the calibration list;
  - the rule;
  - the 80% unchanged line;
  - predictions P1 to P6.

  The calibrated keys (`evidence.tol_abs_m`, `noise_line.fraction`) are still `null`; nothing has been written into
  them.
- **`stages.log` of the calibration folder** has two `calibrate` lines, both at `106ff2f`. The first attempt stopped
  in the fetch step on a missing Hugging Face login, before any pair was read. The second ran to the end.
  - **Code and settings:** nothing changed after the commit.
- **Command:** `python scripts/explain_changes_multiscan.py --config configs/stage2/ladder_gt_multiscan_v2.yaml --stage calibrate`.
  - It needs a Hugging Face login on the server that can read MultiScan.
  - Output goes to `runs/stage2/ladder_gt_multiscan_v2_calibration/` (not versioned): `calibration.json`, `pairs/`,
    the resolved config and `stages.log`.
- **Cost:** CPU only, with 32 workers, from 10:58 to 12:16 UTC.
  - **Time per pair, across all 9 tolerances:** median 750 s, max 4117 s.
  - **Downloads:** 21 scans (0.26 GB). The ledger now totals 3.60 GB, within the approved 45 GB.
- **Not run:** the noise, run, aggregate, trace and figures stages. All of them read test pairs. There are no tables,
  no example figures and no trace.

## Calibration set

- 37 pairs in 32 scenes: stage 1b's 46 pairs with no changed part, minus the 9 that v1's misaligned-pair rule flags.
  None is a test pair (checked by the code).
- 18 pairs have no paired, unambiguous part, so there is nothing to measure in them.
- The other 19 hold 99 unchanged parts: 78 revolute and 21 prismatic. All 99 are checked at every grid point.
- Shared with the test set: 10 calibration pairs share a scene, and each of them a scan, with a test pair. They are the
  same 10 for the main 103 and for all 110:
  - `scene_00088_00__scene_00088_01`
  - `scene_00094_01__scene_00094_02`
  - `scene_00101_01__scene_00101_02`
  - `scene_00102_01__scene_00102_02`
  - `scene_00104_00__scene_00104_01`
  - `scene_00104_07__scene_00104_08`
  - `scene_00109_02__scene_00109_03`
  - `scene_00112_00__scene_00112_01`
  - `scene_00115_00__scene_00115_01`
  - `scene_00115_02__scene_00115_03`

  These are different scan pairs from the test pairs, so not a leak.

## The grid (pre-registered rule)

A part crosses the line (t, f) on either side:

- **Vanished side:** V >= 20 cm² and V >= f · O.
- **Appeared side:** A >= 20 cm².

The terms are:

- **V:** the vanished area of the part's memory points.
- **O:** the part of that area scan b could check.
- **A:** the part's own scan-b points that scan a sees through and L0 keeps.

"Share" is the share of the 99 checked parts that do not cross. The rule needs 0.95.

| t (cm) | f | crossing | of them vanished side | of them appeared side | share | revolute | prismatic |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.2 | 56 | 31 | 43 | 0.434 | 0.410 | 0.524 |
| 2 | 0.5 | 51 | 18 | 43 | 0.485 | 0.474 | 0.524 |
| 3 | 0.2 | 49 | 26 | 39 | 0.505 | 0.500 | 0.524 |
| 3 | 0.5 | 44 | 14 | 39 | 0.556 | 0.564 | 0.524 |
| 4 | 0.2 | 45 | 21 | 35 | 0.545 | 0.538 | 0.571 |
| 4 | 0.5 | 39 | 11 | 35 | 0.606 | 0.615 | 0.571 |
| 5 | 0.2 | 41 | 19 | 33 | 0.586 | 0.577 | 0.619 |
| 5 | 0.5 | 36 | 8 | 33 | 0.636 | 0.641 | 0.619 |
| 6 | 0.2 | 39 | 17 | 32 | 0.606 | 0.590 | 0.667 |
| 6 | 0.5 | 35 | 8 | 32 | 0.646 | 0.641 | 0.667 |
| 8 | 0.2 | 37 | 16 | 31 | 0.626 | 0.603 | 0.714 |
| 8 | 0.5 | 33 | 3 | 31 | 0.667 | 0.654 | 0.714 |
| 10 | 0.2 | 32 | 14 | 28 | 0.677 | 0.667 | 0.714 |
| 10 | 0.5 | 29 | 2 | 28 | 0.707 | 0.705 | 0.714 |
| 12 | 0.2 | 32 | 12 | 28 | 0.677 | 0.667 | 0.714 |
| 12 | 0.5 | 29 | 2 | 28 | 0.707 | 0.705 | 0.714 |
| 15 | 0.2 | 32 | 11 | 28 | 0.677 | 0.667 | 0.714 |
| 15 | 0.5 | 28 | 0 | 28 | 0.717 | 0.718 | 0.714 |

Fractions 0.3 and 0.4 lie between the two rows of each tolerance. All 36 rows are in `calibration.json`. A part can
cross on both sides, so the two side columns can add up to more than "crossing".

### What blocks it

The appeared side binds, as P1 expected. Widening the tolerance does not help past 10 cm:

- From 10 cm on, 28 parts still cross on the appeared side.
- At 15 cm and 50%, no part crosses on the vanished side; all 28 crossings are appeared-side.
- The fraction cannot help, because by the rule it gates only the vanished side.
- The area line (20 cm²) was kept on purpose, so that cannot help either. It is also the scoring and visibility
  threshold.

The 28 parts at 15 cm and 50% (22 revolute, 6 prismatic) sit in 15 of the 19 pairs. The most is
`scene_00104_07__scene_00104_08`, with 6. The leftover appeared area is:

- median 0.037 m² (range 0.0036 m² to 1.09 m²);
- a median 6.9% of what scan a could check of the part.

Two kinds of part make up the 28:

- **23 are a small leftover patch on a part that otherwise matches.** The patch is under 25% of the part's checkable
  area, but above the fixed 20 cm². An example is `door.1#14` in `scene_00110_00__scene_00110_01`: 0.032 m² of
  1.89 m², or 1.7%.
- **5 are large.** Four doors show 45 to 59% of their area as appeared, and one seat shows 26%.
  - The largest is `door.1#43` in `scene_00104_07__scene_00104_08`: 1.09 m² of 1.84 m².
  - Such a part looks as if it is somewhere else in the second scan, although its annotated state did not change.
  - The cause is one of these: the annotation, the mesh, or the dataset's alignment of that pair. Which of them was
    not traced.

### Consistency with v1

At v1's own settings (2 cm, 20%), 43.4% of the calibration parts stay under the line. On its test set, v1 left 43.9%
of unchanged parts unchanged.

The two numbers are not the same quantity. One counts crossings of the line; the other counts the ladder's final
attributions. What their closeness says: the line captures what made v1 call unchanged parts changed, and v1's low
share comes from the two-scan input itself, not from tuning on the test set.

### Post-hoc check (not pre-registered, not a valid choice)

This check asks: would a relative rule on the appeared side (A >= 20 cm² and A >= f · Ob) have rescued the
calibration? The fractions are the vanished side's.

| t (cm) | f = 0.2 | f = 0.3 | f = 0.4 | f = 0.5 |
|---:|---:|---:|---:|---:|
| 2 | 0.556 | 0.606 | 0.657 | 0.707 |
| 5 | 0.707 | 0.768 | 0.808 | 0.879 |
| 8 | 0.778 | 0.828 | 0.899 | 0.939 |
| 10 | 0.818 | 0.869 | 0.919 | 0.949 |
| 12 | 0.828 | 0.879 | 0.929 | 0.960 |
| 15 | 0.848 | 0.909 | 0.960 | 0.990 |

Even under that rule, 95% is first reached at 12 cm. That is four times G1's 3 cm prismatic line.

By the mechanism stated with the predictions, a drawer moved by less than the tolerance is not seen at all. Within
the tolerance, the state estimate is pulled toward no change. Such a rule would therefore be a second re-judgment
(a new pre-registration), and G1's prismatic line would be out of reach under it.

## Predictions

| | Prediction | Held? |
|---|---|---|
| P1 | a (t, f) is found, t between 4 and 10 cm, f stays 20%; at 2 cm at most 70% of parts are under the line | **No.** No (t, f) is found. The second half held: 43.4% at 2 cm. The reason given, that the appeared side binds first, held. |
| P2 | G1 fails again, on the prismatic state error | not tested (no test pair ran) |
| P3 | the ladder leaves 80 to 92% of unchanged parts unchanged | not tested |
| P4 | the ladder deletes <= 12% of changed and <= 5% of unchanged parts | not tested |
| P5 | the misaligned-included version gives the same verdicts | not tested |
| P6 | the largest trace class is "visibility" | not tested |

## Verdicts

- **G1:** not judged. Under the pre-registered rule, no test pair may run.
- **The 80% unchanged line:** not judged. Stage 3 is not released.
- **Required next:** the project lead's decision. The config says so, and the issue asks that it be relayed by the
  Research Lead.

## The decision for the project lead

The options (Mika's recommendation first):

1. **Count v2 as failed, which stops direction A.**
   - Under the rule fixed before the calibration ran, unchanged parts across two real scans look changed for at least
     28% of them, whatever tolerance and fraction from the grids are used.
   - At v1's settings, the calibration set reproduces v1's 43.9% almost exactly.
   - The obstacle is the two-scan input at the part level, not v1's settings.
2. **Approve a new pre-registration with a relative appeared-area rule.** This is a second re-judgment, against the
   "only one" agreed on 15 December. By the post-hoc check above, it would need t >= 12 cm, which puts the 3 cm
   prismatic line of G1 out of reach. Not recommended.
3. **Before deciding, a report-only trace of the 5 large cases.** CPU only, about an hour, no test pair. It would check
   whether each is the annotation, the mesh or the dataset's alignment. It would not change the outcome above. It would
   only say whether MultiScan's labels for these parts are reliable, which matters if MultiScan is used again in stage 3.
