# Cells of build_report_2026_12_07_week5.py, part 3 (revisits in 3D, readouts, MultiScan, next steps, notes, appendix):
# run in order by that builder, with md() and code() in scope.

md(r"""
## 5. One revisit told in full: pair 85

The same kitchen as section 3, at its second visit. Between the visits a drawer slid out, a shaker moved across the
room and a cucumber was removed; a dishwasher door was open both times. Three buttons: **the ladder's explanation**
(default), **visit 1** (the memory) and **visit 2** (what the camera saw).
- **Blue:** a unit as the memory had it.
- **Orange:** the same points moved by the ladder's explanation.
- **Green:** that unit's real second-visit points, from the simulator, drawn only so you can check by eye.

Where orange lies on green, the explanation is right. Labels end in ✓ or ✗ against the truth.
""")

code(r"""
fig = W3.revisit_figure(VIEW_85, "Pair 85, visit 2: a drawer slid, a shaker moved across the room, a cucumber was removed")
fig.show()
display(Markdown("\n".join(f"- {line}" for line in W3.explanations(VIEW_85))))
""")

md(r"""
**How the ladder reached each answer.** For every unit it tries the cheapest story first, and each story pays for
its degrees of freedom:
- **Drawer: L1, one number.** It slid 28.9 cm along its known axis (truth 29.1 cm). One number explains its points,
  so the ladder stops there.
- **Shaker: L2, six numbers.** An object has no joint, so L1 cannot apply. A rigid move of 4.0 m fits the points
  that appeared on the far side of the room.
- **Cucumber: L2, wrong.** It was removed (an L3 story). Something of similar size appeared elsewhere in the room,
  and one 6-number move costs less than "removed" plus "added", so the ladder called it a move. This is one of the
  ladder's own 5 errors in section 4.
- **Dishwasher door: L0, no change.** Its θ is the same at both visits, so there is nothing to explain, even though
  the door stands open. It is not in the figure (only units that changed, or were said to change, are drawn); it is
  marked on the first AR frame below.

A second pair, showing the most common object error, is in the appendix.
""")

code(r"""
units85 = {u["name"]: u for u in PAIRS["pair_0085"]["methods"]["ladder"]["units"]}
drawer, shaker, cucumber, dishwasher = (units85[k] for k in ("stack_1_island_group_1_1_slidejoint", "obj_00", "obj_03",
                                                             "dishwasher_1_main_group_1_door_joint"))
assert (drawer["via"], round(abs(drawer["delta"]) * 100, 1), round(abs(drawer["gt_delta"]) * 100, 1)) == ("L1", 28.9, 29.1)
assert (shaker["via"], shaker["gt"], shaker["generous"]) == ("L2", "moved", "moved")
assert (cucumber["via"], cucumber["gt"], cucumber["generous"]) == ("L2", "removal", "moved")
assert (dishwasher["via"], dishwasher["gt"], dishwasher["generous"]) == ("L0", "unchanged", "unchanged")
conf = S["ladder"]["attribution"]["generous"]["confusion"]["unchanged"]
assert sum(conf.values()) == 10236 and sum(v for k, v in conf.items() if k != "unchanged") == 5
assert S["ladder"]["deletions"]["parts_deleted"] == 0
assert tree["also wrong with true registration"] == {"removed → said unchanged": 4, "added → said unchanged": 4,
                                                     "object moved → said added": 8, "object moved → said removed": 1}
assert tree["the ladder's own"]["object moved → said removed"] == 2 and tree["the ladder's own"]["removed → said object moved"] == 3
per_pair_s = [sum(p["timing"].values()) for p in RUN.pairs]
assert round(float(np.median(per_pair_s))) == 97
print("section 4 and 5 numbers checked")
""")

md(r"""
## 6. Readouts: AR and the iPhone (C3)

### 6.1 The same pair through the AR readout

Pair 85 again, one large frame at a time (buttons above the frame). The frames were drawn from simulator truth
(AFFO-37 and 7 Dec). Each caption puts the ladder's reading of the same thing beside the truth.
1. **What changed:** the marks on the frame, one line each.
2. **Restore the drawer:** the arrow is the drawer's one number θ, so drawing it from the ladder changes it by 0.2 cm.
3. **Find the shaker:** the arrow ends where the ladder's 6-number move puts the shaker: on the truth, 0.00 m
   apart.

The labels on frame 1 are in Chinese (it was made on 3 Dec); the caption translates them.
""")

code(r"""
frames = WM.example_frames(ROOT, PAIRS, "pair_0085")
WM.frames_figure(frames, "Pair 85 through the AR readout: truth on the frame, the ladder in red").show()
rows = WM.guidance_rows(ROOT, PAIRS)
diff = {r["unit"]: abs(r["difference"]) for r in rows}
assert len(frames) == 3 and (round(diff["cm"], 1), round(diff["deg"], 1), round(diff["m"], 2)) == (0.2, 0.3, 0.0)
door92 = next(r for r in rows if r["unit"] == "deg")
print(f"the third guidance still (pair {int(door92['pair'][5:])}, '{door92['label on the still']}'): "
      f"ladder {door92['ladder']:.1f}° against truth {door92['truth']:.1f}°")
""")

md(r"""
The other AR stills (four more kitchens, and the see-through view of a closed cabinet) show the same readout on
other pairs. They stay in `report/assets/ar_demo/` and `report/assets/ar_guidance/` and are not repeated here.
""")

md(r"""
### 6.2 The iPhone demo (AFFO-40, accepted 10 Dec)

The phone finds the drawer by two printed markers: A (10 cm) on the drawer front and B (15 cm) on the cabinet body.
It learns the slide axis from one closed and one open recording. After that, the opening is the movement of A in B's
frame, measured along that axis. This is the same idea as module B, "two states give the joint", in its simplest form.

- **Your check:** the opening shown at the second visit was within 2 cm of a tape measure.
- **Tests:** the 45 unit tests of the app's core pass.
- **Interface:** now in English (AFFO-69).

It demonstrates the readout. It does not test the method: the markers do the hard part. The figure below is a model
of the rule, not a recording; no photo of the office goes into the public repository. Move the slider.
""")

code(r"""
WM.iphone_figure().show()
""")

md(r"""
## 7. Stage 1b: real rescans from MultiScan (AFFO-29, accepted 11 Dec)

MultiScan scanned the same real rooms more than once, with the parts annotated with joints and states. Mika paired
every two consecutive scans of a room and matched each articulated part across them. It read the dataset through
the Hugging Face login already on the server; no token was copied, and the download stayed far below the 45 GB cap.
- **Scan pairs:** 156, from 101 scenes.
- **Matching:** 1,655 of 1,860 parts matched (89.0%). Most misses fall in 14 pairs whose dataset alignment is off by
  0.2 to 0.4 m; the next run leaves those out.
- **Changes:** 397 parts changed state, in 110 pairs. That is enough for the main table (the rule was at least 100).
- **Hand check:** 30 of 30 judged right.

**The catch, on one door.** The state annotation itself is noisy. The figure takes one door of the hand-check pairs:
the one whose error is the median of the 105 changed doors, picked by that rule and not by eye. The annotation says
it turned 37°. The centre of its mesh points turned 29.6° about the annotated hinge. The gap is 7.4°: inside G1's
10° door line, but it uses three quarters of the line before any method runs. The two centres also sit at different
distances from the hinge (21 and 18 cm), because each scan saw a different part of the door; that is real-scan noise
of its own. Across the 105 doors, only 65 are within 10°. AFFO-74 therefore also reports the error against the
mesh-measured state; that number is reported, not judged.
""")

code(r"""
ms, mesh = WR.multiscan_numbers(ROOT)
ms_config = json.loads((ROOT / WR.MULTISCAN / "resolved_config.json").read_text())["config"]
line_deg = ms_config["state"]["mesh_tolerance"]["rotation_deg"]
door = WR.median_door(mesh)
WR.door_figure(door, line_deg).show()
rot, tr = ms["by_type"]["rotation"], ms["by_type"]["translation"]
assert (ms["scan_pairs"], ms["scenes"], ms["matched"], ms["joints_in_scan_a"], ms["changed"]) == (156, 101, 1655, 1860, 397)
assert round(100 * ms["matched_share_of_a"], 1) == 89.0 and ms["pairs_with_a_change"] == 110 and ms["enough_for_main_table"]
assert (rot["changed"], tr["changed"]) == (274, 123)
assert round(rot["abs_change_quantiles"]["p50"]) == 80 and round(tr["abs_change_quantiles"]["p50"], 1) == 22.1
verdict = json.loads((ROOT / WR.MULTISCAN / "check_verdict.json").read_text())
assert (verdict["rows"], verdict["right"]) == (30, 30)
rc = mesh["summary"]["rotation_changed"]
assert (rc["parts"], rc["within_tolerance"], round(rc["abs_error_readable"]["p50"], 1)) == (105, 65, 7.4)
assert line_deg == 10 and abs(door["error_readable"]) == rc["abs_error_readable"]["p50"]
assert (door["delta_readable"], round(door["measured_readable"], 1), round(abs(door["error_readable"]), 1)) == (37.0, 29.6, 7.4)
assert [round(100 * r) for r in door["radius_m"]] == [21, 18]
print(f"the door: {door['scan_a']} part {door['part_a']} ({door['label_a']}) → {door['scan_b']} part {door['part_b']}")
""")

md(r"""
## 8. Next, and what needs you

**Running:** AFFO-74, the ladder on the MultiScan pairs (the second half of G1).

**For you now:**
- [ ] **AFFO-31, approve stage 2 → 3.** The four decisions are on AFFO-7:
  - the release condition (the recommendation is to release only if G1 also passes on MultiScan);
  - the GPU-hour cap and queue for stage 3 (estimated axes, the real test of C1 and C2);
  - the downloads;
  - whether to adopt this run's three follow-ups: count colour-only change towards removals, let an accepted part
    motion claim its leftover points, rerun on MultiScan.
- [ ] Reinstall DrawerMemory and check the English interface; then mark AFFO-69 done.
- [ ] Anything here to change: write it in the cell below; it is carried into the builder before the next rebuild.

**On hold by your choice:** the venue; the generator v3 spec; the first run of the guidance evaluation.
""")

md(r"""
## ✏️ 你的批注

（在这里写。重建这本 notebook 前，这里的内容会先搬进 builder。）
""")

md(r"""
## Appendix: where the numbers come from

- **Checked:** every number in the text is asserted, in the code cell after it, against the files of the G1 run
  (`runs/stage2/ladder_gt_v1/`: `summary.json`, `pairs/*.json`, `resolved_config.json`) or the AR value files in
  `report/assets/`.
- **Quoted, not checked here:** these are taken from `docs/mem/stage2a_results_ladder_gt_v1_2026-12-11.md`.
  - the 11.7 minutes of P6;
  - that 3 of the 5 false alarms had a moving neighbour;
  - the depth-tolerance cause of the shared object errors;
  - the 14 badly aligned MultiScan pairs and the four AFFO-31 decisions (`docs/HANDOVER.md`, sections 5.11 and 8.1).
- **Media:** the 3D views are our own renders of RoboCasa kitchens (the stage-1a pairs), thinned for the browser.
  The stills are the committed AR assets. The iPhone figure is a model. No photo or video of the office is used.
- **Weeks 3 and 4** (23 Nov – 6 Dec) never got a notebook; their decisions are in `docs/HANDOVER.md` (sections 0
  and 6).
- **MultiScan:** the door figure is drawn from the numbers of the hand check (`state_mesh_check.json`: the annotated
  states, the measured turn, the centres' distances from the hinge). No scan, mesh or image of the dataset is shown.

### A second revisit, for reference: pair 169

The main text follows one pair. This one shows the most common object error. The door and the drawer are right, but
the small moved object stays at its old place in the memory, and its new place is reported as a new object. It is
one of the 8 moved objects that stay wrong even with true registration; the run's write-up traces them to old places
that vanished only in part, which happens with thin or low objects.
""")

code(r"""
VIEW_169 = W3.load_view(ROOT, "pair_0169")
fig = W3.revisit_figure(VIEW_169, "Pair 169, visit 2: a door swung, a drawer slid, and a small object moved")
fig.show()
display(Markdown("\n".join(f"- {line}" for line in W3.explanations(VIEW_169))))
""")
