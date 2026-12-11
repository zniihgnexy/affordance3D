# Cells of build_report_2026_12_07_week5.py, part 3 (revisits in 3D, readouts, MultiScan, next steps, notes, appendix):
# run in order by that builder, with md() and code() in scope.

md(r"""
## 5. Revisits in 3D: what the ladder said, unit by unit

The same kitchen at its second visit. Three buttons: **the ladder's explanation** (default), **visit 1** (the memory)
and **visit 2** (what the camera saw).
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
In pair 85 the drawer and the shaker are explained correctly. The ladder slid the drawer along its axis (L1) and
moved the shaker 4 m in 6 degrees of freedom (L2). The cucumber was removed, but something of similar size appeared
elsewhere, so the ladder read it as a move. That is one of the ladder's own 5 errors in section 4.
""")

code(r"""
VIEW_169 = W3.load_view(ROOT, "pair_0169")
fig = W3.revisit_figure(VIEW_169, "Pair 169, visit 2: a door swung, a drawer slid, and a small object moved")
fig.show()
display(Markdown("\n".join(f"- {line}" for line in W3.explanations(VIEW_169))))
""")

md(r"""
Pair 169 shows the typical failure. The door and the drawer are right, but the small moved object stays at its old
place in the memory, and its new place is reported as a new object. It is one of the 8 moved objects that stay wrong
even with true registration. The run's write-up traces them to old places that vanished only in part, which happens
with thin or low objects.
""")

code(r"""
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

### 6.1 The AR clips of AFFO-37, as stills

These are drawn from simulator truth: they show what the readout looks like, not what the method found. Each
caption adds what the ladder read for the same part this week.
""")

code(r"""
demo = json.loads((ROOT / "report/assets/ar_demo/values.json").read_text())
xray = json.loads((ROOT / "report/assets/ar_demo/values_xray.json").read_text())

def ladder_note(pair_name):
    notes = []
    for u in PAIRS[pair_name]["methods"]["ladder"]["units"]:
        if u["gt"] != "part_state" or u["delta"] is None:
            continue
        scale, unit = (100, " cm") if u["joint_type"] == "prismatic" else (180 / np.pi, "°")
        notes.append(f"{u['via']} {abs(u['delta']) * scale:.1f}{unit} (truth {abs(u['gt_delta']) * scale:.1f}{unit})")
    return "; ".join(notes) or "no part change"

items = [(ROOT / "report/assets/ar_demo" / p["still"],
          f"<b>Change highlight · pair {int(p['pair'][5:])}</b> (truth): " + " · ".join(f"{v['title']}: {v['drawn']}" for v in p["values"])
          + f"<br><span style='color:#c8553d'>Ladder: {ladder_note(p['pair'])}</span>") for p in demo["pairs"]]
items += [(ROOT / "report/assets/ar_demo" / p["still"],
           f"<b>See-through · pair {int(p['pair'][5:])}</b>: {p['title']} · {p['drawn']} (open at visit 1, closed now; "
           f"the memory keeps what was seen inside)<br><span style='color:#c8553d'>Ladder: {ladder_note(p['pair'])}</span>")
          for p in xray["pairs"]]
display(HTML(WM.stills_html(items)))
""")

md(r"""
### 6.2 Action guidance (7 Dec): the same arrows, drawn from the ladder instead of the truth

The three guidance stills say what to do and how much. Their amounts came from simulator truth. The table puts the
same amounts, read from the ladder's output on the same pairs, next to them.
""")

code(r"""
rows = WM.guidance_rows(ROOT, PAIRS)
values = json.loads((ROOT / "report/assets/ar_guidance/values.json").read_text())
display(HTML(WM.stills_html([(ROOT / "report/assets/ar_guidance" / im["image"], f"<b>{im['drawn']['label']}</b> · pair "
                                                                                f"{int(im['pair'][5:])}") for im in values["images"]], columns=3)))
table = pd.DataFrame(rows)[["label on the still", "unit", "truth", "ladder", "difference", "ladder said"]]
display(table.style.hide(axis="index").format({"truth": "{:.2f}", "ladder": "{:.2f}", "difference": "{:+.2f}"}))
diff = {r["unit"]: abs(r["difference"]) for r in rows}
assert (round(diff["cm"], 1), round(diff["deg"], 1), round(diff["m"], 2)) == (0.2, 0.3, 0.0)
""")

md(r"""
### 6.3 The iPhone demo (AFFO-40, accepted 10 Dec)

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

**The catch** (right panel): the state annotation itself is noisy. Measured on the meshes, the changed doors of the
hand check are off by a median 7.4°, and only 65 of 105 are within 10°. G1's door line is 10°, so the annotation
alone uses most of it. AFFO-74 therefore also reports the error against the mesh-measured state; that number is
reported, not judged.
""")

code(r"""
fig, ms, mesh = WR.multiscan_figure(ROOT)
fig.show()
rot, tr = ms["by_type"]["rotation"], ms["by_type"]["translation"]
assert (ms["scan_pairs"], ms["scenes"], ms["matched"], ms["joints_in_scan_a"], ms["changed"]) == (156, 101, 1655, 1860, 397)
assert round(100 * ms["matched_share_of_a"], 1) == 89.0 and ms["pairs_with_a_change"] == 110 and ms["enough_for_main_table"]
assert (rot["changed"], tr["changed"]) == (274, 123)
assert round(rot["abs_change_quantiles"]["p50"]) == 80 and round(tr["abs_change_quantiles"]["p50"], 1) == 22.1
verdict = json.loads((ROOT / WR.MULTISCAN / "check_verdict.json").read_text())
assert (verdict["rows"], verdict["right"]) == (30, 30)
rc = mesh["rotation_changed"]
assert (rc["parts"], rc["within_tolerance"], round(rc["abs_error_readable"]["p50"], 1)) == (105, 65, 7.4)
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
""")
