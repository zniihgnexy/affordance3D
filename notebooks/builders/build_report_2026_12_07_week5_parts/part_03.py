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
## 7. Stage 1b: real rescans from MultiScan (AFFO-29, running)

Since 11 December, Mika has been pairing consecutive scans of the same MultiScan rooms and matching each articulated
part across the two scans. It records both states and the change. It reads the dataset through the Hugging Face
login already on the server; no token is copied, and the download is capped near 45 GB. The code is on `main`
(commits `fd573d4`, `242b84d`, `bc090b7`); the statistics are not in yet. When they are, G1 is judged a second time
on real data. That second half decides whether the stage-2 approval comes to you as a pass.
""")

md(r"""
## 8. Next, and what needs you

**Coming to you on AFFO-7** (at the stage-2 summary, after MultiScan): the second half of G1, the plan for stage 3
(estimated axes, the real test of C1 and C2), and three follow-ups from this run:
- count colour-only change towards removals;
- let an accepted part motion claim its leftover points;
- rerun on MultiScan.

**For you now:**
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
  - the depth-tolerance cause of the shared object errors.
- **Media:** the 3D views are our own renders of RoboCasa kitchens (the stage-1a pairs), thinned for the browser.
  The stills are the committed AR assets. The iPhone figure is a model. No photo or video of the office is used.
- **Weeks 3 and 4** (23 Nov – 6 Dec) never got a notebook; their decisions are in `docs/HANDOVER.md` (sections 0
  and 6).
""")
