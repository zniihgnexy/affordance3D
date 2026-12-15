"""Tables and G1 of stage 2b (AFFO-74) from the per-pair records of `multiscan_run.run_ms_pair`.

Scoring is stage 2a's (`metrics`), on the units with truth only: parts that stage 1b paired across the two scans and
did not flag ambiguous. Two versions: the main one leaves out the misaligned pairs (the config lists them), the other
keeps them; G1 is judged on the main one. MultiScan has no object correspondence across scans and no truth for
additions: objects and reported additions are counted, never scored. A secondary state error uses the change
measured on the two meshes instead of the annotated one (reported only, not part of G1).

Stage 2c (AFFO-77) adds, when the config has them: the unchanged-parts line (`unchanged_line`: the share of unchanged
parts the method leaves unchanged; stricter than G1, stage 3 is not released without it) and, in every table, a
column with the numbers of the run it re-judges (`reference`: that run's summary.json, same version).
"""

from __future__ import annotations

import numpy as np

from affordance3d.explain import metrics as M
from affordance3d.explain.scene import PART_STATE, UNCHANGED
from affordance3d.explain.tables import NAMES, _check, _num, _pct, confusion_table, state_table

REMOVED = "removed"


def scored(pairs: list[dict]) -> list[dict]:
    """The records with every method's units cut to the units with truth."""
    out = []
    for p in pairs:
        keep = set(p["scored"])
        methods = {m: {**r, "units": [u for u in r["units"] if u["uid"] in keep]} for m, r in p["methods"].items()}
        out.append({**p, "methods": methods})
    return out


def mesh_truth(pairs: list[dict]) -> list[dict]:
    """Scored records whose changed parts carry the mesh-measured change as their truth (parts where it could not be
    measured are left out)."""
    out = []
    for p in scored(pairs):
        measured = {int(k): v for k, v in p["mesh_delta"].items() if v is not None}
        methods = {}
        for m, r in p["methods"].items():
            units = [{**u, "gt_delta": measured[u["uid"]]} for u in r["units"]
                     if u["gt"] == PART_STATE and u["uid"] in measured]
            methods[m] = {**r, "units": units}
        out.append({**p, "methods": methods})
    return out


def counts(pairs: list[dict]) -> dict:
    units = [u for p in scored(pairs) for u in p["methods"]["ladder"]["units"]]
    changed = [u for u in units if u["gt"] == PART_STATE]
    every = [u for p in pairs for u in p["methods"]["ladder"]["units"]]
    return {"pairs": len(pairs), "scenes": len({p["pair"][:11] for p in pairs}),
            "pairs_with_changed_part": sum(any(u["gt"] == PART_STATE for u in p["methods"]["ladder"]["units"]
                                               if u["uid"] in set(p["scored"])) for p in pairs),
            "changed_parts": len(changed),
            "changed_revolute": sum(u["joint_type"] == "revolute" for u in changed),
            "changed_prismatic": sum(u["joint_type"] == "prismatic" for u in changed),
            "unchanged_parts": sum(u["gt"] == UNCHANGED for u in units),
            "parts_without_truth": sum(u["kind"] == "part" for u in every) - len(units),
            "objects_without_truth": sum(u["kind"] != "part" for u in every)}


def unscored(pairs: list[dict], methods: list[str]) -> dict:
    """Per method, what it did with what has no truth: objects deleted, additions reported."""
    out = {}
    for m in methods:
        objects = [u for p in pairs for u in p["methods"][m]["units"] if u["kind"] != "part" and u["m"] is not None]
        added = sum(len(p["methods"][m]["added"]) for p in pairs)
        out[m] = {"objects_in_memory_checked": len(objects), "objects_deleted": sum(u["m"] == REMOVED for u in objects),
                  "additions_reported": added, "additions_per_pair": added / max(len(pairs), 1)}
    return out


def unchanged_verdict(s: dict, cfg: dict) -> dict:
    line = cfg["unchanged_line"]
    share = s[line["method"]]["attribution"][line["reading"]]["recall"]["unchanged"]
    return {"method": line["method"], "reading": line["reading"], "share": share, "min_share": line["min_share"],
            "pass": share is not None and share >= line["min_share"]}


def _version(pairs: list[dict], cfg: dict) -> dict:
    s = M.summarise(scored(pairs), cfg)
    if "unchanged_line" in cfg:
        s["unchanged_line"] = unchanged_verdict(s, cfg)
    s["counts"] = counts(pairs)
    s["unscored"] = unscored(pairs, list(cfg["methods"]))
    mesh = mesh_truth(pairs)
    s["mesh_state_error"] = {m: M.state_errors([u for p in mesh for u in p["methods"][m]["units"]])
                             for m in cfg["methods"]}
    return s


def summarise_runs(pairs: list[dict], cfg: dict) -> dict:
    main = [p for p in pairs if not p["misaligned"]]
    timing = {k: float(sum(p["timing"][k] for p in pairs)) for k in pairs[0]["timing"]}
    labelled = {k: float(np.mean([p["labelled_share"][k] for p in pairs])) for k in ("memory", "observed")}
    return {"main": _version(main, cfg), "all": _version(pairs, cfg),
            "misaligned_pairs": sorted(p["pair"] for p in pairs if p["misaligned"]),
            "timing_cpu_s": timing, "labelled_share_mean": labelled}


def _ref_attribution(ref: dict | None, m: str) -> str:
    if ref is None or m not in ref:
        return ""
    a = ref[m]["attribution"]["generous"]
    return f" {_pct(a['changed_parts'])} / {_pct(a['recall']['unchanged'])} |"


def attribution_table(s: dict, methods: list[str], ref: dict | None = None) -> str:
    extra = (" v1: changed, generous / unchanged left unchanged, generous |", "---|") if ref else ("", "")
    rows = [("| Method | Changed parts, generous (G1) | strict | Unchanged parts left unchanged, generous | strict | "
             f"Objects deleted (no truth) | Additions reported (no truth) |{extra[0]}"),
            "|---|---|---|---|---|---|---|" + extra[1]]
    for m in methods:
        a, x = s[m]["attribution"], s["unscored"][m]
        rows.append(f"| {NAMES[m]} | {_pct(a['generous']['changed_parts'])} | {_pct(a['strict']['changed_parts'])} | "
                    f"{_pct(a['generous']['recall']['unchanged'])} | {_pct(a['strict']['recall']['unchanged'])} | "
                    f"{x['objects_deleted']} of {x['objects_in_memory_checked']} | {x['additions_reported']} |"
                    f"{_ref_attribution(ref, m)}")
    return "\n".join(rows)


def _ref_deletions(ref: dict | None, m: str) -> str:
    if ref is None or m not in ref:
        return ""
    d = ref[m]["deletions"]
    return f" {_pct(d['parts'])} / {_pct(d['changed_parts'])} / {_pct(d['unchanged_parts'])} |"


def deletion_table(s: dict, methods: list[str], ref: dict | None = None) -> str:
    extra = (" v1: all / changed / unchanged (%) |", "---|") if ref else ("", "")
    rows = [f"| Method | Parts deleted, all scored parts (%) | changed parts (%) | unchanged parts (%) |{extra[0]}",
            "|---|---|---|---|" + extra[1]]
    for m in methods:
        d = s[m]["deletions"]
        rows.append(f"| {NAMES[m]} | {_pct(d['parts'])} ({d['parts_deleted']} of {d['parts_n']}) | "
                    f"{_pct(d['changed_parts'])} | {_pct(d['unchanged_parts'])} |{_ref_deletions(ref, m)}")
    return "\n".join(rows)


def g1_text(g1: dict, cfg: dict) -> str:
    g, b = cfg["g1"], g1["bootstrap"]
    return "\n".join([
        f"**G1 on MultiScan (main version, misaligned pairs left out): {'PASS' if g1['pass'] else 'FAIL'}**", "",
        (f"- Attribution on changed parts ({g1['reading']} reading): {NAMES[g1['method']]} {_pct(g1['accuracy'])}%, "
         f"{NAMES[g1['compared_to']]} {_pct(g1['rival_accuracy'])}%, margin {g1['margin_points']:+.1f} points "
         f"(needed >= {g['attribution_margin_points']}; pair bootstrap 95% interval {b['low']:+.1f} to "
         f"{b['high']:+.1f}, reported only) -> {_check(g1['checks']['attribution_margin'])}"),
        (f"- Median state error, revolute: {_num(g1['revolute_median_deg'])} deg (needed <= {g['revolute_median_deg']})"
         f" -> {_check(g1['checks']['revolute_median'])}"),
        (f"- Median state error, prismatic: {_num(g1['prismatic_median_cm'])} cm (needed <= {g['prismatic_median_cm']})"
         f" -> {_check(g1['checks']['prismatic_median'])}"),
    ])


def unchanged_text(u: dict, ref: dict | None) -> str:
    was = f" (v1: {_pct(ref[u['method']]['attribution'][u['reading']]['recall']['unchanged'])}%)" if ref else ""
    return (f"**Unchanged-parts line (stricter than G1; stage 3 is not released without it): "
            f"{'MET' if u['pass'] else 'NOT MET'}.** {NAMES[u['method']]} leaves {_pct(u['share'])}% of the unchanged "
            f"parts unchanged ({u['reading']} reading){was}; needed >= {_pct(u['min_share'])}%.")


def _counts_text(c: dict) -> str:
    return (f"{c['pairs']} scan pairs in {c['scenes']} scenes ({c['pairs_with_changed_part']} with a scored changed "
            f"part); scored parts: {c['changed_parts']} changed ({c['changed_revolute']} rotation, "
            f"{c['changed_prismatic']} translation), {c['unchanged_parts']} unchanged; without truth (in the memory, "
            f"not scored): {c['parts_without_truth']} parts, {c['objects_without_truth']} objects")


def _section(title: str, s: dict, methods: list[str], ref: dict | None) -> list[str]:
    state_methods = [m for m in methods if m in ("ladder", "oracle")]
    mesh = {m: {"state_error": s["mesh_state_error"][m]} for m in state_methods}
    ref_mesh = {m: {"state_error": ref["mesh_state_error"][m]} for m in state_methods} if ref else None
    return [f"## {title}", _counts_text(s["counts"]),
            "### Table 1: change attribution (accuracy %, scored parts)", attribution_table(s, methods, ref),
            "### Table 2: part state error (changed parts, annotated truth)", state_table(s, state_methods, ref),
            "### Table 2b: part state error against the change measured on the meshes (reported only, not G1)",
            state_table(mesh, state_methods, ref_mesh),
            "### Table 3: false deletions (scored parts)", deletion_table(s, methods, ref),
            "### Confusion matrices (generous reading)", *[confusion_table(s, m, "generous") for m in methods]]


def markdown(summary: dict, cfg: dict, reference: dict | None = None) -> str:
    """The tables; with `reference` (the summary of the run this one re-judges) a v1 column in every table."""
    methods = list(cfg["methods"])
    main = summary["main"]
    ref = reference or {}
    head = [f"# {cfg['name']}: MultiScan, ground-truth parts and axes (results use ground truth)",
            g1_text(main["g1"], cfg)]
    if "unchanged_line" in main:
        head.append(unchanged_text(main["unchanged_line"], ref.get("main")))
    if "calibration" in summary:
        c = summary["calibration"]
        head.append(f"Calibrated across two scans (stage 2c): depth tolerance {c['tol_abs_m']} m + "
                    f"{cfg['evidence']['tol_rel']} x depth, noise line {cfg['noise_line']['area_m2']} m^2 and "
                    f"{c['fraction']} of what could be checked.")
    return "\n\n".join([
        *head,
        f"Misaligned pairs left out of the main version: {', '.join(summary['misaligned_pairs']) or 'none'}",
        *_section("Main version (misaligned pairs left out)", main, methods, ref.get("main")),
        (f"G1 reading on all pairs, reported only: {'pass' if summary['all']['g1']['pass'] else 'fail'}, margin "
         f"{summary['all']['g1']['margin_points']:+.1f} points"),
        *_section("All pairs (misaligned pairs included)", summary["all"], methods, ref.get("all")),
    ]) + "\n"
