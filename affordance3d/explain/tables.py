"""The three tables and the confusion matrices as Markdown, from metrics.summarise."""

from __future__ import annotations

from affordance3d.explain.metrics import PRED_COLUMNS
from affordance3d.explain.scene import GT_CLASSES

NAMES = {"ladder": "Explanation ladder (GT parts, GT axes)",
         "latest": "Latest frame wins",
         "triad": "Appearance three-way (GEMS-style, reproduced)",
         "scenediff": "SceneDiff classification rule (reproduced)",
         "oracle": "UPPER BOUND, not a method: ladder + GT registration"}
SHORT = {"unchanged": "unch", "part_state": "part", "moved": "moved", "addition": "add", "removal": "rem",
         "modified": "mod"}


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def _num(x: float | None, digits: int = 1) -> str:
    return "–" if x is None else ("inf" if x == float("inf") else f"{x:.{digits}f}")


def attribution_table(summary: dict, methods: list[str]) -> str:
    rows = [("| Method | Changed parts, generous (G1) | strict | All changed units, generous | strict | "
            "Recall gen.: part / moved / add / rem / unch (%) | Additions reported (spurious) |"),
            "|---|---|---|---|---|---|---|"]
    for m in methods:
        a, add = summary[m]["attribution"], summary[m]["additions"]
        rec = a["generous"]["recall"]
        rows.append(f"| {NAMES[m]} | {_pct(a['generous']['changed_parts'])} | {_pct(a['strict']['changed_parts'])} | "
                    f"{_pct(a['generous']['changed'])} | {_pct(a['strict']['changed'])} | "
                    f"{' / '.join(_pct(rec[g]) for g in ('part_state', 'moved', 'addition', 'removal', 'unchanged'))}"
                    f" | {add['reported']} ({add['spurious']}) |")
    return "\n".join(rows)


def state_table(summary: dict, methods: list[str], reference: dict | None = None) -> str:
    """With `reference` (another run's summary, stage 2c) a last column with its medians (all parts) per method."""
    extra = (" v1: median deg / cm |", "---|") if reference else ("", "")
    rows = [("| Method | Revolute: median deg [p25, p75], p90 (n) | attributed only: median | "
            f"Prismatic: median cm [p25, p75], p90 (n) | attributed only: median |{extra[0]}"),
            "|---|---|---|---|---|" + extra[1]]

    def ref(m: str) -> str:
        if not reference or m not in reference:
            return ""
        e = reference[m]["state_error"]
        return f" {_num(e['revolute_memory'].get('median'))} / {_num(e['prismatic_memory'].get('median'))} |"

    def cell(q: dict) -> str:
        if not q.get("n"):
            return "–"
        return f"{_num(q['median'])} [{_num(q['p25'])}, {_num(q['p75'])}], {_num(q['p90'])} ({q['n']})"

    for m in methods:
        e = summary[m]["state_error"]
        rows.append(f"| {NAMES[m]} | {cell(e['revolute_memory'])} | {_num(e['revolute_attributed'].get('median'))} "
                    f"({e['revolute_attributed']['n']}) | {cell(e['prismatic_memory'])} | "
                    f"{_num(e['prismatic_attributed'].get('median'))} ({e['prismatic_attributed']['n']}) |{ref(m)}")
    e = summary[methods[0]]["state_error"]
    rows.append(f"| Reference: memory not updated (= the baselines, which give no theta) | "
                f"{cell(e['revolute_not_updated'])} | – | {cell(e['prismatic_not_updated'])} | – |"
                + (" – |" if reference else ""))
    return "\n".join(rows)


def deletion_table(summary: dict, methods: list[str]) -> str:
    rows = [("| Method | Parts deleted, all parts (%) | changed parts (%) | unchanged parts (%) | "
            "Objects still there but deleted (%) |"), "|---|---|---|---|---|"]
    for m in methods:
        d = summary[m]["deletions"]
        rows.append(f"| {NAMES[m]} | {_pct(d['parts'])} ({d['parts_deleted']} of {d['parts_n']}) | "
                    f"{_pct(d['changed_parts'])} | {_pct(d['unchanged_parts'])} | {_pct(d['present_objects'])} |")
    return "\n".join(rows)


def confusion_table(summary: dict, method: str, reading: str) -> str:
    c = summary[method]["attribution"][reading]["confusion"]
    rows = [f"**{NAMES[method]}** ({reading}; rows truth, columns prediction)", "",
            "| truth \\ pred | " + " | ".join(SHORT[p] for p in PRED_COLUMNS) + " |",
            "|---|" + "---|" * len(PRED_COLUMNS)]
    for g in GT_CLASSES:
        rows.append(f"| {SHORT[g]} | " + " | ".join(str(c[g][p]) for p in PRED_COLUMNS) + " |")
    return "\n".join(rows)


def _check(value: bool | None) -> str:
    return "not applicable" if value is None else ("met" if value else "NOT met")


def g1_text(g1: dict, cfg: dict) -> str:
    g = cfg["g1"]
    b = g1["bootstrap"]
    verdict = "PASS" if g1["pass"] else "FAIL"
    return "\n".join([
        f"**G1 on RoboCasa only (MultiScan pending): {verdict}**",
        "",
        (f"- Attribution on changed parts ({g1['reading']} reading): {NAMES[g1['method']]} {_pct(g1['accuracy'])}%, "
        f"{NAMES[g1['compared_to']]} {_pct(g1['rival_accuracy'])}%, margin {g1['margin_points']:+.1f} points "
        f"(needed >= {g['attribution_margin_points']}; pair bootstrap 95% interval {b['low']:+.1f} to "
        f"{b['high']:+.1f}) -> {_check(g1['checks']['attribution_margin'])}"),
        (f"- Median state error, revolute: {_num(g1['revolute_median_deg'])} deg (needed <= {g['revolute_median_deg']})"
        f" -> {_check(g1['checks']['revolute_median'])}"),
        (f"- Median state error, prismatic: {_num(g1['prismatic_median_cm'])} cm (needed <= {g['prismatic_median_cm']})"
        f" -> {_check(g1['checks']['prismatic_median'])}"),
    ])


def markdown(summary: dict, cfg: dict, n_pairs: int) -> str:
    methods = list(cfg["methods"])
    return "\n\n".join([
        f"# {cfg['name']}: RoboCasa ({n_pairs} pairs); MultiScan pending",
        g1_text(summary["g1"], cfg),
        "## Table 1: change attribution (accuracy %, five classes)", attribution_table(summary, methods),
        "## Table 2: part state error (changed parts)", state_table(summary, [m for m in methods
                                                                             if m in ("ladder", "oracle")]),
        "## Table 3: false deletions", deletion_table(summary, methods),
        "## Confusion matrices (generous reading)",
        *[confusion_table(summary, m, "generous") for m in methods],
        "## Confusion matrices (strict reading)",
        *[confusion_table(summary, m, "strict") for m in methods],
    ]) + "\n"
