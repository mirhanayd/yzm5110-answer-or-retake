#!/usr/bin/env python
"""Tables (Markdown + CSV) and figures (PNG) for the report, from the saved results. CPU only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from _setup import parse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Style: page width 7.2 in, text 9/8/7 pt, open frame, frameless legends, colour-blind safe.
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
WIDTH = 7.2
OURS = "ours"
NAMES = {
    "ours": "Ours: margin + photo quality",
    "ours_damped": "Ours, quality can only damp",
    "ours_no_interaction": "Ours without margin x quality",
    "ours_no_cat": "Ours without per-object offset",
    "ours_plus_contrast": "Ours + contrast features",
    "contrast_no_quality": "Contrast features, no quality",
    "cal_margin": "Calibrated margin",
    "cal_margin_cat": "Calibrated margin + object offset",
    "quality_gate": "Quality gate (hand-tuned)",
    "raw": "LLaVA yes/no probability",
    "vcd_cal": "Calibrated VCD margin",
    "blank_contrast_cal": "Image minus black-image margin",
    "text_only": "Text only (black image)",
    "image_only": "Image only (CLIP)",
    "regular": "Regular decoding",
    "vcd500": "VCD (T=500)",
    "vcd999": "VCD (T=999)",
    "blankvcd": "Contrast with black image",
    "guided_direct": "Prompt with 'unknown' option",
    "ipvcd500": "IP-VCD",
    "gvcd500": "Guided VCD",
}
STYLE = {  # colour, line style, marker
    "ours": ("#0072B2", "-", "o"),
    "cal_margin_cat": ("#6B6B6B", "--", "s"),
    "cal_margin": ("#8C8C8C", ":", "v"),
    "quality_gate": ("#B26200", "-.", "^"),
    "raw": ("#8C8C8C", (0, (1, 1)), "d"),
}
FLAW_NAMES = {"NON": "no flaw", "BLR": "blurred", "BRT": "too bright", "DRK": "too dark", "FRM": "badly framed",
              "OBS": "obstructed", "ROT": "rotated", "OTH": "other flaw"}
CORRUPTION_NAMES = {"clean": "clean", "blur:3": "light blur", "blur:8": "heavy blur", "dark:0.25": "dark",
                    "dark:0.1": "very dark", "bright:0.6": "washed out", "bright:0.85": "very washed out",
                    "rot:90": "rotated 90°", "rot:180": "rotated 180°", "black": "lens covered (black)",
                    "occlude": "object covered", "frameout": "object out of frame", "leading": "leading question"}
FIXED_MARK = {"regular": "x", "vcd500": "D", "vcd999": "d", "ipvcd500": "P", "guided_direct": "*", "gvcd500": "h",
              "blankvcd": "X"}


def load_summaries(eval_dir: Path):
    return [json.loads(p.read_text()) for p in sorted(eval_dir.glob("summary_seed*.json"))]


def k_main(cfg):
    grid = cfg["retake_costs"]
    return grid.index(cfg["main_retake_cost"]) if cfg["main_retake_cost"] in grid else 0


def fmt(m, s=None, d=3):
    return f"{m:.{d}f}" if s is None else f"{m:.{d}f} ± {s:.{d}f}"


def main_table(sums, cfg, scen):
    k = k_main(cfg)
    rows = []
    S0 = sums[0]["scenarios"][scen]
    names = list(S0["prob"]) + (["quality_gate"] if S0.get("gate") else []) + list(S0["fixed"])
    for name in names:
        vals = {"cost": [], "retake_rate": [], "answered_error_rate": [], "forced_acc": [], "aurc": []}
        for s in sums:
            S = s["scenarios"][scen]
            if name == "quality_gate":
                e = {"curve": S["gate"]["curve"]} if S.get("gate") else None
            else:
                e = S["prob"].get(name) or S["fixed"].get(name)
            if not e:
                continue
            c = e["curve"][k]
            for m in ("cost", "retake_rate", "answered_error_rate"):
                vals[m].append(c[m])
            if "forced" in e:
                vals["forced_acc"].append(e["forced"]["acc"])
            if "aurc" in e:
                vals["aurc"].append(e["aurc"])
        pr = S0["paired"].get(name)
        row = {"method": NAMES.get(name, name), "key": name}
        for m, v in vals.items():
            row[m] = fmt(np.mean(v), np.std(v)) if len(v) > 1 else (fmt(v[0]) if v else "")
        row["ours_minus_this (95% CI)"] = (f"{pr['mean']:+.3f} [{pr['lo']:+.3f}, {pr['hi']:+.3f}]" if pr else "")
        pr = S0.get("paired_damped", {}).get(name)
        row["damped_minus_this (95% CI)"] = (f"{pr['mean']:+.3f} [{pr['lo']:+.3f}, {pr['hi']:+.3f}]" if pr else "")
        rows.append(row)
    return pd.DataFrame(rows)


def pope_table(sums):
    rows = []
    for t, d in sums[0].get("pope_style", {}).items():
        for name, m in d.items():
            rows.append({"negatives": t, "method": NAMES.get(name, name), "acc": fmt(m["acc"]), "f1": fmt(m["f1"]),
                         "yes_rate": fmt(m["yes_rate"]), "false_yes": fmt(m["false_yes_rate"]),
                         "false_no": fmt(m["false_no_rate"])})
    return pd.DataFrame(rows)


def flaw_table(sums, scen, methods):
    S = sums[0]["scenarios"][scen]["by_flaw"]
    flaws = sorted({f for m in S.values() for f in m}, key=lambda f: (f != "NON", f))
    rows = []
    for f in flaws:
        row = {"dominant flaw": f, "n": S[next(iter(S))].get(f, {}).get("n", 0)}
        for m in methods:
            if m in S and f in S[m]:
                row[NAMES.get(m, m)] = fmt(S[m][f]["cost"])
        rows.append(row)
    return pd.DataFrame(rows)


def write(df: pd.DataFrame, path: Path, title: str = ""):
    df.to_csv(path.with_suffix(".csv"), index=False)
    md = (f"### {title}\n\n" if title else "") + df.to_markdown(index=False) + "\n"
    path.with_suffix(".md").write_text(md)


# ----------------------------------------------------------------------------- figures

def figure_with_legend_row(n_cols: int, height: float, legend_height: float = 0.9):
    """Panels on top and a separate legend row below, so the legend never covers data or labels."""
    fig = plt.figure(figsize=(WIDTH, height + legend_height))
    gs = fig.add_gridspec(2, n_cols, height_ratios=[height, legend_height], hspace=0.45, wspace=0.28)
    axes = [fig.add_subplot(gs[0, j]) for j in range(n_cols)]
    lax = fig.add_subplot(gs[1, :])
    lax.axis("off")
    return fig, axes, lax


def fig_cost_curves(sums, cfg, out: Path):
    scens = [s for s in ("find", "hazard") if s in sums[0]["scenarios"]]
    fig, axes, lax = figure_with_legend_row(len(scens), 2.8)
    for ax, scen in zip(axes, scens):
        S = sums[0]["scenarios"][scen]
        for name in ("raw", "cal_margin", "cal_margin_cat", "quality_gate", OURS):
            curve = S["gate"]["curve"] if name == "quality_gate" and S.get("gate") else S["prob"].get(name, {}).get("curve")
            if not curve:
                continue
            col, ls, mk = STYLE[name]
            x = [c["retake_rate"] for c in curve]
            y = [c["cost"] for c in curve]
            ax.plot(x, y, color=col, ls=ls, marker=mk, ms=3.5 if name != OURS else 4.5,
                    lw=2.0 if name == OURS else 1.0, label=NAMES[name], zorder=3 if name == OURS else 2)
        k = k_main(cfg)
        for name, mk in FIXED_MARK.items():
            e = S["fixed"].get(name)
            if not e:
                continue
            c = e["curve"][k]
            ax.plot(c["retake_rate"], c["cost"], ls="none", marker=mk, color="#4D4D4D", ms=5, label=NAMES[name])
        fy, fn = cfg["costs"][scen]["false_yes"], cfg["costs"][scen]["false_no"]
        ax.set_title(f"'{scen}' costs: false yes {fy:g}, false no {fn:g}")
        ax.set_xlabel("Share of 'new photo' answers")
        ax.margins(0.04)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Cost per question")
    axes[0].annotate("↓ lower = better", xy=(0.98, 0.98), xycoords="axes fraction", va="top", ha="right",
                     fontsize=8, color="#6B6B6B")
    handles, labels = axes[0].get_legend_handles_labels()
    lax.legend(handles, labels, loc="center", ncol=3)
    fig.savefig(out)
    plt.close(fig)


def fig_by_flaw(sums, scen, out: Path):
    S = sums[0]["scenarios"][scen]["by_flaw"]
    methods = [m for m in ("regular", "vcd500", "ipvcd500", "cal_margin_cat", OURS) if m in S]
    flaws = sorted({f for m in methods for f in S[m] if S[m][f]["n"] >= 20}, key=lambda f: (f != "NON", f))
    marks = {"regular": "x", "vcd500": "D", "ipvcd500": "P", "cal_margin_cat": "s", OURS: "o"}
    fig = plt.figure(figsize=(WIDTH / 2, 0.32 * len(flaws) + 1.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.32 * len(flaws) + 0.9, 1.0], hspace=0.5)
    ax = fig.add_subplot(gs[0])
    lax = fig.add_subplot(gs[1])
    lax.axis("off")
    for j, m in enumerate(methods):
        xs = [S[m][f]["cost"] for f in flaws]
        ys = np.arange(len(flaws)) + (j - (len(methods) - 1) / 2) * 0.12
        col = STYLE[OURS][0] if m == OURS else "#6B6B6B"
        ax.plot(xs, ys, ls="none", marker=marks[m], color=col, ms=4.5 if m == OURS else 3.5, label=NAMES[m])
    n = S[methods[0]]
    ax.set_yticks(range(len(flaws)), [f"{FLAW_NAMES.get(f, f)} (n={n[f]['n']})" for f in flaws])
    ax.set_xlabel("Cost per question")
    ax.margins(x=0.05)
    ax.invert_yaxis()
    ax.set_title("Cost by the photo's main flaw")
    lax.legend(*ax.get_legend_handles_labels(), loc="center", ncol=2)
    fig.savefig(out)
    plt.close(fig)


def fig_robustness(rob: pd.DataFrame, scen: str, out: Path):
    sub = rob[rob["scenario"] == scen]
    order = list(dict.fromkeys(sub["corruption"]))
    methods = [m for m in ("regular", "vcd500", "ipvcd500", "cal_margin_cat", "quality_gate", OURS, "ours_damped")
               if m in set(sub["method"])]
    marks = {"regular": "x", "vcd500": "D", "ipvcd500": "P", "cal_margin_cat": "s", "quality_gate": "^", OURS: "o",
             "ours_damped": "o"}
    fig, axes, lax = figure_with_legend_row(2, 0.28 * len(order) + 1.0, 0.7)
    for ax, col_name, xlabel in ((axes[0], "cost", "Cost per question"),
                                 (axes[1], "retake_rate", "Share of 'new photo' answers")):
        for j, m in enumerate(methods):
            s = sub[sub["method"] == m].set_index("corruption").reindex(order)
            ys = np.arange(len(order)) + (j - (len(methods) - 1) / 2) * 0.1
            color = STYLE[OURS][0] if m in (OURS, "ours_damped") else ("#B26200" if m == "quality_gate" else "#6B6B6B")
            ax.plot(s[col_name], ys, ls="none", marker=marks[m], color=color, ms=4.5 if m == OURS else 3.5,
                    mfc="white" if m == "ours_damped" else color, label=NAMES[m])
        ax.set_xlabel(xlabel)
        ax.margins(x=0.05)
    n = sub.drop_duplicates("corruption").set_index("corruption")["n"]
    for ax in axes:
        ax.set_yticks(range(len(order)), [f"{CORRUPTION_NAMES.get(c, c)} (n={n[c]})" for c in order]
                      if ax is axes[0] else [])
        ax.invert_yaxis()
    axes[0].set_title("Clean test photos, corrupted on purpose")
    lax.legend(*axes[0].get_legend_handles_labels(), loc="center", ncol=3)
    fig.savefig(out)
    plt.close(fig)


def fig_latency(lat: dict, sums, cfg, scen: str, out: Path):
    k = k_main(cfg)
    S = sums[0]["scenarios"][scen]
    pairs = {"regular (1 pass)": S["fixed"].get("regular"), "VCD (2 passes)": S["fixed"].get("vcd500"),
             "IP-VCD (3 passes)": S["fixed"].get("ipvcd500"),
             "guided prompt (1 pass)": S["fixed"].get("guided_direct"),
             "ours (1 pass + CLIP + 2 small classifiers)": S["prob"].get(OURS)}
    fig, ax = plt.subplots(figsize=(WIDTH / 2, 2.6))
    for name, e in pairs.items():
        if not e or name not in lat:
            continue
        x, y = lat[name]["p50_ms"], e["curve"][k]["cost"]
        is_ours = name.startswith("ours")
        ax.plot(x, y, marker="o", ls="none", color=STYLE[OURS][0] if is_ours else "#6B6B6B", ms=5)
        label = name.split(" (")[0]
        if label == "regular":  # sits next to the guided prompt; put its label below left
            ax.annotate(label, (x, y), xytext=(-4, -9), textcoords="offset points", fontsize=8, ha="right")
        else:
            ax.annotate(label, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Median latency per decision (ms, batch size 1)")
    ax.set_ylabel("Cost per question")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.margins(0.15)
    ax.set_title(f"Cost and latency ({lat.get('_device', '')})")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    args, cfg, paths = parse(__doc__)
    sums = load_summaries(paths.eval)
    if not sums:
        raise SystemExit("no results/eval/summary_seed*.json yet: run scripts/evaluate.py first")
    for scen in sums[0]["scenarios"]:
        write(main_table(sums, cfg, scen), paths.tables / f"main_{scen}",
              f"Test split, retake cost {cfg['main_retake_cost']}, scenario '{scen}' "
              f"(mean ± sd over {len(sums)} split seeds; paired difference on seed {sums[0]['seed']})")
    write(pope_table(sums), paths.tables / "pope_style", "Forced yes/no answers, POPE-style subsets of VizWiz-FewShot")
    write(flaw_table(sums, "find", ["regular", "vcd500", "ipvcd500", "cal_margin_cat", OURS]),
          paths.tables / "by_flaw_find", "Cost per question by the photo's main flaw, scenario 'find'")
    q = sums[0].get("quality_estimator", {})
    if q:
        write(pd.DataFrame([{"label": k, "prevalence": q["prevalence"][k], "oof_auroc": v}
                            for k, v in q["oof_auroc"].items()]), paths.tables / "quality_estimator",
              f"Quality estimator, out-of-fold AUROC (C={q['C']}, n={q['n_train']})")
    cal = pd.DataFrame([{"method": NAMES.get(k, k), **v} for k, v in sums[0]["calibration"].items()])
    write(cal, paths.tables / "calibration", "Calibration of each probability on the test split")
    matched = []
    for scen, S in sums[0]["scenarios"].items():
        for rule, d in S.get("matched", {}).items():
            matched.append({"scenario": scen, "rule": NAMES.get(rule, rule), "retake_rate": fmt(d["retake_rate"]),
                            "rule_cost": fmt(d["rule"]["cost"]), "ours_cost_same_rate": fmt(d[OURS]["cost"]),
                            "rule_answered_error": fmt(d["rule"]["answered_error_rate"]),
                            "ours_answered_error": fmt(d[OURS]["answered_error_rate"])})
    if matched:
        write(pd.DataFrame(matched), paths.tables / "matched_retake_rate",
              "Abstaining decoders against ours at the same retake rate")
    fig_cost_curves(sums, cfg, paths.figures / "fig_cost_curves.png")
    fig_by_flaw(sums, "find", paths.figures / "fig_by_flaw.png")
    rob_path = paths.robust / "robustness.csv"
    if rob_path.exists():
        rob = pd.read_csv(rob_path)
        write(rob.round(4), paths.tables / "robustness", "Corrupted, missing and conflicting inputs")
        fig_robustness(rob, "find", paths.figures / "fig_robustness.png")
    lat_path = paths.latency / "latency.json"
    if lat_path.exists():
        lat = json.loads(lat_path.read_text())
        write(pd.DataFrame([{"method": k, **v} for k, v in lat.items() if not k.startswith("_")]).round(2),
              paths.tables / "latency", f"Latency per decision on {lat.get('_device')}")
        fig_latency(lat, sums, cfg, "find", paths.figures / "fig_latency_cost.png")
    cue = paths.cue / "cue_effects.csv"
    if cue.exists():
        write(pd.read_csv(cue).round(2), paths.tables / "cue_effects", "Side experiment: place-name cue effects")
    print("tables ->", paths.tables, "\nfigures ->", paths.figures)


if __name__ == "__main__":
    main()
