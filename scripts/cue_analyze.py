#!/usr/bin/env python
"""Side experiment, step 3: damage-report rates, cue effects with a bootstrap over disasters, and a figure."""
import pandas as pd
from _setup import parse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from retake import cuebias  # noqa: E402

LABELS = {"plain": "No safeguard", "evidence_only": "'Use only the image' instruction",
          "cfc_grey": "Calibration with grey image", "cfc_noise": "Calibration with noise image",
          "vcd_grey": "Contrast with grey image", "vcd_noise500": "VCD (diffusion noise)"}


def main():
    args, cfg, paths = parse(__doc__)
    df = pd.read_csv(paths.cue / "cue_records.csv")
    per_ev = cuebias.rates(df)
    per_ev.to_csv(paths.cue / "cue_rates.csv", index=False)
    eff = cuebias.cue_effects(per_ev, cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
    eff.to_csv(paths.cue / "cue_effects.csv", index=False)
    tr = per_ev[per_ev["event"] == "turkey-earthquake"]
    if len(tr):
        tr.pivot_table(index=["method", "cond"], columns="kind", values="yes").round(3).to_csv(paths.cue / "turkey.csv")
    show = eff[eff["cond"].isin(["place", "place_date", "control"])]
    print(show.round(2).to_string(index=False))

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    kinds = [k for k in ("intact", "damaged") if k in set(eff["kind"])]
    fig, axes = plt.subplots(1, len(kinds), figsize=(7.2, 2.8), sharey=True)
    axes = [axes] if len(kinds) == 1 else axes
    methods = [m for m in LABELS if m in set(eff["method"])]
    for ax, kind in zip(axes, kinds):
        sub = eff[(eff["kind"] == kind) & (eff["cond"] == "place_date")].set_index("method").reindex(methods)
        ys = range(len(methods))
        ax.errorbar(sub["effect_pp"], ys, xerr=[sub["effect_pp"] - sub["lo_pp"], sub["hi_pp"] - sub["effect_pp"]],
                    fmt="o", color="#0072B2", ecolor="#6B6B6B", ms=4, capsize=2)
        ax.axvline(0, color="#6B6B6B", lw=0.8)
        ax.set_title("Intact buildings: false alarms" if kind == "intact" else "Damaged buildings: detection")
        ax.set_xlabel("Change in damage reports with place and date (pp)")
        n = int(sub["n_events"].max()) if sub["n_events"].notna().any() else 0
        ax.text(1.0, 0.0, f"n = {n} disasters", transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                color="#6B6B6B")
    axes[0].set_yticks(list(range(len(methods))), [LABELS[m] for m in methods])
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(paths.figures / "fig_cue_effects.png")
    print("figure ->", paths.figures / "fig_cue_effects.png")


if __name__ == "__main__":
    main()
