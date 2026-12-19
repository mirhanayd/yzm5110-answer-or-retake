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
    methods = [m for m in LABELS if m in set(eff["method"])]
    ys = list(range(len(methods)))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.12})
    # left: false alarms on intact buildings caused by naming the place
    ax = axes[0]
    sub = eff[(eff["kind"] == "intact") & (eff["cond"] == "place")].set_index("method").reindex(methods)
    ax.errorbar(sub["effect_pp"], ys, xerr=[sub["effect_pp"] - sub["lo_pp"], sub["hi_pp"] - sub["effect_pp"]],
                fmt="o", color="#0072B2", ecolor="#6B6B6B", ms=4, capsize=2)
    ax.axvline(0, color="#6B6B6B", lw=0.8)
    n_int = int(sub["n_events"].max())
    ax.set_title(f"Intact buildings ({n_int} disasters)")
    ax.set_xlabel("Extra damage reports when the place\nis named (points, 95% CI)")
    # right: detection on damaged buildings, without and with the place name
    ax = axes[1]
    sub = eff[(eff["kind"] == "damaged") & (eff["cond"] == "place")].set_index("method").reindex(methods)
    ax.plot(100 * sub["rate_none"], ys, ls="none", marker="o", mfc="white", mec="#0072B2", ms=5,
            label="no place named")
    ax.plot(100 * sub["rate_cue"], ys, ls="none", marker="o", color="#0072B2", ms=4, label="place named")
    n_dam = int(sub["n_events"].max())
    ax.set_title(f"Damaged buildings ({n_dam} disasters)")
    ax.set_xlabel("Damaged tiles reported\nas damaged (%)")
    ax.set_xlim(-5, 105)
    ax.legend(loc="lower left", fontsize=7, handletextpad=0.3)
    axes[0].set_yticks(ys, [LABELS[m] for m in methods])
    axes[0].invert_yaxis()
    fig.savefig(paths.figures / "fig_cue_effects.png")
    print("figure ->", paths.figures / "fig_cue_effects.png")


if __name__ == "__main__":
    main()
