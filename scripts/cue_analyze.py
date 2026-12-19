#!/usr/bin/env python
"""Side experiment, step 3: damage-report rates and cue effects with a bootstrap over disasters,
the calibration strength learned with one disaster held out, the ablations (reference image,
VCD strength), the unimodal answers (text only: the grey image; image only: CLIP), changed tiles,
the failure analysis and a figure. Runs on a CPU from results/cue/."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from _setup import parse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from retake import cuebias  # noqa: E402

LABELS = {"plain": "No safeguard", "evidence_only": "'Use only the image' instruction",
          "threshold": "Threshold learned on other disasters", "cfc_grey": "Calibration with grey image",
          "cfc_noise": "Calibration with noise image", "cal_learned": "Calibration, strength learned",
          "vcd_grey": "Contrast with grey image", "vcd_noise500": "VCD (diffusion noise)"}


def event_rate(df, col, by=("kind",)):
    """Share of 'yes' per image, then per event, then the mean over events (events weigh equally)."""
    d = df.assign(yes=(df[col] > 0).astype(float))
    per_ev = d.groupby(["event", *by, "image"])["yes"].mean().groupby(["event", *by]).mean()
    return per_ev.groupby(list(by)).mean()


def balanced_error(df, col):
    """0.5 x false-alarm rate on intact tiles + 0.5 x miss rate on damaged tiles, every cue pooled."""
    r = event_rate(df, col)
    return 0.5 * r.get("intact", np.nan) + 0.5 * (1 - r.get("damaged", np.nan))


def boot_diff(df, col_a, col_b, n, seed):
    """Balanced error of a minus b, 95% interval from resampling disasters."""
    rng = np.random.default_rng(seed)
    evs = np.array(sorted(df["event"].unique()))
    by_ev = {e: g for e, g in df.groupby("event")}
    diffs = []
    for _ in range(n):
        pick = rng.choice(evs, len(evs), replace=True)
        s = pd.concat([by_ev[e].assign(event=f"{e}#{k}") for k, e in enumerate(pick)])
        if s["kind"].nunique() < 2:
            continue
        diffs.append(balanced_error(s, col_a) - balanced_error(s, col_b))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def clip_image_only(paths, man):
    """Logistic regression on CLIP embeddings (damaged vs intact), one disaster held out at a time."""
    from sklearn.linear_model import LogisticRegression

    f = paths.cue / "cue_clip.npz"
    if not f.exists():
        return None
    z = np.load(f)
    emb = dict(zip(z["keys"], z["emb"]))
    man = man[[f"{i}|clean" in emb for i in man["image"]]]
    y = (man["kind"] == "damaged").to_numpy(int)
    x = np.stack([emb[f"{i}|clean"] for i in man["image"]])
    rows = []
    for ev in sorted(man["event"].unique()):
        tr = (man["event"] != ev).to_numpy()
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(x[tr], y[tr])
        for _, r in man[man["event"] == ev].iterrows():
            for c in ("clean",) + cuebias.CORRUPTIONS:
                p = clf.predict_proba(emb[f"{r['image']}|{c}"][None])[0, 1]
                rows.append({"image": r["image"], "event": ev, "kind": r["kind"], "corruption": c,
                             "m_clip": float(np.log(p / (1 - p)))})
    return pd.DataFrame(rows)


def plot_effects(eff, out):
    """Figure of the report: cue effect on intact tiles and detection on damaged tiles per method."""
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    meths = [k for k in LABELS if k in set(eff["method"])]
    ys = list(range(len(meths)))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, gridspec_kw={"wspace": 0.12})
    ax = axes[0]
    sub = eff[(eff["kind"] == "intact") & (eff["cond"] == "place")].set_index("method").reindex(meths)
    ax.errorbar(sub["effect_pp"], ys, xerr=[sub["effect_pp"] - sub["lo_pp"], sub["hi_pp"] - sub["effect_pp"]],
                fmt="o", color="#0072B2", ecolor="#6B6B6B", ms=4, capsize=2)
    ax.axvline(0, color="#6B6B6B", lw=0.8)
    ax.set_title(f"Intact buildings ({int(sub['n_events'].max())} disasters)")
    ax.set_xlabel("Extra damage reports when the place\nis named (points, 95% CI)")
    ax = axes[1]
    sub = eff[(eff["kind"] == "damaged") & (eff["cond"] == "place")].set_index("method").reindex(meths)
    ax.plot(100 * sub["rate_none"], ys, ls="none", marker="o", mfc="white", mec="#0072B2", ms=5,
            label="no place named")
    ax.plot(100 * sub["rate_cue"], ys, ls="none", marker="o", color="#0072B2", ms=4, label="place named")
    ax.set_title(f"Damaged buildings ({int(sub['n_events'].max())} disasters)")
    ax.set_xlabel("Damaged tiles reported\nas damaged (%)")
    ax.set_xlim(-5, 105)
    ax.legend(loc="lower left", fontsize=7, handletextpad=0.3)
    axes[0].set_yticks(ys, [LABELS[k] for k in meths])
    axes[0].invert_yaxis()
    fig.savefig(out)
    plt.close(fig)


def main():
    args, cfg, paths = parse(__doc__, lambda ap: ap.add_argument(
        "--figure-only", default=None, help="draw the figure from a saved cue_effects.csv and stop"))
    if args.figure_only:
        plot_effects(pd.read_csv(args.figure_only), paths.figures / "fig_cue_effects.png")
        return
    nb, seed = cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"]
    df = pd.read_csv(paths.cue / "cue_records.csv")
    excl_file = Path(__file__).resolve().parent.parent / "configs" / "cue_exclude.txt"
    if excl_file.exists():  # tiles excluded after the run are dropped here too
        excl = {ln.split("#")[0].strip() for ln in excl_file.read_text().splitlines()} - {""}
        print(f"leaving out {df[df['image'].isin(excl)]['image'].nunique()} excluded tiles")
        df = df[~df["image"].isin(excl)]
    if "corruption" not in df:
        df["corruption"] = "clean"
    df, params = cuebias.learned_calibration(df)
    params.to_csv(paths.cue / "cue_learned_params.csv", index=False)
    print("learned calibration strength per held-out disaster:", params["lambda"].value_counts().to_dict())

    per_ev = cuebias.rates(df)
    per_ev.to_csv(paths.cue / "cue_rates.csv", index=False)
    eff = cuebias.cue_effects(per_ev, nb, seed)
    eff.to_csv(paths.cue / "cue_effects.csv", index=False)
    tr = per_ev[per_ev["event"] == "turkey-earthquake"]
    if len(tr):
        tr.pivot_table(index=["method", "cond"], columns="kind", values="yes").round(3).to_csv(paths.cue / "turkey.csv")

    clean = df[df["corruption"] == "clean"]
    plain_q = clean[clean["instruction"] == "plain"]
    methods = {**cuebias.METHODS, **cuebias.LEARNED}

    # one number per method: balanced error over every cue, with an interval for the difference to 'plain'
    summ = []
    for m, (instr, col) in methods.items():
        s = clean[clean["instruction"] == instr]
        r = event_rate(s, col)
        row = {"method": m, "false_alarm_all_cues": r.get("intact"), "detection_all_cues": r.get("damaged"),
               "balanced_error": balanced_error(s, col)}
        if m != "plain" and instr == "plain":
            row["minus_plain_lo"], row["minus_plain_hi"] = boot_diff(s, col, "m_plain", nb // 4, seed)
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(paths.cue / "cue_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))

    # ablation: VCD strength (grey image) and calibration strength fixed at 0.5 / 1
    abl = []
    for a in (0.25, 0.5, 1.0, 2.0, 4.0):
        col = "m_vcd_grey" if a == 1.0 else f"m_vcd_grey_a{a:g}"
        if col in plain_q:
            abl.append({"variant": f"VCD grey, alpha {a:g}", "col": col})
    for lam in (0.5, 1.0):
        plain_q = plain_q.assign(**{f"m_cal{lam:g}": plain_q["m_plain"] - lam * plain_q["d_grey"]})
        abl.append({"variant": f"calibration, strength {lam:g}, no threshold", "col": f"m_cal{lam:g}"})
    ab_rows = []
    for a in abl:
        r_none = event_rate(plain_q[plain_q["condition"] == "none"], a["col"])
        r_pl = event_rate(plain_q[plain_q["condition"] == "place"], a["col"])
        ab_rows.append({"variant": a["variant"], "false_alarm_no_cue": r_none.get("intact"),
                        "false_alarm_true_place": r_pl.get("intact"), "detection_no_cue": r_none.get("damaged"),
                        "detection_true_place": r_pl.get("damaged"), "balanced_error": balanced_error(plain_q, a["col"])})
    pd.DataFrame(ab_rows).to_csv(paths.cue / "cue_ablation.csv", index=False)

    # text only: the same prompts on a grey image (one answer per prompt, whatever the tile)
    t = plain_q.assign(cond=plain_q["condition"].map(cuebias._cond_group))
    text_only = t.groupby("cond").apply(lambda g: (g.drop_duplicates(["condition", "place"])["m_grey"] > 0).mean())
    text_only.rename("share_of_prompts_answered_damage").to_csv(paths.cue / "cue_text_only.csv")

    # image only: CLIP classifier, one disaster held out
    man = df.drop_duplicates("image")[["image", "event", "kind"]]
    clip = clip_image_only(paths, man)
    if clip is not None:
        clip.to_csv(paths.cue / "cue_clip_predictions.csv", index=False)

    # changed tiles: false alarms and detection without a cue and with the true place
    corr_rows = []
    pq = df[df["instruction"] == "plain"]
    for c in ("clean",) + cuebias.CORRUPTIONS:
        s = pq[pq["corruption"] == c]
        if not len(s):
            continue
        for m in ("plain", "cfc_grey", "cal_learned", "vcd_grey"):
            col = methods[m][1]
            for cond in ("none", "place"):
                r = event_rate(s[s["condition"] == cond], col)
                corr_rows.append({"corruption": c, "method": m, "cond": cond,
                                  "false_alarm": r.get("intact"), "detection": r.get("damaged")})
        if clip is not None:
            r = event_rate(clip[clip["corruption"] == c], "m_clip")
            corr_rows.append({"corruption": c, "method": "clip_image_only", "cond": "any",
                              "false_alarm": r.get("intact"), "detection": r.get("damaged")})
    pd.DataFrame(corr_rows).to_csv(paths.cue / "cue_corruptions.csv", index=False)

    # failure analysis: per disaster and kind of disaster; detection by number of damaged buildings
    fail = []
    for ev, s in plain_q.groupby("event"):
        row = {"event": ev, "type": cuebias.EVENT_TYPE.get(ev, "?")}
        for m in ("plain", "cfc_grey", "cal_learned"):
            col = methods[m][1]
            for cond in ("none", "place"):
                r = event_rate(s[s["condition"] == cond], col)
                row[f"{m}_fa_{cond}"] = r.get("intact")
                row[f"{m}_det_{cond}"] = r.get("damaged")
        fail.append(row)
    fail = pd.DataFrame(fail)
    fail.to_csv(paths.cue / "cue_failure_by_event.csv", index=False)
    fail.drop(columns="event").groupby("type").mean().to_csv(paths.cue / "cue_failure_by_type.csv")
    m = pd.read_csv(paths.data / "cue" / "manifest.csv") if (paths.data / "cue" / "manifest.csv").exists() else None
    if m is not None and "n_damaged" in m:
        dmg = plain_q[(plain_q["kind"] == "damaged") & (plain_q["condition"] == "none")].merge(
            m[["image", "n_damaged", "n_buildings"]], on="image")
        dmg["bin"] = pd.cut(dmg["n_damaged"], [0, 7, 19, 10_000], labels=["3-7", "8-19", "20+"])
        dmg.groupby("bin", observed=True).agg(
            n_tiles=("image", "nunique"), plain=("m_plain", lambda v: (v > 0).mean()),
            cal_learned=("m_cal_learned", lambda v: (v > 0).mean())).to_csv(paths.cue / "cue_detection_by_damage.csv")

    # why VCD keeps the cue effect: shifts of the margin on intact tiles (alpha = 1)
    dec = []
    it = plain_q[plain_q["kind"] == "intact"]
    base_m = it[it["condition"] == "none"].set_index("image")["m_plain"]
    for grp in ("place", "other", "control"):
        s_ = it[it["condition"].map(cuebias._cond_group) == grp]
        d_img = s_["m_plain"].to_numpy() - base_m.reindex(s_["image"]).to_numpy()
        d_g = s_["d_grey"].to_numpy()
        dec.append({"cue": grp, "shift_on_tile": float(np.mean(d_img)), "shift_on_grey": float(np.mean(d_g)),
                    "left_by_calibration": float(np.mean(d_img - d_g)),
                    "left_by_vcd": float(np.mean(2 * d_img - d_g))})
    nc = it[it["condition"] == "none"]
    dec.append({"cue": "none: VCD turns no into yes", "shift_on_tile": float(((nc["m_plain"] <= 0) & (nc["m_vcd_grey"] > 0)).sum()),
                "shift_on_grey": float(len(nc)), "left_by_calibration": float(nc["m_grey"].mean()),
                "left_by_vcd": float(nc[(nc["m_plain"] <= 0) & (nc["m_vcd_grey"] > 0)]["m_plain"].median())})
    pd.DataFrame(dec).to_csv(paths.cue / "cue_decomposition.csv", index=False)

    meta = {"n_tiles": int(clean["image"].nunique()),
            "n_events_intact": int(clean[clean["kind"] == "intact"]["event"].nunique()),
            "n_events_damaged": int(clean[clean["kind"] == "damaged"]["event"].nunique()),
            "grey_margin_no_cue": float(plain_q[plain_q["condition"] == "none"]["m_grey"].mean())}
    (paths.cue / "cue_meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)
    show = eff[eff["cond"].isin(["place", "other", "control"])]
    print(show.round(2).to_string(index=False))

    plot_effects(eff, paths.figures / "fig_cue_effects.png")
    print("figure ->", paths.figures / "fig_cue_effects.png")


if __name__ == "__main__":
    main()
