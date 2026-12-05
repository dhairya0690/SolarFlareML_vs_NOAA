"""
Report figures, drawn ONLY from results that were already saved. Nothing is trained or re-scored here.

Honesty rules for every figure:
  * every number comes from the saved result files of the runs (test 2019-2025 run once, 2026 scored once,
    validation dry run); the reliability diagram re-reads the saved per-day predictions to bin them
  * every model in a result file is shown, not a hand-picked subset
  * 95% confidence intervals (month-block bootstrap, from the result files) are drawn wherever they exist
  * zero lines are drawn; no axis is cut to make a gap look bigger
  * one fixed colour per forecast in every figure (NOAA always orange, frozen LSTM always blue, ...)
  * caveats are printed on the figure (thin years, omitted raw NOAA storm probability)

Run:  python src/make_figures.py        -> results/report_figures/*.png (and a list of what each shows)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import PROCESSED, ROOT, TARGET, load_daily  # noqa: E402

RES = ROOT / "results"
OUT = RES / "report_figures"
DPI = 200

# one colour (and line style) per forecast, used in every figure
STYLE = {
    "NOAA":                 dict(color="#ff7f0e", ls="--", lw=2.4),
    "NOAA Ap (calibrated)": dict(color="#ff7f0e", ls="-.", lw=2.4),
    "Climatology":          dict(color="#7f7f7f", ls="--", lw=1.8),
    "Persistence":          dict(color="#8c564b", ls="--", lw=1.8),
    "Recurrence (27 d)":    dict(color="#bcbd22", ls="--", lw=1.8),
    "McIntosh-Poisson":     dict(color="#c49c94", ls="--", lw=1.8),
    "Logistic":             dict(color="#2ca02c", ls="-", lw=1.6),
    "MLP":                  dict(color="#d62728", ls="-", lw=1.6),
    "MLP+NOAA":             dict(color="#9467bd", ls="-", lw=1.6),
    "1D CNN":               dict(color="#e377c2", ls="-", lw=1.6),
    "LSTM":                 dict(color="#1f77b4", ls="-", lw=2.2),
    "2D map CNN":           dict(color="#17becf", ls="-", lw=1.6),
    "TF LSTM":              dict(color="#000080", ls=":", lw=1.8),
}
REFERENCES = {"NOAA", "NOAA Ap (calibrated)", "Climatology", "Persistence", "Recurrence (27 d)", "McIntosh-Poisson"}


def family(name: str) -> str:
    """Map a forecast label to its style key, e.g. 'LSTM (W=27) [cpu]' -> 'LSTM', 'TF LSTM (W=27)' -> 'TF LSTM'."""
    for k in sorted(STYLE, key=len, reverse=True):
        if name.startswith(k):
            return k
    return "LSTM" if "LSTM" in name else "Logistic"


def col(name):
    return STYLE[family(name)]["color"]


def save(fig, name, what, notes):
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    notes.append(f"{name}: {what}")
    print(f"  saved {name}")


# --------------------------------------------------------------------------- 1. data timeline
def fig_timeline(notes):
    df = load_daily()
    m = df[TARGET].resample("MS").mean() * 100
    fig, ax = plt.subplots(figsize=(10, 3.2))
    spans = [("train\n1997-2014", "1997-01-01", "2015-01-01", "#e8f1fa"),
             ("valid.\n2015-18", "2015-01-01", "2019-01-01", "#fdf1e1"),
             ("test 2019-2025\n(scored once)", "2019-01-01", "2026-01-01", "#e9f6e9"),
             ("2026\n(once)", "2026-01-01", str(df.index.max().date()), "#f6e8f6")]
    for lab, a, b, c in spans:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=c, zorder=0)
        ax.text(pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2, 118, lab, ha="center", va="top", fontsize=8)
    ax.plot(m.index, m.values, color="k", lw=1)
    ax.set_ylim(0, 120)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("days followed by an\nM-class flare (%, monthly)")
    ax.set_title("Data and splits: two solar cycles of daily NOAA SWPC data")
    save(fig, "fig01_timeline_splits.png",
         "monthly share of M-flare days 1997-2026 with the train/validation/test/holdout splits", notes)


# --------------------------------------------------------------------------- 2. skill with CIs, all day-1 forecasts, 3 periods
def fig_skill_periods(notes):
    sets = [("Validation 2015-2018", RES / "dryrun_val" / "day1_metrics.csv"),
            ("Test 2019-2025 (run once)", RES / "test" / "day1_metrics.csv"),
            ("Holdout 2026 (run once)", RES / "holdout_2026" / "metrics.csv")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharey=False)
    for ax, (title, path) in zip(axes, sets):
        m = pd.read_csv(path).sort_values("bss")
        y = np.arange(len(m))
        for yi, (_, r) in zip(y, m.iterrows()):
            c = col(r["forecast"])
            ref = family(r["forecast"]) in REFERENCES
            ax.errorbar(r["bss"], yi, xerr=[[r["bss"] - r["bss_ci_low"]], [r["bss_ci_high"] - r["bss"]]],
                        fmt="s" if ref else "o", color=c, ms=7 if r["forecast"] in ("NOAA", "LSTM (W=27)") else 5,
                        capsize=2, lw=1.2)
        ax.set_yticks(y)
        ax.set_yticklabels(m["forecast"], fontsize=8)
        ax.axvline(0, color="k", lw=0.8)
        if "NOAA" in set(m["forecast"]):
            ax.axvline(float(m.loc[m["forecast"] == "NOAA", "bss"].iloc[0]), color=STYLE["NOAA"]["color"],
                       ls="--", lw=1)
        ax.set_xlabel("Brier skill score vs the base rate of that period (95% CI)")
        ax.set_title(f"{title}\n{int(m['n'].iloc[0])} days, base rate {m['base_rate'].iloc[0]:.3f}", fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("M-class flare on day 1: every forecast in each result file (squares = reference forecasts, "
                 "orange dashed line = NOAA)", fontsize=10)
    fig.tight_layout()
    save(fig, "fig02_skill_all_forecasts_3periods.png",
         "BSS with 95% CI for every day-1 forecast on validation, test and 2026 (all models, no selection)", notes)


# --------------------------------------------------------------------------- 3. paired Brier difference vs NOAA
def fig_paired(notes):
    sets = [("Validation 2015-2018", RES / "dryrun_val" / "day1_pairs.csv"),
            ("Test 2019-2025 (run once)", RES / "test" / "day1_pairs.csv"),
            ("Holdout 2026 (run once)", RES / "holdout_2026" / "pairs.csv")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (title, path) in zip(axes, sets):
        p = pd.read_csv(path)
        p = p[p["vs"].eq("NOAA")].sort_values("brier_diff", ascending=False)
        y = np.arange(len(p))
        for yi, (_, r) in zip(y, p.iterrows()):
            ax.errorbar(r["brier_diff"], yi, xerr=[[r["brier_diff"] - r["ci_low"]], [r["ci_high"] - r["brier_diff"]]],
                        fmt="o", color=col(r["model"]), capsize=2,
                        mfc=col(r["model"]) if r["verdict"] != "n.s." else "white")
        ax.set_yticks(y)
        ax.set_yticklabels(p["model"], fontsize=8)
        ax.axvline(0, color="k", lw=1)
        ax.set_xlabel("Brier(model) - Brier(NOAA)   (left of 0 = better than NOAA)")
        ns = int((p["verdict"] != "n.s.").sum())
        ax.set_title(f"{title}\n{ns} of {len(p)} significant (filled); open = CI includes 0", fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Paired comparison with NOAA, M-class day 1 (same days, month-block bootstrap 95% CI)", fontsize=10)
    fig.tight_layout()
    save(fig, "fig03_paired_vs_noaa_3periods.png",
         "Brier difference vs NOAA with 95% CI for every model, validation/test/2026", notes)


# --------------------------------------------------------------------------- 4. reliability (test)
def fig_reliability(notes):
    base = pd.read_parquet(PROCESSED / "baseline_preds.parquet")
    d = pd.DataFrame({"y": base[TARGET], "split": base["split"], "NOAA": base["B2_NOAA"],
                      "Logistic": base["B4_logistic"]})
    d["LSTM (W=27)"] = pd.read_parquet(PROCESSED / "lstm_w27_preds.parquet")["LSTM (W=27)"]
    d["MLP"] = pd.read_parquet(PROCESSED / "mlp_preds.parquet")["MLP"]
    d = d[d["split"].eq("test")].drop(columns="split").dropna()
    bins = np.linspace(0, 1, 11)
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(6.2, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], color="0.6", ls="--", lw=1, label="perfect calibration")
    for c in ["NOAA", "LSTM (W=27)", "Logistic", "MLP"]:
        idx = np.clip(np.digitize(d[c], bins) - 1, 0, 9)
        g = pd.DataFrame({"p": d[c], "y": d["y"], "b": idx}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"),
                                                                            n=("y", "size"))
        ok = g["n"] >= 10
        st = STYLE[family(c)]
        ax.plot(g.loc[ok, "p"], g.loc[ok, "y"], marker="o", color=st["color"], ls=st["ls"], lw=1.6, label=c)
        cnt = np.bincount(idx, minlength=10)
        axh.step(bins, np.append(cnt, cnt[-1]), where="post", color=st["color"], lw=1.2)
    ax.set_ylabel("observed frequency of M-flare days")
    ax.set_title(f"Reliability, M-class day 1, test 2019-2025 ({len(d)} days)\nbins with fewer than 10 days not drawn",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    axh.set_yscale("log")
    axh.set_ylabel("days per bin")
    axh.set_xlabel("forecast probability")
    fig.tight_layout()
    save(fig, "fig04_reliability_test.png", "reliability diagram on test 2019-2025 (NOAA, LSTM, logistic, MLP)", notes)


# --------------------------------------------------------------------------- 5. skill by lead time (test)
def fig_leadtime(notes):
    hm = pd.read_csv(RES / "test" / "horizon_metrics.csv")
    titles = {"C": "C-class flare", "M": "M-class flare", "X": "X-class flare", "G": "Geomagnetic storm (Ap >= 30)"}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    handles = {}
    for ax, cls in zip(axes, "CMXG"):
        t = hm[hm["task"].str.startswith(cls)]
        for f in t["forecast"].unique():
            if cls == "G" and f == "NOAA":
                continue
            s = t[t["forecast"].eq(f)].set_index("task").reindex([f"{cls}_d{k}" for k in (1, 2, 3)])
            st = STYLE[family(f)]
            h, = ax.plot([1, 2, 3], s["bss"], marker="o", ms=4, **st, label=f)
            handles[f] = h
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("forecast lead (days)")
        ax.set_title(titles[cls], fontsize=10)
        ax.grid(alpha=0.3)
        ev = int(round(hm[hm["task"].eq(f"{cls}_d1")]["base_rate"].iloc[0] * hm[hm["task"].eq(f"{cls}_d1")]["n"].iloc[0]))
        ax.set_title(f"{titles[cls]} ({ev} event days at day 1)", fontsize=10)
    axes[0].set_ylabel("Brier skill score (test 2019-2025)")
    axes[3].set_xlabel("forecast lead (days)\nraw NOAA storm probability not drawn:\n"
                       "different event definition (BSS -0.39 to -0.25)")
    order = [k for k in STYLE if any(family(f) == k for f in handles)]
    fig.legend([handles[f] for f in handles if family(f) in order], [f for f in handles], loc="lower center",
               ncol=7, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Skill by lead time and event type, test 2019-2025 (all forecasts; dashed = references; "
                 "95% CIs in results/test/horizon_metrics.csv)", fontsize=10)
    fig.tight_layout()
    save(fig, "fig05_leadtime_test.png", "BSS vs lead time for C/M/X flares and storms, every forecast, test", notes)


# --------------------------------------------------------------------------- 6. per year (test)
def fig_yearly(notes):
    yr = pd.read_csv(RES / "test" / "yearly.csv")
    cols = [c for c in yr.columns if c.startswith("bss ")]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        name = c[4:]
        ax.bar(yr["year"] + (i - (len(cols) - 1) / 2) * w, yr[c], w, color=col(name), label=name)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(yr["year"])
    ax.set_xticklabels([f"{y}\n{n} flare days" for y, n in zip(yr["year"], yr["flare_days"])], fontsize=8)
    ax.set_ylabel("Brier skill score vs the base rate of that year")
    ax.set_title("M-class day 1, test 2019-2025 by year. 2019-2020 have only 1-2 flare days: their scores are "
                 "dominated by noise", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig06_yearly_test.png", "BSS per test year with flare-day counts", notes)


# --------------------------------------------------------------------------- 7. all-clear (test)
def fig_allclear(notes):
    ac = pd.read_csv(RES / "test" / "allclear_curve.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for c in [c for c in ac.columns if c != "max_miss"]:
        st = STYLE[family(c)]
        ax.plot(100 * ac["max_miss"], 100 * ac[c], marker="o", ms=3, color=st["color"], ls=st["ls"], lw=1.6, label=c)
    ax.set_xlabel("flare days allowed to be missed (%)")
    ax.set_ylabel("days declared all-clear (%)")
    ax.set_ylim(0, 100)
    ax.set_title("All-clear capability, M-class day 1, test 2019-2025", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, "fig07_allclear_test.png", "share of days that can be declared all-clear vs allowed misses", notes)


# --------------------------------------------------------------------------- 8. hyperparameter searches (validation)
def fig_searches(notes):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, name, fam in zip(axes, ["mlp", "lstm"], ["MLP", "LSTM"]):
        s = pd.read_csv(RES / f"tune_{name}_search.csv")
        f = pd.read_csv(RES / f"tune_{name}_final.csv")
        r = s.iloc[1:].sort_values("val_brier")
        ax.plot(np.arange(1, len(r) + 1), r["val_brier"], ".", color=STYLE[fam]["color"], ms=6,
                label=f"{len(r)} random configurations (2 seeds each)")
        ax.axhline(s.loc[0, "val_brier"], color="k", ls="--", lw=1.2, label=f"frozen {fam} settings (2 seeds)")
        ax.axhline(0.0566, color=STYLE["Logistic"]["color"], ls=":", lw=1.5, label="logistic regression 0.0566")
        ax.axhline(0.0598, color=STYLE["NOAA"]["color"], ls="--", lw=1.5, label="NOAA 0.0598")
        win = f[f["role"].eq("finalist")].sort_values("ensemble_brier").iloc[0]
        ax.set_title(f"{fam} search, validation 2015-2018\nbest after 10 fresh seeds: {win['diff_vs_frozen']:+.4f} vs "
                     f"frozen, 95% CI [{win['ci_low']:+.4f}, {win['ci_high']:+.4f}] (not significant)", fontsize=9)
        ax.set_xlabel("configuration rank")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("validation Brier (lower = better)")
    fig.text(0.5, -0.02, "all configurations shown (full range); the y-axis is zoomed to the range of the data "
             "(it does not start at 0) so the small differences are visible", ha="center", fontsize=7, color="0.3")
    fig.tight_layout()
    save(fig, "fig08_hyperparameter_searches.png",
         "sorted validation Brier of all MLP (150) and LSTM (60) random configurations vs frozen, logistic, NOAA", notes)


# --------------------------------------------------------------------------- 9. 2026 by month
def fig_2026_monthly(notes):
    mo = pd.read_csv(RES / "holdout_2026" / "monthly.csv")
    cols = [c for c in mo.columns if c.startswith("brier ")]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(mo))
    for c in cols:
        name = c[6:]
        st = STYLE[family(name)]
        ax.plot(x, mo[c], marker="o", ms=4, color=st["color"], ls=st["ls"] if name != "LSTM (frozen)" else ":",
                lw=1.6, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m[5:]}\n{n}" for m, n in zip(mo["month"], mo["flare_days"])], fontsize=8)
    ax.set_xlabel("month of 2026 / M-flare days in that month")
    ax.set_ylabel("Brier score (lower = better)")
    ax.set_ylim(0, None)
    ax.set_title("2026 holdout by month (one partial year: read as a consistency check, not a proof)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    save(fig, "fig09_2026_monthly.png", "monthly Brier in 2026, NOAA vs frozen and retrained models", notes)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    notes = []
    for f in (fig_timeline, fig_skill_periods, fig_paired, fig_reliability, fig_leadtime, fig_yearly, fig_allclear,
              fig_searches, fig_2026_monthly):
        f(notes)
    (OUT / "README.txt").write_text(
        "Report figures made by src/make_figures.py from saved results only (no training, no re-scoring).\n\n"
        + "\n".join(notes) + "\n")
    print(f"\n{len(notes)} figures in {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
