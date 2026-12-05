"""
Evaluation tools for probabilistic flare forecasts. Shared by baselines and all models.

Every function takes:
    y : array of 0/1 outcomes (did a >=M flare happen on day D+1?)
    p : array of forecast probabilities in [0, 1]

Main entry point:
    evaluate(y, p)                    -> dict of all metrics
    bootstrap(y, p, dates, ...)       -> 95% confidence intervals (block bootstrap by month)
    compare(y, p_a, p_b, dates, ...)  -> CI for the difference between two forecasts
    plot_reliability(...)             -> reliability diagram

Metric guide (what each one tells you):
    brier       mean squared error of the probability (0 = perfect, lower is better)
    bss         Brier skill score vs. always forecasting the base rate
                (1 = perfect, 0 = no better than the base rate, <0 = worse)
    ece         expected calibration error: average gap between "forecast 30%" and
                "it actually happened 30% of the time" (0 = perfectly calibrated)
    auc         ROC area: how well the forecast ranks flare days above quiet days
    tss         true skill statistic = hit rate - false alarm rate, at the best threshold
    allclear_*  share of all days that can be declared "all clear" while missing at most
                1%, 5% or 10% of flare days (higher = more useful all-clear calls)
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def _clean(y, p):
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    ok = ~(np.isnan(y) | np.isnan(p))
    return y[ok], p[ok], ok


# --------------------------------------------------------------------------- scores
def brier(y, p) -> float:
    y, p, _ = _clean(y, p)
    return float(np.mean((p - y) ** 2))


def brier_skill(y, p) -> float:
    """BSS relative to the sample base rate of this evaluation period."""
    y, p, _ = _clean(y, p)
    ref = np.mean((y.mean() - y) ** 2)
    return float(1 - np.mean((p - y) ** 2) / max(ref, EPS))


def log_loss(y, p) -> float:
    y, p, _ = _clean(y, p)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_curve(y, p, n_bins: int = 10):
    """Per probability bin: mean forecast, observed frequency, count."""
    y, p, _ = _clean(y, p)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    mean_p, obs, n = [], [], []
    for b in range(n_bins):
        m = idx == b
        mean_p.append(p[m].mean() if m.any() else np.nan)
        obs.append(y[m].mean() if m.any() else np.nan)
        n.append(int(m.sum()))
    return np.array(mean_p), np.array(obs), np.array(n)


def ece(y, p, n_bins: int = 10) -> float:
    mp, ob, n = reliability_curve(y, p, n_bins)
    m = n > 0
    return float(np.sum(n[m] * np.abs(mp[m] - ob[m])) / max(n.sum(), 1))


def roc_auc(y, p) -> float:
    """Probability that a random flare day gets a higher forecast than a random quiet day."""
    y, p, _ = _clean(y, p)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([neg, pos]), kind="mergesort")
    ranks = np.empty(len(order))
    allp = np.concatenate([neg, pos])[order]
    # average ranks for ties
    i = 0
    r = np.arange(1, len(allp) + 1, dtype=float)
    while i < len(allp):
        j = i
        while j + 1 < len(allp) and allp[j + 1] == allp[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2
        i = j + 1
    ranks[order] = r
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def skill_at_threshold(y, p, t: float) -> dict:
    y, p, _ = _clean(y, p)
    pred = p >= t
    tp = np.sum(pred & (y == 1)); fn = np.sum(~pred & (y == 1))
    fp = np.sum(pred & (y == 0)); tn = np.sum(~pred & (y == 0))
    pod = tp / max(tp + fn, 1)            # hit rate
    pofd = fp / max(fp + tn, 1)           # false alarm rate (of quiet days)
    far = fp / max(tp + fp, 1)            # false alarm ratio (of warnings)
    n = tp + fn + fp + tn
    exp = ((tp + fn) * (tp + fp) + (tn + fn) * (tn + fp)) / max(n, 1)
    hss = (tp + tn - exp) / max(n - exp, EPS)
    return {"t": t, "pod": pod, "pofd": pofd, "far": far, "tss": pod - pofd, "hss": hss}


def best_tss(y, p) -> dict:
    """Threshold that maximises TSS (thresholds 0.01 ... 0.99)."""
    best = max((skill_at_threshold(y, p, t) for t in np.arange(0.01, 1.0, 0.01)), key=lambda d: d["tss"])
    return best


def all_clear(y, p, max_miss: float) -> dict:
    """
    Declare 'all clear' on days with p < t. Choose the largest t such that at most
    `max_miss` of the actual flare days fall below t (i.e. are missed).
    Returns the threshold and the share of ALL days declared clear.
    """
    y, p, _ = _clean(y, p)
    pos = np.sort(p[y == 1])
    if len(pos) == 0:
        return {"t": 1.0, "clear_frac": 1.0, "miss_frac": 0.0}
    k = int(np.floor(max_miss * len(pos)))          # how many flare days we may miss
    t = pos[k] if k < len(pos) else 1.0             # days strictly below this are 'clear'
    clear = p < t
    return {"t": float(t), "clear_frac": float(clear.mean()), "miss_frac": float(np.mean(pos < t))}


def evaluate(y, p) -> dict:
    y_, p_, _ = _clean(y, p)
    out = {
        "n": int(len(y_)),
        "base_rate": float(y_.mean()) if len(y_) else float("nan"),
        "mean_p": float(p_.mean()) if len(p_) else float("nan"),
        "brier": brier(y_, p_),
        "bss": brier_skill(y_, p_),
        "log_loss": log_loss(y_, p_),
        "ece": ece(y_, p_),
        "auc": roc_auc(y_, p_),
    }
    bt = best_tss(y_, p_)
    out.update({"tss": bt["tss"], "tss_threshold": bt["t"], "hss_at_tss": bt["hss"]})
    for m in (0.01, 0.05, 0.10):
        out[f"allclear_{int(m*100)}pct"] = all_clear(y_, p_, m)["clear_frac"]
    return out


# --------------------------------------------------------------------------- uncertainty
def _month_blocks(dates):
    months = np.asarray(dates, dtype="datetime64[M]")
    uniq, inv = np.unique(months, return_inverse=True)
    return [np.where(inv == i)[0] for i in range(len(uniq))]


def bootstrap(y, p, dates, metric=brier_skill, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI of `metric`, resampling whole calendar months (keeps day-to-day correlation)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    blocks = _month_blocks(dates)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        vals.append(metric(y[idx], p[idx]))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def compare(y, p_a, p_b, dates, metric=brier, n_boot: int = 1000, seed: int = 0) -> dict:
    """metric(a) - metric(b) with a paired month-block bootstrap CI.
    For Brier: a negative difference means forecast a is better."""
    y, a, b = np.asarray(y, float), np.asarray(p_a, float), np.asarray(p_b, float)
    blocks = _month_blocks(dates)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        diffs.append(metric(y[idx], a[idx]) - metric(y[idx], b[idx]))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"diff": float(metric(y, a) - metric(y, b)), "ci_low": float(lo), "ci_high": float(hi),
            "significant": bool(lo > 0 or hi < 0)}


# --------------------------------------------------------------------------- plots
def plot_reliability(forecasts: dict, y, path, title: str = "Reliability diagram", n_bins: int = 10):
    """forecasts: {name: probability array}. Saves a PNG with reliability + histogram panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, axh) = plt.subplots(2, 1, figsize=(6, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect calibration")
    for name, p in forecasts.items():
        mp, ob, n = reliability_curve(y, p, n_bins)
        m = n >= 10
        ax.plot(mp[m], ob[m], marker="o", lw=1.5, label=name)
        axh.hist(np.asarray(p, float)[~np.isnan(np.asarray(p, float))], bins=np.linspace(0, 1, n_bins + 1),
                 histtype="step", lw=1.5)
    ax.set_ylabel("Observed frequency of >=M flare")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axh.set_xlabel("Forecast probability"); axh.set_ylabel("Days"); axh.set_yscale("log")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
