"""
Step 5: rebuild the frozen 27-day LSTM in TensorFlow/Keras, as an independent cross-check.

Why: if a second framework, written separately, trained on the same data with the same settings,
gives about the same score, the PyTorch result is not a bug or a quirk of one library.
It also meets the course requirement to use both frameworks.

What is identical to PyTorch (step 4):
    data, 27-day windows, scaling (fitted on 1997-2014), features, labels, splits
    settings, read from results/models/lstm_w27_config.json (the frozen PyTorch config):
        LSTM 64 units -> dropout 0.3 -> 1 output; AdamW lr 1e-3, weight decay 1e-4; batch 256
    early stopping on validation Brier (patience 25), 5 seeds averaged
What is NOT identical (so expect close, not equal, numbers):
    the random starting weights (Keras and PyTorch initialise LSTMs differently) and the
    random shuffling, so individual numbers differ a little, as between two seeds.
No search is done here: the design was frozen before this step.

Run:
    python src/train_tf.py --quick     1 seed, prints a time estimate
    python src/train_tf.py             5 seeds + comparison with the PyTorch LSTM
Outputs: results/tf_lstm_w27_metrics.csv, tf_lstm_w27_vs_others.csv,
         results/figures/tf_lstm_w27_reliability_val.png, results/models/tf_lstm_w27_seed*.keras,
         data/processed/tf_lstm_w27_preds.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TensorFlow's start-up chatter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from features import ALL_FEATURES, PROCESSED, ROOT, TARGET, Standardizer, load_daily, transform  # noqa: E402
from train_seq import make_windows  # noqa: E402

RESULTS, MODELS, FIGS = ROOT / "results", ROOT / "results" / "models", ROOT / "results" / "figures"
TAG, LABEL = "tf_lstm_w27", "TF LSTM (W=27)"
PT_FILE, PT_COL = "lstm_w27_preds.parquet", "LSTM (W=27)"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def main() -> None:
    import tensorflow as tf
    keras = tf.keras

    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    frozen = json.loads((MODELS / "lstm_w27_config.json").read_text())
    cfg, W = frozen["config"], frozen["window"]
    print(f"TensorFlow {tf.__version__} | devices: {[d.device_type for d in tf.config.list_physical_devices()]}")
    print(f"frozen PyTorch settings: window={W}, hidden={cfg['hidden']}, dropout={cfg['dropout']}, "
          f"lr={cfg['lr']}, wd={cfg['wd']}, batch={cfg['batch']}")

    # ---- data: same as train_seq.py ----
    df_all = load_daily()
    feats = list(ALL_FEATURES)
    sc = Standardizer().fit(transform(df_all[df_all["split"].eq("train")], feats))
    df = df_all[df_all[TARGET].notna()]
    X = make_windows(df_all, feats, sc, df.index, W)
    y = df[TARGET].values.astype(np.float32)
    tr, va = df["split"].eq("train").values, df["split"].eq("val").values
    Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
    print(f"windows {X.shape} | train {len(Xtr)} | val {len(Xva)}")

    class BrierEarlyStop(keras.callbacks.Callback):
        """After each epoch: score validation Brier, keep the best weights, stop after `patience` misses."""

        def __init__(self, patience=25):
            super().__init__()
            self.patience, self.best, self.wait, self.best_ep, self.best_w = patience, np.inf, 0, 0, None

        def on_epoch_end(self, epoch, logs=None):
            b = ev.brier(yva, sigmoid(self.model.predict(Xva, batch_size=4096, verbose=0).ravel()))
            if b < self.best - 1e-6:
                self.best, self.best_ep, self.wait, self.best_w = b, epoch, 0, self.model.get_weights()
            else:
                self.wait += 1
                if self.wait >= self.patience:
                    self.model.stop_training = True

    def train(seed):
        keras.utils.set_random_seed(seed)                    # seeds Python, NumPy and TensorFlow
        model = keras.Sequential([
            keras.Input(shape=X.shape[1:]),
            keras.layers.LSTM(cfg["hidden"]),                # memory after the newest day
            keras.layers.Dropout(cfg["dropout"]),
            keras.layers.Dense(1),                           # logit
        ])
        model.compile(optimizer=keras.optimizers.AdamW(learning_rate=cfg["lr"], weight_decay=cfg["wd"]),
                      loss=keras.losses.BinaryCrossentropy(from_logits=True))
        cb = BrierEarlyStop(patience=25)
        model.fit(Xtr, ytr, batch_size=cfg["batch"], epochs=300, shuffle=True, callbacks=[cb], verbose=0)
        model.set_weights(cb.best_w)
        return model, {"seed": seed, "val_brier": cb.best, "best_epoch": cb.best_ep}

    seeds = [0] if args.quick else [0, 1, 2, 3, 4]
    probs, info, t0 = [], [], time.time()
    MODELS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        t1 = time.time()
        model, i = train(s)
        info.append(i)
        print(f"  seed {s}: val Brier {i['val_brier']:.4f}, best epoch {i['best_epoch']}, {time.time() - t1:.0f} s")
        if args.quick:
            print(f"Estimated full run: 5 x ~{time.time() - t1:.0f} s = about {5 * (time.time() - t1) / 60:.0f} min")
            print("(PyTorch LSTM per-seed val Brier was 0.0557-0.0564; ensemble 0.0556)")
            return
        probs.append(sigmoid(model.predict(X, batch_size=4096, verbose=0).ravel()))
        model.save(MODELS / f"{TAG}_seed{s}.keras")
    p_tf = pd.Series(np.mean(probs, axis=0), index=df.index, name=LABEL)
    print(f"total {(time.time() - t0) / 60:.1f} min")
    pd.DataFrame({LABEL: p_tf, TARGET: df[TARGET], "split": df["split"]}).to_parquet(PROCESSED / f"{TAG}_preds.parquet")
    (MODELS / f"{TAG}_config.json").write_text(json.dumps({"from": "lstm_w27_config.json", "config": cfg,
                                                           "window": W, "seeds": info}, indent=2, default=float))

    # ---- compare with the PyTorch LSTM and the references, same validation days ----
    base = pd.read_parquet(PROCESSED / "baseline_preds.parquet")
    cols_in = {LABEL: p_tf, PT_COL: pd.read_parquet(PROCESSED / PT_FILE)[PT_COL],
               "B4_logistic": base["B4_logistic"], "B2_NOAA": base["B2_NOAA"]}
    comp = pd.concat([pd.DataFrame(cols_in), df[[TARGET, "split"]]], axis=1, join="inner")
    sub = comp[comp["split"].eq("val")].dropna()
    yv, dates = sub[TARGET].values, sub.index.values
    fc = {k: sub[k].values for k in cols_in}

    metrics = []
    for k, p in fc.items():
        lo, hi = ev.bootstrap(yv, p, dates, n_boot=500)
        metrics.append({"forecast": k, **ev.evaluate(yv, p), "bss_ci_low": lo, "bss_ci_high": hi})
    metrics = pd.DataFrame(metrics)
    pairs = []
    for other in [PT_COL, "B4_logistic", "B2_NOAA"]:
        c = ev.compare(yv, fc[LABEL], fc[other], dates, metric=ev.brier, n_boot=500)
        pairs.append({"vs": other, "brier_diff": c["diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                      "verdict": ("TF better" if c["ci_high"] < 0 else "TF worse" if c["ci_low"] > 0
                                  else "not significantly different")})
    pairs = pd.DataFrame(pairs)
    metrics.to_csv(RESULTS / f"{TAG}_metrics.csv", index=False)
    pairs.to_csv(RESULTS / f"{TAG}_vs_others.csv", index=False)
    ev.plot_reliability(fc, yv, FIGS / f"{TAG}_reliability_val.png", title="TensorFlow vs PyTorch LSTM (val 2015-2018)")

    a, b = fc[LABEL], fc[PT_COL]
    pd.set_option("display.width", 170)
    print("\nPer-seed validation Brier:", [round(i["val_brier"], 4) for i in info],
          "| best epochs:", [i["best_epoch"] for i in info])
    print(f"\nAgreement with the PyTorch LSTM on {len(sub)} validation days: correlation {np.corrcoef(a, b)[0, 1]:.3f}, "
          f"mean |difference| {np.mean(np.abs(a - b)) * 100:.2f} percentage points, "
          f"95% of days within {np.percentile(np.abs(a - b), 95) * 100:.1f} points")
    print(f"\n=== validation 2015-2018 ({len(sub)} days) ===")
    cols = ["forecast", "brier", "bss", "bss_ci_low", "bss_ci_high", "log_loss", "ece", "auc", "tss",
            "allclear_5pct", "allclear_10pct"]
    print(metrics[cols].round(4).to_string(index=False))
    print("\nBrier of TF LSTM minus each other forecast (negative = TF better):")
    print(pairs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
