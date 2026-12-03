"""Build report assets from saved run outputs (no retraining).

Outputs (in report_assets/):
  results_table.md / .csv   - every model's test metrics, with 95% bootstrap CIs (resampled by song/track)
  mcnemar.md                - paired CNN vs SVM significance tests
  training_curves.png       - train loss and validation AUC per epoch
  roc_curves.png            - test ROC curves, CNN vs SVM (M6 band-limited and SONICS)

Run from the repo root:  python report_assets/make_assets.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "report_assets"
B = 1000
RNG = np.random.default_rng(0)

# Validated categorical slots (dataviz reference palette): blue, orange, aqua.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# (dataset, model label, run dir). The threshold is the one stored in that run's metrics.json.
RUNS_TABLE = [
    ("M6 (band-limited 16 kHz)", "SVM (MFCC+centroid)", "m6_bl_classical"),
    ("M6 (band-limited 16 kHz)", "ResNet-18 CNN", "m6_bl_modern"),
    ("SONICS, before shortcut fixes", "SVM", "sonics_classical_before_fix"),
    ("SONICS, before shortcut fixes", "ResNet-18 CNN", "sonics_modern_before_fix"),
    ("SONICS (after fixes)", "SVM", "sonics_classical"),
    ("SONICS (after fixes)", "SVM without MFCC0", "sonics_classical_nomfcc0"),
    ("SONICS (after fixes)", "ResNet-18 CNN", "sonics_modern"),
    ("SONICS + MUSE (Suno v5)", "ResNet-18 CNN", "sonics_muse_modern"),
    ("Combined (M6 + SONICS)", "ResNet-18 CNN", "combined_modern"),
    ("Esoteric 48 kHz (caveat: 1 epoch, shortcut-flagged)", "SVM", "esoteric_classical"),
    ("Esoteric 48 kHz (caveat: 1 epoch, shortcut-flagged)", "ResNet-18 CNN (1 epoch)", "esoteric_modern"),
]
# Reference rows without per-clip predictions on disk (no CI possible).
NO_PRED_ROWS = [
    ("M6 (original 44.1 kHz, shortcut)", "Sample-rate rule (no audio)", RUNS / "sr_baseline.json", "test"),
    ("M6 (original 44.1 kHz, shortcut)", "SVM", RUNS / "m6_classical/metrics.json", None),
    ("M6 (original 44.1 kHz, shortcut)", "ResNet-18 CNN", RUNS / "m6_modern/metrics.json", None),
]


def load_preds(run: str) -> pd.DataFrame:
    frame = pd.read_csv(RUNS / run / "predictions_test.csv")
    return frame[["path", "label", "track_id", "ai_probability"]]


def threshold_of(run: str) -> float:
    return float(json.loads((RUNS / run / "metrics.json").read_text())["threshold"])


def auc_fast(y: np.ndarray, p: np.ndarray) -> float:
    pos = y == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(p)
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def point_metrics(y: np.ndarray, p: np.ndarray, t: float) -> dict[str, float]:
    pred = p >= t
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1)); tn = np.sum(~pred & (y == 0))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "accuracy": (tp + tn) / len(y),
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "auc": auc_fast(y, p),
    }


def song_key(frame: pd.DataFrame) -> np.ndarray:
    # SONICS track_id is already per song; clip suffixes (_s0/_s1/_s2) are stripped defensively.
    return frame["track_id"].astype(str).str.replace(r"_s\d+$", "", regex=True).to_numpy()


def bootstrap(frame: pd.DataFrame, t: float) -> dict[str, tuple[float, float]]:
    """Cluster bootstrap: resample songs/tracks, not clips, because clips of one song are correlated."""
    keys = song_key(frame)
    uniq, inverse = np.unique(keys, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(uniq))]
    y = frame["label"].to_numpy(); p = frame["ai_probability"].to_numpy()
    f1s, aucs = [], []
    for _ in range(B):
        pick = RNG.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        m = point_metrics(y[idx], p[idx], t)
        f1s.append(m["f1"]); aucs.append(m["auc"])
    ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    return {"f1": ci(f1s), "auc": ci(aucs)}


def results_table() -> pd.DataFrame:
    rows = []
    for dataset, model, path, key in NO_PRED_ROWS:
        d = json.loads(path.read_text())
        d = d[key] if key else d
        rows.append({"dataset": dataset, "model": model, "n_test": None, "threshold": d.get("threshold", 0.5),
                     "accuracy": d["accuracy"], "precision": d["precision"], "recall": d["recall"], "f1": d["f1"],
                     "fpr": d.get("false_positive_rate"), "auc": d["roc_auc"], "f1_ci": "n/a", "auc_ci": "n/a"})
    for dataset, model, run in RUNS_TABLE:
        frame = load_preds(run); t = threshold_of(run)
        y = frame["label"].to_numpy(); p = frame["ai_probability"].to_numpy()
        m = point_metrics(y, p, t)
        stored = json.loads((RUNS / run / "metrics.json").read_text())
        assert abs(m["f1"] - stored["f1"]) < 1e-6, (run, m["f1"], stored["f1"])  # recomputation matches the logs
        ci = bootstrap(frame, t)
        rows.append({"dataset": dataset, "model": model, "n_test": len(frame), "threshold": t, **m,
                     "f1_ci": f"[{ci['f1'][0]:.3f}, {ci['f1'][1]:.3f}]",
                     "auc_ci": f"[{ci['auc'][0]:.4f}, {ci['auc'][1]:.4f}]"})
        print(f"{run}: F1 {m['f1']:.4f} {rows[-1]['f1_ci']}  AUC {m['auc']:.4f} {rows[-1]['auc_ci']}", flush=True)
    return pd.DataFrame(rows)


def write_results(df: pd.DataFrame) -> None:
    df.to_csv(OUT / "results_table.csv", index=False)
    fmt = lambda v, d=3: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
    lines = [
        "# Test-set results (track level: mean AI probability over 5 s windows)",
        "",
        f"Thresholds are tuned on validation (stored in each run). 95% CIs: cluster bootstrap over songs/tracks, {B} resamples, seed 0.",
        "Original-M6 rows have no per-clip predictions saved, so they have no CI. All models: single training seed (42).",
        "",
        "| Dataset | Model | n test | Thr | Acc | Prec | Rec | F1 | F1 95% CI | FPR | ROC-AUC | AUC 95% CI |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples():
        n = "-" if r.n_test is None or (isinstance(r.n_test, float) and np.isnan(r.n_test)) else f"{int(r.n_test):,}"
        lines.append(f"| {r.dataset} | {r.model} | {n} | {fmt(r.threshold)} | {fmt(r.accuracy)} | {fmt(r.precision)} | "
                     f"{fmt(r.recall)} | **{fmt(r.f1)}** | {r.f1_ci} | {fmt(r.fpr)} | **{fmt(r.auc, 4)}** | {r.auc_ci} |")
    (OUT / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def mcnemar() -> None:
    pairs = [
        ("M6 band-limited", "m6_bl_modern", "m6_bl_classical"),
        ("SONICS (after fixes)", "sonics_modern", "sonics_classical"),
        ("SONICS (after fixes), CNN vs SVM without MFCC0", "sonics_modern", "sonics_classical_nomfcc0"),
        ("Esoteric 48 kHz (caveat)", "esoteric_modern", "esoteric_classical"),
    ]
    lines = [
        "# McNemar tests: CNN vs SVM on the same test clips",
        "",
        "Exact two-sided McNemar test (binomial on discordant pairs). b = CNN right and SVM wrong; c = CNN wrong and SVM right.",
        "Tested at each model's tuned threshold, and at 0.5 for both (threshold-independent check).",
        "Caveat: clips from the same song are not independent, so p-values are somewhat optimistic.",
        "",
        "| Comparison | Thresholds | n | CNN acc | SVM acc | b | c | p-value |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, cnn, svm in pairs:
        a, s = load_preds(cnn), load_preds(svm)
        joined = a.merge(s, on="path", suffixes=("_c", "_s"))
        assert len(joined) == len(a) == len(s), (name, len(joined), len(a), len(s))
        y = joined["label_c"].to_numpy()
        for label, tc, ts in (("tuned", threshold_of(cnn), threshold_of(svm)), ("0.5 / 0.5", 0.5, 0.5)):
            rc = (joined["ai_probability_c"].to_numpy() >= tc) == y
            rs = (joined["ai_probability_s"].to_numpy() >= ts) == y
            b, c = int(np.sum(rc & ~rs)), int(np.sum(~rc & rs))
            p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
            ptxt = "< 1e-300" if p == 0 else f"{p:.2e}"
            tlab = f"{tc:.3f} / {ts:.3f}" if label == "tuned" else label
            lines.append(f"| {name} | {tlab} | {len(y):,} | {rc.mean():.4f} | {rs.mean():.4f} | {b} | {c} | {ptxt} |")
    (OUT / "mcnemar.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK); ax.yaxis.label.set_color(INK); ax.title.set_color(INK)


def training_curves() -> None:
    runs = [("M6 band-limited", "m6_bl_modern"), ("SONICS", "sonics_modern"),
            ("Combined M6+SONICS", "combined_modern"), ("SONICS+MUSE", "sonics_muse_modern")]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), sharex="col")
    for col, (title, run) in enumerate(runs):
        h = pd.DataFrame(json.loads((RUNS / run / "history.json").read_text()))
        best = int(h.loc[h["val_auc"].idxmax(), "epoch"])
        ax = axes[0, col]
        ax.plot(h["epoch"], h["train_loss"], color=BLUE, linewidth=2, marker="o", markersize=4)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(bottom=0)
        style(ax)
        ax2 = axes[1, col]
        ax2.plot(h["epoch"], h["val_auc"], color=ORANGE, linewidth=2, marker="s", markersize=4)
        ax2.axvline(best, color=INK2, linestyle=":", linewidth=1)
        ax2.annotate(f"best epoch {best}\nAUC {h['val_auc'].max():.4f}", xy=(best, h["val_auc"].max()),
                     xytext=(-6, -28), textcoords="offset points", ha="right", fontsize=8, color=INK)
        ax2.set_xlabel("Epoch")
        ax2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        style(ax2)
    axes[0, 0].set_ylabel("Train loss\n(class-weighted CE)")
    axes[1, 0].set_ylabel("Validation ROC-AUC\n(track level)")
    fig.suptitle("ResNet-18 training: train loss (top) and validation AUC (bottom); model kept at best val AUC",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=200)
    plt.close(fig)


def roc_curves() -> None:
    panels = [("M6 band-limited (16 kHz), test n=1,328", "m6_bl_modern", "m6_bl_classical", None),
              ("SONICS after shortcut fixes, test n=8,208", "sonics_modern", "sonics_classical", "sonics_classical_nomfcc0")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (title, cnn, svm, svm2) in zip(axes, panels):
        series = [("ResNet-18 CNN", cnn, BLUE, "-"), ("SVM (MFCC+centroid)", svm, ORANGE, "--")]
        if svm2:
            series.append(("SVM without MFCC0", svm2, AQUA, ":"))
        for name, run, color, ls in series:
            f = load_preds(run)
            fpr, tpr, _ = roc_curve(f["label"], f["ai_probability"])
            auc = auc_fast(f["label"].to_numpy(), f["ai_probability"].to_numpy())
            ax.plot(np.maximum(fpr, 1e-4), tpr, color=color, linestyle=ls, linewidth=2, label=f"{name} (AUC {auc:.4f})")
        ax.axvline(0.02, color=INK2, linestyle=":", linewidth=1)
        ax.text(0.022, 0.30, "FPR 2% cap", fontsize=8, color=INK2)
        ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(0, 1.01)
        ax.set_xlabel("False positive rate (human flagged as AI), log scale")
        ax.set_ylabel("True positive rate (AI caught)")
        ax.set_title(title, fontsize=11)
        ax.legend(loc="lower right", fontsize=8.5, frameon=False, labelcolor=INK)
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "roc_curves.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    write_results(results_table())
    mcnemar()
    training_curves()
    roc_curves()
    print("done")
