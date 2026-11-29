"""Shortcut battery: can simple, mostly non-musical audio statistics separate the two classes?

Computes ~25 cheap per-clip statistics (level, dynamics, silence, spectral roll-off points, energy in
narrow bands near the 8 kHz edge, flatness, ...), then reports
  * the AUC of every single statistic on its own (0.5 = useless, 1.0 = perfect separator), and
  * the cross-validated AUC of a logistic regression and a gradient-boosting model on all of them,
    with folds grouped by song so clips of one song never sit in both training and test folds.
If a handful of such statistics already reach AUC ~0.95+, the classes differ in processing (codec,
resampler, band edge), not only in musical content.

    python -m music_detection.shared.evaluation.shortcut_features --manifest data/sonics_manifest.csv \
        --out runs/sonics_shortcuts
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data.manifest import load_manifest

BANDS_HZ = [(0, 250), (250, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 7000),
            (7000, 7500), (7500, 7800), (7800, 8000)]


def clip_features(path: str) -> dict | None:
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
    except RuntimeError:
        return None
    y = audio.mean(axis=1)
    if y.size < 2048:
        return None
    eps = 1e-10
    rms = float(np.sqrt(np.mean(y ** 2)) + eps)
    peak = float(np.max(np.abs(y)) + eps)
    n_fft, hop = 1024, 256
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop]
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1)) + eps
    spec = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1)) ** 2 + eps
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mean_spec = spec.mean(axis=0)
    cumulative = np.cumsum(mean_spec) / mean_spec.sum()
    total = mean_spec.sum()
    feats = {
        "rms_db": 20 * np.log10(rms),
        "peak_db": 20 * np.log10(peak),
        "crest_db": 20 * np.log10(peak / rms),
        "frame_rms_std_db": float(np.std(20 * np.log10(frame_rms))),
        "silence_ratio": float(np.mean(20 * np.log10(frame_rms) < -50)),
        "silence_ratio_rel": float(np.mean(20 * np.log10(frame_rms / peak) < -60)),  # level-independent
        "clip_ratio": float(np.mean(np.abs(y) > 0.99)),
        "zcr": float(np.mean(np.abs(np.diff(np.sign(y))) > 0)),
        "centroid_hz": float((freqs * mean_spec).sum() / total),
        "flatness": float(np.mean(np.exp(np.mean(np.log(spec), axis=1)) / np.mean(spec, axis=1))),
    }
    for q in (0.85, 0.95, 0.99, 0.999):
        feats[f"rolloff_{q}"] = float(freqs[min(np.searchsorted(cumulative, q), len(freqs) - 1)])
    for lo, hi in BANDS_HZ:
        band = (freqs >= lo) & (freqs < hi)
        feats[f"band_{lo}_{hi}_db"] = float(10 * np.log10(mean_spec[band].sum() / total + eps))
    feats["edge_slope_db"] = feats["band_7500_7800_db"] - feats["band_6000_7000_db"]
    # Clip-boundary and format checks: encoder padding, glitches or length differences at the edges.
    n = y.size
    loud = np.flatnonzero(np.abs(y) > 1e-4)
    edge = int(0.05 * sr)
    feats["n_samples"] = n
    feats["lead_silence_ms"] = (loud[0] if loud.size else n) / sr * 1000
    feats["trail_silence_ms"] = (n - 1 - loud[-1] if loud.size else n) / sr * 1000
    feats["head_rel_db"] = 20 * np.log10((np.sqrt(np.mean(y[:edge] ** 2)) + eps) / rms)
    feats["tail_rel_db"] = 20 * np.log10((np.sqrt(np.mean(y[-edge:] ** 2)) + eps) / rms)
    feats["dc_offset"] = float(np.mean(y))
    feats["exact_zero_ratio"] = float(np.mean(y == 0))
    out = {k: float(v) for k, v in feats.items()}
    out["_log_spectrum"] = 10 * np.log10(mean_spec / total)
    out["_freqs"] = freqs
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Can simple audio statistics separate AI from human clips?")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--per-class", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--drop", nargs="+", default=[], metavar="FEATURE",
                        help="Leave statistics out, e.g. --drop rms_db peak_db silence_ratio (level-free view)")
    args = parser.parse_args()

    frame = load_manifest(args.manifest)
    n = min(args.per_class, int(frame["label"].value_counts().min()))
    frame = frame.groupby("label").sample(n=n, random_state=args.seed).reset_index(drop=True)
    print(f"Computing statistics for {len(frame)} clips...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(clip_features, frame["path"]))
    keep = [i for i, r in enumerate(rows) if r is not None]
    spectra = np.vstack([rows[i].pop("_log_spectrum") for i in keep])
    freqs = rows[keep[0]].pop("_freqs")
    for i in keep:
        rows[i].pop("_freqs", None)
    features = pd.DataFrame([rows[i] for i in keep]).drop(columns=args.drop, errors="ignore")
    if args.drop:
        print(f"Left out: {args.drop}")
    labels = frame["label"].to_numpy()[keep]
    groups = frame["track_id"].to_numpy()[keep]

    single = []
    for name in features.columns:
        auc = roc_auc_score(labels, features[name])
        single.append({"feature": name, "auc": round(max(auc, 1 - auc), 4),
                       "higher_for": "ai" if auc >= 0.5 else "human",
                       "ai_median": round(float(features[name][labels == 1].median()), 4),
                       "human_median": round(float(features[name][labels == 0].median()), 4)})
    single = pd.DataFrame(single).sort_values("auc", ascending=False)

    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "gradient_boosting": HistGradientBoostingClassifier(random_state=args.seed),
    }
    combined = {name: round(float(cross_val_score(model, features, labels, groups=groups, cv=folds,
                                                  scoring="roc_auc").mean()), 4)
                for name, model in models.items()}

    pd.set_option("display.width", 140)
    print("\nSingle statistics (AUC on their own, best first):")
    print(single.head(15).to_string(index=False))
    print(f"\nAll statistics together, 5-fold CV grouped by song: {combined}")
    args.out.mkdir(parents=True, exist_ok=True)
    single.to_csv(args.out / "single_feature_auc.csv", index=False)
    (args.out / "shortcut_summary.json").write_text(json.dumps(
        {"n_clips": int(len(labels)), "combined_cv_auc": combined, "top_single": single.head(10).to_dict("records")},
        indent=2))
    # Average spectrum per class: narrow peaks/notches in the difference point at codec/resampler fingerprints.
    ai_spec, hu_spec = spectra[labels == 1], spectra[labels == 0]
    diff = ai_spec.mean(axis=0) - hu_spec.mean(axis=0)
    t_stat = diff / np.sqrt(ai_spec.var(axis=0) / len(ai_spec) + hu_spec.var(axis=0) / len(hu_spec) + 1e-12)
    pd.DataFrame({"freq_hz": freqs, "ai_mean_db": ai_spec.mean(axis=0), "human_mean_db": hu_spec.mean(axis=0),
                  "diff_db": diff, "t": t_stat}).to_csv(args.out / "mean_spectrum.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(freqs, hu_spec.mean(axis=0), label="human", lw=1)
    axes[0].plot(freqs, ai_spec.mean(axis=0), label="AI", lw=1)
    axes[0].set_ylabel("mean level (dB, rel. total)")
    axes[0].legend()
    axes[1].plot(freqs, diff, lw=1, color="k")
    axes[1].axhline(0, color="grey", lw=0.5)
    axes[1].set_ylabel("AI minus human (dB)")
    axes[1].set_xlabel("frequency (Hz)")
    fig.suptitle("Average spectrum per class (smooth = content differences; narrow spikes = processing fingerprints)")
    fig.tight_layout()
    fig.savefig(args.out / "mean_spectrum.png", dpi=130)
    top = np.argsort(-np.abs(t_stat))[:8]
    print("Largest per-frequency differences (AI minus human):",
          ", ".join(f"{freqs[i]:.0f} Hz {diff[i]:+.2f} dB" for i in sorted(top)))
    print(f"Saved to {args.out}/ (see mean_spectrum.png). Rule of thumb: top single AUC > 0.9 or combined > 0.95 "
          "= processing shortcut.")


if __name__ == "__main__":
    main()
