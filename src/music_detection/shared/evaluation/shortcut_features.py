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
    return {k: float(v) for k, v in feats.items()}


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
    print(f"Saved to {args.out}/. Rule of thumb: top single AUC > 0.9 or combined > 0.95 = processing shortcut.")


if __name__ == "__main__":
    main()
