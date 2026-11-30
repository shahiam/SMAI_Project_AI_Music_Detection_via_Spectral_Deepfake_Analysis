"""Which of its 42 (or 40) features does a trained SVM actually rely on? Permutation importance on test windows.

Each feature (and each feature group) is shuffled across windows, breaking its link to the label; the drop
in window-level ROC-AUC is that feature's importance. A large drop for MFCC 0 (log energy) means the
model leans on loudness-like information; large drops for the centroid or low MFCCs mean it uses the
overall spectral tilt ("brightness").

    python -m music_detection.shared.evaluation.feature_importance --manifest data/sonics_manifest.csv \
        --model runs/sonics_classical/svm.joblib --out runs/importance_svm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..data.manifest import load_manifest
from ..evaluation.track_level import build_window_index
from ..features.spectral import classical_feature_names
from ..output.predict import ClassicalScorer
from ..training.classical import _window_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Permutation importance of a trained classical model's features.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    scorer = ClassicalScorer(args.model)
    frame = load_manifest(args.manifest)
    frame = frame[frame["split"] == args.split]
    n = min(args.per_class, int(frame["label"].value_counts().min()))
    frame = frame.groupby("label").sample(n=n, random_state=args.seed).reset_index(drop=True)
    windows = build_window_index(frame, scorer.window_duration, scorer.window_duration)
    x = _window_features(windows, scorer.sample_rate, scorer.window_duration, args.jobs, **scorer.options)
    y = frame["label"].to_numpy()[windows["clip"].to_numpy()]
    names = classical_feature_names(scorer.options["drop_mfcc0"])
    base = roc_auc_score(y, scorer.model.predict_proba(x)[:, 1])
    rng = np.random.default_rng(args.seed)

    def drop_when_shuffled(columns: list[int]) -> float:
        drops = []
        for _ in range(args.repeats):
            shuffled = x.copy()
            order = rng.permutation(len(x))
            shuffled[:, columns] = x[order][:, columns]
            drops.append(base - roc_auc_score(y, scorer.model.predict_proba(shuffled)[:, 1]))
        return float(np.mean(drops))

    single = pd.DataFrame([{"feature": name, "auc_drop": drop_when_shuffled([i])} for i, name in enumerate(names)])
    single = single.sort_values("auc_drop", ascending=False)
    groups = {
        "mfcc0 (log energy)": [i for i, nm in enumerate(names) if nm.startswith("mfcc0_")],
        "mfcc1-4 (spectral tilt)": [i for i, nm in enumerate(names) if nm.split("_")[0] in {f"mfcc{k}" for k in range(1, 5)}],
        "mfcc5-12": [i for i, nm in enumerate(names) if nm.split("_")[0] in {f"mfcc{k}" for k in range(5, 13)}],
        "mfcc13-19 (fine envelope)": [i for i, nm in enumerate(names) if nm.split("_")[0] in {f"mfcc{k}" for k in range(13, 20)}],
        "all means": [i for i, nm in enumerate(names) if nm.endswith("_mean")],
        "all stds (variation over time)": [i for i, nm in enumerate(names) if nm.endswith("_std")],
        "centroid": [i for i, nm in enumerate(names) if nm.startswith("centroid")],
    }
    grouped = pd.DataFrame([{"group": g, "features": len(c), "auc_drop": drop_when_shuffled(c)}
                            for g, c in groups.items() if c]).sort_values("auc_drop", ascending=False)
    args.out.mkdir(parents=True, exist_ok=True)
    single.to_csv(args.out / "feature_importance.csv", index=False)
    grouped.to_csv(args.out / "group_importance.csv", index=False)
    (args.out / "importance.json").write_text(json.dumps(
        {"model": args.model, "window_auc": base, "options": scorer.options, "windows": int(len(x)),
         "top_features": single.head(10).to_dict("records"), "groups": grouped.to_dict("records")}, indent=2))
    print(f"{args.model}: window-level AUC {base:.4f} on {len(x)} {args.split} windows, options {scorer.options}")
    print("\nFeature groups (AUC drop when shuffled):")
    print(grouped.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nTop single features:")
    print(single.head(12).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
