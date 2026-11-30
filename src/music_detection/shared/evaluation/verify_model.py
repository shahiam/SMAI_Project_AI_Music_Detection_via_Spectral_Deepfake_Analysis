"""Check that a model copied from another machine gives the same scores here.

Re-scores a sample of test clips exactly as training did (stored clip, 5 s windows at 0 s and 4.2 s, mean,
no preprocessing) and compares with the run's predictions_test.csv written on the training machine.
Use it after copying models between computers, e.g. when the scikit-learn or PyTorch versions differ.

    python -m music_detection.shared.evaluation.verify_model --model runs/sonics_classical/svm.joblib \
        --predictions runs/sonics_classical/predictions_test.csv --manifest data/sonics_manifest.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.audio import load_segment, native_duration
from ..data.manifest import load_manifest
from ..features.spectral import _pad_audio, window_starts
from ..output.predict import make_scorer


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare this machine's scores with the training machine's.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--predictions", required=True, help="predictions_test.csv from the training run")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()

    scorer = make_scorer(args.model, args.device)
    preds = pd.read_csv(args.predictions)
    preds["name"] = preds["path"].astype(str).str.replace("\\\\", "/", regex=True).str.split("/").str[-1]
    manifest = load_manifest(args.manifest)
    manifest["name"] = manifest["path"].map(lambda p: Path(p).name)
    joined = manifest.merge(preds[["name", "ai_probability"]], on="name").sample(
        n=min(args.n, len(preds)), random_state=0)
    window = scorer.window_duration
    here = []
    for path in joined["path"]:
        windows = [_pad_audio(load_segment(path, scorer.sample_rate, s, window), int(window * scorer.sample_rate))
                   for s in window_starts(native_duration(path), window, window)]
        here.append(float(np.mean(scorer.window_probabilities(windows))))
    diff = np.abs(np.asarray(here) - joined["ai_probability"].to_numpy())
    print(f"{args.model}: {len(diff)} clips, max |difference| {diff.max():.5f}, mean {diff.mean():.5f}")
    print("MATCH - safe to use on this machine." if diff.max() < 0.01 else
          "MISMATCH - scores differ from the training machine; do not use this copy (see the versions).")


if __name__ == "__main__":
    main()
