"""Where does a trained model make its mistakes? Per genre, generator and (humans) release era.

Uses the predictions_test.csv every training run writes, the tuned threshold from metrics.json and the
manifest's metadata. Even accuracy across groups is what a model that learned "AI-ness" should show;
errors piling up in one genre or era point at a confound.

    python -m music_detection.shared.evaluation.breakdown --run runs/sonics_modern --manifest data/sonics_manifest.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def table(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    grouped = frame.groupby(by)
    return pd.DataFrame({
        "clips": grouped.size(),
        "accuracy": grouped["correct"].mean().round(4),
        "mean_ai_prob": grouped["ai_probability"].mean().round(3),
    }).sort_values("accuracy")


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-group error breakdown for a training run.")
    parser.add_argument("--run", required=True, type=Path, help="Run folder with predictions_test.csv and metrics.json")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    preds = pd.read_csv(args.run / f"predictions_{args.split}.csv")
    metrics = json.loads((args.run / "metrics.json").read_text())
    threshold = float(metrics.get("tuned_threshold", metrics.get("threshold", 0.5)))
    manifest = pd.read_csv(args.manifest)
    extra = [c for c in ("genre", "generator", "sonics_label", "year", "segment_start") if c in manifest.columns]
    # Join on a slash-normalised path: Windows runs write predictions with backslashes, manifests use forward slashes.
    preds["_key"] = preds["path"].astype(str).str.replace("\\", "/", regex=False)
    manifest["_key"] = manifest["path"].astype(str).str.replace("\\", "/", regex=False)
    preds = preds.drop(columns=[c for c in extra if c in preds.columns]).merge(
        manifest[["_key", *extra]], on="_key", how="left").drop(columns="_key")
    preds["predicted_ai"] = preds["ai_probability"] >= threshold
    preds["correct"] = preds["predicted_ai"] == preds["label"].astype(bool)
    preds["class"] = preds["label"].map({0: "human", 1: "ai"})
    pd.set_option("display.width", 140)
    print(f"{args.run}: {len(preds)} {args.split} clips, threshold {threshold:.3f}, accuracy {preds['correct'].mean():.4f}")

    for name, part in (("HUMAN clips (accuracy = not flagged)", preds[preds["label"] == 0]),
                       ("AI clips (accuracy = caught)", preds[preds["label"] == 1])):
        print(f"\n=== {name} by genre ===")
        print(table(part, "genre").to_string())
    print("\n=== AI clips by generator ===")
    print(table(preds[preds["label"] == 1], "generator").to_string())
    if "sonics_label" in preds.columns:
        print("\n=== AI clips by SONICS label (half fake = real lyrics) ===")
        print(table(preds[preds["label"] == 1], "sonics_label").to_string())
    if "year" in preds.columns and preds.loc[preds["label"] == 0, "year"].notna().any():
        human = preds[preds["label"] == 0].copy()
        human["era"] = pd.cut(pd.to_numeric(human["year"], errors="coerce"), [0, 1979, 1989, 1999, 2009, 2019, 2100],
                              labels=["<1980", "1980s", "1990s", "2000s", "2010s", "2020s"])
        print("\n=== HUMAN clips by release era ===")
        print(table(human, "era").to_string())
    wrong = preds[~preds["correct"]].sort_values("ai_probability")
    out = args.run / f"errors_{args.split}.csv"
    wrong.to_csv(out, index=False)
    print(f"\n{len(wrong)} misclassified clips listed in {out} (listen to a few!)")


if __name__ == "__main__":
    main()
