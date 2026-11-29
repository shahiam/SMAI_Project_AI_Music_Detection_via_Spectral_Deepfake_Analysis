"""Leakage check for the SONICS manifest: could the test set contain songs the model trained on?

Checks
  * the same clip/song (track_id) or AI prompt in more than one split
  * the same human ARTIST in more than one split (the model could learn a voice)
  * the same human song (artist + normalised title) uploaded under different YouTube IDs, across splits
  * whether the human artist information was available when the split was made

    python -m music_detection.sonics.preprocessing.leakage_check --manifest data/sonics_manifest.csv \
        --real-csv ~/Datasets/SONICS/real_songs.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def normalise_title(value: object) -> str:
    text = str(value).lower()
    text = re.sub(r"[\(\[].*?[\)\]]", " ", text)           # (feat. X), [Remastered], (Live)
    text = re.sub(r"\b(feat|ft|featuring)\b.*$", " ", text)
    return re.sub(r"[^a-z0-9]+", "", text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the SONICS manifest for split leakage.")
    parser.add_argument("--manifest", default="data/sonics_manifest.csv")
    parser.add_argument("--real-csv", type=Path, default=Path.home() / "Datasets" / "SONICS" / "real_songs.csv")
    args = parser.parse_args()

    m = pd.read_csv(args.manifest)
    print(f"{len(m)} clips")
    print("same track_id in more than one split:", int((m.groupby("track_id")["split"].nunique() > 1).sum()))
    ai = m[m["label"] == 1].assign(prompt=lambda f: f["track_id"].str.extract(r"fake_fake_(\d+)_", expand=False))
    print("same AI prompt in more than one split:", int((ai.groupby("prompt")["split"].nunique() > 1).sum()))

    human = m[m["label"] == 0].copy()
    human["youtube_id"] = human["track_id"].str.replace("real_", "", n=1, regex=False)
    real = pd.read_csv(args.real_csv, low_memory=False)
    cols = [c for c in ("youtube_id", "artist", "title") if c in real.columns]
    print("columns available in real_songs.csv:", cols)
    if "artist" not in cols:
        print("No artist column: the split could only keep each song together, not each artist.")
        return
    real["youtube_id"] = real["youtube_id"].astype(str).str.strip()
    human = human.merge(real[cols].drop_duplicates("youtube_id"), on="youtube_id", how="left")
    print(f"human clips with an artist: {100 * human['artist'].notna().mean():.1f}%")

    songs = human.drop_duplicates("track_id").copy()
    songs["artist_key"] = songs["artist"].astype(str).str.strip().str.lower()
    spans = songs.groupby("artist_key")["split"].nunique()
    leaked = spans[spans > 1]
    print(f"artists: {len(spans)}; in more than one split: {len(leaked)} "
          f"({int(songs['artist_key'].isin(leaked.index).sum())} songs)")
    if len(leaked):
        print("  examples:", list(leaked.index[:8]))

    if "title" in cols:
        songs["song_key"] = songs["artist_key"] + "|" + songs["title"].map(normalise_title)
        dup = songs.groupby("song_key").agg(videos=("track_id", "nunique"), splits=("split", "nunique"))
        print(f"same artist+title under different YouTube videos: {int((dup['videos'] > 1).sum())}; "
              f"of those across splits: {int(((dup['videos'] > 1) & (dup['splits'] > 1)).sum())}")
    print("Anything above 0 in the 'more than one split' lines is leakage worth fixing.")


if __name__ == "__main__":
    main()
