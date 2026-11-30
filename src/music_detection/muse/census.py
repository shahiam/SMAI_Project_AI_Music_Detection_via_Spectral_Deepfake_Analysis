"""How many Muse (Suno v5) clips do we have per genre, and can we keep human:AI at 1:1 in every genre?

Reads the genre tags written by tag_genres for the Muse songs (same AST tagger and buckets as SONICS), the
song lengths (ffprobe) and the current SONICS manifest, and prints per genre:

  * SONICS human clips and SONICS AI clips (the current dataset, 1:1 per genre)
  * Muse songs, Muse prompt groups (two songs per song_id) and Muse clips (3 x 9.2 s per song, as SONICS)
  * scenario "mix": keep every human clip and 1:1 per genre, with a share s of the AI side coming from Muse
    (the rest from SONICS AI). Shows how many Muse clips each genre needs and whether we have them.
  * scenario "parallel": Muse is the only AI source; per genre min(human, Muse) clips of each class.

    python -m music_detection.muse.census --muse-root ~/Datasets/Muse --manifest data/sonics_manifest.csv
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ..sonics.preprocessing.prepare_clips import probe_duration
from ..sonics.preprocessing.utils import AUDIO_EXTS
from .evaluate_sonics_models import clip_starts


def main() -> None:
    parser = argparse.ArgumentParser(description="Muse clips per genre vs SONICS humans; 1:1 balancing scenarios.")
    parser.add_argument("--muse-root", required=True, type=Path)
    parser.add_argument("--songs-dir", default="suno_en_songs")
    parser.add_argument("--tags", type=Path, help="Muse genre tags (default <muse-root>/genre_tags.csv)")
    parser.add_argument("--manifest", default="data/sonics_manifest.csv")
    parser.add_argument("--shares", nargs="+", type=float, default=[0.25, 0.33, 0.5],
                        help="Fractions of the AI side that would come from Muse in the 'mix' scenario")
    parser.add_argument("--out", type=Path, default=Path("runs/muse_census"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    root = args.muse_root.expanduser()
    files = sorted(p for p in (root / args.songs_dir).rglob("*")
                   if p.suffix.lower() in AUDIO_EXTS and not p.name.startswith("._"))
    tags_path = args.tags or root / "genre_tags.csv"
    if not tags_path.is_file():
        raise SystemExit(f"{tags_path} not found: run `make muse-genres` first.")
    tags = pd.read_csv(tags_path)
    tags["stem"] = tags["key"].astype(str).str.replace(r"^muse_", "", regex=True)
    print(f"{len(files)} Muse audio files; {len(tags)} tagged", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        durations = list(pool.map(lambda p: probe_duration(p) or 0.0, files))
    songs = pd.DataFrame({"stem": [p.stem for p in files], "duration_s": durations})
    songs["clips"] = songs["duration_s"].map(lambda d: len(clip_starts(d)))
    # Muse names: suno_en_<song>_<track>.mp3 -> two tracks of one prompt share a group.
    songs["group"] = songs["stem"].str.replace(r"_\d+$", "", regex=True)
    songs = songs.merge(tags[["stem", "genre"]], on="stem", how="left")
    songs["genre"] = songs["genre"].fillna("untagged")

    manifest = pd.read_csv(args.manifest)
    human = manifest[manifest["label"] == 0].groupby("genre").size().rename("sonics_human_clips")
    sonics_ai = manifest[manifest["label"] == 1].groupby("genre").size().rename("sonics_ai_clips")
    muse = songs.groupby("genre").agg(muse_songs=("stem", "size"), muse_groups=("group", "nunique"),
                                      muse_clips=("clips", "sum"))
    table = pd.concat([human, sonics_ai, muse], axis=1).fillna(0).astype(int)
    table = table.sort_values("sonics_human_clips", ascending=False)
    for share in args.shares:
        need = (table["sonics_human_clips"] * share).round().astype(int)
        table[f"mix{int(share * 100)}_muse_needed"] = need
        table[f"mix{int(share * 100)}_short"] = (need - table["muse_clips"]).clip(lower=0)
    table["parallel_clips_per_class"] = table[["sonics_human_clips", "muse_clips"]].min(axis=1)

    totals = table.sum(numeric_only=True)
    pd.set_option("display.width", 200)
    print("\nPer genre (clips are 9.2 s; SONICS columns are the current dataset):")
    print(table.to_string())
    print("\nTotals:")
    print(totals.to_string())
    print(f"\nMuse song length: median {songs['duration_s'].median():.0f} s, "
          f"{(songs['clips'] < 3).sum()} songs give fewer than 3 clips; "
          f"{songs['group'].nunique()} prompt groups for {len(songs)} songs")
    for share in args.shares:
        short = int(table[f"mix{int(share * 100)}_short"].sum())
        need = int(table[f"mix{int(share * 100)}_muse_needed"].sum())
        print(f"mix {share:.0%} Muse: needs {need} Muse clips; short by {short} "
              + ("(enough Muse)" if short == 0 else "in the genres listed above -> download more or lower the share"))
    print(f"parallel (Muse-only AI): {int(totals['parallel_clips_per_class'])} clips per class at 1:1 per genre")

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "genre_table.csv")
    songs.to_csv(args.out / "muse_songs.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps({k: int(v) for k, v in totals.items()}, indent=2))
    print(f"\nSaved to {args.out}/ (genre_table.csv, muse_songs.csv)")


if __name__ == "__main__":
    main()
