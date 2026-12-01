"""Copy the SONICS human source files (48 kHz YouTube downloads) that the dataset uses into one folder,
so they can be zipped and sent to another machine. Only songs in the SONICS manifest are copied.

    python -m music_detection.esoteric.pack_humans --sonics-manifest data/sonics_manifest.csv \
        --human-dir ~/Datasets/SONICS/real_songs --out ~/Desktop/sonics_human_48k
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from ..sonics.preprocessing.prepare_clips import index_audio


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect the SONICS human source songs used by the dataset.")
    parser.add_argument("--sonics-manifest", default="data/sonics_manifest.csv")
    parser.add_argument("--human-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    sonics = pd.read_csv(args.sonics_manifest)
    stems = sorted(set(sonics.loc[sonics["label"] == 0, "track_id"].astype(str).str.replace(r"^real_", "", regex=True)))
    files = index_audio(args.human_dir.expanduser())
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    copied = missing = 0
    size = 0
    for stem in stems:
        src = files.get(stem)
        if src is None:
            missing += 1
            continue
        dst = out / src.name
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        copied += 1
        size += dst.stat().st_size
    print(f"{copied} human songs in {out} ({size / 1e9:.1f} GB); {missing} not found in {args.human_dir}")
    print("Zip that folder and send it; on the other machine point ESO_HUMAN_DIR at the unzipped folder.")


if __name__ == "__main__":
    main()
