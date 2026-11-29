"""Point a SONICS manifest at the folder where the clips live on THIS machine.

The manifest written by prepare_clips stores absolute paths from the machine that built the clips
(e.g. /Users/<name>/Datasets/SONICS/clips/real/x.flac). After copying the clips folder elsewhere,
rewrite the paths once:

    python -m music_detection.sonics.preprocessing.relocate_manifest \
        --manifest D:/SONICS/clips/sonics_manifest.csv --clips-dir D:/SONICS/clips

The result goes to data/sonics_manifest.csv (the default every sonics-* command uses).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def relocate(paths: pd.Series, clips_dir: Path) -> pd.Series:
    """Replace everything up to and including '/clips/' with clips_dir; prefix bare relative paths."""
    prefix = clips_dir.resolve().as_posix().rstrip("/") + "/"
    text = paths.astype(str).str.replace("\\", "/", regex=False)
    has_clips = text.str.contains("/clips/", regex=False)
    relocated = text.str.replace(r"^.*/clips/", prefix, regex=True)
    return relocated.where(has_clips, prefix + text.str.lstrip("/"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Rewrite SONICS manifest paths for this machine.")
    parser.add_argument("--manifest", required=True, type=Path, help="Manifest copied with the clips")
    parser.add_argument("--clips-dir", required=True, type=Path, help="Folder that contains fake/ and real/")
    parser.add_argument("--out", type=Path, default=Path("data/sonics_manifest.csv"))
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    manifest["path"] = relocate(manifest["path"], args.clips_dir)
    missing = int((~manifest["path"].map(lambda p: Path(p).is_file())).sum())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out, index=False)
    print(f"{len(manifest)} rows -> {args.out}; example: {manifest['path'].iloc[0]}")
    print("All clip files found." if missing == 0 else
          f"WARNING: {missing} clip files not found under {args.clips_dir} - check the folder.")


if __name__ == "__main__":
    main()
