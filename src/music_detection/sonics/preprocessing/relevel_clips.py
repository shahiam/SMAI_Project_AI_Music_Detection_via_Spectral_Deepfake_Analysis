"""Re-level existing SONICS clips so every stored clip really sits at the target RMS level.

Why: clips built before the fix measured the loudness of human (stereo) clips on a different
stereo-to-mono mixdown than the one that was stored, leaving human clips ~2.6 dB louder than AI
clips - a loudness shortcut. This measures each STORED clip and applies the missing gain. FLAC is
lossless, so nothing else about the audio changes. Safe to re-run: clips already at the target
are skipped.

    python -m music_detection.sonics.preprocessing.relevel_clips --manifest data/sonics_manifest.csv --dry-run
    python -m music_detection.sonics.preprocessing.relevel_clips --manifest data/sonics_manifest.csv

After re-levelling, delete old spectrogram caches (runs/sonics_modern/window_cache) and retrain.
"""
from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .prepare_clips import parse_volumedetect


def measure(path: str) -> tuple[float | None, float | None]:
    result = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-v", "info", "-i", path,
                             "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True)
    return parse_volumedetect(result.stderr)


def relevel(path: str, target: float, ceiling: float, tolerance: float, dry_run: bool) -> dict:
    mean, peak = measure(path)
    if mean is None or peak is None:
        return {"status": "failed", "level_db": None, "gain_db": None}
    if abs(mean - target) <= tolerance:
        return {"status": "ok", "level_db": mean, "gain_db": 0.0}
    gain = target - mean
    if peak + gain > ceiling:  # never push peaks above the ceiling
        gain = ceiling - peak
    if abs(gain) < 0.01 or dry_run:
        return {"status": "would_fix" if dry_run and abs(gain) >= 0.01 else "limited", "level_db": mean, "gain_db": gain}
    src = Path(path)
    tmp = src.with_name(src.stem + ".relevel" + src.suffix)
    result = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", path,
                             "-af", f"volume={gain:.2f}dB", "-ac", "1", "-c:a", "flac", str(tmp)],
                            capture_output=True, text=True)
    if result.returncode != 0 or not tmp.is_file():
        tmp.unlink(missing_ok=True)
        return {"status": "failed", "level_db": mean, "gain_db": None}
    tmp.replace(src)
    return {"status": "fixed", "level_db": mean, "gain_db": gain}


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-level stored SONICS clips to the target RMS.")
    parser.add_argument("--manifest", default="data/sonics_manifest.csv")
    parser.add_argument("--target", type=float, default=-20.0, help="RMS level in dBFS (same as prepare_clips)")
    parser.add_argument("--peak-ceiling", type=float, default=-1.0)
    parser.add_argument("--tolerance", type=float, default=0.2, help="dB; clips this close to target are left alone")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="Only measure and report, change nothing")
    parser.add_argument("--report", type=Path, default=Path("data/sonics_relevel_report.csv"))
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    paths = manifest["path"].tolist()
    print(f"{'Measuring' if args.dry_run else 'Re-levelling'} {len(paths)} clips with {args.workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda p: relevel(p, args.target, args.peak_ceiling, args.tolerance, args.dry_run), paths))
    report = pd.DataFrame(results)
    report.insert(0, "path", paths)
    report.insert(1, "label", manifest["label"].map({0: "human", 1: "ai"}))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.report, index=False)
    print("Stored level before (dBFS), by class:")
    print(report.groupby("label")["level_db"].describe(percentiles=[0.05, 0.5, 0.95]).round(2)[["count", "5%", "50%", "95%"]])
    print("Outcome by class:", report.groupby(["label", "status"]).size().to_dict())
    print(f"Report: {args.report}")
    if not args.dry_run:
        print("Done. Delete runs/sonics_modern/window_cache before retraining (cached spectrograms are stale).")


if __name__ == "__main__":
    main()
