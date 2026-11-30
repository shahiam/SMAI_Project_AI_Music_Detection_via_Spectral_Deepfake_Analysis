"""Remove the clip-edge and encoder-edge fingerprints from existing SONICS clips, in place.

Why (found by shortcut_features):
  * Every AI clip started with ~60 ms of exact digital silence. prepare_clips seeked straight to the
    clip start inside the AI MP3, and the MP3 decoder outputs silence for the first frame after a seek
    (its bit reservoir is missing). Human clips were cut from Opus first, so they start with music.
    "Silence at the start" alone separated the classes perfectly (AUC 1.0).
  * The AI MP3s (SONICS's encoder) and our human MP3 step (LAME) shape the ~7.2 kHz cutoff slightly
    differently: AI clips have a narrow +6 dB bump at ~7.25 kHz.

What it does to EVERY clip (both classes, identically):
  1. a steep linear-phase low-pass (default 6.9 kHz; both classes have almost nothing above 7.2 kHz anyway),
  2. trims 0.4 s from each end (10 s -> 9.2 s), which removes the silent gap and filter edge effects
     (0.25 s was not enough: 3 clips start with up to 319 ms of silence),
  3. re-levels to -20 dBFS RMS (peak ceiling -1 dBFS) and rewrites the FLAC as 16-bit.

Safe to re-run: clips that already have the trimmed length are skipped. Works on Windows and macOS.

    python -m music_detection.sonics.preprocessing.trim_clips --manifest data/sonics_manifest.csv --dry-run
    python -m music_detection.sonics.preprocessing.trim_clips --manifest data/sonics_manifest.csv

Afterwards delete runs/sonics_modern/window_cache and retrain (cached spectrograms are stale).
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import firwin, oaconvolve

FILTER_TAPS = 255  # odd -> symmetric FIR, zero delay with mode="same"


def leading_gap(y: np.ndarray, sr: int) -> float:
    loud = np.flatnonzero(np.abs(y) > 1e-5)
    return (loud[0] if loud.size else len(y)) / sr * 1000


def process(path: str, opts: dict) -> dict:
    try:
        y, sr = sf.read(path, dtype="float64", always_2d=False)
    except Exception as exc:  # unreadable file
        return {"status": "failed", "error": str(exc)[:120]}
    if y.ndim > 1:
        y = y.mean(axis=1)
    trim = int(round(opts["trim"] * sr))
    expected = int(round(opts["clip_seconds"] * sr))
    target_len = expected - 2 * trim
    if len(y) == target_len:
        return {"status": "already_trimmed", "lead_gap_ms": leading_gap(y, sr)}
    if len(y) < trim + target_len:  # slightly short clips (a few human sections end <20 ms early) are fine
        return {"status": "unexpected_length", "lead_gap_ms": leading_gap(y, sr), "samples": len(y)}
    gap_ms = leading_gap(y, sr)
    if opts["lowpass"]:
        taps = firwin(FILTER_TAPS, opts["lowpass"], fs=sr, window=("kaiser", 8.0))
        y = oaconvolve(y, taps, mode="same")
    y = y[trim:trim + target_len]
    rms = float(np.sqrt(np.mean(y ** 2)))
    peak = float(np.max(np.abs(y)))
    if rms <= 0 or peak <= 0:
        return {"status": "silent", "lead_gap_ms": gap_ms}
    gain = 10 ** ((opts["target"] - 20 * np.log10(rms)) / 20)
    gain = min(gain, 10 ** (opts["ceiling"] / 20) / peak)  # never push peaks above the ceiling
    y = y * gain
    status = "gap_remains" if gap_ms > opts["trim"] * 1000 - FILTER_TAPS / sr * 500 else "trimmed"
    if opts["dry_run"]:
        return {"status": "would_" + status, "lead_gap_ms": gap_ms}
    src = Path(path)
    tmp = src.with_name(src.stem + ".trim" + src.suffix)
    sf.write(tmp, y, sr, format="FLAC", subtype="PCM_16")
    os.replace(tmp, src)
    return {"status": status, "lead_gap_ms": gap_ms, "level_db": 20 * np.log10(np.sqrt(np.mean(y ** 2))),
            "gain_db": 20 * np.log10(gain)}


def _work(item: tuple[str, dict]) -> dict:
    return process(*item)


def main() -> None:
    parser = argparse.ArgumentParser(description="Trim clip edges, low-pass and re-level SONICS clips in place.")
    parser.add_argument("--manifest", default="data/sonics_manifest.csv")
    parser.add_argument("--trim", type=float, default=0.40, help="seconds removed from EACH end")
    parser.add_argument("--clip-seconds", type=float, default=10.0, help="length of untrimmed clips")
    parser.add_argument("--lowpass", type=float, default=6900.0, help="Hz; 0 disables the low-pass")
    parser.add_argument("--target", type=float, default=-20.0, help="RMS level in dBFS")
    parser.add_argument("--peak-ceiling", type=float, default=-1.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="Only measure and report, change nothing")
    parser.add_argument("--report", type=Path, default=Path("data/sonics_trim_report.csv"))
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    paths = manifest["path"].tolist()
    opts = {"trim": args.trim, "clip_seconds": args.clip_seconds, "lowpass": args.lowpass,
            "target": args.target, "ceiling": args.peak_ceiling}

    def run(dry_run: bool) -> list[dict]:
        items = [(p, {**opts, "dry_run": dry_run}) for p in paths]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            return list(pool.map(_work, items, chunksize=64))

    print(f"Checking {len(paths)} clips with {args.workers} workers...", flush=True)
    results = run(dry_run=True)
    gaps = [r for r in results if r["status"] == "would_gap_remains"]
    if gaps:
        longest = max(r["lead_gap_ms"] for r in gaps)
        suggestion = np.ceil((longest + 50) / 50) * 0.05
        print(f"{len(gaps)} clips have a leading silent gap of up to {longest:.0f} ms, longer than --trim. "
              f"Nothing was changed. Rerun with --trim {suggestion:.2f}.")
        if not args.dry_run:
            raise SystemExit(1)
    if not args.dry_run:
        print("Check passed. Trimming...", flush=True)
        results = run(dry_run=False)
    report = pd.DataFrame(results)
    report.insert(0, "path", paths)
    report.insert(1, "label", manifest["label"].map({0: "human", 1: "ai"}))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.report, index=False)
    print("Leading digital silence before trimming (ms), by class:")
    print(report.groupby("label")["lead_gap_ms"].describe(percentiles=[0.5, 0.95, 0.999]).round(1))
    print("Outcome by class:", report.groupby(["label", "status"]).size().to_dict())
    print(f"Report: {args.report}")
    if not args.dry_run:
        print("Done. Delete runs/sonics_modern/window_cache before retraining (cached spectrograms are stale).")


if __name__ == "__main__":
    main()
