"""Score the Muse (Suno v5) songs with the models trained on SONICS (Suno v2-v3.5 + Udio).

Every Muse song is AI, so the main number is the share caught (AI recall). To also get an AUC, the SONICS
human TEST clips are scored the same way and used as the negatives.

Every file goes through the canonical SONICS preprocessing first (mono, 16 kHz, 37 kbps MP3 round trip,
6.9 kHz low-pass), exactly as the dashboard does. Two views are reported:

  clips  - like the SONICS dataset: three 9.2 s clips taken from 25% into the song, each scored like a test
           clip (two 5 s windows, mean). Each Muse clip is one sample; directly comparable with the SONICS
           test set, and the AUC uses these clips against SONICS human test clips.
  tracks - like the dashboard: the whole song in 5 s windows, quiet windows skipped, mean over windows.

    python -m music_detection.muse.evaluate_sonics_models --muse-root ~/Datasets/Muse \
        --models cnn=runs/sonics_modern/resnet18.pt svm=runs/sonics_classical/svm.joblib \
        --human-manifest data/sonics_manifest.csv --out runs/muse_eval

Outputs (in --out): per_clip.csv, per_track.csv, summary.json, muse_formats.csv, probability_hist.png.
Resumable per song: rerun the same command after Ctrl-C.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..shared.data.canonical import canonical_audio
from ..shared.data.manifest import load_manifest
from ..shared.output.predict import make_scorer, score_track
from ..sonics.preprocessing.utils import coarse_genre

SR = 16000
CLIP_SECONDS = 9.2


def read_metadata(root: Path) -> pd.DataFrame:
    """Muse metadata (.jsonl) joined by file name; empty frame if none is found."""
    frames = []
    for path in sorted(root.glob("*.jsonl")):
        try:
            frames.append(pd.read_json(path, lines=True))
        except ValueError:
            continue
    if not frames:
        return pd.DataFrame()
    meta = pd.concat(frames, ignore_index=True)
    path_col = next((c for c in ("audio_path", "path", "audio") if c in meta.columns), None)
    if path_col is None:
        return pd.DataFrame()
    meta["file"] = meta[path_col].astype(str).str.replace("\\\\", "/", regex=True).str.split("/").str[-1]
    return meta.drop_duplicates("file")


def probe(path: str) -> dict:
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                             "stream=codec_name,sample_rate,channels,bit_rate:format=duration,bit_rate",
                             "-of", "json", path], capture_output=True, text=True)
    try:
        info = json.loads(result.stdout)
        stream, fmt = info["streams"][0], info["format"]
        bitrate = stream.get("bit_rate") or fmt.get("bit_rate")
        return {"codec": stream.get("codec_name"), "sample_rate": int(stream.get("sample_rate", 0)),
                "channels": int(stream.get("channels", 0)), "duration_s": float(fmt.get("duration", 0)),
                "bitrate_kbps": round(int(bitrate) / 1000) if bitrate else None}
    except (KeyError, IndexError, ValueError):
        return {}


def clip_starts(duration: float, count: int = 3) -> list[float]:
    """Three consecutive 9.2 s clips from 25% into the song (earlier if the song is short)."""
    need = count * CLIP_SECONDS
    if duration < CLIP_SECONDS:
        return []
    start = min(0.25 * duration, max(0.0, duration - need))
    return [start + i * CLIP_SECONDS for i in range(count) if start + (i + 1) * CLIP_SECONDS <= duration + 1e-6]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Muse (Suno v5) songs with the SONICS models.")
    parser.add_argument("--muse-root", required=True, type=Path, help="folder with suno_en_songs/ and the .jsonl")
    parser.add_argument("--songs-dir", default="suno_en_songs")
    parser.add_argument("--models", nargs="+", required=True, metavar="NAME=PATH")
    parser.add_argument("--human-manifest", help="SONICS manifest; its human TEST clips become the negatives")
    parser.add_argument("--limit", type=int, default=1000, help="Muse songs to score (random sample; 0 = all)")
    parser.add_argument("--modes", nargs="+", choices=["clips", "tracks"], default=["clips", "tracks"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6, help="parallel ffmpeg decodes (scoring is single-threaded)")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], help="CNN device (default: cuda, else mps, else cpu)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    songs_dir = args.muse_root.expanduser() / args.songs_dir
    files = sorted(p for p in songs_dir.glob("*") if p.suffix.lower() in {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus"})
    if not files:
        raise SystemExit(f"No audio files found in {songs_dir}")
    rng = np.random.default_rng(args.seed)
    if args.limit and len(files) > args.limit:
        files = [files[i] for i in sorted(rng.choice(len(files), size=args.limit, replace=False))]
    meta = read_metadata(args.muse_root.expanduser())
    print(f"{len(files)} Muse songs from {songs_dir}; metadata rows: {len(meta)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    # Format profile of a sample (needed for planning the 48 kHz esoteric model).
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        formats = pd.DataFrame(list(pool.map(lambda p: {"file": p.name, **probe(str(p))}, files[:200])))
    formats.to_csv(args.out / "muse_formats.csv", index=False)
    print("Muse file formats (first 200 sampled songs):")
    for col in ("codec", "sample_rate", "channels"):
        if col in formats:
            print(f"  {col}: {formats[col].value_counts().to_dict()}")
    if "bitrate_kbps" in formats and "duration_s" in formats:
        print(f"  bitrate kbps: median {formats['bitrate_kbps'].median()}, "
              f"range {formats['bitrate_kbps'].min()}-{formats['bitrate_kbps'].max()}; "
              f"duration s: median {formats['duration_s'].median():.0f}, "
              f"range {formats['duration_s'].min():.0f}-{formats['duration_s'].max():.0f}", flush=True)

    model_paths = dict(item.split("=", 1) for item in args.models)
    missing = {n: p for n, p in model_paths.items() if not Path(p).is_file()}
    for name, path in missing.items():
        print(f"Skipping model '{name}': {path} not found", flush=True)
    model_paths = {n: p for n, p in model_paths.items() if n not in missing}
    if not model_paths:
        raise SystemExit("None of the --models files exist (copy them from the machine that trained them).")
    scorers = {name: make_scorer(path, args.device) for name, path in model_paths.items()}
    thresholds = {name: s.threshold for name, s in scorers.items()}

    def score_audio(audio: np.ndarray, source: str, item: str, extra: dict) -> tuple[list[dict], list[dict]]:
        clip_rows, track_rows = [], []
        duration = len(audio) / SR
        if "clips" in args.modes:
            for index, start in enumerate(clip_starts(duration) if source == "muse" else [0.0]):
                segment = audio[int(start * SR):int((start + CLIP_SECONDS) * SR)] if source == "muse" else audio
                for name, scorer in scorers.items():
                    p, _ = score_track(scorer, segment, skip_quiet_db=None)
                    clip_rows.append({"source": source, "item": item, "clip": index, "model": name,
                                      "probability": p, **extra})
        if "tracks" in args.modes and source == "muse":
            for name, scorer in scorers.items():
                p, segments = score_track(scorer, audio, skip_quiet_db=20.0)
                skipped = sum(s["skipped"] for s in segments)
                track_rows.append({"source": source, "item": item, "model": name, "probability": p,
                                   "windows": len(segments) - skipped, "skipped_windows": skipped,
                                   "duration_s": round(duration, 1), **extra})
        return clip_rows, track_rows

    clip_path, track_path = args.out / "per_clip.csv", args.out / "per_track.csv"
    clips = pd.read_csv(clip_path) if clip_path.is_file() else pd.DataFrame()
    tracks = pd.read_csv(track_path) if track_path.is_file() else pd.DataFrame()
    done = set(clips["item"]) if not clips.empty else set()

    jobs: list[tuple[str, str, dict]] = []
    meta_by_file = meta.set_index("file") if not meta.empty else None
    for path in files:
        if path.name in done:
            continue
        extra = {"genre": "unknown", "song_id": path.stem}
        if meta_by_file is not None and path.name in meta_by_file.index:
            row = meta_by_file.loc[path.name]
            extra["genre"] = coarse_genre(row.get("style"))
            extra["song_id"] = str(row.get("song_id", path.stem))
        jobs.append(("muse", str(path), extra))
    if args.human_manifest:
        humans = load_manifest(args.human_manifest)
        humans = humans[(humans["label"] == 0) & (humans["split"] == "test")]
        n = min(len(humans), max(len(files) * 3, 1))  # about as many human clips as Muse clips
        humans = humans.sample(n=n, random_state=args.seed)
        for row in humans.itertuples():
            if Path(row.path).name not in done:
                jobs.append(("sonics_human", row.path, {"genre": getattr(row, "genre", "unknown"),
                                                         "song_id": row.track_id}))
    print(f"Scoring {len(jobs)} files ({sum(j[0] == 'muse' for j in jobs)} Muse songs, "
          f"{sum(j[0] != 'muse' for j in jobs)} SONICS human test clips) with {list(scorers)}...", flush=True)

    def decode(job):
        source, path, extra = job
        try:
            return job, canonical_audio(path, SR), None
        except Exception as exc:  # unreadable file
            return job, None, f"{Path(path).name}: {exc}"

    # ffmpeg decoding runs in parallel threads; the models score in this (main) thread only, because
    # PyTorch on Apple-silicon (MPS) and some BLAS builds crash when several threads use them at once.
    batch = max(20, args.workers * 4)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(jobs), batch):
            new_clips, new_tracks, errors = [], [], []
            for (source, path, extra), audio, err in pool.map(decode, jobs[start:start + batch]):
                if err:
                    errors.append(err)
                    continue
                c, t = score_audio(audio, source, Path(path).name, extra)
                new_clips += c
                new_tracks += t
            clips = pd.concat([clips, pd.DataFrame(new_clips)], ignore_index=True)
            tracks = pd.concat([tracks, pd.DataFrame(new_tracks)], ignore_index=True)
            clips.to_csv(clip_path, index=False)
            tracks.to_csv(track_path, index=False)
            print(f"  {min(start + batch, len(jobs))}/{len(jobs)} files" + (f" ({len(errors)} unreadable: {errors[0]})" if errors else ""),
                  flush=True)

    summary: dict = {"muse_songs": int(len(files)), "thresholds": thresholds, "models": model_paths}
    print("\n=== Results ===")
    for name in scorers:
        cut = thresholds[name]
        result = {"threshold": cut}
        mc = clips[(clips["model"] == name) & (clips["source"] == "muse")] if not clips.empty else pd.DataFrame()
        if len(mc):
            result["clips"] = {"n": int(len(mc)), "ai_recall": float((mc["probability"] >= cut).mean()),
                               "ai_recall_at_0_5": float((mc["probability"] >= 0.5).mean()),
                               "median_probability": float(mc["probability"].median())}
            hc = clips[(clips["model"] == name) & (clips["source"] == "sonics_human")]
            if len(hc):
                y = np.r_[np.ones(len(mc)), np.zeros(len(hc))]
                p = np.r_[mc["probability"].to_numpy(), hc["probability"].to_numpy()]
                result["clips"]["auc_vs_sonics_human_test"] = float(roc_auc_score(y, p))
                result["clips"]["sonics_human_correct"] = float((hc["probability"] < cut).mean())
            result["clips"]["by_genre"] = {g: round(float((part["probability"] >= cut).mean()), 4)
                                           for g, part in mc.groupby("genre") if len(part) >= 20}
        mt = tracks[tracks["model"] == name] if not tracks.empty else pd.DataFrame()
        if len(mt):
            result["tracks"] = {"n": int(len(mt)), "ai_recall": float((mt["probability"] >= cut).mean()),
                                "ai_recall_at_0_5": float((mt["probability"] >= 0.5).mean()),
                                "median_probability": float(mt["probability"].median()),
                                "mean_skipped_windows": float(mt["skipped_windows"].mean())}
        summary[name] = result
        line = f"{name:12s} threshold {cut:.3f}"
        if "clips" in result:
            c = result["clips"]
            line += f" | clips: caught {c['ai_recall'] * 100:.1f}% (at 0.5: {c['ai_recall_at_0_5'] * 100:.1f}%)"
            if "auc_vs_sonics_human_test" in c:
                line += f", AUC vs SONICS humans {c['auc_vs_sonics_human_test']:.4f}, humans correct {c['sonics_human_correct'] * 100:.1f}%"
        if "tracks" in result:
            t = result["tracks"]
            line += f" | full tracks: caught {t['ai_recall'] * 100:.1f}% (at 0.5: {t['ai_recall_at_0_5'] * 100:.1f}%)"
        print(line)
        if result.get("clips", {}).get("by_genre"):
            print(f"{'':12s} caught per genre (clips): {result['clips']['by_genre']}")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(scorers), figsize=(5 * len(scorers), 3.4), squeeze=False)
    for ax, name in zip(axes[0], scorers):
        for source, colour in (("muse", "#d1495b"), ("sonics_human", "#2e86ab")):
            part = clips[(clips["model"] == name) & (clips["source"] == source)] if not clips.empty else []
            if len(part):
                ax.hist(part["probability"], bins=40, range=(0, 1), alpha=0.6, color=colour,
                        label="Muse (Suno v5) clips" if source == "muse" else "SONICS human test clips")
        ax.axvline(thresholds[name], color="k", ls="--", lw=1)
        ax.set_title(f"{name}: AI probability")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out / "probability_hist.png", dpi=120)
    print(f"\nSaved to {args.out}/ (summary.json, per_clip.csv, per_track.csv, probability_hist.png)")


if __name__ == "__main__":
    main()
