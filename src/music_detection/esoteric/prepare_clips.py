"""Esoteric 48 kHz dataset: Muse (Suno v5) songs as AI vs SONICS human songs as human, both at 48 kHz.

Both sources are 48 kHz originals: Muse = Suno's own MP3 exports (stereo, ~180 kbps), SONICS human = the
YouTube downloads (Opus, stereo, ~97 kbps, 40 s sections). The 16 kHz SONICS clips are NOT used: they
were cut to 6.9 kHz. Every clip of BOTH classes goes through the same chain:

  1. 10 s excerpt, decoded with a 1 s pre-roll (no MP3 seek gap), mono downmix, 48 kHz
  2. LAME MP3 round trip at --mp3-kbps (default 128) - one common final codec on top of Opus / Suno MP3
  3. steep linear-phase low-pass at --lowpass (default 16 kHz): below both sources' own cut-offs, so the
     codecs' different band edges (Opus ~20 kHz, MP3 >16 kHz scale-factor band) cannot be seen
  4. 0.4 s cut from each end (10 s -> 9.2 s = 441,600 samples), -20 dBFS RMS (peaks <= -1 dBFS), 16-bit FLAC

Where clips come from
  human: exactly the positions of the existing SONICS human clips (segment_start in the SONICS manifest), so
         the 48 kHz clips cover the same audio and keep the SONICS split (artist-grouped) and genre.
  Muse:  three clips spread over a 40 s region from 25% into the song (the SONICS AI rule), genre from the
         same AST tagger (make muse-genres), split 80/10/10 by genre with both songs of a prompt together.

Balance: in every split x genre cell, human clips = Muse clips (= the smaller of the two; whole songs are
picked at random). The cell sizes are fixed BEFORE encoding, so only needed clips are encoded, and re-checked
after (a clip that turns out silent is dropped together with one clip of the other class).

    python -m music_detection.esoteric.prepare_clips --profile 100 ...   # check both sources' bandwidth first
    python -m music_detection.esoteric.prepare_clips --sonics-manifest data/sonics_manifest.csv \
        --human-dir ~/Datasets/SONICS/real_songs --muse-root ~/Datasets/Muse --out-dir ~/Datasets/Esoteric/clips
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from ..shared.data.canonical import fir_lowpass
from ..sonics.preprocessing.prepare_clips import (
    assign_splits,
    clip_region,
    clip_starts,
    index_audio,
    probe_duration,
)
from ..sonics.preprocessing.utils import AUDIO_EXTS

SPLITS = ("train", "val", "test")
SEGMENT = 10.0
SECTION_START, SECTION_SECONDS, FRAC_START, FRAC_END = 0.25, 40.0, 0.10, 0.90


# ----------------------------------------------------------------------------- decoding / encoding
def ffmpeg(*args: str, capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
                          capture_output=capture)


def excerpt_args(src: Path, start: float, seconds: float) -> list[str]:
    preroll = min(start, 1.0)
    return ["-ss", f"{start - preroll:.3f}", "-i", str(src), "-ss", f"{preroll:.3f}", "-t", f"{seconds:.3f}"]


def make_clip(job: dict, opts: dict) -> dict:
    """One clip through the common chain; returns status and the leading silence before trimming."""
    dst = Path(job["clip_path"])
    sr = opts["sample_rate"]
    target_len = int(round((SEGMENT - 2 * opts["trim"]) * sr))
    if dst.is_file():
        try:
            if sf.info(str(dst)).frames == target_len:
                return {"status": "ok", "lead_gap_ms": None}
        except RuntimeError:
            pass
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="eso-") as tmp:
        mp3 = str(Path(tmp) / "clip.mp3")
        done = ffmpeg(*excerpt_args(Path(job["source"]), job["start"], SEGMENT), "-af", "aformat=channel_layouts=mono",
                      "-ac", "1", "-ar", str(sr), "-c:a", "libmp3lame", "-b:a", f"{opts['mp3_kbps']}k", mp3)
        if done.returncode != 0 or not Path(mp3).is_file():
            return {"status": "failed", "error": done.stderr.decode(errors="replace").strip()[:160]}
        done = ffmpeg("-i", mp3, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-")
    y = np.frombuffer(done.stdout, dtype=np.float32).astype(np.float64)
    loud = np.flatnonzero(np.abs(y) > 1e-5)
    lead_gap_ms = (loud[0] if loud.size else len(y)) / sr * 1000
    trim = int(round(opts["trim"] * sr))
    if len(y) < trim + target_len:
        return {"status": "short", "lead_gap_ms": lead_gap_ms}
    y = fir_lowpass(y, sr, opts["lowpass"])[trim:trim + target_len]
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms <= 0 or 20 * np.log10(rms) < opts["min_rms_db"]:
        return {"status": "silent", "lead_gap_ms": lead_gap_ms}
    gain = min(10 ** ((opts["target_db"] - 20 * np.log10(rms)) / 20),
               10 ** (opts["peak_ceiling"] / 20) / float(np.max(np.abs(y))))
    part = dst.with_name(dst.stem + ".part.flac")
    sf.write(str(part), y * gain, sr, format="FLAC", subtype="PCM_16")
    part.replace(dst)
    return {"status": "ok", "lead_gap_ms": lead_gap_ms}


# ----------------------------------------------------------------------------- bandwidth profile
def cutoff_hz(path: Path, start: float, sr: int = 48000, seconds: float = 20.0) -> float | None:
    """Highest frequency whose average level is within 60 dB of the 1-4 kHz level (the codec's band edge)."""
    done = ffmpeg(*excerpt_args(path, start, seconds), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-")
    y = np.frombuffer(done.stdout, dtype=np.float32)
    if y.size < 8192:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(y, 4096)[::2048] * np.hanning(4096)
    spec = 10 * np.log10(np.mean(np.abs(np.fft.rfft(frames, axis=1)) ** 2, axis=0) + 1e-20)
    freqs = np.fft.rfftfreq(4096, 1 / sr)
    ref = np.median(spec[(freqs >= 1000) & (freqs <= 4000)])
    above = np.flatnonzero(spec > ref - 60)
    return float(freqs[above[-1]]) if above.size else None


def profile(humans: pd.DataFrame, muse: pd.DataFrame, n: int, workers: int, lowpass: float) -> None:
    def probe(path: Path) -> dict:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                              "stream=codec_name,sample_rate,channels,bit_rate:format=bit_rate", "-of", "json", str(path)],
                             capture_output=True, text=True)
        try:
            info = json.loads(out.stdout)
            stream = info["streams"][0]
            bitrate = stream.get("bit_rate") or info["format"].get("bit_rate")
            return {"codec": stream.get("codec_name"), "sample_rate": int(stream["sample_rate"]),
                    "channels": int(stream["channels"]), "kbps": round(int(bitrate) / 1000) if bitrate else None}
        except (KeyError, IndexError, ValueError):
            return {}

    rows = []
    for name, frame in (("human (SONICS)", humans.drop_duplicates("source")), ("AI (Muse)", muse.drop_duplicates("source"))):
        sample = frame.sample(n=min(n, len(frame)), random_state=0)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            cuts = list(pool.map(lambda r: cutoff_hz(Path(r.source), r.start), sample.itertuples()))
            infos = list(pool.map(lambda r: probe(Path(r.source)), sample.itertuples()))
        info = pd.DataFrame(infos)
        cuts = pd.Series([c for c in cuts if c])
        rows.append(name)
        print(f"\n{name}: {len(sample)} files")
        for col in ("codec", "sample_rate", "channels"):
            if col in info:
                print(f"  {col}: {info[col].value_counts().to_dict()}")
        if "kbps" in info:
            print(f"  bitrate kbps: median {info['kbps'].median()}, range {info['kbps'].min()}-{info['kbps'].max()}")
        print(f"  band edge (-60 dB): median {cuts.median() / 1000:.1f} kHz, 10th percentile "
              f"{cuts.quantile(0.1) / 1000:.1f} kHz, lowest {cuts.min() / 1000:.1f} kHz")
        if cuts.quantile(0.1) < lowpass + 500:
            print(f"  WARNING: >10% of {name} files end below {lowpass / 1000 + 0.5:.1f} kHz; consider a lower --lowpass")
    print(f"\nThe common low-pass is {lowpass / 1000:.1f} kHz. It should sit below the 10th-percentile band edge of "
          f"BOTH classes, so no class's codec edge survives.")


# ----------------------------------------------------------------------------- planning
def human_jobs(manifest: Path, human_dir: Path, out_dir: Path) -> pd.DataFrame:
    sonics = pd.read_csv(manifest)
    human = sonics[sonics["label"] == 0].copy()
    if "segment_start" not in human.columns:
        raise SystemExit("The SONICS manifest has no segment_start column (needed for the human clip positions).")
    files = index_audio(human_dir)
    human["stem"] = human["track_id"].astype(str).str.replace(r"^real_", "", regex=True)
    human["source"] = human["stem"].map(files)
    missing = human["source"].isna().sum()
    if missing:
        print(f"WARNING: {missing} human clips have no source file in {human_dir} and are skipped")
    human = human[human["source"].notna()].copy()
    human["clip_index"] = human["path"].astype(str).str.extract(r"_s(\d+)\.[A-Za-z0-9]+$")[0].fillna("0")
    human["start"] = human["segment_start"].astype(float)
    human["clip_path"] = [str(out_dir / "human" / f"{t}_s{k}.flac") for t, k in zip(human["track_id"], human["clip_index"])]
    human["group"] = human["track_id"]
    human["generator"] = "human"
    human["source_set"] = "sonics_human"
    keep = ["track_id", "group", "split", "genre", "generator", "source", "start", "clip_path", "source_set"]
    keep += [c for c in ("year",) if c in human.columns]
    return human[keep]


def muse_jobs(muse_root: Path, songs_dir: str, out_dir: Path, workers: int, limit: int | None) -> pd.DataFrame:
    tags_path = muse_root / "genre_tags.csv"
    if not tags_path.is_file():
        raise SystemExit(f"{tags_path} not found: run `make muse-genres` first.")
    tags = pd.read_csv(tags_path)
    genre_of = dict(zip(tags["key"].astype(str), tags["genre"].astype(str)))
    songs = sorted(p for p in (muse_root / songs_dir).rglob("*")
                   if p.suffix.lower() in AUDIO_EXTS and not p.name.startswith("._"))
    if limit:
        songs = songs[:limit]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        durations = list(pool.map(probe_duration, songs))
    rows = []
    for path, duration in zip(songs, durations):
        if not duration:
            continue
        region = clip_region(duration, 0.0, False, SECTION_START, SECTION_SECONDS)
        for k, start in enumerate(clip_starts(duration, 0.0, region, 3, SEGMENT, FRAC_START, FRAC_END)):
            key = f"muse_{path.stem}"
            rows.append({"track_id": key, "group": "muse:" + path.stem.rsplit("_", 1)[0],
                         "genre": genre_of.get(key, "untagged"), "generator": "suno-v5", "source": str(path),
                         "start": start, "clip_path": str(out_dir / "muse" / f"{key}_s{k}.flac"),
                         "source_set": "muse"})
    frame = pd.DataFrame(rows)
    return frame[frame["genre"] != "untagged"]


def split_muse(muse: pd.DataFrame, ratios: list[float], seed: int) -> pd.DataFrame:
    songs = muse.drop_duplicates("track_id")[["track_id", "group", "genre", "generator"]].copy()
    songs["label_int"] = 1
    songs["split"] = assign_splits(songs, dict(zip(SPLITS, ratios)), seed).to_numpy()
    return muse.merge(songs[["track_id", "split"]], on="track_id")


def take_songs(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n <= 0 or pool.empty:
        return pool.head(0)
    order = rng.permutation(pool["track_id"].unique())
    return pool.set_index("track_id").loc[order].reset_index().head(n)


def balance(human: pd.DataFrame, muse: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same number of clips of each class in every split x genre cell (whole songs first)."""
    rng = np.random.default_rng(seed)
    picked, report = [], []
    for split in SPLITS:
        genres = sorted(set(human.loc[human["split"] == split, "genre"]) | set(muse.loc[muse["split"] == split, "genre"]))
        for genre in genres:
            h = human[(human["split"] == split) & (human["genre"] == genre)]
            m = muse[(muse["split"] == split) & (muse["genre"] == genre)]
            n = min(len(h), len(m))
            picked += [take_songs(h, n, rng), take_songs(m, n, rng)]
            report.append({"split": split, "genre": genre, "human_available": len(h), "muse_available": len(m),
                           "clips_per_class": n})
    return pd.concat(picked, ignore_index=True), pd.DataFrame(report)


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="48 kHz esoteric dataset: Muse AI vs SONICS human.")
    parser.add_argument("--sonics-manifest", default="data/sonics_manifest.csv")
    parser.add_argument("--human-dir", required=True, type=Path, help="SONICS human downloads (real_songs)")
    parser.add_argument("--muse-root", required=True, type=Path)
    parser.add_argument("--songs-dir", default="suno_en_songs")
    parser.add_argument("--out-dir", required=True, type=Path, help="clips root (outside the repo)")
    parser.add_argument("--manifest-out", type=Path, default=Path("data/esoteric_manifest.csv"))
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--mp3-kbps", type=int, default=128, help="common final codec for both classes")
    parser.add_argument("--lowpass", type=float, default=16000.0, help="common band limit for both classes (Hz)")
    parser.add_argument("--trim", type=float, default=0.4)
    parser.add_argument("--target-db", type=float, default=-20.0)
    parser.add_argument("--peak-ceiling", type=float, default=-1.0)
    parser.add_argument("--min-rms-db", type=float, default=-45.0)
    parser.add_argument("--split-ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-muse", type=int, help="only the first N Muse songs (quick test)")
    parser.add_argument("--profile", type=int, metavar="N", help="only profile N files per class (bandwidth) and stop")
    parser.add_argument("--dry-run", action="store_true", help="plan and print the balance, encode nothing")
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser()
    human = human_jobs(Path(args.sonics_manifest), args.human_dir.expanduser(), out_dir)
    muse = muse_jobs(args.muse_root.expanduser(), args.songs_dir, out_dir, args.workers, args.limit_muse)
    print(f"Available: {len(human)} human clips ({human['track_id'].nunique()} songs), "
          f"{len(muse)} Muse clips ({muse['track_id'].nunique()} songs)", flush=True)
    if args.profile:
        profile(human, muse, args.profile, args.workers, args.lowpass)
        return

    muse = split_muse(muse, args.split_ratios, args.seed)
    planned, report = balance(human, muse, args.seed)
    pd.set_option("display.width", 160)
    print("\nPlanned clips per split and genre (each class):")
    print(report.pivot_table(index="genre", columns="split", values="clips_per_class", aggfunc="sum", fill_value=0)
          .assign(total=lambda t: t.sum(axis=1)).sort_values("total", ascending=False).to_string())
    limited = report.groupby("genre")[["human_available", "muse_available"]].sum()
    limited["limited_by"] = np.where(limited["muse_available"] < limited["human_available"], "Muse", "human")
    print("\nWhich side limits each genre (all splits):")
    print(limited.to_string())
    print(f"\nTotal: {int(report['clips_per_class'].sum())} clips per class "
          f"(human clips unused: {len(human) - int(report['clips_per_class'].sum())}; "
          f"Muse clips unused: {len(muse) - int(report['clips_per_class'].sum())})", flush=True)
    if args.dry_run:
        return

    opts = {"sample_rate": args.sample_rate, "mp3_kbps": args.mp3_kbps, "lowpass": args.lowpass, "trim": args.trim,
            "target_db": args.target_db, "peak_ceiling": args.peak_ceiling, "min_rms_db": args.min_rms_db}
    jobs = planned.to_dict("records")
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(lambda j: make_clip(j, opts), jobs), 1):
            results.append(result)
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} clips", flush=True)
    planned["status"] = [r["status"] for r in results]
    planned["lead_gap_ms"] = [r.get("lead_gap_ms") for r in results]
    print("Clip status by class:", planned.groupby(["source_set", "status"]).size().to_dict())
    gaps = planned.groupby("source_set")["lead_gap_ms"].median()
    print("Median leading silence before trimming (ms):", gaps.round(1).to_dict())

    ok = planned[planned["status"] == "ok"]
    final, _ = balance(ok[ok["source_set"] == "sonics_human"], ok[ok["source_set"] == "muse"], args.seed)
    manifest = pd.DataFrame({
        "path": final["clip_path"].map(lambda p: Path(p).resolve().as_posix()),
        "label": (final["source_set"] == "muse").astype(int),
        "track_id": final["track_id"], "split": final["split"], "genre": final["genre"],
        "generator": final["generator"], "source": final["source_set"], "segment_start": final["start"],
    })
    if "year" in final.columns:
        manifest["year"] = final["year"]
    groups = final.groupby("group")["split"].nunique()
    assert manifest["path"].is_unique, "a clip appears twice"
    assert (manifest.groupby("track_id")["split"].nunique() == 1).all(), "a song spans two splits"
    assert (groups == 1).all(), "a Muse prompt group spans two splits"
    counts = manifest.groupby(["split", "genre", "label"]).size().unstack(fill_value=0)
    assert (counts[0] == counts[1]).all(), "classes are not 1:1 in every split x genre"
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.manifest_out, index=False)
    print(f"\nLeakage and balance checks passed. {args.manifest_out}: {len(manifest)} clips")
    print(manifest.groupby(["split", "label"]).size().unstack(fill_value=0).rename(columns={0: "human", 1: "AI"}))


if __name__ == "__main__":
    main()
