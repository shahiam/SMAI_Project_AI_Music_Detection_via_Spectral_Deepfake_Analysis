"""Loophole / robustness test for a trained model: score the same test clips after controlled changes.

If a model is near-perfect because of a processing fingerprint instead of musical cues, its accuracy
collapses under changes that should not matter musically. Conditions (all outputs 16 kHz mono FLAC):

  original                no change (reproduces the reported test result on the sample)
  ai_through_human_codec  ONLY the AI clips get the exact MP3 step the human clips got (16 kHz, ~37 kbps
                          ABR, ffmpeg/LAME). If AI recall drops sharply, the model was detecting the SONICS
                          encoder/resampler fingerprint, not AI music.
  both_mp3_24k            both classes re-encoded with a new, harsher MP3
  both_opus_32k           both classes through Opus 32 kbps
  both_lowpass_6k/_4k     both classes band-limited further (steep resampling filter)
  both_minus_10db         both classes 10 dB quieter (loudness reliance; matters mostly for the SVM)
  human_double_mp3        ONLY human clips get one more identical MP3 pass. If humans start being called AI,
                          the model keys on "how much compression", not on AI music.
  both_trim_edges         first and last 0.5 s removed from every clip (clip-boundary / encoder-padding cues)
  both_highpass_2k        everything below 2 kHz removed (is it all in the high band?)
  both_pitch_up_1st       pitch raised by one semitone, same length (musically harmless)
  both_noise_35db         faint white noise added (~35 dB below the music)
  both_reversed           audio played backwards: keeps spectral texture, destroys musical structure
                          (high accuracy here = the model uses texture/artefacts, not musical content)

Cross-dataset: point --manifest at another dataset's manifest with --conditions original.

    python -m music_detection.shared.evaluation.robustness --manifest data/sonics_manifest.csv \
        --model runs/sonics_modern/resnet18.pt --model-type modern --out runs/sonics_modern/robustness
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..data.manifest import load_manifest

CONDITIONS = {
    "original": None,
    "ai_through_human_codec": ("ai", "mp3_abr"),
    "both_mp3_24k": ("both", "mp3_24"),
    "both_opus_32k": ("both", "opus_32"),
    "both_lowpass_6k": ("both", "band_12000"),
    "both_lowpass_4k": ("both", "band_8000"),
    "both_minus_10db": ("both", "gain_-10"),
    "human_double_mp3": ("human", "mp3_abr"),
    "both_trim_edges": ("both", "trim"),
    "both_highpass_2k": ("both", "highpass_2000"),
    "both_pitch_up_1st": ("both", "pitch_1.059463"),
    "both_noise_35db": ("both", "noise_0.003"),
    "both_reversed": ("both", "reverse"),
}


def _ffmpeg(*args: str) -> bool:
    result = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
                            capture_output=True, text=True)
    return result.returncode == 0


def transform(src: Path, dst: Path, chain: str, sample_rate: int, human_bitrate: int) -> bool:
    if dst.is_file() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Fixed FLAC block size: newer ffmpeg rejects a variable first frame (e.g. after -ss or areverse).
    out = ["-ac", "1", "-ar", str(sample_rate), "-c:a", "flac", "-frame_size", "4096", str(dst)]
    if chain in ("mp3_abr", "mp3_24", "opus_32"):
        tmp = dst.with_name(dst.stem + (".tmp.opus" if chain == "opus_32" else ".tmp.mp3"))
        if chain == "mp3_abr":
            enc = ["-ac", "1", "-ar", str(sample_rate), "-c:a", "libmp3lame", "-b:a", f"{human_bitrate}k", "-abr", "1"]
        elif chain == "mp3_24":
            enc = ["-ac", "1", "-ar", str(sample_rate), "-c:a", "libmp3lame", "-b:a", "24k"]
        else:
            enc = ["-ac", "1", "-c:a", "libopus", "-b:a", "32k"]
        ok = _ffmpeg("-i", str(src), *enc, str(tmp)) and _ffmpeg("-i", str(tmp), *out)
        tmp.unlink(missing_ok=True)
        return ok
    if chain.startswith("band_"):
        rate = chain.split("_")[1]
        return _ffmpeg("-i", str(src), "-af", f"aresample={rate},aresample={sample_rate}", *out)
    if chain.startswith("gain_"):
        return _ffmpeg("-i", str(src), "-af", f"volume={chain.split('_')[1]}dB", *out)
    if chain == "trim":
        return _ffmpeg("-ss", "0.5", "-t", "9.0", "-i", str(src), *out)
    if chain.startswith("highpass_"):
        f = chain.split("_")[1]
        return _ffmpeg("-i", str(src), "-af", f"highpass=f={f},highpass=f={f}", *out)
    if chain.startswith("pitch_"):
        factor = float(chain.split("_")[1])
        return _ffmpeg("-i", str(src), "-af",
                       f"asetrate={int(round(sample_rate * factor))},aresample={sample_rate},atempo={1 / factor:.6f}", *out)
    if chain.startswith("noise_"):
        amp = chain.split("_")[1]
        return _ffmpeg("-i", str(src), "-af", f"aeval=val(0)+{amp}*(random(0)*2-1):c=same", *out)
    if chain == "reverse":
        return _ffmpeg("-i", str(src), "-af", "areverse", *out)
    raise ValueError(chain)


def score(paths: list[str], model: str, model_type: str) -> tuple[np.ndarray, float]:
    from ..output.predict import predict_classical_files, predict_modern_files

    predict = predict_modern_files if model_type == "modern" else predict_classical_files
    frame = predict(model, paths, window_duration=5.0, hop_duration=5.0, aggregation="mean",
                    threshold=None, detailed=True)
    return frame["ai_probability"].to_numpy(dtype=float), float(frame["threshold"].iloc[0])


def summarise(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = probs >= threshold
    return {
        "auc": round(float(roc_auc_score(labels, probs)), 4),
        "accuracy": round(float((pred == labels.astype(bool)).mean()), 4),
        "ai_recall": round(float(pred[labels == 1].mean()), 4),
        "human_correct": round(float((~pred[labels == 0]).mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score test clips under controlled changes to find loopholes.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True, help="resnet18.pt or svm.joblib / random_forest.joblib")
    parser.add_argument("--model-type", choices=["modern", "classical"], default="modern")
    parser.add_argument("--split", default="test")
    parser.add_argument("--per-class", type=int, default=500, help="Clips per class to test (0 = all)")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--out", required=True, type=Path, help="Folder for results and transformed clips")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--human-codec-bitrate", type=int, default=37, help="kbps of the human MP3 step")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--keep-clips", action="store_true", help="Keep the transformed clips afterwards")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")
    frame = load_manifest(args.manifest)
    frame = frame[frame["split"] == args.split]
    if args.per_class:
        n = min(args.per_class, int(frame["label"].value_counts().min()))
        frame = frame.groupby("label").sample(n=n, random_state=args.seed)
    frame = frame.reset_index(drop=True)
    labels = frame["label"].to_numpy()
    print(f"{len(frame)} {args.split} clips ({int((labels == 1).sum())} AI, {int((labels == 0).sum())} human)", flush=True)

    clip_dir = args.out / "clips"
    results, per_clip = {}, {"path": frame["path"], "label": labels}
    for name in args.conditions:
        spec = CONDITIONS[name]
        paths = list(frame["path"])
        if spec is not None:
            which, chain = spec
            jobs = []
            for i, (path, label) in enumerate(zip(frame["path"], labels)):
                if which == "both" or (which == "ai" and label == 1) or (which == "human" and label == 0):
                    dst = clip_dir / name / f"{i:05d}_{Path(path).stem}.flac"
                    paths[i] = str(dst)
                    jobs.append((Path(path), dst))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                ok = list(pool.map(lambda j: transform(j[0], j[1], chain, args.sample_rate,
                                                       args.human_codec_bitrate), jobs))
            if not all(ok):
                print(f"  {name}: {ok.count(False)} clips failed to transform", flush=True)
        probs, threshold = score(paths, args.model, args.model_type)
        results[name] = summarise(labels, probs, threshold)
        per_clip[name] = probs
        delta = "" if name == "original" or "original" not in results else \
            f"  (AUC change {results[name]['auc'] - results['original']['auc']:+.4f})"
        print(f"{name:24s} {results[name]}{delta}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "robustness.json").write_text(json.dumps(
        {"model": args.model, "threshold": threshold, "n_clips": len(frame), "results": results}, indent=2))
    pd.DataFrame(per_clip).to_csv(args.out / "robustness_per_clip.csv", index=False)
    if not args.keep_clips:
        shutil.rmtree(clip_dir, ignore_errors=True)
    print(f"\nSaved {args.out / 'robustness.json'}")
    print("Read it like this: 'original' should match the reported test result. A big drop in ai_recall under "
          "'ai_through_human_codec' means the model keys on the SONICS processing fingerprint. Large drops under "
          "the 'both_*' conditions mean the model is fragile to codec/bandwidth/loudness changes.")


if __name__ == "__main__":
    main()
