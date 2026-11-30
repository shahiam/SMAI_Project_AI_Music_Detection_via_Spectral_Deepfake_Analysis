"""Tag every SONICS song (AI and human) with a genre using ONE audio classifier.

real_songs.csv has no genre column, and AI genres are free-text prompts, so metadata cannot give
both classes comparable genre labels. Instead a pretrained AudioSet tagger (AST) listens to a
10 s excerpt of every song, taken from the middle of the region the training clips come from.
Its music-genre outputs are mapped to the coarse buckets used for balancing. One model, one
taxonomy, both classes, based on what the audio sounds like (which is what the detector sees).

Output: <root>/genre_tags.csv (resumable; re-run to tag newly downloaded songs). `audit` and
`prepare_clips` pick it up automatically.

    python -m music_detection.sonics.preprocessing.tag_genres --root ~/Datasets/SONICS

Requirements: torch, transformers, ffmpeg/ffprobe. The first run downloads the model (~350 MB).
"""
from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from .prepare_clips import TAGS_FILE, clip_region, probe_duration
from .utils import AUDIO_EXTS

DEFAULT_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
SAMPLE_RATE = 16_000
FIELDS = ["key", "class", "file", "genre", "genre_score", "top_label", "top_label_score",
          "second_genre", "second_score", "music_prob"]

# AudioSet "Music genre" classes -> coarse buckets (same bucket names as utils.COARSE_GENRES).
AUDIOSET_GENRES = {
    "Pop music": "pop",
    "Hip hop music": "hiphop",
    "Rock music": "rock", "Punk rock": "rock", "Grunge": "rock", "Progressive rock": "rock",
    "Rock and roll": "rock", "Psychedelic rock": "rock", "Independent music": "rock",
    "Heavy metal": "metal",
    "Rhythm and blues": "rnb_soul", "Soul music": "rnb_soul", "Funk": "rnb_soul", "Gospel music": "rnb_soul",
    "Country": "country_folk", "Bluegrass": "country_folk", "Folk music": "country_folk",
    "Jazz": "jazz_blues", "Swing music": "jazz_blues", "Blues": "jazz_blues",
    "Classical music": "classical", "Opera": "classical",
    "Electronic music": "electronic", "House music": "electronic", "Techno": "electronic",
    "Dubstep": "electronic", "Drum and bass": "electronic", "Electronica": "electronic",
    "Electronic dance music": "electronic", "Ambient music": "electronic", "Trance music": "electronic",
    "Disco": "electronic",
    "Music of Latin America": "latin_reggae", "Salsa music": "latin_reggae", "Flamenco": "latin_reggae",
    "Reggae": "latin_reggae", "Ska": "latin_reggae", "Afrobeat": "latin_reggae", "Music of Africa": "latin_reggae",
    "Christian music": "other", "New-age music": "other", "Vocal music": "other", "A capella": "other",
    "Music for children": "other", "Middle Eastern music": "other", "Music of Asia": "other",
    "Carnatic music": "other", "Music of Bollywood": "other", "Traditional music": "other",
}


def summarise_genres(label_probs: dict[str, float], min_confidence: float = 0.05) -> dict:
    """Pick the coarse genre with the highest (max over its AudioSet labels) probability."""
    buckets: dict[str, float] = {}
    for label, prob in label_probs.items():
        bucket = AUDIOSET_GENRES.get(label)
        if bucket is not None and prob > buckets.get(bucket, -1.0):
            buckets[bucket] = prob
    ranked = sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_score = max(
        ((label, prob) for label, prob in label_probs.items() if label in AUDIOSET_GENRES),
        key=lambda kv: kv[1], default=("", 0.0),
    )
    if not ranked or ranked[0][1] < min_confidence:
        genre, score = "uncertain", (ranked[0][1] if ranked else 0.0)
    else:
        genre, score = ranked[0]
    second = ranked[1] if len(ranked) > 1 else ("", 0.0)
    return {
        "genre": genre, "genre_score": round(score, 4),
        "top_label": top_label, "top_label_score": round(top_score, 4),
        "second_genre": second[0], "second_score": round(second[1], 4),
    }


def list_songs(root: Path, songs_dir: Path | None = None, cls: str = "ai", prefix: str = "") -> list[dict]:
    """Every audio file on disk, keyed exactly like prepare_clips keys (fake_<stem>, real_<youtube id>).

    With songs_dir (e.g. the Muse folder), every audio file in that folder is listed as class ``cls``
    with keys ``prefix + stem`` instead."""
    if songs_dir is not None:
        return [{"key": prefix + path.stem, "class": cls, "path": path} for path in sorted(songs_dir.rglob("*"))
                if path.suffix.lower() in AUDIO_EXTS and not path.name.startswith("._")]
    songs = []
    for cls, folder, prefix in (("ai", root / "fake_songs", "fake_"), ("human", root / "real_songs", "real_")):
        if folder.is_dir():
            for path in sorted(folder.rglob("*")):
                if path.suffix.lower() in AUDIO_EXTS and not path.name.startswith("._"):
                    songs.append({"key": prefix + path.stem, "class": cls, "path": path})
    return songs


def load_excerpt(path: Path, cls: str, args: argparse.Namespace) -> np.ndarray | None:
    duration = probe_duration(path)
    if not duration:
        return None
    is_section = cls == "human" and duration <= 1.5 * args.section_seconds
    lo, hi = clip_region(duration, 0.0, is_section, args.section_start, args.section_seconds)
    start = max(0.0, (lo + hi) / 2 - args.excerpt_seconds / 2)
    command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.2f}", "-t", f"{args.excerpt_seconds:.2f}",
               "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    audio = np.frombuffer(subprocess.run(command, capture_output=True).stdout, dtype=np.float32)
    return audio if audio.size >= SAMPLE_RATE else None


def pick_device(name: str):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tag SONICS songs with genres using one audio classifier.")
    parser.add_argument("--root", type=Path, default=Path.home() / "Datasets" / "SONICS")
    parser.add_argument("--out", type=Path, help=f"Output CSV (default <root>/{TAGS_FILE})")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6, help="Threads decoding audio excerpts")
    parser.add_argument("--excerpt-seconds", type=float, default=10.0)
    parser.add_argument("--section-start", type=float, default=0.25, help="Must match prepare_clips")
    parser.add_argument("--section-seconds", type=float, default=40.0, help="Must match prepare_clips")
    parser.add_argument("--min-confidence", type=float, default=0.05, help="Below this the genre is 'uncertain'")
    parser.add_argument("--limit", type=int, help="Only tag this many new songs (quick test)")
    parser.add_argument("--songs-dir", type=Path, help="Tag every audio file in this folder instead (e.g. Muse)")
    parser.add_argument("--class-name", default="ai", choices=["ai", "human"], help="Class of --songs-dir files")
    parser.add_argument("--key-prefix", default="", help="Key prefix for --songs-dir files, e.g. muse_")
    args = parser.parse_args()

    import torch
    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    out = args.out or args.root / TAGS_FILE
    done = set(pd.read_csv(out)["key"]) if out.is_file() else set()
    songs = list_songs(args.root, args.songs_dir, args.class_name, args.key_prefix)
    todo = [song for song in songs if song["key"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(done)} songs already tagged, {len(todo)} to tag -> {out}", flush=True)
    if not todo:
        return

    device = pick_device(args.device)
    extractor = AutoFeatureExtractor.from_pretrained(args.model)
    model = ASTForAudioClassification.from_pretrained(args.model).to(device).eval()
    id2label = {int(i): name for i, name in model.config.id2label.items()}
    genre_ids = [i for i, name in id2label.items() if name in AUDIOSET_GENRES]
    if not genre_ids:
        raise SystemExit(f"{args.model} has none of the AudioSet genre labels.")
    missing = sorted(set(AUDIOSET_GENRES) - {id2label[i] for i in genre_ids})
    print(f"Model on {device}; using {len(genre_ids)} genre labels" + (f"; not in model: {missing}" if missing else ""))
    music_id = next((i for i, name in id2label.items() if name == "Music"), None)

    batches = [todo[i: i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    new_file = not out.is_file()
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, out.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        submit = lambda batch: [pool.submit(load_excerpt, s["path"], s["class"], args) for s in batch]  # noqa: E731
        pending = submit(batches[0])
        tagged = 0
        for index, batch in enumerate(batches):
            audios = [future.result() for future in pending]
            if index + 1 < len(batches):
                pending = submit(batches[index + 1])  # decode the next batch while the model runs
            rows = [{"key": s["key"], "class": s["class"], "file": s["path"].name, "genre": "unreadable"}
                    for s, audio in zip(batch, audios) if audio is None]
            ready = [(s, audio) for s, audio in zip(batch, audios) if audio is not None]
            if ready:
                inputs = extractor([audio for _, audio in ready], sampling_rate=SAMPLE_RATE, return_tensors="pt")
                with torch.no_grad():
                    logits = model(**{k: v.to(device) for k, v in inputs.items()}).logits
                probs = torch.sigmoid(logits).float().cpu().numpy()
                for (song, _), p in zip(ready, probs):
                    summary = summarise_genres({id2label[i]: float(p[i]) for i in genre_ids}, args.min_confidence)
                    rows.append({"key": song["key"], "class": song["class"], "file": song["path"].name, **summary,
                                 "music_prob": round(float(p[music_id]), 4) if music_id is not None else ""})
            writer.writerows(rows)
            handle.flush()
            tagged += len(batch)
            if (index + 1) % 20 == 0 or index + 1 == len(batches):
                rate = tagged / max(time.perf_counter() - started, 1e-6)
                print(f"{tagged}/{len(todo)} songs, {rate:.1f}/s, ~{(len(todo) - tagged) / max(rate, 1e-6) / 60:.0f} min left",
                      flush=True)

    tags = pd.read_csv(out)
    print("\nGenre x class (all tagged songs):")
    print(pd.crosstab(tags["genre"], tags["class"], margins=True))


if __name__ == "__main__":
    main()
