"""Canonical SONICS format: bring ANY audio file into the exact form the SONICS training clips have.

Every SONICS training clip went through: mono downmix -> 16 kHz -> ~37 kbps MP3 -> steep 6.9 kHz
low-pass (see sonics/preprocessing/prepare_clips.py and trim_clips.py). A model trained on that never
saw content above 6.9 kHz or audio without 37 kbps MP3 artefacts, so a raw WAV/FLAC/M4A upload is
out of distribution. ``canonical_audio`` applies the same chain to any input, so the file format,
bitrate and sample rate of an upload no longer matter.

Steps (identical to the human training clips):
  1. decode anything ffmpeg can read (wav, flac, mp3, m4a/aac, opus, ogg, webm, mp4 audio, ...)
  2. mono downmix with the same filter as prepare_clips (aformat=channel_layouts=mono)
  3. resample to 16 kHz
  4. encode as LAME MP3 37 kbps ABR and decode again. The WHOLE track is encoded through a real file
     (not a pipe), so the LAME header is written and the decoder removes the encoder delay: no silent
     gap at the start (the gap that was a shortcut before).
  5. the same linear-phase 6.9 kHz low-pass as trim_clips (255-tap Kaiser FIR, zero delay)

Loudness is NOT changed here: every model normalises the level of each 5 s window itself (or is
level-invariant), so the gain of an upload cannot matter.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import firwin, oaconvolve

SAMPLE_RATE = 16_000
MP3_KBPS = 37
LOWPASS_HZ = 6_900.0
FILTER_TAPS = 255  # odd -> symmetric FIR, zero delay with mode="same"

# Preprocessing presets: (sample rate, MP3 kbps, low-pass Hz). "sonics" = the 16 kHz SONICS clip format;
# "esoteric" = the 48 kHz format of the esoteric model's clips (esoteric/prepare_clips.py), same chain.
PRESETS = {
    "sonics": (SAMPLE_RATE, MP3_KBPS, LOWPASS_HZ),
    "esoteric": (48_000, 128, 15_000.0),  # 15 kHz: clips rebuilt with --lowpass 15000 (Soham, 1 Dec)
}


def fir_lowpass(y: np.ndarray, sr: int, cutoff: float = LOWPASS_HZ) -> np.ndarray:
    """Steep linear-phase low-pass used for the SONICS clips (shared with trim_clips)."""
    if not cutoff or cutoff >= sr / 2:
        return y
    taps = firwin(FILTER_TAPS, cutoff, fs=sr, window=("kaiser", 8.0))
    return oaconvolve(y, taps, mode="same")


def _require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH; it is needed to canonicalise audio "
                           "(Windows: winget install Gyan.FFmpeg, then open a new terminal)")


def _run(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True)


def canonical_audio(path: str | Path, sample_rate: int = SAMPLE_RATE, mp3_kbps: int | None = MP3_KBPS,
                    lowpass_hz: float | None = LOWPASS_HZ) -> np.ndarray:
    """Decode ``path`` and return mono float32 audio in the canonical SONICS format."""
    _require_ffmpeg()
    base = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    mono = ["-af", "aformat=channel_layouts=mono", "-ac", "1", "-ar", str(sample_rate)]
    with tempfile.TemporaryDirectory(prefix="canon-") as tmp:
        source = str(path)
        if mp3_kbps:
            mp3 = str(Path(tmp) / "canon.mp3")
            done = _run(base + ["-i", source, *mono, "-c:a", "libmp3lame", "-b:a", f"{mp3_kbps}k", "-abr", "1", mp3])
            if done.returncode != 0 or not Path(mp3).is_file():
                raise RuntimeError(f"ffmpeg could not read {Path(path).name}: "
                                   f"{done.stderr.decode(errors='replace').strip()[:200]}")
            source, decode = mp3, ["-ac", "1", "-ar", str(sample_rate)]
        else:
            decode = mono
        done = _run(base + ["-i", source, *decode, "-f", "f32le", "-"])
        if done.returncode != 0:
            raise RuntimeError(f"ffmpeg could not decode {Path(path).name}: "
                               f"{done.stderr.decode(errors='replace').strip()[:200]}")
    audio = np.frombuffer(done.stdout, dtype=np.float32).astype(np.float64)
    if lowpass_hz:
        audio = fir_lowpass(audio, sample_rate, lowpass_hz)
    return audio.astype(np.float32)


def canonicalise_file(src: str | Path, dst: str | Path, sample_rate: int = SAMPLE_RATE) -> Path:
    """Write the canonical version of ``src`` as 16-bit mono FLAC (used by the stress test)."""
    import soundfile as sf

    audio = canonical_audio(src, sample_rate)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.999:  # FLAC is integer: scale down instead of clipping (models are level-invariant)
        audio = audio * (0.999 / peak)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, audio, sample_rate, format="FLAC", subtype="PCM_16")
    return dst


def load_track(path: str | Path, sample_rate: int, preprocess: str = "none") -> np.ndarray:
    """Load a whole track for inference. 'sonics' / 'esoteric' apply that preset's canonical chain."""
    if preprocess in PRESETS:
        rate, kbps, lowpass = PRESETS[preprocess]
        if rate != sample_rate:
            raise ValueError(f"preprocess '{preprocess}' produces {rate} Hz but the model expects {sample_rate} Hz")
        return canonical_audio(path, rate, kbps, lowpass)
    if preprocess != "none":
        raise ValueError(f"unknown preprocess '{preprocess}' (use {sorted(PRESETS)} or 'none')")
    from .audio import load_full_audio

    audio, _ = load_full_audio(path, sample_rate)
    return np.asarray(audio, dtype=np.float32)
