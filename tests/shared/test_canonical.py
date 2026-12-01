import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from music_detection.shared.data.canonical import canonical_audio
from music_detection.shared.features.spectral import classical_features, normalise_level, quiet_window_mask

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _tone(path, sr=44100, seconds=6.0, channels=2):
    t = np.arange(int(sr * seconds)) / sr
    y = 0.2 * np.sin(2 * np.pi * 440 * t) + 0.05 * np.random.default_rng(0).standard_normal(t.size)
    sf.write(path, np.stack([y] * channels, axis=1), sr)


@needs_ffmpeg
def test_canonical_audio_is_16k_mono_bandlimited_and_format_independent(tmp_path):
    wav = tmp_path / "x.wav"
    _tone(wav)
    m4a = tmp_path / "x.m4a"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-c:a", "aac", "-b:a", "256k", str(m4a)],
                   check=True)
    a, b = canonical_audio(wav), canonical_audio(m4a)
    assert abs(len(a) / 16000 - 6.0) < 0.05
    assert np.flatnonzero(np.abs(a) > 1e-4)[0] < 160  # no silent gap at the start (< 10 ms)
    spectrum = np.abs(np.fft.rfft(a)) ** 2
    freqs = np.fft.rfftfreq(len(a), 1 / 16000)
    assert 10 * np.log10(spectrum[freqs > 7200].sum() / spectrum.sum()) < -60
    n = min(len(a), len(b))
    corr = np.corrcoef(a[2000:n - 2000], b[2000:n - 2000])[0, 1]
    assert corr > 0.95


def test_level_normalised_features_ignore_gain():
    y = np.random.default_rng(1).standard_normal(16000 * 5).astype(np.float32) * 0.1
    a = classical_features(y, sr=16000, level_normalise=True)
    b = classical_features(y * 0.01, sr=16000, level_normalise=True)
    assert np.allclose(a, b, rtol=1e-3, atol=1e-3)
    assert classical_features(y, sr=16000, drop_mfcc0=True).shape == (40,)
    assert abs(20 * np.log10(np.sqrt(np.mean(normalise_level(y) ** 2))) + 20) < 0.01


def test_quiet_window_mask():
    skip = quiet_window_mask([-60.0, -22.0, -20.0, -45.0])
    assert list(skip) == [True, False, False, True]
    assert not quiet_window_mask([-80.0]).any()  # the loudest window is always kept


@needs_ffmpeg
def test_esoteric_preset_is_48k_and_bandlimited_at_16k(tmp_path):
    from music_detection.shared.data.canonical import load_track

    wav = tmp_path / "x.wav"
    t = np.arange(48000 * 4) / 48000
    y = 0.2 * np.random.default_rng(0).standard_normal(t.size)  # white noise up to 24 kHz
    sf.write(wav, y, 48000)
    a = load_track(wav, 48000, "esoteric")
    assert abs(len(a) / 48000 - 4.0) < 0.05
    spectrum = np.abs(np.fft.rfft(a)) ** 2
    freqs = np.fft.rfftfreq(len(a), 1 / 48000)
    assert 10 * np.log10(spectrum[freqs > 16800].sum() / spectrum.sum()) < -50
    assert 10 * np.log10(spectrum[(freqs > 10000) & (freqs < 15000)].sum() / spectrum.sum()) > -20
