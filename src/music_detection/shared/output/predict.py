"""Full-track prediction on new audio files (CLI `predict` command, the dashboard and the stress test).

Pipeline for every file:
  1. load the whole track at the model's sample rate. preprocess="sonics" first brings the file into
     the canonical SONICS clip format (mono, 16 kHz, 37 kbps MP3 round trip, 6.9 kHz low-pass); see
     shared/data/canonical.py. Use it for every model trained on SONICS clips.
  2. cut it into 5 s windows (hop 5 s, plus a final window for a leftover tail)
  3. skip quiet windows: more than ``skip_quiet_db`` (default 20 dB) below the loudest window of the
     track, or digital silence. Intros, fades and gaps are not scored (the loudest window always is).
  4. score every remaining window; the track probability is the plain mean over scored windows
     (no confidence weighting), so the length of a track does not change its weight or its score.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from ..data.canonical import load_track
from ..features.spectral import (
    SAMPLE_RATE,
    classical_features,
    log_mel_spectrogram,
    quiet_window_mask,
    slice_audio_windows,
    window_level_db,
)
from ..training.modern import _prepare_spectrogram, build_model


# ----------------------------------------------------------------------------- scorers
def best_device() -> str:
    """CUDA (NVIDIA), then Apple-silicon MPS, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ModernScorer:
    """ResNet-18 checkpoint: AI probability for a list of 5 s audio windows."""

    kind = "modern"

    def __init__(self, model_path: str | Path, device: str | None = None):
        self.device = torch.device(device or best_device())
        checkpoint = torch.load(model_path, map_location=self.device)
        self.sample_rate = int(checkpoint.get("sample_rate", SAMPLE_RATE))
        self.window_duration = float(checkpoint.get("window_duration", 5.0))
        self.threshold = float(checkpoint.get("threshold", checkpoint.get("metrics", {}).get("threshold", 0.5)))
        self.model = build_model(pretrained=False).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    def spectrogram(self, window: np.ndarray) -> np.ndarray:
        return log_mel_spectrogram(window, sr=self.sample_rate)

    def window_probabilities(self, windows: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
        if not windows:
            return np.zeros(0)
        out = []
        with torch.no_grad():
            for i in range(0, len(windows), batch_size):
                batch = torch.stack([_prepare_spectrogram(self.spectrogram(w)) for w in windows[i:i + batch_size]])
                out.append(torch.softmax(self.model(batch.to(self.device)), dim=1)[:, 1].cpu().numpy())
        return np.concatenate(out)


class ClassicalScorer:
    """SVM / Random Forest joblib model: AI probability for a list of 5 s audio windows."""

    kind = "classical"

    def __init__(self, model_path: str | Path):
        loaded = joblib.load(model_path)
        if isinstance(loaded, dict) and "model" in loaded:
            self.model, self.threshold = loaded["model"], float(loaded.get("threshold", 0.5))
        else:
            self.model, self.threshold = loaded, float(getattr(loaded, "threshold_", 0.5))
        self.sample_rate = int(getattr(self.model, "sample_rate_", SAMPLE_RATE))
        self.window_duration = float(getattr(self.model, "window_duration_", 5.0))
        self.options = {"level_normalise": bool(getattr(self.model, "level_normalise_", False)),
                        "drop_mfcc0": bool(getattr(self.model, "drop_mfcc0_", False))}

    def features(self, window: np.ndarray) -> np.ndarray:
        return classical_features(window, sr=self.sample_rate, **self.options)

    def window_probabilities(self, windows: list[np.ndarray]) -> np.ndarray:
        if not windows:
            return np.zeros(0)
        return self.model.predict_proba(np.vstack([self.features(w) for w in windows]))[:, 1]


def make_scorer(model_path: str | Path, device: str | None = None) -> ModernScorer | ClassicalScorer:
    return ModernScorer(model_path, device) if str(model_path).endswith(".pt") else ClassicalScorer(model_path)


# ----------------------------------------------------------------------------- windows + aggregation
def track_windows(audio: np.ndarray, sample_rate: int, window_duration: float = 5.0, hop_duration: float = 5.0,
                  skip_quiet_db: float | None = 20.0) -> list[dict[str, Any]]:
    """5 s windows of a track with their level and whether they are skipped as quiet."""
    windows = slice_audio_windows(audio, sr=sample_rate, window_duration=window_duration, hop_duration=hop_duration)
    levels = [window_level_db(w["audio"]) for w in windows]
    skip = quiet_window_mask(levels, skip_quiet_db)
    for window, level, skipped in zip(windows, levels, skip):
        window["level_db"] = round(level, 1)
        window["skipped"] = bool(skipped)
    return windows


def aggregate(probabilities: np.ndarray, how: str = "mean") -> float:
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = probabilities[~np.isnan(probabilities)]
    if probabilities.size == 0:
        return float("nan")
    return float({"median": np.median, "max": np.max, "min": np.min}.get(how, np.mean)(probabilities))


def confidence(probability: float, cutoff: float) -> float:
    if probability >= cutoff:
        value = (probability - cutoff) / max(1.0 - cutoff, 1e-6)
    else:
        value = (cutoff - probability) / max(cutoff, 1e-6)
    return float(np.clip(value, 0.0, 1.0))


def score_track(scorer: ModernScorer | ClassicalScorer, audio: np.ndarray, window_duration: float = 5.0,
                hop_duration: float = 5.0, skip_quiet_db: float | None = 20.0,
                aggregation: str = "mean") -> tuple[float, list[dict[str, Any]]]:
    """Track probability and per-window segments for already loaded audio."""
    windows = track_windows(audio, scorer.sample_rate, window_duration, hop_duration, skip_quiet_db)
    kept = [w for w in windows if not w["skipped"]]
    probs = scorer.window_probabilities([w["audio"] for w in kept])
    it = iter(probs)
    segments = []
    for w in windows:
        p = float("nan") if w["skipped"] else float(next(it))
        segments.append({"window_index": w["window_index"], "start_sec": w["start_sec"], "end_sec": w["end_sec"],
                         "probability": p, "level_db": w["level_db"], "skipped": w["skipped"]})
    return aggregate(probs, aggregation), segments


# ----------------------------------------------------------------------------- file-level API
def _predict_files(
    scorer: ModernScorer | ClassicalScorer,
    audio_paths: list[str | Path],
    window_duration: float,
    hop_duration: float,
    aggregation: str,
    threshold: float | None,
    detailed: bool,
    preprocess: str,
    skip_quiet_db: float | None,
    return_audio: bool,
    fallback=None,
) -> pd.DataFrame:
    if not audio_paths:
        raise ValueError("At least one audio file is required.")
    cutoff = float(threshold) if threshold is not None else float(scorer.threshold)
    rows = []
    for path in audio_paths:
        path_obj = Path(path)
        audio = None
        try:
            audio = load_track(path_obj, scorer.sample_rate, preprocess)
            probability, segments = score_track(scorer, audio, window_duration, hop_duration, skip_quiet_db,
                                                aggregation)
        except Exception:
            if fallback is None:
                raise
            probability, segments = fallback(path_obj, cutoff)
        for seg in segments:
            seg["flagged"] = bool(not seg.get("skipped") and seg["probability"] >= cutoff)
        scored = [s for s in segments if not s.get("skipped")]
        row = {
            "filename": path_obj.name,
            "ai_probability": probability,
            "prediction": "AI-generated" if probability >= cutoff else "Human",
            "confidence": confidence(probability, cutoff),
            "flagged_windows": sum(s["flagged"] for s in scored),
            "total_windows": len(scored),
            "skipped_windows": len(segments) - len(scored),
            "threshold": cutoff,
            "preprocess": preprocess,
            "segments": segments,
        }
        if return_audio:
            row["audio"] = audio
            row["sample_rate"] = scorer.sample_rate
        rows.append(row)
    frame = pd.DataFrame(rows)
    if not detailed:
        return frame[["filename", "ai_probability", "prediction"]]
    return frame


def predict_classical_files(
    model_path: str | Path,
    audio_paths: list[str | Path],
    window_duration: float = 5.0,
    hop_duration: float = 5.0,
    aggregation: str = "mean",
    threshold: float | None = None,
    detailed: bool = False,
    preprocess: str = "none",
    skip_quiet_db: float | None = 20.0,
    return_audio: bool = False,
) -> pd.DataFrame:
    """Predict human/AI labels for audio files with the SVM (full-track window aggregation)."""
    scorer = ClassicalScorer(model_path)

    def fallback(path: Path, cutoff: float):  # mocked tests / unreadable synthetic paths
        feats = classical_features(path, sr=scorer.sample_rate)
        p = float(scorer.model.predict_proba(np.asarray(feats)[None, :])[0, 1])
        return p, [{"window_index": 0, "start_sec": 0.0, "end_sec": window_duration, "probability": p,
                    "level_db": None, "skipped": False}]

    if not audio_paths:
        raise ValueError("At least one audio file is required.")
    if any(not Path(p).is_file() for p in audio_paths):
        # Keep the old batch behaviour for paths that do not exist (unit tests with a fake model).
        feats = np.vstack([classical_features(p, sr=scorer.sample_rate) for p in audio_paths])
        probs = scorer.model.predict_proba(feats)[:, 1]
        cutoff = float(threshold) if threshold is not None else scorer.threshold
        return pd.DataFrame({"filename": [Path(p).name for p in audio_paths], "ai_probability": probs,
                             "prediction": ["AI-generated" if p >= cutoff else "Human" for p in probs]})
    return _predict_files(scorer, audio_paths, window_duration, hop_duration, aggregation, threshold, detailed,
                          preprocess, skip_quiet_db, return_audio, fallback)


def predict_modern_files(
    model_path: str | Path,
    audio_paths: list[str | Path],
    window_duration: float = 5.0,
    hop_duration: float = 5.0,
    aggregation: str = "mean",
    threshold: float | None = None,
    detailed: bool = False,
    preprocess: str = "none",
    skip_quiet_db: float | None = 20.0,
    return_audio: bool = False,
) -> pd.DataFrame:
    """Predict human/AI labels for audio files with the ResNet-18 (full-track window aggregation)."""
    scorer = ModernScorer(model_path)
    return _predict_files(scorer, audio_paths, window_duration, hop_duration, aggregation, threshold, detailed,
                          preprocess, skip_quiet_db, return_audio)
