"""Grad-CAM for the ResNet-18: where in time and frequency the evidence for "AI" sits.

For every scored 5 s window the gradient of (AI logit - human logit) with respect to the feature maps
of a ResNet block is averaged per channel (channel importance) and used to weight those feature maps.
The positive part is the class-activation map: high values mark time-frequency regions that pushed
the window towards "AI". Each window's map is stretched back onto its spectrogram (the network sees a
224x224 resize of a 128-band x time spectrogram), weighted by that window's AI probability, and the
windows are stitched into one full-track map that is normalised over the whole track - so a window
the model calls human (low probability) stays dark instead of showing a misleading hot spot.

Limits: layer4 gives a 7x7 grid per window (each cell ~0.7 s x 1/7 of the mel axis); layer3 gives
14x14. Grad-CAM shows where the evidence is, not why.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
from torch import nn

from ..features.spectral import N_MELS, log_mel_spectrogram, quiet_window_mask, slice_audio_windows, stft_params, \
    window_level_db
from ..training.modern import _prepare_spectrogram


def window_cam(model: nn.Module, image: torch.Tensor, layer: str = "layer4") -> tuple[np.ndarray, float]:
    """Grad-CAM map (grid of the chosen block, >= 0) and AI probability for one prepared spectrogram."""
    block = getattr(model, layer)
    store: dict[str, torch.Tensor] = {}

    def forward_hook(_module, _inputs, output):
        store["activation"] = output
        output.register_hook(lambda grad: store.__setitem__("gradient", grad))

    handle = block.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(image.unsqueeze(0))
            (logits[0, 1] - logits[0, 0]).backward()
        weights = store["gradient"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * store["activation"]).sum(dim=1))[0].detach().cpu().numpy()
        probability = float(torch.softmax(logits.detach(), dim=1)[0, 1])
    finally:
        handle.remove()
    return cam, probability


def explain_track(model_path: str | Path | None, audio: np.ndarray, sample_rate: int, window_duration: float = 5.0,
                  hop_duration: float = 2.5, layer: str = "layer4", skip_quiet_db: float | None = 20.0,
                  model: nn.Module | None = None, device: str | None = None) -> dict[str, Any]:
    """Full-track spectrogram + Grad-CAM map for already loaded (canonicalised) audio."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if model is None:
        from ..training.modern import build_model

        checkpoint = torch.load(model_path, map_location=dev)
        model = build_model(pretrained=False).to(dev)
        model.load_state_dict(checkpoint["model"])
    model.eval()
    n_fft, hop_length = stft_params(sample_rate)
    full = librosa.power_to_db(
        librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=N_MELS),
        ref=np.max)
    total_frames = full.shape[1]
    cam_sum = np.zeros_like(full, dtype=np.float64)
    cam_count = np.zeros(total_frames, dtype=np.float64)
    windows = slice_audio_windows(audio, sr=sample_rate, window_duration=window_duration, hop_duration=hop_duration)
    skip = quiet_window_mask([window_level_db(w["audio"]) for w in windows], skip_quiet_db)
    probabilities = []
    for window, skipped in zip(windows, skip):
        start = int(round(window["start_sec"] * sample_rate / hop_length))
        spec = log_mel_spectrogram(window["audio"], sr=sample_rate)
        width = min(spec.shape[1], total_frames - start)
        if width <= 0:
            continue
        if skipped:
            probabilities.append({"start_sec": window["start_sec"], "end_sec": window["end_sec"], "probability": None})
            cam_count[start:start + width] += 1
            continue
        cam, probability = window_cam(model, _prepare_spectrogram(spec).to(dev), layer)
        cam = torch.nn.functional.interpolate(torch.from_numpy(cam)[None, None], size=spec.shape, mode="bilinear",
                                              align_corners=False)[0, 0].numpy()
        cam_sum[:, start:start + width] += cam[:, :width] * probability
        cam_count[start:start + width] += 1
        probabilities.append({"start_sec": window["start_sec"], "end_sec": window["end_sec"],
                              "probability": probability})
    cam_full = cam_sum / np.maximum(cam_count, 1)[None, :]
    if cam_full.max() > 0:
        cam_full = cam_full / cam_full.max()
    mel_hz = librosa.mel_frequencies(n_mels=N_MELS, fmin=0.0, fmax=sample_rate / 2)
    times = librosa.frames_to_time(np.arange(total_frames), sr=sample_rate, hop_length=hop_length)
    return {"spectrogram": full, "cam": cam_full, "times": times, "mel_hz": mel_hz, "windows": probabilities,
            "frequency_profile": cam_full.mean(axis=1), "sample_rate": sample_rate, "layer": layer}


def top_ai_regions(explanation: dict[str, Any], count: int = 3, window_seconds: float = 5.0) -> list[dict[str, float]]:
    """Non-overlapping windows with the most AI evidence (CAM energy x probability)."""
    windows = [w for w in explanation["windows"] if w["probability"] is not None]
    ranked = sorted(windows, key=lambda w: w["probability"], reverse=True)
    picked: list[dict[str, float]] = []
    for w in ranked:
        if all(abs(w["start_sec"] - p["start_sec"]) >= window_seconds for p in picked):
            picked.append(w)
        if len(picked) == count:
            break
    return picked


def explanation_figure(explanation: dict[str, Any], threshold: float | None = None):
    """Matplotlib figure: probability timeline, spectrogram with Grad-CAM overlay, frequency profile."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec, cam, times, mel_hz = (explanation[k] for k in ("spectrogram", "cam", "times", "mel_hz"))
    fig = plt.figure(figsize=(12, 6.2), facecolor="#0d131d")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 3.2], width_ratios=[6, 1], hspace=0.08, wspace=0.04)
    ax_p = fig.add_subplot(grid[0, 0])
    ax_s = fig.add_subplot(grid[1, 0], sharex=ax_p)
    ax_f = fig.add_subplot(grid[1, 1], sharey=ax_s)
    for ax in (ax_p, ax_s, ax_f):
        ax.set_facecolor("#0d131d")
        ax.tick_params(colors="#8d9aad", labelsize=8)
        for side in ax.spines.values():
            side.set_color("#2a3647")
    mids = [(w["start_sec"] + w["end_sec"]) / 2 for w in explanation["windows"] if w["probability"] is not None]
    probs = [w["probability"] for w in explanation["windows"] if w["probability"] is not None]
    ax_p.plot(mids, probs, color="#62e4e6", lw=1.6, marker="o", ms=3)
    if threshold is not None:
        ax_p.axhline(threshold, color="#ff6b6b", lw=0.8, ls="--")
    ax_p.set_ylim(-0.02, 1.02)
    ax_p.set_ylabel("AI prob.", color="#8d9aad", fontsize=8)
    plt.setp(ax_p.get_xticklabels(), visible=False)
    extent = [times[0], times[-1] if len(times) > 1 else 1.0, 0, len(mel_hz)]
    ax_s.imshow(spec, origin="lower", aspect="auto", cmap="gray", extent=extent, vmin=-80, vmax=0)
    overlay = np.ma.masked_less(cam, 0.05)
    ax_s.imshow(overlay, origin="lower", aspect="auto", cmap="inferno", alpha=0.55, extent=extent, vmin=0, vmax=1)
    ticks_hz = [hz for hz in (250, 500, 1000, 2000, 4000, 6000, 7000) if hz < mel_hz[-1]]
    tick_rows = [int(np.argmin(np.abs(mel_hz - hz))) for hz in ticks_hz]
    ax_s.set_yticks(tick_rows)
    ax_s.set_yticklabels([f"{hz / 1000:g}k" if hz >= 1000 else str(hz) for hz in ticks_hz])
    ax_s.set_xlabel("time (s)", color="#8d9aad", fontsize=8)
    ax_s.set_ylabel("frequency (Hz, mel scale)", color="#8d9aad", fontsize=8)
    ax_f.plot(explanation["frequency_profile"], np.arange(len(mel_hz)) + 0.5, color="#ff9f6b", lw=1.4)
    ax_f.set_xlabel("AI evidence\nby band", color="#8d9aad", fontsize=8)
    plt.setp(ax_f.get_yticklabels(), visible=False)
    fig.suptitle(f"Grad-CAM ({explanation['layer']}): bright = regions that pushed the model towards AI",
                 color="#f4f7fb", fontsize=10)
    return fig


def save_gradcam(model: nn.Module, image: torch.Tensor, output_path: str | Path, target_layer: str = "layer4") -> None:
    """Save the Grad-CAM grid of one prepared spectrogram as an image (kept for scripts)."""
    import matplotlib.pyplot as plt

    cam, _ = window_cam(model, image, target_layer)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    plt.imsave(output_path, cam, cmap="magma", origin="lower")
