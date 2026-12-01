"""Stress test: re-score test clips after format changes and degradations, for several models at once,
and write a detailed HTML robustness report.

Every condition turns each test clip into a new file (e.g. a 44.1 kHz AAC .m4a, a noisy WAV, a clip with
5 s of silence around it), then scores it through the SAME code path the dashboard uses
(predict.score_track: optional canonical SONICS preprocessing, 5 s windows, quiet-window skipping, mean
over windows). Clips are transformed once per condition and shared by all models, so the models are
compared on identical audio.

Suites
  core  - the most important conditions (~30): formats/codecs, common degradations, shortcut probes
  full  - core + harsher/rarer conditions and a frequency-band occlusion sweep

Condition families
  format      - the same audio in another container/codec/sample rate. With --preprocess sonics these
                should change (almost) nothing: that is the point of canonicalisation.
  degradation - real changes to the sound (noise, filtering, pitch, reverb, ...).
  probe       - class-targeted changes that would expose a shortcut, e.g. giving AI clips a
                YouTube-like Opus history; only the named class is changed.
  occlusion   - one frequency band attenuated by 6 dB (full suite): which bands each model relies on.

Results are saved after every condition; rerunning the same command resumes where it stopped.

    python -m music_detection.shared.evaluation.stress_test --manifest data/sonics_manifest.csv \
        --models cnn=runs/sonics_modern/resnet18.pt svm=runs/sonics_classical/svm.joblib \
        --ensemble runs/sonics_ensemble/ensemble.json --preprocess sonics --out runs/stress_pipeline
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..data.canonical import PRESETS, load_track
from ..data.manifest import load_manifest
from ..output.predict import make_scorer, score_track

SR = 16000
CLIP_SECONDS = 9.2


@dataclass
class Condition:
    name: str
    family: str
    target: str = "both"  # both | ai | human
    steps: list[tuple[str | None, list[str], str]] = field(default_factory=list)  # (filter, codec args, ext)
    note: str = ""


def _enc(codec: list[str], ext: str, af: str | None = None) -> tuple[str | None, list[str], str]:
    return (af, codec, ext)


PCM16 = ["-c:a", "pcm_s16le"]
F32 = ["-c:a", "pcm_f32le"]


def _noise(snr_db: float, signal_db: float = -20.0) -> str:
    amplitude = 10 ** ((signal_db - snr_db) / 20) * np.sqrt(3)  # uniform noise: rms = a / sqrt(3)
    return f"aeval=val(0)+{amplitude:.6f}*(random(0)*2-1):c=same"


def _pitch(semitones: float, sr: int = SR) -> str:
    ratio = 2 ** (semitones / 12)
    return f"asetrate={sr * ratio:.0f},aresample={sr},atempo={1 / ratio:.6f}"


def build_conditions(SR: int = 16000, CODEC_KBPS: int = 37) -> tuple[list[Condition], list[Condition]]:
    """Core and extra conditions for clips at sample rate SR (16 kHz SONICS, 48 kHz esoteric)."""
    CORE = [
        Condition("original", "format", note="test clip as stored"),
        # ---- formats: same audio, different container / codec / rate (what real uploads look like)
        Condition("wav_44k", "format", steps=[_enc(["-ar", "44100", *PCM16], "wav")], note="16-bit WAV, 44.1 kHz"),
        Condition("flac_48k_24bit", "format", steps=[_enc(["-ar", "48000", "-c:a", "flac", "-sample_fmt", "s32"], "flac")]),
        Condition("mp3_320_44k", "format", steps=[_enc(["-ar", "44100", "-c:a", "libmp3lame", "-b:a", "320k"], "mp3")]),
        Condition("mp3_128_44k", "format", steps=[_enc(["-ar", "44100", "-c:a", "libmp3lame", "-b:a", "128k"], "mp3")]),
        Condition("mp3_64_44k", "format", steps=[_enc(["-ar", "44100", "-c:a", "libmp3lame", "-b:a", "64k"], "mp3")]),
        Condition("aac_256_44k", "format", steps=[_enc(["-ar", "44100", "-c:a", "aac", "-b:a", "256k"], "m4a")]),
        Condition("aac_128_44k", "format", steps=[_enc(["-ar", "44100", "-c:a", "aac", "-b:a", "128k"], "m4a")]),
        Condition("opus_128_48k", "format", steps=[_enc(["-ar", "48000", "-c:a", "libopus", "-b:a", "128k"], "opus")]),
        Condition("opus_64_48k", "format", steps=[_enc(["-ar", "48000", "-c:a", "libopus", "-b:a", "64k"], "opus")]),
        Condition("vorbis_q5_44k", "format", steps=[_enc(["-ar", "44100", "-c:a", "libvorbis", "-q:a", "5"], "ogg")]),
        Condition("stereo_wav_44k", "format", steps=[_enc(["-ac", "2", "-ar", "44100", *PCM16], "wav",
                                                          "pan=stereo|c0=c0|c1=c0")], note="dual-mono stereo"),
        Condition("aac128_then_mp3_128", "format", steps=[
            _enc(["-ar", "44100", "-c:a", "aac", "-b:a", "128k"], "m4a"),
            _enc(["-ar", "44100", "-c:a", "libmp3lame", "-b:a", "128k"], "mp3")], note="re-encoded twice"),
        # ---- degradations
        Condition("gain_minus20db", "degradation", steps=[_enc(F32, "wav", "volume=-20dB")], note="volume must not matter"),
        Condition("clipping_plus12db", "degradation", steps=[_enc(PCM16, "wav", "volume=12dB")], note="hard clipping"),
        Condition("noise_snr30", "degradation", steps=[_enc(F32, "wav", _noise(30))]),
        Condition("noise_snr20", "degradation", steps=[_enc(F32, "wav", _noise(20))]),
        Condition("lowpass_4k", "degradation", steps=[_enc(F32, "wav", f"aresample=8000,aresample={SR}")]),
        Condition("highpass_300", "degradation", steps=[_enc(F32, "wav", "highpass=f=300,highpass=f=300")]),
        Condition("pitch_up_1st", "degradation", steps=[_enc(F32, "wav", _pitch(1, SR))]),
        Condition("speed_105", "degradation", steps=[_enc(F32, "wav", f"asetrate={SR * 1.05:.0f},aresample={SR}")],
                  note="5% faster, pitch up (like a sped-up edit)"),
        Condition("reverb", "degradation", steps=[_enc(F32, "wav", "aecho=0.8:0.6:50|90:0.35|0.25")]),
        Condition("compression", "degradation", steps=[_enc(F32, "wav",
                                                            "acompressor=threshold=0.05:ratio=6:attack=5:release=60:makeup=4")]),
        Condition("fade_in_out_2s", "degradation", steps=[_enc(F32, "wav", f"afade=t=in:d=2,afade=t=out:st={CLIP_SECONDS - 2}:d=2")]),
        Condition("silence_pad_5s", "degradation", steps=[_enc(F32, "wav", "adelay=5s:all=1,apad=pad_dur=5")],
                  note="5 s of silence before and after: tests quiet-window skipping"),
        Condition("crop_3s", "degradation", steps=[_enc(F32, "wav", "atrim=0:3")], note="shorter than one window"),
        # ---- shortcut probes (only the named class is changed)
        Condition("ai_youtube_opus_history", "probe", target="ai",
                  steps=[_enc(["-ac", "2", "-ar", "48000", "-c:a", "libopus", "-b:a", "128k"], "opus")],
                  note="AI clips get the Opus history every human clip has"),
        Condition(f"human_extra_mp3_{CODEC_KBPS}k", "probe", target="human",
                  steps=[_enc(["-ar", str(SR), "-c:a", "libmp3lame", "-b:a", f"{CODEC_KBPS}k", "-abr", "1"], "mp3")]),
        Condition("ai_presence_plus2db", "probe", target="ai",
                  steps=[_enc(F32, "wav", "equalizer=f=3500:t=h:width=2500:g=2")],
                  note="removes the AI clips' 2-3 dB dip at 2.5-5 kHz"),
        Condition("human_presence_minus2db", "probe", target="human",
                  steps=[_enc(F32, "wav", "equalizer=f=3500:t=h:width=2500:g=-2")]),
    ]

    FULL_EXTRA = [
        Condition("mp3_32_22k", "format", steps=[_enc(["-ar", "22050", "-c:a", "libmp3lame", "-b:a", "32k"], "mp3")]),
        Condition("aac_64_44k", "format", steps=[_enc(["-ar", "44100", "-c:a", "aac", "-b:a", "64k"], "m4a")]),
        Condition("opus_32_mono", "format", steps=[_enc(["-ar", "48000", "-c:a", "libopus", "-b:a", "32k"], "opus")]),
        Condition("double_mp3_128", "format", steps=[
            _enc(["-ar", "44100", "-c:a", "libmp3lame", "-b:a", "128k"], "mp3"),
            _enc(["-ar", "44100", "-c:a", "libmp3lame", "-b:a", "128k"], "mp3")]),
        Condition("resample_8k", "degradation", steps=[_enc(["-ar", "8000", *PCM16], "wav")], note="telephone bandwidth"),
        Condition("lowpass_3k", "degradation", steps=[_enc(F32, "wav", f"aresample=6000,aresample={SR}")]),
        Condition("lowpass_5k", "degradation", steps=[_enc(F32, "wav", f"aresample=10000,aresample={SR}")]),
        Condition("lowpass_6k", "degradation", steps=[_enc(F32, "wav", f"aresample=12000,aresample={SR}")]),
        Condition("highpass_1k", "degradation", steps=[_enc(F32, "wav", "highpass=f=1000,highpass=f=1000")]),
        Condition("highpass_2k", "degradation", steps=[_enc(F32, "wav", "highpass=f=2000,highpass=f=2000")]),
        Condition("pitch_down_1st", "degradation", steps=[_enc(F32, "wav", _pitch(-1, SR))]),
        Condition("pitch_up_2st", "degradation", steps=[_enc(F32, "wav", _pitch(2, SR))]),
        Condition("speed_95", "degradation", steps=[_enc(F32, "wav", f"asetrate={SR * 0.95:.0f},aresample={SR}")]),
        Condition("noise_snr10", "degradation", steps=[_enc(F32, "wav", _noise(10))]),
        Condition("gain_minus40db", "degradation", steps=[_enc(F32, "wav", "volume=-40dB")]),
        Condition("reversed", "degradation", steps=[_enc(F32, "wav", "areverse")]),
        Condition("trim_edges_0p5", "degradation", steps=[_enc(F32, "wav", f"atrim=0.5:{CLIP_SECONDS - 0.5}")]),
    ] + [
        Condition(f"band_{hz}hz_minus6db", "occlusion", steps=[_enc(F32, "wav", f"equalizer=f={hz}:t=o:width=0.7:g=-6")])
        for hz in (100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 6700)
    ]
    if SR > 16000:  # 48 kHz clips: does the model need the band above 8 / 12 kHz?
        at = next(i for i, c in enumerate(CORE) if c.name == "lowpass_4k")
        CORE[at:at] = [Condition("lowpass_12k", "degradation", steps=[_enc(F32, "wav", f"aresample=24000,aresample={SR}")]),
                       Condition("lowpass_8k", "degradation", steps=[_enc(F32, "wav", f"aresample=16000,aresample={SR}")])]
    return CORE, FULL_EXTRA


def conditions_for(suite: str, sr: int = 16000, codec_kbps: int = 37) -> list[Condition]:
    core, extra = build_conditions(sr, codec_kbps)
    return core + (extra if suite == "full" else [])


# ----------------------------------------------------------------------------- transform stage
def _ffmpeg(*args: str) -> bool:
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args]
    return subprocess.run(command, capture_output=True).returncode == 0


def transform(src: str, dst_base: Path, condition: Condition) -> str | None:
    """Apply a condition's steps to one clip; returns the produced file (or None on failure)."""
    current = src
    dst_base.parent.mkdir(parents=True, exist_ok=True)
    for i, (af, codec, ext) in enumerate(condition.steps):
        dst = dst_base.with_name(f"{dst_base.name}_{i}.{ext}")
        if not (dst.is_file() and dst.stat().st_size > 0):
            args = ["-i", current]
            if af:
                args += ["-af", af]
            if not _ffmpeg(*args, *codec, str(dst)):
                return None
        current = str(dst)
    return current


# ----------------------------------------------------------------------------- metrics
def _auc(labels: np.ndarray, probs: np.ndarray) -> float:
    ok = ~np.isnan(probs)
    if len(set(labels[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(labels[ok], probs[ok]))


def _bootstrap_auc(labels: np.ndarray, probs: np.ndarray, rounds: int = 200, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    ok = np.flatnonzero(~np.isnan(probs))
    values = []
    for _ in range(rounds):
        sample = rng.choice(ok, size=len(ok), replace=True)
        if len(set(labels[sample])) == 2:
            values.append(roc_auc_score(labels[sample], probs[sample]))
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def summarise(per_clip: pd.DataFrame, thresholds: dict[str, float], conditions: list[Condition]) -> pd.DataFrame:
    info = {c.name: c for c in conditions}
    rows = []
    for (model, name), part in per_clip.groupby(["model", "condition"], sort=False):
        base = per_clip[(per_clip["model"] == model) & (per_clip["condition"] == "original")].set_index("clip")
        part = part.set_index("clip")
        labels, probs = part["label"].to_numpy(), part["probability"].to_numpy(dtype=float)
        cut = thresholds[model]
        pred = probs >= cut
        lo, hi = _bootstrap_auc(labels, probs)
        joined = part.join(base["probability"], rsuffix="_orig", how="inner").dropna(
            subset=["probability", "probability_orig"])
        flips = ((joined["probability"] >= cut) != (joined["probability_orig"] >= cut)).mean() if len(joined) else 0.0
        cond = info.get(name, Condition(name, "?"))
        if cond.target in ("ai", "human"):
            target_label = 1 if cond.target == "ai" else 0
            in_target = joined["label"] == target_label
            target_flips = float(((joined["probability"] >= cut) != (joined["probability_orig"] >= cut))[in_target].mean())
        else:
            target_flips = float("nan")
        row = {
            "model": model, "condition": name, "family": cond.family, "target": cond.target,
            "n": int((~np.isnan(probs)).sum()),
            "auc": _auc(labels, probs), "auc_lo": lo, "auc_hi": hi,
            "accuracy": float((pred == labels)[~np.isnan(probs)].mean()),
            "accuracy_at_0_5": float(((probs >= 0.5) == labels)[~np.isnan(probs)].mean()),
            "ai_recall": float(pred[(labels == 1) & ~np.isnan(probs)].mean()),
            "human_correct": float((~pred)[(labels == 0) & ~np.isnan(probs)].mean()),
            "flip_rate": float(flips),
            "target_flip_rate": target_flips,
            "mean_abs_shift": float((joined["probability"] - joined["probability_orig"]).abs().mean()) if len(joined) else 0.0,
            "mean_p_ai": float(np.nanmean(probs[labels == 1])) if np.any(~np.isnan(probs[labels == 1])) else float("nan"),
            "mean_p_human": float(np.nanmean(probs[labels == 0])) if np.any(~np.isnan(probs[labels == 0])) else float("nan"),
            "skipped_window_share": float(part["skipped_windows"].sum() / max(1, (part["skipped_windows"] + part["scored_windows"]).sum())),
            "threshold": cut,
        }
        rows.append(row)
    summary = pd.DataFrame(rows)
    original = summary[summary["condition"] == "original"].set_index("model")["auc"]
    summary["delta_auc"] = summary["auc"] - summary["model"].map(original)
    summary["verdict"] = summary.apply(_verdict, axis=1)
    return summary


def _verdict(row: pd.Series) -> str:
    if row["condition"] == "original":
        return "baseline"
    d, flips = row["delta_auc"], row["flip_rate"]
    if row["family"] == "format":
        if abs(d) <= 0.01 and flips <= 0.02:
            return "PASS"
        return "WARN" if abs(d) <= 0.03 and flips <= 0.05 else "FAIL"
    if row["family"] == "probe":
        return "SHORTCUT?" if row["target_flip_rate"] > 0.05 else "PASS"
    if d >= -0.01:
        return "robust"
    return "moderate" if d >= -0.05 else "severe"


# ----------------------------------------------------------------------------- report
def _png(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    return base64.b64encode(buffer.getvalue()).decode()


VERDICT_COLOURS = {"PASS": "#1f7a4d", "robust": "#1f7a4d", "WARN": "#a87b00", "moderate": "#a87b00",
                   "FAIL": "#b3261e", "severe": "#b3261e", "SHORTCUT?": "#b3261e", "baseline": "#555"}


def build_report(per_clip: pd.DataFrame, summary: pd.DataFrame, out: Path, meta: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(summary["model"]))
    families = ["format", "degradation", "probe", "occlusion"]
    parts = [f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Robustness report</title>
<style>body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:32px auto;max-width:1200px;color:#1f2328;padding:0 16px}}
h1{{margin-bottom:4px}} h2{{margin-top:36px;border-bottom:1px solid #d0d7de;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:12.5px;margin:10px 0}} th,td{{border:1px solid #d0d7de;padding:4px 7px;text-align:right}}
th{{background:#f3f5f7}} td.l,th.l{{text-align:left}} .v{{color:#fff;border-radius:4px;padding:1px 6px;font-size:11px}}
.muted{{color:#57606a}} img{{max-width:100%}} .card{{background:#f6f8fa;border:1px solid #d0d7de;border-radius:8px;padding:10px 14px;margin:10px 0}}</style>
</head><body><h1>Robustness report</h1>
<div class="muted">{meta['n_clips']} test clips ({meta['per_class']} per class) · preprocessing: <b>{meta['preprocess']}</b> ·
suite: {meta['suite']} · models: {', '.join(f"{m} = {meta['models'].get(m, 'blend')}" for m in models)}</div>
<div class="card"><b>How to read this.</b> Every condition re-scores the same clips through the dashboard's code path.
<b>ΔAUC</b> is the change against the original clips; <b>flips</b> is the share of clips whose decision changed.
Formats should PASS (|ΔAUC| ≤ 0.01, ≤ 2% flips) when preprocessing is "sonics". Probes change only one class; a high flip
rate in that class (&gt;5%) suggests the model relies on that difference (a shortcut). Degradations are real changes to
the sound: "robust" = ΔAUC ≥ −0.01, "moderate" ≥ −0.05, otherwise "severe".</div>"""]
    # overview per model
    parts.append("<h2>Overview</h2><table><tr><th class='l'>model</th><th>original AUC</th><th>threshold</th>"
                 "<th>formats PASS</th><th>worst format ΔAUC</th><th>mean degradation AUC</th><th>worst degradation</th>"
                 "<th>probes flagged</th></tr>")
    for m in models:
        s = summary[summary["model"] == m]
        orig = s[s["condition"] == "original"]
        fmt = s[s["family"] == "format"].query("condition != 'original'")
        deg = s[s["family"] == "degradation"]
        probes = s[s["family"] == "probe"]
        worst_deg = deg.loc[deg["delta_auc"].idxmin()] if len(deg) else None
        parts.append(
            f"<tr><td class='l'><b>{m}</b></td><td>{orig['auc'].iloc[0]:.4f}</td><td>{orig['threshold'].iloc[0]:.3f}</td>"
            f"<td>{(fmt['verdict'] == 'PASS').sum()}/{len(fmt)}</td><td>{fmt['delta_auc'].min():+.4f}</td>"
            f"<td>{deg['auc'].mean():.4f}</td>"
            f"<td>{'' if worst_deg is None else worst_deg['condition'] + f' ({worst_deg.delta_auc:+.3f})'}</td>"
            f"<td>{(probes['verdict'] == 'SHORTCUT?').sum()}/{len(probes)}</td></tr>")
    parts.append("</table>")
    # side-by-side AUC table
    parts.append("<h2>AUC by condition (all models)</h2><table><tr><th class='l'>condition</th><th class='l'>family</th>"
                 + "".join(f"<th>{m} AUC</th><th>{m} ΔAUC</th><th>{m} flips</th><th>{m}</th>" for m in models) + "</tr>")
    for name in dict.fromkeys(summary["condition"]):
        rows = summary[summary["condition"] == name].set_index("model")
        fam = rows["family"].iloc[0]
        cells = ""
        for m in models:
            if m not in rows.index:
                cells += "<td></td>" * 4
                continue
            r = rows.loc[m]
            colour = VERDICT_COLOURS.get(r["verdict"], "#555")
            cells += (f"<td>{r['auc']:.4f}</td><td>{r['delta_auc']:+.4f}</td><td>{r['flip_rate'] * 100:.1f}%</td>"
                      f"<td><span class='v' style='background:{colour}'>{r['verdict']}</span></td>")
        parts.append(f"<tr><td class='l'>{name}</td><td class='l'>{fam}</td>{cells}</tr>")
    parts.append("</table>")
    # charts per family
    for fam in families:
        s = summary[(summary["family"] == fam) | ((summary["condition"] == "original") & (fam == "format"))]
        if s.empty:
            continue
        names = list(dict.fromkeys(s["condition"]))
        fig, ax = plt.subplots(figsize=(min(16, 2 + 0.55 * len(names) * len(models) / 2), 3.6))
        width = 0.8 / len(models)
        for i, m in enumerate(models):
            values = [s[(s["model"] == m) & (s["condition"] == n)]["auc"].mean() for n in names]
            ax.bar(np.arange(len(names)) + i * width, values, width, label=m)
        ax.set_xticks(np.arange(len(names)) + 0.4 - width / 2)
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
        low = np.nanmin(s["auc"].to_numpy()) if s["auc"].notna().any() else 0.5
        ax.set_ylim(max(0.0, min(0.9, low - 0.05)), 1.0)
        ax.set_ylabel("AUC")
        ax.legend(fontsize=8)
        ax.set_title(f"{fam}: AUC per condition")
        parts.append(f"<h2>{fam.capitalize()} conditions</h2><img src='data:image/png;base64,{_png(fig)}'>")
        plt.close(fig)
        detail = s[["model", "condition", "auc", "auc_lo", "auc_hi", "accuracy", "accuracy_at_0_5", "ai_recall",
                    "human_correct", "flip_rate", "target_flip_rate", "mean_abs_shift", "skipped_window_share",
                    "verdict"]]
        parts.append(detail.to_html(index=False, float_format=lambda v: f"{v:.4f}", na_rep="", border=0))
    # per-generator AI recall heatmap for each model
    if "generator" in per_clip.columns:
        for m in models:
            p = per_clip[(per_clip["model"] == m) & (per_clip["label"] == 1)].copy()
            if p.empty:
                continue
            cut = summary[summary["model"] == m]["threshold"].iloc[0]
            p["caught"] = p["probability"] >= cut
            table = p.pivot_table(index="condition", columns="generator", values="caught", aggfunc="mean", sort=False)
            fig, ax = plt.subplots(figsize=(1.6 + 1.1 * table.shape[1], 0.28 * table.shape[0] + 1.2))
            image = ax.imshow(table.to_numpy(dtype=float), aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=1.0)
            ax.set_xticks(range(table.shape[1]))
            ax.set_xticklabels(table.columns, rotation=30, ha="right", fontsize=8)
            ax.set_yticks(range(table.shape[0]))
            ax.set_yticklabels(table.index, fontsize=7)
            fig.colorbar(image, ax=ax, fraction=0.03)
            ax.set_title(f"{m}: share of AI clips caught, per generator")
            parts.append(f"<h2>{m}: AI clips caught per generator</h2><img src='data:image/png;base64,{_png(fig)}'>")
            plt.close(fig)
    # human clips flagged per genre for each model (original + worst conditions)
    parts.append("<h2>Files</h2><p class='muted'>per_clip.csv (every clip × condition × model), summary.csv, "
                 "summary.json in the same folder.</p></body></html>")
    path = out / "report.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Format / degradation stress test with an HTML robustness report.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--models", nargs="+", required=True, metavar="NAME=PATH",
                        help="e.g. cnn=runs/sonics_modern/resnet18.pt svm=runs/sonics_classical/svm.joblib")
    parser.add_argument("--ensemble", help="ensemble.json; adds an 'ensemble' model blending --ensemble-models")
    parser.add_argument("--ensemble-models", nargs=2, default=["cnn", "svm"], metavar=("MODERN", "CLASSICAL"))
    parser.add_argument("--preprocess", choices=["sonics", "esoteric", "none"], default="sonics",
                        help="sonics / esoteric = that model's canonical format first, as the dashboard does")
    parser.add_argument("--suite", choices=["core", "full"], default="core")
    parser.add_argument("--conditions", nargs="+", help="Run only these conditions (plus original)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--per-class", type=int, default=250)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--keep-clips", action="store_true")
    parser.add_argument("--report-only", action="store_true", help="Rebuild report.html from saved results")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")
    args.out.mkdir(parents=True, exist_ok=True)
    model_paths = dict(item.split("=", 1) for item in args.models)
    frame = load_manifest(args.manifest)
    import soundfile as sf

    clip_sr = int(sf.info(frame["path"].iloc[0]).samplerate)  # 16 kHz SONICS clips, 48 kHz esoteric clips
    codec_kbps = PRESETS[args.preprocess][1] if args.preprocess in PRESETS else (128 if clip_sr > 16000 else 37)
    conditions = conditions_for(args.suite, clip_sr, codec_kbps)
    all_conditions = conditions_for("full", clip_sr, codec_kbps)
    if args.conditions:
        wanted = set(args.conditions) | {"original"}
        unknown = wanted - {c.name for c in all_conditions}
        if unknown:
            raise SystemExit(f"Unknown conditions: {sorted(unknown)}")
        conditions = [c for c in all_conditions if c.name in wanted]
    per_clip_path = args.out / "per_clip.csv"

    frame = frame[frame["split"] == args.split]
    n = min(args.per_class, int(frame["label"].value_counts().min()))
    frame = frame.groupby("label").sample(n=n, random_state=args.seed).reset_index(drop=True)
    frame["clip"] = np.arange(len(frame))
    meta_cols = [c for c in ("generator", "genre", "track_id") if c in frame.columns]

    done = pd.read_csv(per_clip_path) if per_clip_path.is_file() else pd.DataFrame()
    scorers = {} if args.report_only else {name: make_scorer(path) for name, path in model_paths.items()}
    thresholds = {name: s.threshold for name, s in scorers.items()}
    ensemble = None
    if args.ensemble:
        ensemble = json.loads(Path(args.ensemble).read_text(encoding="utf-8"))

    if not args.report_only:
        clip_dir = args.out / "clips"
        for condition in conditions:
            if not done.empty and condition.name in set(done["condition"]):
                print(f"{condition.name:26s} already done", flush=True)
                continue
            jobs = []
            for row in frame.itertuples():
                changes = condition.steps and (condition.target == "both"
                                               or (condition.target == "ai") == (row.label == 1))
                jobs.append((row.path, clip_dir / condition.name / f"c{row.clip}") if changes else (row.path, None))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                paths = list(pool.map(lambda j: j[0] if j[1] is None else transform(j[0], j[1], condition), jobs))
            failed = sum(p is None for p in paths)
            if failed == len(paths):
                print(f"{condition.name:26s} SKIPPED: ffmpeg could not produce it (codec missing?)", flush=True)
                continue
            needed = {(s.sample_rate) for s in scorers.values()}
            audio: dict[tuple[int, int], np.ndarray | None] = {}

            def load(item):
                index, path, rate = item
                try:
                    return (index, rate), (None if path is None else load_track(path, rate, args.preprocess))
                except Exception:
                    return (index, rate), None

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for key, value in pool.map(load, [(i, p, r) for i, p in enumerate(paths) for r in needed]):
                    audio[key] = value
            rows = []
            for name, scorer in scorers.items():
                def score(i):
                    a = audio[(i, scorer.sample_rate)]
                    if a is None or len(a) == 0:
                        return float("nan"), 0, 0
                    p, segs = score_track(scorer, a, skip_quiet_db=20.0)
                    skipped = sum(s["skipped"] for s in segs)
                    return p, len(segs) - skipped, skipped

                with ThreadPoolExecutor(max_workers=max(1, args.workers // 2)) as pool:
                    results = list(pool.map(score, range(len(paths))))
                for row, (p, kept, skipped) in zip(frame.itertuples(), results):
                    rows.append({"condition": condition.name, "model": name, "clip": row.clip, "label": row.label,
                                 "probability": p, "scored_windows": kept, "skipped_windows": skipped,
                                 **{c: getattr(row, c) for c in meta_cols}})
            if ensemble is not None:
                modern, classical = args.ensemble_models
                block = pd.DataFrame(rows)
                pm = block[block["model"] == modern].set_index("clip")
                pc = block[block["model"] == classical].set_index("clip")
                w = float(ensemble["modern_weight"])
                blend = pm.copy()
                blend["probability"] = w * pm["probability"] + (1 - w) * pc["probability"]
                blend["model"] = "ensemble"
                rows += blend.reset_index().to_dict("records")
            new = pd.DataFrame(rows)
            done = pd.concat([done, new], ignore_index=True)
            done.to_csv(per_clip_path, index=False)
            if not args.keep_clips:
                shutil.rmtree(clip_dir / condition.name, ignore_errors=True)
            quick = {m: _auc(g["label"].to_numpy(), g["probability"].to_numpy(float)) for m, g in new.groupby("model")}
            print(f"{condition.name:26s} " + "  ".join(f"{m}: AUC {v:.4f}" for m, v in quick.items())
                  + (f"  ({failed} clips failed)" if failed else ""), flush=True)

    if done.empty:
        raise SystemExit("No results yet.")
    if args.report_only:
        for name, path in model_paths.items():
            thresholds[name] = make_scorer(path).threshold
    if ensemble is not None:
        thresholds["ensemble"] = float(ensemble["threshold"])
    summary = summarise(done, thresholds, all_conditions)
    summary.to_csv(args.out / "summary.csv", index=False)
    meta = {"n_clips": int(len(frame)), "per_class": int(n), "preprocess": args.preprocess, "suite": args.suite,
            "models": model_paths, "ensemble": args.ensemble}
    (args.out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary.to_dict("records")},
                                                      indent=2, default=float), encoding="utf-8")
    report = build_report(done, summary, args.out, meta)
    pd.set_option("display.width", 160)
    print(summary[["model", "condition", "auc", "delta_auc", "flip_rate", "verdict"]].to_string(index=False))
    print(f"\nReport: {report}")


if __name__ == "__main__":
    main()
