"""Shortcut battery: can simple, mostly non-musical audio statistics separate the two classes?

Computes ~25 cheap per-clip statistics (level, dynamics, silence, spectral roll-off points, energy in
narrow bands near the 8 kHz edge, flatness, ...), then reports
  * the AUC of every single statistic on its own (0.5 = useless, 1.0 = perfect separator), and
  * the cross-validated AUC of a logistic regression and a gradient-boosting model on all of them,
    with folds grouped by song so clips of one song never sit in both training and test folds.
If a handful of such statistics already reach AUC ~0.95+, the classes differ in processing (codec,
resampler, band edge), not only in musical content.

    python -m music_detection.shared.evaluation.shortcut_features --manifest data/sonics_manifest.csv \
        --out runs/sonics_shortcuts
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data.manifest import load_manifest

BANDS_HZ = [(0, 250), (250, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 7000),
            (7000, 7500), (7500, 7800), (7800, 8000)]
# Extra bands for 48 kHz clips (esoteric model, low-passed at 16 kHz): what happens above 8 kHz?
BANDS_HZ_HIGH = [(8000, 10000), (10000, 12000), (12000, 14000), (14000, 15500), (15500, 16500), (16500, 20000),
                 (20000, 24000)]
FLOOR_BANDS_HZ = [(0, 500), (500, 1500), (1500, 3000), (3000, 4500), (4500, 6000), (6000, 6800)]
FLOOR_BANDS_HZ_HIGH = [(6800, 10000), (10000, 13000), (13000, 15500)]
# MP3 long-block scale-factor band edges in MDCT lines of 576: MPEG-2 at 16 kHz (13.9 Hz per line) and
# MPEG-1 at 48 kHz (41.7 Hz per line).
SFB_EDGES_16K = [6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464]
SFB_EDGES_48K = [4, 8, 12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 88, 106, 128, 156, 190, 230, 276, 330, 384]


def sfb_edges(sr: int) -> list[int]:
    return SFB_EDGES_48K if sr > 24000 else SFB_EDGES_16K
# Which statistics describe what. "content" = the music itself (tempo, onsets, ...), not processing.
KIND = {
    "level": {"rms_db", "peak_db", "crest_db", "clip_ratio", "win_level_diff_db", "frame_rms_std_db"},
    "edge": {"n_samples", "lead_silence_ms", "trail_silence_ms", "head_rel_db", "tail_rel_db", "first1s_rel_db",
             "last1s_rel_db", "dc_offset", "exact_zero_ratio", "silence_ratio", "silence_ratio_rel"},
    "codec": {"tf_hole_ratio", "sfb_edge_jump_db", "edge_slope_db"},
    "content": {"spectral_flux", "onset_rate", "ioi_cv", "rms_modulation"},
}


def kind_of(name: str) -> str:
    for kind, names in KIND.items():
        if name in names:
            return kind
    if name.startswith("floor_"):
        return "codec"
    return "spectral"


def clip_features(path: str) -> dict | None:
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
    except RuntimeError:
        return None
    y = audio.mean(axis=1)
    if y.size < 2048:
        return None
    eps = 1e-10
    rms = float(np.sqrt(np.mean(y ** 2)) + eps)
    peak = float(np.max(np.abs(y)) + eps)
    n_fft, hop = 1024, 256
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop]
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1)) + eps
    spec = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1)) ** 2 + eps
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mean_spec = spec.mean(axis=0)
    cumulative = np.cumsum(mean_spec) / mean_spec.sum()
    total = mean_spec.sum()
    feats = {
        "rms_db": 20 * np.log10(rms),
        "peak_db": 20 * np.log10(peak),
        "crest_db": 20 * np.log10(peak / rms),
        "frame_rms_std_db": float(np.std(20 * np.log10(frame_rms))),
        "silence_ratio": float(np.mean(20 * np.log10(frame_rms) < -50)),
        "silence_ratio_rel": float(np.mean(20 * np.log10(frame_rms / peak) < -60)),  # level-independent
        "clip_ratio": float(np.mean(np.abs(y) > 0.99)),
        "zcr": float(np.mean(np.abs(np.diff(np.sign(y))) > 0)),
        "centroid_hz": float((freqs * mean_spec).sum() / total),
        "flatness": float(np.mean(np.exp(np.mean(np.log(spec), axis=1)) / np.mean(spec, axis=1))),
    }
    for q in (0.85, 0.95, 0.99, 0.999):
        feats[f"rolloff_{q}"] = float(freqs[min(np.searchsorted(cumulative, q), len(freqs) - 1)])
    for lo, hi in BANDS_HZ + (BANDS_HZ_HIGH if sr > 16000 else []):
        band = (freqs >= lo) & (freqs < hi)
        feats[f"band_{lo}_{hi}_db"] = float(10 * np.log10(mean_spec[band].sum() / total + eps))
    feats["edge_slope_db"] = feats["band_7500_7800_db"] - feats["band_6000_7000_db"]
    # Clip-boundary and format checks: encoder padding, glitches or length differences at the edges.
    n = y.size
    loud = np.flatnonzero(np.abs(y) > 1e-4)
    edge = int(0.05 * sr)
    feats["n_samples"] = n
    feats["lead_silence_ms"] = (loud[0] if loud.size else n) / sr * 1000
    feats["trail_silence_ms"] = (n - 1 - loud[-1] if loud.size else n) / sr * 1000
    feats["head_rel_db"] = 20 * np.log10((np.sqrt(np.mean(y[:edge] ** 2)) + eps) / rms)
    feats["tail_rel_db"] = 20 * np.log10((np.sqrt(np.mean(y[-edge:] ** 2)) + eps) / rms)
    feats["dc_offset"] = float(np.mean(y))
    feats["exact_zero_ratio"] = float(np.mean(y == 0))
    second = int(sr)
    feats["first1s_rel_db"] = 20 * np.log10((np.sqrt(np.mean(y[:second] ** 2)) + eps) / rms)
    feats["last1s_rel_db"] = 20 * np.log10((np.sqrt(np.mean(y[-second:] ** 2)) + eps) / rms)
    win = int(5 * sr)
    if n > win:  # the two 5 s windows the models score: does loudness change inside a clip?
        a, b = y[:win], y[-win:]
        feats["win_level_diff_db"] = abs(20 * np.log10((np.sqrt(np.mean(a ** 2)) + eps) / (np.sqrt(np.mean(b ** 2)) + eps)))
    # Codec traces. Noise floor per band: quietest 5% of frames (relative to the clip's mean spectrum level),
    # which depends on how an encoder quantises quiet passages.
    rel = 10 * np.log10(spec / total)
    for lo, hi in FLOOR_BANDS_HZ + (FLOOR_BANDS_HZ_HIGH if sr > 16000 else []):
        band = (freqs >= lo) & (freqs < hi)
        feats[f"floor_{lo}_{hi}_db"] = float(np.percentile(10 * np.log10(spec[:, band].sum(axis=1) / total + eps), 5))
    # Share of time-frequency cells (0-6.5 kHz) zeroed by MP3 quantisation: a proxy for the bitrate.
    usable = freqs < (6500 if sr <= 16000 else 15000)
    feats["tf_hole_ratio"] = float(np.mean(rel[:, usable] < rel[:, usable].max() - 90))
    # Energy jumps at the MP3 scale-factor band edges vs. elsewhere (encoder structure).
    fine = np.abs(np.fft.rfft(y[: (n // 1152) * 1152].reshape(-1, 1152) * np.hanning(1152), axis=1)) ** 2
    fine_db = 10 * np.log10(fine.mean(axis=0) + eps)[:576]
    jumps = np.abs(np.diff(fine_db))
    at_edges = jumps[[e - 1 for e in sfb_edges(sr) if e - 1 < len(jumps)]]
    feats["sfb_edge_jump_db"] = float(np.mean(at_edges) - np.median(jumps))
    # Content descriptors (the music, not the processing) - reported separately.
    log_spec = np.log(spec + eps)
    flux = np.maximum(np.diff(log_spec, axis=0), 0).sum(axis=1)
    feats["spectral_flux"] = float(np.mean(flux))
    threshold = np.median(flux) + 2 * np.std(flux)
    peaks = np.flatnonzero((flux[1:-1] > flux[:-2]) & (flux[1:-1] >= flux[2:]) & (flux[1:-1] > threshold)) + 1
    feats["onset_rate"] = len(peaks) / (n / sr)
    intervals = np.diff(peaks)
    feats["ioi_cv"] = float(np.std(intervals) / np.mean(intervals)) if len(intervals) > 2 else 0.0
    env = 20 * np.log10(frame_rms)
    env = env - env.mean()
    ac = np.correlate(env, env, mode="full")[len(env) - 1:]
    lags = np.arange(len(ac)) * hop / sr
    band = (lags >= 0.25) & (lags <= 2.0)
    feats["rms_modulation"] = float(ac[band].max() / (ac[0] + eps)) if band.any() else 0.0
    out = {k: float(v) for k, v in feats.items()}
    out["_log_spectrum"] = 10 * np.log10(mean_spec / total)
    out["_freqs"] = freqs
    out["_fine_spectrum"] = fine_db - fine_db.mean()
    out["_sr"] = sr
    return out


def _single_aucs(features: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    rows = []
    for name in features.columns:
        values = features[name]
        if values.nunique() < 2:
            auc = 0.5
        else:
            auc = roc_auc_score(labels, values.fillna(values.median()))
        rows.append({"feature": name, "kind": kind_of(name), "auc": round(max(auc, 1 - auc), 4),
                     "higher_for": "ai" if auc >= 0.5 else "human",
                     "ai_median": round(float(values[labels == 1].median()), 4),
                     "human_median": round(float(values[labels == 0].median()), 4)})
    return pd.DataFrame(rows).sort_values("auc", ascending=False)


def _savefig(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    parser = argparse.ArgumentParser(description="Can simple audio statistics separate AI from human clips?")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--per-class", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--drop", nargs="+", default=[], metavar="FEATURE",
                        help="Leave statistics out, e.g. --drop rms_db peak_db silence_ratio (level-free view)")
    args = parser.parse_args()

    frame = load_manifest(args.manifest)
    n = min(args.per_class, int(frame["label"].value_counts().min()))
    frame = frame.groupby("label").sample(n=n, random_state=args.seed).reset_index(drop=True)
    print(f"Computing statistics for {len(frame)} clips...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(clip_features, frame["path"]))
    keep = [i for i, r in enumerate(rows) if r is not None]
    spectra = np.vstack([rows[i].pop("_log_spectrum") for i in keep])
    fine_spectra = np.vstack([rows[i].pop("_fine_spectrum") for i in keep])
    clip_sr = int(rows[keep[0]].pop("_sr"))
    for i in keep:
        rows[i].pop("_sr", None)
    freqs = rows[keep[0]].pop("_freqs")
    for i in keep:
        rows[i].pop("_freqs", None)
    features = pd.DataFrame([rows[i] for i in keep]).drop(columns=args.drop, errors="ignore")
    if args.drop:
        print(f"Left out: {args.drop}")
    labels = frame["label"].to_numpy()[keep]
    groups = frame["track_id"].to_numpy()[keep]

    features = features.fillna(features.median(numeric_only=True))
    single = _single_aucs(features, labels)

    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "gradient_boosting": HistGradientBoostingClassifier(random_state=args.seed),
    }

    def cv_auc(columns: list[str]) -> dict[str, float]:
        if not columns:
            return {}
        return {name: round(float(cross_val_score(model, features[columns], labels, groups=groups, cv=folds,
                                                  scoring="roc_auc").mean()), 4)
                for name, model in models.items()}

    combined = cv_auc(list(features.columns))
    by_kind = {kind: cv_auc([c for c in features.columns if kind_of(c) == kind])
               for kind in ("level", "edge", "codec", "spectral", "content")}
    no_content = cv_auc([c for c in features.columns if kind_of(c) != "content"])

    pd.set_option("display.width", 140)
    print("\nSingle statistics (AUC on their own, best first):")
    print(single.head(20).to_string(index=False))
    print(f"\nAll statistics together, 5-fold CV grouped by song: {combined}")
    print(f"Everything except content descriptors: {no_content}")
    print("Per kind of statistic (CV AUC): " + "; ".join(f"{k}: {v.get('gradient_boosting', float('nan'))}"
                                                       for k, v in by_kind.items() if v))
    args.out.mkdir(parents=True, exist_ok=True)
    single.to_csv(args.out / "single_feature_auc.csv", index=False)

    # Generator-specific shortcuts: each AI generator against all human clips.
    per_generator = []
    if "generator" in frame.columns:
        gens = frame["generator"].to_numpy()[keep]
        for gen in sorted(set(gens[labels == 1])):
            mask = (labels == 0) | (gens == gen)
            top = _single_aucs(features[mask], labels[mask]).head(5)
            for record in top.to_dict("records"):
                per_generator.append({"generator": gen, **record})
        per_generator = pd.DataFrame(per_generator)
        per_generator.to_csv(args.out / "per_generator_top.csv", index=False)
        print("\nStrongest statistic per generator (that generator vs all human clips):")
        print(per_generator.groupby("generator").head(1)[["generator", "feature", "kind", "auc"]].to_string(index=False))

    # Metadata confounders the models never see but that could make AI and human clips differ in content.
    confounders = {}
    meta = frame.iloc[keep].reset_index(drop=True)
    if "segment_start" in meta.columns and meta["segment_start"].notna().all():
        auc = roc_auc_score(labels, meta["segment_start"])
        confounders["segment_start_auc"] = round(max(auc, 1 - auc), 4)
    clip_index = meta["path"].astype(str).str.extract(r"_s(\d+)\.[a-z0-9]+$")[0]
    if clip_index.notna().any():
        confounders["clip_index_share"] = pd.crosstab(clip_index, labels, normalize="columns").round(3).to_dict()
    if confounders:
        print(f"\nMetadata confounders: {confounders}")

    # Bitrate: source bitrates (before our processing) and decoded-audio bitrate proxies.
    bitrate = {}
    profile = Path(args.manifest).parent / "sonics_profile_raw.csv"
    if profile.is_file():
        raw = pd.read_csv(profile)
        bitrate["source_bitrate_kbps"] = raw.groupby("class")["bitrate_kbps"].describe()[
            ["count", "min", "50%", "max"]].round(1).to_dict("index")
    for name in ("tf_hole_ratio", "sfb_edge_jump_db"):
        if name in set(single["feature"]):
            bitrate[f"{name}_auc"] = float(single.set_index("feature").loc[name, "auc"])
    if bitrate:
        print(f"Bitrate check: {bitrate}")

    (args.out / "shortcut_summary.json").write_text(json.dumps(
        {"n_clips": int(len(labels)), "combined_cv_auc": combined, "without_content_cv_auc": no_content,
         "cv_auc_by_kind": by_kind, "top_single": single.head(10).to_dict("records"),
         "confounders": confounders, "bitrate": bitrate}, indent=2, default=str))
    # Average spectrum per class: narrow peaks/notches in the difference point at codec/resampler fingerprints.
    ai_spec, hu_spec = spectra[labels == 1], spectra[labels == 0]
    diff = ai_spec.mean(axis=0) - hu_spec.mean(axis=0)
    t_stat = diff / np.sqrt(ai_spec.var(axis=0) / len(ai_spec) + hu_spec.var(axis=0) / len(hu_spec) + 1e-12)
    pd.DataFrame({"freq_hz": freqs, "ai_mean_db": ai_spec.mean(axis=0), "human_mean_db": hu_spec.mean(axis=0),
                  "diff_db": diff, "t": t_stat}).to_csv(args.out / "mean_spectrum.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(freqs, hu_spec.mean(axis=0), label="human", lw=1)
    axes[0].plot(freqs, ai_spec.mean(axis=0), label="AI", lw=1)
    axes[0].set_ylabel("mean level (dB, rel. total)")
    axes[0].legend()
    axes[1].plot(freqs, diff, lw=1, color="k")
    axes[1].axhline(0, color="grey", lw=0.5)
    axes[1].set_ylabel("AI minus human (dB)")
    axes[1].set_xlabel("frequency (Hz)")
    fig.suptitle("Average spectrum per class (smooth = content differences; narrow spikes = processing fingerprints)")
    fig.tight_layout()
    fig.savefig(args.out / "mean_spectrum.png", dpi=130)
    top = np.argsort(-np.abs(t_stat))[:8]
    print("Largest per-frequency differences (AI minus human):",
          ", ".join(f"{freqs[i]:.0f} Hz {diff[i]:+.2f} dB" for i in sorted(top)))
    # Fine spectrum (13.9 Hz resolution): narrow ripples left after removing the smooth trend point at
    # encoder structure (e.g. scale-factor band edges) rather than musical content.
    from scipy.ndimage import median_filter

    fine_freqs = np.arange(fine_spectra.shape[1]) * (clip_sr / 1152)
    fine_diff = fine_spectra[labels == 1].mean(axis=0) - fine_spectra[labels == 0].mean(axis=0)
    ripple = fine_diff - median_filter(fine_diff, size=11, mode="nearest")
    usable = fine_freqs < (6600 if clip_sr <= 16000 else 15500)
    top_ripple = np.argsort(-np.abs(np.where(usable, ripple, 0)))[:8]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    axes[0].plot(fine_freqs, fine_diff, lw=0.8, color="k")
    axes[0].set_ylabel("AI minus human (dB)")
    axes[1].plot(fine_freqs, ripple, lw=0.8, color="#b3261e")
    for edge in sfb_edges(clip_sr):
        axes[1].axvline(edge * clip_sr / 1152, color="grey", lw=0.3)
    axes[1].set_ylabel("narrow ripple (dB)")
    axes[1].set_xlabel("frequency (Hz); grey lines = MP3 scale-factor band edges")
    fig.suptitle("Fine spectrum difference and its narrow ripple (should be flat noise)")
    _savefig(fig, args.out / "fine_spectrum.png")
    max_ripple = float(np.max(np.abs(ripple[usable])))
    print(f"Fine-spectrum ripple: max {max_ripple:.2f} dB at "
          + ", ".join(f"{fine_freqs[i]:.0f} Hz" for i in sorted(top_ripple)))

    # Group spectra: is the AI clips' 2.5-5 kHz dip the same for every generator, genre and era?
    groups_out = []
    meta_cols = [c for c in ("generator", "genre", "year") if c in frame.columns]
    if meta_cols:
        meta = frame.iloc[keep].reset_index(drop=True)
        if "year" in meta.columns:
            year = pd.to_numeric(meta["year"], errors="coerce")
            meta["era"] = pd.cut(year, [0, 1989, 1999, 2009, 2019, 2100], labels=["<1990", "1990s", "2000s", "2010s", "2020s"])
        hu_mean, ai_mean = hu_spec.mean(axis=0), ai_spec.mean(axis=0)
        dip = (freqs >= 2500) & (freqs <= 5000)
        rows_g = []
        if "generator" in meta.columns:
            for gen, idx in meta[labels == 1].groupby("generator").groups.items():
                rows_g.append({"group": f"AI {gen}", "n": len(idx), "dip_2500_5000_db": float((spectra[idx].mean(axis=0) - hu_mean)[dip].mean())})
        for col in ("genre", "era"):
            if col in meta.columns:
                for value, idx in meta[labels == 0].groupby(col, observed=True).groups.items():
                    if len(idx) >= 30:
                        rows_g.append({"group": f"human {col}={value}", "n": len(idx),
                                       "dip_2500_5000_db": float((ai_mean - spectra[idx].mean(axis=0))[dip].mean())})
        groups_out = pd.DataFrame(rows_g)
        groups_out.to_csv(args.out / "group_spectra.csv", index=False)
        print("\nAI-minus-human level at 2.5-5 kHz per group (AI generator vs all humans; all AI vs human group):")
        print(groups_out.to_string(index=False))
    print(f"\nSaved to {args.out}/ (mean_spectrum.png, fine_spectrum.png, per_generator_top.csv, group_spectra.csv). "
          "Rule of thumb: a non-content single AUC > 0.9 or combined > 0.95 = processing shortcut.")


if __name__ == "__main__":
    main()
