# Sarcospectus: AI-Generated Music Detection via Spectral Deepfake Analysis

SMAI project, Team Sarcosuchus.

Binary detection of AI-generated vs human music from audio alone, with two branches built on the
same preprocessing:

- **Classical:** MFCC + spectral-centroid features (42-dim per 5 s window) → RBF SVM (and Random Forest).
- **Modern:** log-Mel spectrograms → ResNet-18 (ImageNet weights), trained on random 5 s crops with augmentation.

A track's score is the mean AI probability over its 5 s windows. Model epoch, decision threshold and
ensemble weight are all chosen on the validation split; the test split is used once.

Datasets: **M6**, **SONICS** (Suno/Udio vs human songs) and **MUSE** (Suno v5). Before training, each
dataset is checked for shortcuts (sample rate, leading silence, loudness, codec artefacts), and the
ones found are removed.

## Results (test split, track level)

| Dataset | Model | F1 | ROC-AUC |
|---|---|---|---|
| M6, band-limited to 16 kHz | SVM | 0.804 | 0.960 |
| M6, band-limited to 16 kHz | ResNet-18 | 0.982 | 0.998 |
| SONICS (after shortcut fixes) | SVM | 0.895 | 0.958 |
| SONICS (after shortcut fixes) | ResNet-18 | 0.995 | 0.9999 |
| SONICS + MUSE (Suno v5) | ResNet-18 | 0.996 | 0.9999 |

95% confidence intervals, McNemar tests, training curves and ROC curves are in `report_assets/`.

## Setup

Requires Python ≥ 3.10 and `ffmpeg` on the PATH (used for codec round trips). A CUDA GPU is recommended
for the ResNet.

```bash
make install            # creates .venv, installs requirements.txt and the package (pip install -e .)
make test               # unit tests
```

Without `make` (Windows):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -m pytest -q
```

To use an existing environment, pass `VENV=path/to/env` to `make`, or put `VENV := path/to/env` in a
gitignored `local.mk`. On Windows, add `PYTHON=py`.

## Quick smoke test (synthetic data, no download)

```bash
python -m music_detection.cli make-demo-data --output data/demo
python -m music_detection.cli classical --manifest data/demo/manifest.csv --output runs/classical
python -m music_detection.cli modern --manifest data/demo/manifest.csv --output runs/modern --epochs 1 --no-pretrained
```

## Data format

Every pipeline reads a manifest CSV with the columns `path,label,track_id,split`:
- `label` is 0 for human and 1 for AI.
- `split` is `train`, `val` or `test`.
- All clips of one track must be in the same split; the loader rejects the manifest otherwise.

Datasets, manifests and `runs/` are not in the repository.

## Running the experiments

### M6
Download the M6 archive (~28 GB) to `data/M6_database.tar.gz`, then:

```bash
make extract-m6
make m6-manifest        # data/m6_manifest.csv, 80/10/10 split by hash of track_id
make sr-baseline        # sample-rate-only rule (shortcut check) -> runs/sr_baseline.json
make m6-bl              # 16 kHz SVM/RF, augmented ResNet-18, validated ensemble -> runs/m6_bl_*
```

### SONICS
Set `SONICS_ROOT` (e.g. in `local.mk`). Step-by-step details are in `src/music_detection/sonics/README.md`.

```bash
make sonics-fakes sonics-reals   # download AI songs and the human YouTube songs
make sonics-clips                # 9.2 s, 16 kHz clips; balanced, genre/generator-stratified split
make sonics-trim                 # remove the edge-silence and encoder shortcuts
make sonics-shortcuts            # shortcut battery: can simple statistics separate the classes?
make sonics-train                # SVM, ResNet-18, ensemble -> runs/sonics_*
make sonics-stress               # codec/degradation stress test -> runs/stress_pipeline/report.html
```

### MUSE (Suno v5)
Download two English parts of `bolshyC/Muse` from Hugging Face into `MUSE_ROOT`, then:

```bash
make muse-eval MUSE_ROOT=path/to/Muse     # score MUSE with the SONICS models
python -m music_detection.cli modern --manifest data/sonics_muse_manifest.csv --output runs/sonics_muse_modern \
    --sample-rate 16000 --epochs 6 --augment --audio-augment --threshold-criterion flag_ai
```

### Scoring your own files

```bash
make sonics-predict AUDIO="song1.mp3 song2.m4a"
```

Files are first converted to the training clip format: mono, 16 kHz, 37 kbps MP3 round trip, 6.9 kHz
low-pass.

## Dashboard

```bash
make dashboard          # or: streamlit run app.py
```

The dashboard takes uploaded audio, shows the AI probability per window over time and a Grad-CAM
view, and has a model-family selector (SONICS+MUSE, SONICS, M6 band-limited, M6 legacy, esoteric). By
default it opens the first family whose models exist in `runs/`, and it warns if a selected family's
models are missing. Set `SARCOSPECTUS_PROFILE=<family>` to choose the default.

## Project layout

```text
src/music_detection/
  cli.py                 command-line entry point (python -m music_detection.cli <command>)
  shared/
    data/                manifest contract, audio loading, canonical input format
    features/            log-Mel, MFCC + centroid, windowing, augmentations
    training/            classical.py (SVM/RF), modern.py (ResNet-18)
    tuning/              threshold selection, threshold re-tuning, validated ensemble
    evaluation/          metrics, track-level aggregation, shortcut checks, robustness, stress test
    output/              prediction, Grad-CAM, Streamlit dashboard
  m6/                    M6 manifest builder, synthetic demo data
  sonics/                SONICS download, clip preparation, leakage checks, genre tagging
  muse/                  MUSE census and evaluation
  esoteric/              48 kHz MUSE-vs-human clip builder
tests/                   unit tests
report_assets/           result tables and figures for the report
docs/                    evaluation slides
app.py                   dashboard launcher
Makefile                 all workflows (run `make help`)
```
