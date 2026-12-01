# Use python3 in WSL/Linux when the `python` alias is unavailable.
# Only used to create a new virtual environment; override with `make PYTHON=py` on Windows.
PYTHON ?= $(shell command -v python 2>/dev/null || command -v python3 2>/dev/null || echo python3)

# Optional per-machine settings (gitignored). Example local.mk:
#   VENV := ../../SMAI_env
-include local.mk

# Virtual environment used for every command. Defaults to a project-local .venv.
# Point it at an existing environment with `make VENV=../../SMAI_env <target>` or in local.mk.
VENV ?= .venv

ifeq ($(OS),Windows_NT)
VENV_PYTHON := $(VENV)/Scripts/python.exe
else
VENV_PYTHON := $(VENV)/bin/python
endif

# Paths are quoted so folders containing spaces work.
PY := "$(VENV_PYTHON)"
PIP := $(PY) -m pip
STREAMLIT := $(PY) -m streamlit

DEMO_MANIFEST := data/demo/manifest.csv
M6_ARCHIVE ?= data/M6_database.tar.gz
M6_ROOT ?= data/M6_database
M6_MANIFEST ?= data/m6_manifest.csv

# SONICS (MP3) pipeline. Override SONICS_ROOT in local.mk on other machines (e.g. D:/SONICS on Windows).
SONICS_ROOT ?= $(if $(HOME),$(HOME),$(USERPROFILE))/Datasets/SONICS
SONICS_MANIFEST ?= data/sonics_manifest.csv
SONICS_GB ?= 15
SONICS_JOBS ?= 8
SONICS_CLIP_RATE ?= 16000
# --balance: equal AI/human per split x genre; --resplit: our own genre/generator-stratified 80/10/10 split
SONICS_CLIP_FLAGS ?= --balance --resplit
# YouTube download settings. Set in local.mk, e.g.:
#   SONICS_BROWSER := chrome                       (browser where you are logged in to YouTube)
#   YTDLP_PY := $(HOME)/ytdlp_env/bin/python       (Python >= 3.11 env with yt-dlp + pandas)
SONICS_BROWSER ?=
SONICS_YT_JOBS ?= 4
SONICS_YT_SLEEP ?= 15
SONICS_YT_PAUSE ?= 20
SONICS_YT_MAX_PAUSES ?= 8
SONICS_YT_SLEEP_REQUESTS ?= 1.5
# Extra downloader flags, e.g. SONICS_YT_EXTRA=--retry-failed
SONICS_YT_EXTRA ?=
YTDLP_PY ?= $(PY)
SONICS_PREP := $(PY) -m music_detection.sonics.preprocessing

.PHONY: help venv install test demo classical modern extract-m6 m6-manifest m6-classical m6-modern m6-train m6-bl-classical m6-bl-modern m6-bl-ensemble m6-bl sr-baseline sonics-plan sonics-fakes sonics-reals sonics-status sonics-genres sonics-audit sonics-profile sonics-clips sonics-profile-clips sonics-sr-baseline sonics-classical sonics-modern sonics-ensemble sonics-train sonics-leakage sonics-relevel sonics-trim sonics-shortcuts sonics-shortcuts-nolevel sonics-robustness sonics-breakdown sonics-crossdataset sonics-classical-nomfcc0 sonics-retune-cnn sonics-importance sonics-stress sonics-stress-raw sonics-stress-full sonics-predict muse-eval muse-genres muse-census eso-pack-humans eso-profile eso-plan eso-clips eso-shortcuts eso-classical eso-modern eso-ensemble eso-breakdown eso-stress dashboard-esoteric train dashboard dashboard-sonics all clean

help:
	@echo "Sarcospectus project commands:"
	@echo "  make install       Install Python dependencies and this package"
	@echo "  make test          Run the test suite"
	@echo "  make demo          Generate the small smoke-test dataset"
	@echo "  make classical     Train/evaluate the classical SVM on demo data"
	@echo "  make modern        Train/evaluate ResNet-18 on demo data"
	@echo "  make extract-m6    Extract data/M6_database.tar.gz into data/"
	@echo "  make m6-manifest   Build an M6 manifest after extracting the archive"
	@echo "  make m6-train      Train both branches on the M6 manifest (original 44.1 kHz pipeline)"
	@echo "  make m6-bl         Band-limited (16 kHz) classical + augmented CNN + validated ensemble"
	@echo "  make sr-baseline   Shortcut check: classify by native sample rate only"
	@echo ""
	@echo "SONICS pipeline (data in SONICS_ROOT=$(SONICS_ROOT)):"
	@echo "  make sonics-plan     Download metadata, choose a stratified balanced subset (SONICS_GB per class)"
	@echo "  make sonics-fakes    Download the selected AI songs (Hugging Face zip parts)"
	@echo "  make sonics-reals    Download the matching human songs from YouTube (SONICS_YT_JOBS, SONICS_BROWSER)"
	@echo "  make sonics-status   Progress against the plan"
	@echo "  make sonics-genres   Tag every song's genre with one audio classifier (both classes, resumable)"
	@echo "  make sonics-audit    Genre mix + shortcut risks (vocals, era, artists, duplicates) per class"
	@echo "  make sonics-profile  Sample rate / codec / bitrate / bandwidth per class (raw songs)"
	@echo "  make sonics-clips    Build identical-format clips + data/sonics_manifest.csv"
	@echo "  make sonics-train    Classical + modern + validated ensemble on the SONICS manifest"
	@echo "  make sonics-leakage  Artist / duplicate-song leakage across splits"
	@echo "  make sonics-relevel  Fix clip loudness in place (human clips were ~2.6 dB too loud)"
	@echo "  make sonics-trim     Remove clip-edge silence + 7.2 kHz encoder bump, re-level (in place)"
	@echo "  make sonics-shortcuts  Can simple audio statistics separate the classes?"
	@echo "  make sonics-robustness Re-score test clips under codec/band/loudness changes (MODEL=..., TYPE=...)"
	@echo "  make sonics-breakdown  Test accuracy per genre / generator / era (SONICS_DIAG_RUN=runs/sonics_modern)"
	@echo "  make sonics-crossdataset  SONICS model on M6 test clips and M6 band-limited model on SONICS"
	@echo "  make sonics-classical-nomfcc0  SVM without MFCC 0 (log energy)"
	@echo "  make sonics-retune-cnn   Re-tune the CNN threshold with the AI-leaning rule (no retraining)"
	@echo "  make sonics-importance   Which features each SVM relies on (permutation importance)"
	@echo "  make sonics-stress       Format/degradation stress test + HTML report (through preprocessing)"
	@echo "  make sonics-stress-raw   Same, models alone without preprocessing"
	@echo "  make sonics-predict AUDIO=\"a.mp3 b.wav\"  Score your own files with the SONICS models"
	@echo "  make muse-eval          Score Muse (Suno v5) songs with the SONICS models (MUSE_ROOT=...)"
	@echo "  make muse-genres        Genre-tag the Muse songs (same tagger as SONICS)"
	@echo "  make muse-census        Muse clips per genre vs SONICS humans, 1:1 balancing scenarios"
	@echo "  make eso-pack-humans    (Mac) collect the 48 kHz SONICS human originals to send"
	@echo "  make eso-profile / eso-plan / eso-clips  48 kHz esoteric dataset: bandwidth check, plan, build"
	@echo "  make eso-shortcuts / eso-modern / eso-classical / eso-ensemble / eso-breakdown / eso-stress"
	@echo "  make dashboard-esoteric Dashboard with the esoteric 48 kHz models"
	@echo "  make train         Run both demo training branches"
	@echo "  make dashboard     Launch the Streamlit dashboard"
	@echo "  make dashboard-sonics  Dashboard with the SONICS models (runs/sonics_*)"
	@echo "  make all           Install, test, and run both demo branches"
	@echo ""
	@echo "Virtual environment in use: $(VENV)"
	@echo "  Use an existing one:  make install VENV=../../SMAI_env  (or set VENV in local.mk)"
	@echo ""
	@echo "M6 example: make m6-manifest M6_ROOT=data/M6_database"

# Creates $(VENV) only if it does not already contain a virtual environment.
# (The Python fallback also handles absolute VENV paths containing spaces.)
venv:
ifneq ($(wildcard $(VENV)/pyvenv.cfg),)
	@echo "Using existing virtual environment at $(VENV)"
else
	@"$(PYTHON)" -c "import os, sys, venv; p = sys.argv[1]; exists = os.path.isfile(os.path.join(p, 'pyvenv.cfg')); print(('Using existing virtual environment at ' if exists else 'Creating virtual environment at ') + p); exists or venv.create(p, with_pip=True)" "$(VENV)"
endif

install: venv
	@echo "Installing project dependencies..."
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

test: install
	$(PY) -m pytest -q

demo: install
	$(PY) -m music_detection.cli make-demo-data --output "data/demo"

classical: demo
	$(PY) -m music_detection.cli classical --manifest "$(DEMO_MANIFEST)" --output "runs/classical" --no-level-normalise

modern: demo
	$(PY) -m music_detection.cli modern --manifest "$(DEMO_MANIFEST)" --output "runs/modern" --epochs 1 --no-pretrained

m6-manifest:
	$(PY) -m music_detection.cli build-m6-manifest --root "$(M6_ROOT)" --output "$(M6_MANIFEST)" --include-duration

m6-classical: install
	$(PY) -m music_detection.cli classical --manifest "$(M6_MANIFEST)" --output "runs/m6_classical" --no-level-normalise

m6-modern: install
	$(PY) -m music_detection.cli modern --manifest "$(M6_MANIFEST)" --output "runs/m6_modern" --epochs 10

m6-train: m6-classical m6-modern

# Band-limited experiment: every clip resampled to 16 kHz so AI and human audio share the
# same 0-8 kHz bandwidth (removes the native-sample-rate shortcut in M6).
m6-bl-classical: install
	$(PY) -m music_detection.cli classical --manifest "$(M6_MANIFEST)" --output "runs/m6_bl_classical" --sample-rate 16000 --no-level-normalise

m6-bl-modern: install
	$(PY) -m music_detection.cli modern --manifest "$(M6_MANIFEST)" --output "runs/m6_bl_modern" --sample-rate 16000 --epochs 12 --augment --audio-augment

m6-bl-ensemble: install
	$(PY) -m music_detection.cli ensemble --classical "runs/m6_bl_classical" --modern "runs/m6_bl_modern" --output "runs/m6_bl_ensemble"

m6-bl: m6-bl-classical m6-bl-modern m6-bl-ensemble

sr-baseline: install
	$(PY) -m music_detection.cli sr-baseline --manifest "$(M6_MANIFEST)" --output "runs/sr_baseline.json"

# ---------------- SONICS (MP3) pipeline ----------------
# Downloads are long: on macOS prefix with caffeinate, e.g. `caffeinate -i make sonics-reals`.
sonics-plan:
	$(SONICS_PREP).fetch plan --root "$(SONICS_ROOT)" --gb-per-class $(SONICS_GB)

sonics-fakes:
	$(SONICS_PREP).fetch fakes --root "$(SONICS_ROOT)"

# PYTHONPATH lets a separate yt-dlp environment (YTDLP_PY) import this package without torch etc.
sonics-reals: export PYTHONPATH := $(CURDIR)/src
sonics-reals:
	$(YTDLP_PY) -m music_detection.sonics.preprocessing.fetch reals --root "$(SONICS_ROOT)" --jobs $(SONICS_YT_JOBS) --sleep $(SONICS_YT_SLEEP) --pause-minutes $(SONICS_YT_PAUSE) --max-pauses $(SONICS_YT_MAX_PAUSES) --sleep-requests $(SONICS_YT_SLEEP_REQUESTS) $(if $(SONICS_BROWSER),--cookies-from-browser $(SONICS_BROWSER),) $(SONICS_YT_EXTRA)

sonics-status:
	$(SONICS_PREP).fetch status --root "$(SONICS_ROOT)"

SONICS_TAG_DEVICE ?= auto
sonics-genres:
	$(SONICS_PREP).tag_genres --root "$(SONICS_ROOT)" --device $(SONICS_TAG_DEVICE)

sonics-audit:
	$(SONICS_PREP).audit --root "$(SONICS_ROOT)" --out data/sonics_audit

sonics-profile:
	$(SONICS_PREP).profile_audio --dir fake="$(SONICS_ROOT)/fake_songs" --dir real="$(SONICS_ROOT)/real_songs" --csv data/sonics_profile_raw.csv

sonics-clips:
	$(SONICS_PREP).prepare_clips --sonics-root "$(SONICS_ROOT)" --real-dir "$(SONICS_ROOT)/real_songs" --out-dir "$(SONICS_ROOT)/clips" --manifest "$(SONICS_MANIFEST)" $(SONICS_CLIP_FLAGS) --workers $(SONICS_JOBS) --sample-rate $(SONICS_CLIP_RATE)

sonics-profile-clips:
	$(SONICS_PREP).profile_audio --dir fake="$(SONICS_ROOT)/clips/fake" --dir real="$(SONICS_ROOT)/clips/real" --csv data/sonics_profile_clips.csv

sonics-sr-baseline: install
	$(PY) -m music_detection.cli sr-baseline --manifest "$(SONICS_MANIFEST)" --output "runs/sonics_sr_baseline.json"

sonics-classical: install
	$(PY) -m music_detection.cli classical --manifest "$(SONICS_MANIFEST)" --output "runs/sonics_classical" --sample-rate 16000 --threshold-criterion flag_ai

# Same SVM without MFCC 0 (the log-energy coefficient): how much does it rely on it?
sonics-classical-nomfcc0: install
	$(PY) -m music_detection.cli classical --manifest "$(SONICS_MANIFEST)" --output "runs/sonics_classical_nomfcc0" --sample-rate 16000 --threshold-criterion flag_ai --drop-mfcc0

sonics-modern: install
	$(PY) -m music_detection.cli modern --manifest "$(SONICS_MANIFEST)" --output "runs/sonics_modern" --sample-rate 16000 --epochs 12 --augment --audio-augment --threshold-criterion flag_ai

# Re-tune the trained CNN's threshold on validation with the AI-leaning rule (no retraining).
sonics-retune-cnn: install
	$(PY) -m music_detection.cli tune-threshold --manifest "$(SONICS_MANIFEST)" --model runs/sonics_modern/resnet18.pt --model-type modern --criterion flag_ai

sonics-ensemble: install
	$(PY) -m music_detection.cli ensemble --classical "runs/sonics_classical" --modern "runs/sonics_modern" --output "runs/sonics_ensemble" --criterion flag_ai

sonics-train: sonics-classical sonics-modern sonics-ensemble

# Diagnostics: is the near-perfect score real or a loophole?
SONICS_DIAG_MODEL ?= runs/sonics_modern/resnet18.pt
SONICS_DIAG_TYPE ?= modern
sonics-leakage:
	$(SONICS_PREP).leakage_check --manifest "$(SONICS_MANIFEST)" --real-csv "$(SONICS_ROOT)/real_songs.csv"

sonics-relevel:
	$(SONICS_PREP).relevel_clips --manifest "$(SONICS_MANIFEST)" --workers $(SONICS_JOBS)

sonics-trim:
	$(SONICS_PREP).trim_clips --manifest "$(SONICS_MANIFEST)" --workers $(SONICS_JOBS)

sonics-shortcuts:
	$(PY) -m music_detection.shared.evaluation.shortcut_features --manifest "$(SONICS_MANIFEST)" --out runs/sonics_shortcuts

sonics-shortcuts-nolevel:
	$(PY) -m music_detection.shared.evaluation.shortcut_features --manifest "$(SONICS_MANIFEST)" --out runs/sonics_shortcuts_nolevel --drop rms_db peak_db silence_ratio clip_ratio

SONICS_DIAG_RUN ?= runs/sonics_modern
sonics-breakdown:
	$(PY) -m music_detection.shared.evaluation.breakdown --run "$(SONICS_DIAG_RUN)" --manifest "$(SONICS_MANIFEST)"

sonics-crossdataset:
	$(PY) -m music_detection.shared.evaluation.robustness --manifest "$(M6_MANIFEST)" --model runs/sonics_modern/resnet18.pt --model-type modern --conditions original --per-class 1000 --out runs/cross_sonics_model_on_m6
	$(PY) -m music_detection.shared.evaluation.robustness --manifest "$(SONICS_MANIFEST)" --model runs/m6_bl_modern/resnet18.pt --model-type modern --conditions original --per-class 1000 --out runs/cross_m6_model_on_sonics

sonics-robustness:
	$(PY) -m music_detection.shared.evaluation.robustness --manifest "$(SONICS_MANIFEST)" --model "$(SONICS_DIAG_MODEL)" --model-type $(SONICS_DIAG_TYPE) --out "runs/robustness_$(SONICS_DIAG_TYPE)"

# Permutation importance: which features each SVM relies on.
sonics-importance:
	$(PY) -m music_detection.shared.evaluation.feature_importance --manifest "$(SONICS_MANIFEST)" --model runs/sonics_classical/svm.joblib --out runs/importance_svm
	$(PY) -m music_detection.shared.evaluation.feature_importance --manifest "$(SONICS_MANIFEST)" --model runs/sonics_classical_nomfcc0/svm.joblib --out runs/importance_svm_nomfcc0

# Stress test + HTML robustness report. "pipeline" = through canonical preprocessing (what the dashboard
# does); "raw" = the models alone, no preprocessing. Resumable: rerun the same command after Ctrl-C.
SONICS_STRESS_MODELS ?= cnn=runs/sonics_modern/resnet18.pt svm=runs/sonics_classical/svm.joblib svm_nomfcc0=runs/sonics_classical_nomfcc0/svm.joblib
SONICS_STRESS_PER_CLASS ?= 250
SONICS_STRESS_FLAGS = --manifest "$(SONICS_MANIFEST)" --models $(SONICS_STRESS_MODELS) --ensemble runs/sonics_ensemble/ensemble.json --per-class $(SONICS_STRESS_PER_CLASS) --workers $(SONICS_JOBS)
sonics-stress:
	$(PY) -m music_detection.shared.evaluation.stress_test $(SONICS_STRESS_FLAGS) --preprocess sonics --out runs/stress_pipeline

sonics-stress-raw:
	$(PY) -m music_detection.shared.evaluation.stress_test $(SONICS_STRESS_FLAGS) --preprocess none --out runs/stress_raw

sonics-stress-full:
	$(PY) -m music_detection.shared.evaluation.stress_test $(SONICS_STRESS_FLAGS) --preprocess sonics --suite full --out runs/stress_pipeline_full

# Score your own files with the SONICS models (canonical preprocessing): make sonics-predict AUDIO="a.mp3 b.wav"
AUDIO ?=
sonics-predict:
	$(PY) -m music_detection.cli predict --model runs/sonics_modern/resnet18.pt --model-type modern --preprocess sonics --detailed --audio $(AUDIO)
	$(PY) -m music_detection.cli predict --model runs/sonics_classical/svm.joblib --model-type classical --preprocess sonics --detailed --audio $(AUDIO)

# ---------------- Muse (Suno v5, AI only) ----------------
MUSE_ROOT ?= $(if $(HOME),$(HOME),$(USERPROFILE))/Datasets/Muse
MUSE_EVAL_MODELS ?= cnn=runs/sonics_modern/resnet18.pt svm=runs/sonics_classical/svm.joblib svm_nomfcc0=runs/sonics_classical_nomfcc0/svm.joblib
MUSE_EVAL_LIMIT ?= 1000
# Score Muse songs with the SONICS models (canonical preprocessing); SONICS human test clips are the negatives.
muse-eval:
	$(PY) -m music_detection.muse.evaluate_sonics_models --muse-root "$(MUSE_ROOT)" --models $(MUSE_EVAL_MODELS) --human-manifest "$(SONICS_MANIFEST)" --limit $(MUSE_EVAL_LIMIT) --workers $(SONICS_JOBS) --out runs/muse_eval

# Genre-tag every Muse song with the same AST tagger as SONICS (resumable), then count clips per genre.
muse-genres:
	$(PY) -m music_detection.sonics.preprocessing.tag_genres --songs-dir "$(MUSE_ROOT)/suno_en_songs" --class-name ai --key-prefix muse_ --out "$(MUSE_ROOT)/genre_tags.csv" --device $(SONICS_TAG_DEVICE)

muse-census:
	$(PY) -m music_detection.muse.census --muse-root "$(MUSE_ROOT)" --manifest "$(SONICS_MANIFEST)" --out runs/muse_census

# ---------------- Esoteric: 48 kHz, Muse (Suno v5) AI vs SONICS human (original 48 kHz downloads) ----------------
ESO_ROOT ?= $(if $(HOME),$(HOME),$(USERPROFILE))/Datasets/Esoteric
ESO_HUMAN_DIR ?= $(SONICS_ROOT)/real_songs
ESO_MANIFEST ?= data/esoteric_manifest.csv
ESO_LOWPASS ?= 16000
ESO_KBPS ?= 128
ESO_PER_CLASS ?= 250
ESO_FLAGS = --sonics-manifest "$(SONICS_MANIFEST)" --human-dir "$(ESO_HUMAN_DIR)" --muse-root "$(MUSE_ROOT)" --out-dir "$(ESO_ROOT)/clips" --manifest-out "$(ESO_MANIFEST)" --lowpass $(ESO_LOWPASS) --mp3-kbps $(ESO_KBPS) --workers $(SONICS_JOBS)
# Mac only (has the human originals): collect the SONICS human songs the dataset uses, to zip and send
eso-pack-humans:
	$(PY) -m music_detection.esoteric.pack_humans --sonics-manifest "$(SONICS_MANIFEST)" --human-dir "$(ESO_HUMAN_DIR)" --out "$(ESO_ROOT)/sonics_human_48k"

eso-profile:
	$(PY) -m music_detection.esoteric.prepare_clips $(ESO_FLAGS) --profile 100

eso-plan:
	$(PY) -m music_detection.esoteric.prepare_clips $(ESO_FLAGS) --dry-run

eso-clips:
	$(PY) -m music_detection.esoteric.prepare_clips $(ESO_FLAGS)

eso-shortcuts:
	$(PY) -m music_detection.shared.evaluation.shortcut_features --manifest "$(ESO_MANIFEST)" --out runs/esoteric_shortcuts

eso-classical: install
	$(PY) -m music_detection.cli classical --manifest "$(ESO_MANIFEST)" --output "runs/esoteric_classical" --sample-rate 48000 --threshold-criterion flag_ai

eso-modern: install
	$(PY) -m music_detection.cli modern --manifest "$(ESO_MANIFEST)" --output "runs/esoteric_modern" --sample-rate 48000 --epochs 12 --augment --audio-augment --threshold-criterion flag_ai

eso-ensemble: install
	$(PY) -m music_detection.cli ensemble --classical "runs/esoteric_classical" --modern "runs/esoteric_modern" --output "runs/esoteric_ensemble" --criterion flag_ai

eso-breakdown:
	$(PY) -m music_detection.shared.evaluation.breakdown --run runs/esoteric_modern --manifest "$(ESO_MANIFEST)"
	$(PY) -m music_detection.shared.evaluation.breakdown --run runs/esoteric_classical --manifest "$(ESO_MANIFEST)"

eso-stress:
	$(PY) -m music_detection.shared.evaluation.stress_test --manifest "$(ESO_MANIFEST)" --models cnn=runs/esoteric_modern/resnet18.pt svm=runs/esoteric_classical/svm.joblib --ensemble runs/esoteric_ensemble/ensemble.json --per-class $(ESO_PER_CLASS) --workers $(SONICS_JOBS) --preprocess esoteric --out runs/esoteric_stress

dashboard-esoteric: export SARCOSPECTUS_PROFILE := esoteric
dashboard-esoteric: install
	$(STREAMLIT) run app.py

extract-m6:
	tar -xzf "$(M6_ARCHIVE)" -C data

train: classical modern

dashboard: install
	$(STREAMLIT) run app.py

dashboard-sonics: export SARCOSPECTUS_PROFILE := sonics
dashboard-sonics: install
	$(STREAMLIT) run app.py

all: install test train

clean:
	$(PY) -c "from pathlib import Path; [p.unlink() for p in Path('.').rglob('*.pyc')]; print('Removed Python bytecode')"
