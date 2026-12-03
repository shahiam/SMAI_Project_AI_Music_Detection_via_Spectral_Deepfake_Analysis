# Test-set results (track level: mean AI probability over 5 s windows)

Thresholds are tuned on validation (stored in each run). 95% CIs: cluster bootstrap over songs/tracks, 1000 resamples, seed 0.
Original-M6 rows have no per-clip predictions saved, so they have no CI. All models: single training seed (42).

| Dataset | Model | n test | Thr | Acc | Prec | Rec | F1 | F1 95% CI | FPR | ROC-AUC | AUC 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M6 (original 44.1 kHz, shortcut) | Sample-rate rule (no audio) | - | 0.500 | 0.921 | 1.000 | 0.886 | **0.940** | n/a | 0.000 | **0.9612** | n/a |
| M6 (original 44.1 kHz, shortcut) | SVM | - | 0.500 | 0.927 | 0.948 | 0.947 | **0.947** | n/a | - | **0.9736** | n/a |
| M6 (original 44.1 kHz, shortcut) | ResNet-18 CNN | - | 0.085 | 0.985 | 0.985 | 0.993 | **0.989** | n/a | 0.034 | **0.9990** | n/a |
| M6 (band-limited 16 kHz) | SVM (MFCC+centroid) | 1,328 | 0.905 | 0.768 | 0.974 | 0.684 | **0.804** | [0.781, 0.824] | 0.042 | **0.9599** | [0.9472, 0.9703] |
| M6 (band-limited 16 kHz) | ResNet-18 CNN | 1,328 | 0.475 | 0.975 | 0.988 | 0.976 | **0.982** | [0.976, 0.988] | 0.027 | **0.9977** | [0.9963, 0.9988] |
| SONICS, before shortcut fixes | SVM | 8,208 | 0.505 | 0.980 | 0.987 | 0.973 | **0.980** | [0.976, 0.983] | 0.013 | **0.9972** | [0.9963, 0.9981] |
| SONICS, before shortcut fixes | ResNet-18 CNN | 8,208 | 0.510 | 0.999 | 0.999 | 0.999 | **0.999** | [0.998, 1.000] | 0.001 | **1.0000** | [1.0000, 1.0000] |
| SONICS (after fixes) | SVM | 8,208 | 0.450 | 0.893 | 0.880 | 0.910 | **0.895** | [0.885, 0.903] | 0.124 | **0.9584** | [0.9532, 0.9636] |
| SONICS (after fixes) | SVM without MFCC0 | 8,208 | 0.360 | 0.868 | 0.830 | 0.927 | **0.876** | [0.866, 0.886] | 0.190 | **0.9506** | [0.9448, 0.9563] |
| SONICS (after fixes) | ResNet-18 CNN | 8,208 | 0.160 | 0.995 | 0.990 | 1.000 | **0.995** | [0.992, 0.996] | 0.010 | **0.9999** | [0.9998, 1.0000] |
| SONICS + MUSE (Suno v5) | ResNet-18 CNN | 9,008 | 0.210 | 0.995 | 0.994 | 0.997 | **0.996** | [0.994, 0.997] | 0.007 | **0.9999** | [0.9998, 0.9999] |
| Combined (M6 + SONICS) | ResNet-18 CNN | 10,838 | 0.465 | 0.987 | 0.988 | 0.988 | **0.988** | [0.985, 0.990] | 0.014 | **0.9993** | [0.9989, 0.9995] |
| Esoteric 48 kHz (caveat: 1 epoch, shortcut-flagged) | SVM | 2,316 | 0.275 | 0.943 | 0.908 | 0.985 | **0.945** | [0.932, 0.957] | 0.100 | **0.9928** | [0.9896, 0.9956] |
| Esoteric 48 kHz (caveat: 1 epoch, shortcut-flagged) | ResNet-18 CNN (1 epoch) | 2,316 | 0.275 | 0.999 | 0.998 | 0.999 | **0.999** | [0.997, 1.000] | 0.002 | **1.0000** | [1.0000, 1.0000] |
