# McNemar tests: CNN vs SVM on the same test clips

Exact two-sided McNemar test (binomial on discordant pairs). b = CNN right and SVM wrong; c = CNN wrong and SVM right.
Tested at each model's tuned threshold, and at 0.5 for both (threshold-independent check).
Caveat: clips from the same song are not independent, so p-values are somewhat optimistic.

| Comparison | Thresholds | n | CNN acc | SVM acc | b | c | p-value |
|---|---|---|---|---|---|---|---|
| M6 band-limited | 0.475 / 0.905 | 1,328 | 0.9752 | 0.7681 | 284 | 9 | 5.03e-72 |
| M6 band-limited | 0.5 / 0.5 | 1,328 | 0.9736 | 0.9179 | 92 | 18 | 3.80e-13 |
| SONICS (after fixes) | 0.160 / 0.450 | 8,208 | 0.9945 | 0.8929 | 864 | 30 | 1.25e-213 |
| SONICS (after fixes) | 0.5 / 0.5 | 8,208 | 0.9987 | 0.8978 | 833 | 5 | 3.74e-240 |
| SONICS (after fixes), CNN vs SVM without MFCC0 | 0.160 / 0.360 | 8,208 | 0.9945 | 0.8684 | 1063 | 28 | < 1e-300 |
| SONICS (after fixes), CNN vs SVM without MFCC0 | 0.5 / 0.5 | 8,208 | 0.9987 | 0.8829 | 955 | 5 | 1.39e-276 |
| Esoteric 48 kHz (caveat) | 0.275 / 0.275 | 2,316 | 0.9987 | 0.9426 | 131 | 1 | 4.89e-38 |
| Esoteric 48 kHz (caveat) | 0.5 / 0.5 | 2,316 | 0.9987 | 0.9590 | 93 | 1 | 9.59e-27 |
