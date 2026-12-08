# Results

Status: PARTIAL. This report contains the executed seed=42 core runs only.

| Variant | Test accuracy | Test Macro-F1 |
|---|---:|---:|
| V000 | 86.79% | 81.02% |
| V100 | 95.37% | 93.61% |
| V111 | 97.38% | 95.64% |

The executed results indicate higher performance for ImageNet initialization and for the complete augmentation configuration in this seed, but no statistical claim is made because the required three training seeds and full paired matrix are incomplete. The smoke run is excluded from formal results.

Data: 32,609 train, 6,600 validation, 12,630 official test images; bad files: 0. The split was generated with seed 42. Group IDs were derived from the first two underscore-separated components of training filenames.

Limitations: no full 24-run AB-1 matrix, no three-seed replication, no budget review, robustness, external BelgiumTSC, Grad-CAM, latency benchmark, bootstrap, permutation tests, or paper figure suite.


## Resume Audit (2026-11-07)

Status remains **PARTIAL/BLOCKED_PROTECTED_ASSET** for new formal training. The protected legacy runs are unchanged. The supplied manifests contain 8 exact SHA256 duplicates across train and official test (all class 14, documented in `results/resume_audit.json`), so the remaining AB-1 runs were not admitted. The existing test metrics remain historical exposed results and are not reclassified as blind evaluation.


Resume status: old training checkpoints are protected and hash-verified. Historical test metrics exist, but no per-sample prediction artifacts were found, so evaluation is `EVAL_PENDING` for restoration purposes. New training and evaluation are blocked by the documented 8 exact train/test hash overlaps. No daemon is currently running.
