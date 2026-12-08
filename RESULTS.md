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


## Exact-Overlap Disclosure

In the local data copy, 8 train-test exact raw-file-byte SHA256 matches were detected, representing 8 distinct hashes and 8 independent test samples, all class 14. There were no val-test matches. The experiment preserves the current split and complete official test set, records the fixed allowlist at `results/overlap_allowlist.json`, and reports a supplementary non-overlap sensitivity view. Whether this is present in the official original release has not been independently verified.

The allowlist hash is `07135cfee38cd472d60282391146e2380154bb7f8ed14485812168c55f95143d`. It does not claim that near-duplicates or source-instance dependence have been removed.


## Resume Update (2026-11-07T09:36:23.876964+00:00)

The exact-overlap allowlist is active with SHA256 `07135cfee38cd472d60282391146e2380154bb7f8ed14485812168c55f95143d`. Reconciliation changed 21 DATA_OVERLAP tasks to READY while preserving the three legacy training `SUCCEEDED` states and their `EVAL_PENDING` states. One new task, `V000_s2026`, has now completed successfully in the foreground with 15 epochs; 20 new AB-1 tasks remain READY.

The three protected legacy checkpoints were re-hashed after this work and remain unchanged. Their deterministic evaluation generated full-test predictions and a supplementary `test_nonoverlap_sensitivity` view. The historical CSV matches the new official-full evaluation exactly; this is a post-exposure consistency check, not a blind-test claim.

Detached background execution was attempted twice and was reaped by the current platform before the first new checkpoint. No background process is currently claimed alive.


## Foreground Resume Update

Background execution is disabled. The new synchronous driver has completed training for 7/24 AB-1 runs and both-view evaluation for 7/24 runs. The latest completed task is `V001_s2026`; 17 training tasks remain READY. No training process is currently running.


## Phase 1 Completion

AB-1 is complete: 24/24 training runs succeeded and 24/24 runs have both `test_official_full` and `test_nonoverlap_sensitivity` evaluation views. Predictions are stored under `results/aggregate/predictions/`. Aggregates, LaTeX tables, and PDF/300 DPI PNG figures were generated. Overall project status remains PARTIAL because MB-1, AB-2, AB-3, PS-1, RG and other extensions are not complete.

## Phase 2 Execution Snapshot

Updated UTC: 2026-11-08T15:21:53.473806+00:00

Phase 2 foreground registry: DONE=317, IN_PROGRESS=0, BLOCKED=0, total=317.
