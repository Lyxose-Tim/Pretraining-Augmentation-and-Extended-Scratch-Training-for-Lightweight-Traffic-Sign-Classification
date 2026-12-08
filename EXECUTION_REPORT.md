# Execution Report

Generated: 2026-11-07T03:52:34.652708

Overall status: **PARTIAL**

Environment audit and data preparation completed. CUDA was available on one NVIDIA GeForce RTX 3090 with PyTorch 2.12.1+cu130. The supplied archive was used as the dataset; no external dataset download was needed.

Smoke: passed, one epoch, CUDA training and checkpoint creation verified.

Formal runs completed: 3/24 core AB-1 runs, all seed=42: V000, V100, V111.

Test evaluation completed after freezing the executed checkpoints. Results are in `results/aggregate/test_results.csv`.

Missing work is explicitly retained as missing rather than assigned zero: remaining AB-1 variants/seeds, MB-1, AB-2, AB-3, PS-1, MB-2, RG-1, external validation, qualitative analysis, statistical inference, latency, and publication figures.

Resume commands:
```bash
cd /root/experiments/traffic_signs
python pipeline.py --phase train --variant V010 --seed 42
python pipeline.py --phase train --variant V000 --seed 2026
```


## Resume Audit

Protected assets: created under `results/protected_assets.json`; report/CSV snapshot under `results/snapshots/20261107T083919`. Data audit found 8 exact train/test image-hash overlaps. New formal training is paused as `BLOCKED_PROTECTED_ASSET`; no old run was overwritten or retrained. `resume_pipeline.sh --dry-run` generated the 24-task queue and correctly skipped the three protected legacy runs.

The historical runs do not contain per-run resolved configs, stdout/stderr logs, or complete RNG/sampler state. Best epochs were derived from legacy `metrics.jsonl`; exact legacy resume is therefore not claimed.


Resume status: old training checkpoints are protected and hash-verified. Historical test metrics exist, but no per-sample prediction artifacts were found, so evaluation is `EVAL_PENDING` for restoration purposes. New training and evaluation are blocked by the documented 8 exact train/test hash overlaps. No daemon is currently running.


## Exact-Overlap Disclosure

In the local data copy, 8 train-test exact raw-file-byte SHA256 matches were detected, representing 8 distinct hashes and 8 independent test samples, all class 14. There were no val-test matches. The experiment preserves the current split and complete official test set, records the fixed allowlist at `results/overlap_allowlist.json`, and reports a supplementary non-overlap sensitivity view. Whether this is present in the official original release has not been independently verified.

The allowlist hash is `07135cfee38cd472d60282391146e2380154bb7f8ed14485812168c55f95143d`. It does not claim that near-duplicates or source-instance dependence have been removed.


## Background Runtime

Two attempts to use `nohup`/`flock` detached supervision were reaped by the current platform before the first new checkpoint. The queue records the task as INTERRUPTED, not successful. No daemon is currently claimed alive.


## Resume Update (2026-11-07T09:36:23.876964+00:00)

The exact-overlap allowlist is active with SHA256 `07135cfee38cd472d60282391146e2380154bb7f8ed14485812168c55f95143d`. Reconciliation changed 21 DATA_OVERLAP tasks to READY while preserving the three legacy training `SUCCEEDED` states and their `EVAL_PENDING` states. One new task, `V000_s2026`, has now completed successfully in the foreground with 15 epochs; 20 new AB-1 tasks remain READY.

The three protected legacy checkpoints were re-hashed after this work and remain unchanged. Their deterministic evaluation generated full-test predictions and a supplementary `test_nonoverlap_sensitivity` view. The historical CSV matches the new official-full evaluation exactly; this is a post-exposure consistency check, not a blind-test claim.

Detached background execution was attempted twice and was reaped by the current platform before the first new checkpoint. No background process is currently claimed alive.


## Foreground Resume Update

Background execution is disabled. The new synchronous driver has completed training for 7/24 AB-1 runs and both-view evaluation for 7/24 runs. The latest completed task is `V001_s2026`; 17 training tasks remain READY. No training process is currently running.


## Phase 1 Completion

AB-1 is complete: 24/24 training runs succeeded and 24/24 runs have both `test_official_full` and `test_nonoverlap_sensitivity` evaluation views. Predictions are stored under `results/aggregate/predictions/`. Aggregates, LaTeX tables, and PDF/300 DPI PNG figures were generated. Overall project status remains PARTIAL because MB-1, AB-2, AB-3, PS-1, RG and other extensions are not complete.

## Phase 2 Execution Snapshot

Updated UTC: 2026-11-08T15:21:53.473973+00:00

Phase 2 foreground registry: DONE=317, IN_PROGRESS=0, BLOCKED=0, total=317.
