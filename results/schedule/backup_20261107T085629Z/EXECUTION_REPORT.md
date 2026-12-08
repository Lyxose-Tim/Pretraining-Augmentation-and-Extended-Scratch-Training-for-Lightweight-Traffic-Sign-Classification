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
