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
