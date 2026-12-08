# Pretraining, Augmentation, and Extended Scratch Training for Lightweight Traffic Sign Classification

Code, preregistered plans, run logs and result files for the paper of the same title.

The study trains MobileNetV3-Small on GTSRB in a 2 × 2 × 2 factorial design V*pgb*:
- *p*: ImageNet pretraining;
- *g*: geometric augmentation;
- *b*: photometric augmentation.

All arms use paired seeds. Paired contrasts are tested with Holm correction inside each test family. The study also covers:
- 30- vs 90-epoch training budgets;
- corruption robustness;
- external evaluation on BelgiumTSC and TSRD;
- CPU/GPU latency under several inference runtimes.

## Repository layout

| Path | Contents |
|---|---|
| `v2/` | **The pipeline used in the paper** (preregistered v2 protocol). Run each module as `python -m v2.<module>` from the repository root. |
| `v2/tests/` | Regression tests for training, inference and statistics invariants. |
| `configs/v2/` | Frozen base configuration and protocol (`protocol_v2.yaml`). |
| `data/manifests_v2/` | Leakage-free split manifests for GTSRB, BelgiumTSC and TSRD, with a SHA-256 per image. No images are included. |
| `docs/exp_plan/` | Diagnosis, experiment plan, run matrix (`02_run_matrix.csv`), result schema, risk gates, and the frozen post hoc follow-up plan (`05_…frozen_copy.md`). |
| `results_v2/aggregate/` | Per-run test results, summaries, contrasts (H1–H7), robustness and efficiency tables. |
| `results_v2/followup/` | Post hoc follow-up (E19/E20, FU1–FU4), runtime study, TSRD de-duplication and qualitative material. |
| `results_v2/preds/`, `results_v2/followup/preds/` | Clean-test predictions (`*.npz`) for every model. All statistics can be recomputed from these files without a GPU. |
| `results_v2/runs/` | Per-run config, metrics and metadata. Checkpoints are not included. |
| `results_v2/test_access_log.csv` | Log of every test-set access. |
| `logs_v2/` | Training, gate and analysis logs. |
| `paper_figures/gen_figs.py` | Regenerates the paper's Fig. 1–5 from the result files above. |
| `scripts/`, `pipeline.py`, `resume_*`, `results/`, `logs/`, `configs/*.yaml`, `PLAN.md`, `RESULTS.md` | **v1 (legacy) pipeline, not used for the paper's claims.** It is kept for provenance: the v2 protocol was designed after auditing v1, which found train/test duplicates and repeated test exposure (see `RESULTS.md` and `docs/exp_plan/00_diagnosis.md`). |

## Environment

The experiments ran on Linux with:
- Python 3.12, PyTorch 2.12.1 and torchvision 0.27.1 (CUDA 13.0);
- one NVIDIA RTX 3090.

`environment.json` records the exact versions. The v2 modules use `fcntl` file locks, so they run on Linux or macOS only.

```bash
pip install -r requirements.txt
```

## Data

Datasets are not redistributed. Download them from their official sources:
- **GTSRB:** German Traffic Sign Recognition Benchmark.
- **BelgiumTSC:** Belgium Traffic Sign Classification. `v2/prepare_btsc.py` downloads the two official archives and checks them.
- **TSRD:** Chinese Traffic Sign Recognition Database (NLPR, CASIA).

The manifests point to `/root/rivermind-data/{gtsrb,btsc,tsrd}/…`. Either put the datasets at those paths or rewrite the `path` column. The `sha256` column lets you check that each image matches the one used in the study.

## Reproducing the results

The full run order is listed in the `step_id` and `depends_on` columns of `docs/exp_plan/02_run_matrix.csv`. The main entry points are:

```bash
python -m v2.make_manifests ...            # build the leakage-free manifests (already provided)
python -m v2.gate0 --stage assets          # environment and asset gate
python -m v2.matrix --step S3.1            # train all runs of one registered step (serial, with guards)
python -m v2.train --config configs/v2/base.yaml --run-id <id> --seed 42 --set epochs=90
python -m v2.evaluate --exp <exp_id>       # guarded final-checkpoint test evaluation
python -m v2.robust --exp <exp_id>         # corruption evaluation
python -m v2.aggregate                     # rebuild result CSVs from predictions
python -m v2.stats --family all            # paired contrasts with Holm correction
python -m v2.efficiency --archs mobilenet_v3_small,resnet18
python -m v2.followup --status             # post hoc follow-up: --evaluate, --analyze, --runtime
python paper_figures/gen_figs.py           # paper figures
python -m unittest discover -s v2/tests -t .
```

## Notes on the analysis

- **Model selection:** the final checkpoint of each run is evaluated. No model was selected on test results.
- **Test families:** the primary family is H1–H7. The follow-up family FU1–FU4 is labelled post hoc and corrected separately.
- **Follow-up plan:** it was frozen before any follow-up run started. Its SHA-256, and that of the later continuation ruling (`docs/exp_plan/07_followup_continuation.md`), are recorded in `results_v2/followup/FOLLOWUP_PLAN_FROZEN.json`.
- **Not included:**
  - model checkpoints (`*.pt`);
  - predictions on corrupted images (`results_v2/robust_preds/`, ~180 MB);
  - third-party article full texts used to check the literature numbers (`logs_v2/literature/`), so `v2/literature_table.py` cannot be rerun from this repository.

## License

The code is released under the [MIT License](LICENSE). The datasets keep their own licences and are not covered by it.
