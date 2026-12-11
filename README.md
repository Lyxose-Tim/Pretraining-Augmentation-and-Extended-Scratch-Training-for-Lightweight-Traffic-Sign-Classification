# Pretraining, Augmentation, and Extended Scratch Training for Lightweight Traffic Sign Classification

Code, prespecified analysis plans, run logs and result files for the paper of the same title.

The study trains MobileNetV3-Small on GTSRB in a 2 × 2 × 2 factorial design V*pgb*:
- *p*: ImageNet pretraining;
- *g*: geometric augmentation;
- *b*: photometric augmentation.

All arms use paired seeds. Paired contrasts are tested with Holm correction inside each test family. The study also covers:
- 30- vs 90-epoch training budgets, including a validation-only re-selection of the scratch recipe;
- augmentation magnitude;
- corruption robustness;
- external evaluation on BelgiumTSC and TSRD;
- CPU/GPU latency under several inference runtimes.

**Terminology.** The analysis plans were frozen internally, with their SHA-256 hashes recorded before the runs they cover. They were not registered with an external registry, so the tests are called *prespecified*, not preregistered.

## Repository layout

| Path | Contents |
|---|---|
| `v2/` | **The pipeline used in the paper** (v2 protocol). Run each module as `python -m v2.<module>` from the repository root. Revision-2 code is in `v2/revision2*.py`; `v2/pack_predictions.py` builds the corruption-prediction archives. |
| `v2/tests/` | Regression tests for training, inference and statistics invariants. |
| `configs/v2/` | Frozen base configuration and protocol (`protocol_v2.yaml`). |
| `data/manifests_v2/` | Split manifests for GTSRB, BelgiumTSC and TSRD, with a SHA-256 per image. No images are included. GTSRB: track-level train/validation split; the one training track with byte-identical copies in the test set is removed. TSRD: the official split, which **does** contain 224 test images byte-identical to training images. The paper also reports a de-duplicated TSRD view. |
| `docs/exp_plan/` | Diagnosis, experiment plan, run matrix (`02_run_matrix.csv`), result schema and risk gates. Also the post hoc plans: follow-up (`05`–`07`) and revision 2 (`08`–`10`). |
| `results_v2/aggregate/` | Per-run test results, summaries, contrasts (H1–H7), robustness and efficiency tables. |
| `results_v2/followup/` | First post hoc follow-up (E19/E20, FU1–FU4), runtime study, TSRD de-duplication and qualitative material. |
| `results_v2/revision2/` | Second post hoc follow-up (E21–E27, RV1–RV6): factorial, magnitude, recipe, robustness, runtime and near-duplicate analyses. Its frozen-plan record is `REVISION2_PLAN_FROZEN.json`. |
| `results_v2/preds/`, `results_v2/followup/preds/`, `results_v2/revision2/preds/` | Clean-test predictions (`*.npz`: `sample_id`, `y_true`, `y_pred`, `prob`) for every tested model. |
| `results_v2/**/runs/*/val_pred.npz` | Final-epoch validation predictions of every run, including the pilot runs used for selection. |
| `results_v2/robust_ypred/` | Per-image corruption predictions for all 4,471 run/condition pairs: `y_pred` and the true-class probability, aligned to one `sample_id` order. `MANIFEST.csv` lists hashes. Packing them reproduced every per-condition macro-F1 exactly. |
| `results_v2/**/runs/` | Per-run config, metrics and metadata. Checkpoints are not included. |
| `results_v2/test_access_log.csv` | Log of every test-set access. |
| `logs_v2/` | Training, gate and analysis logs. |
| `paper_figures/gen_figs_rev2.py` | Regenerates the figures of the revised paper. `gen_figs.py` produced the earlier version's figures and supplies shared styling. |
| `scripts/`, `pipeline.py`, `resume_*`, `results/`, `logs/`, `configs/*.yaml`, `PLAN.md`, `RESULTS.md` | **v1 (legacy) pipeline, not used for the paper's claims.** It is kept for provenance. The v2 protocol was designed after auditing v1, which found train/test duplicates and repeated test exposure (see `RESULTS.md` and `docs/exp_plan/00_diagnosis.md`). |

## What can be recomputed without a GPU

These can be rebuilt from the files in this repository:
- every clean-test accuracy, macro-F1, paired contrast and Holm-adjusted value;
- the validation-based selections;
- every corruption metric;
- the two-level bootstrap.

These are available only as the summaries in `results_v2/revision2/`:
- **Perceptual-hash near-duplicate audit:** per-image hashes and distances were not archived.
- **Runtime study:** per-call timings, profiler traces and per-image runtime outputs were not archived.

Model training, inference and latency measurement also need the checkpoints and images, which are not included.

## Environment

The experiments ran on Linux with:
- Python 3.12, PyTorch 2.12.1 and torchvision 0.27.1 (CUDA 13.0);
- one NVIDIA RTX 3090;
- an AMD EPYC 7742 CPU for the CPU timings.

`environment.json` and `results_v2/revision2/execution_environment.json` record the exact versions. The v2 modules use `fcntl` file locks, so they run on Linux or macOS only.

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

The full run order is listed in the `step_id` and `depends_on` columns of `docs/exp_plan/02_run_matrix.csv`. The post hoc runs are listed in `06_followup_matrix.csv` and `10_revision2_matrix.csv`. The main entry points are:

```bash
python -m v2.make_manifests ...            # build the manifests (already provided)
python -m v2.gate0 --stage assets          # environment and asset gate
python -m v2.matrix --step S3.1            # train all runs of one registered step (serial, with guards)
python -m v2.train --config configs/v2/base.yaml --run-id <id> --seed 42 --set epochs=90
python -m v2.evaluate --exp <exp_id>       # guarded final-checkpoint test evaluation
python -m v2.robust --exp <exp_id>         # corruption evaluation
python -m v2.aggregate                     # rebuild result CSVs from predictions
python -m v2.stats --family all            # paired contrasts with Holm correction
python -m v2.efficiency --archs mobilenet_v3_small,resnet18
python -m v2.followup --status             # first follow-up: --evaluate, --analyze, --runtime
python -m v2.revision2 ...                 # revision-2 runs (see docs/exp_plan/09_revision2_astra_prompt.md)
python -m v2.pack_predictions              # rebuild results_v2/robust_ypred from full prediction files
python paper_figures/gen_figs_rev2.py      # figures of the revised paper
python -m unittest discover -s v2/tests -t .
```

## Notes on the analysis

- **Model selection.** The final checkpoint of each run is evaluated. No model was selected on test results. Earlier exploratory (v1) work did access the GTSRB test set, so that test set is not blind.
- **Test families.** Each family is Holm-corrected separately:
  - H1–H7: the prespecified primary family;
  - FU1–FU4: the first post hoc follow-up;
  - RV1–RV6: the second post hoc follow-up.
- **Plan freezing.** The SHA-256 of each post hoc plan was recorded before any of its runs, in `results_v2/followup/FOLLOWUP_PLAN_FROZEN.json` and `results_v2/revision2/REVISION2_PLAN_FROZEN.json`.
- **Low-resolution corruption.** The operator keeps at least 8 pixels per side, which binds for 1,354 test images at 25%.
- **Input-space noise control.** The control uses a single noise realization (seed 11).
- **Not included:**
  - model checkpoints (`*.pt`);
  - the full corruption-prediction files with all class probabilities (about 860 MB; `results_v2/robust_ypred/` keeps the per-image predictions);
  - third-party article full texts used to check the literature numbers (`logs_v2/literature/`). As a result, `v2/literature_table.py` cannot be rerun from this repository.

## License

The code is released under the [MIT License](LICENSE). The datasets keep their own licences and are not covered by it.
