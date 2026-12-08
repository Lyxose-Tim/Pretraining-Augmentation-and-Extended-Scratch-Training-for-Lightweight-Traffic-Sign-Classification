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
