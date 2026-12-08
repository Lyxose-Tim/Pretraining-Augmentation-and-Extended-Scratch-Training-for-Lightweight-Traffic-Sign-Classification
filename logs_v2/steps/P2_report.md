# P2_report

```json
{
  "step_id": "P2_report",
  "started_at_utc": "2026-11-23T21:45:48.215654+00:00",
  "finished_at_utc": "2026-11-23T21:45:49.188809+00:00",
  "commands": [
    "v2.evaluate --exp E14,E15,E17",
    "v2.aggregate",
    "v2.figures --phase P2",
    "python -B logs_v2/support/p2_report.py"
  ],
  "outputs": [
    "results_v2/tables/T11_frozen_backbone.csv",
    "results_v2/tables/T11_frozen_backbone.tex",
    "results_v2/tables/T12_tsrd.csv",
    "results_v2/tables/T12_tsrd.tex",
    "results_v2/figures/F11_augmentation_strength_source.csv",
    "results_v2/figures/F11_augmentation_strength.pdf",
    "results_v2/figures/F11_augmentation_strength.png",
    "results_v2/reports/P2_report.md"
  ],
  "status": "PASS",
  "checks": {
    "status": "PASS",
    "scope": "P2 available experiments with explicit E17 availability outcome",
    "formal_runs": 33,
    "test_rows": 51,
    "final_checkpoint_hashes_verified": 33,
    "E14_runs": 12,
    "E15_runs": 6,
    "E17_runs": 15,
    "E17_status": "COMPLETE",
    "T12_status": "COMPLETE",
    "prior_E16_runs": 20,
    "outputs": [
      "results_v2/tables/T11_frozen_backbone.csv",
      "results_v2/tables/T11_frozen_backbone.tex",
      "results_v2/tables/T12_tsrd.csv",
      "results_v2/tables/T12_tsrd.tex",
      "results_v2/figures/F11_augmentation_strength_source.csv",
      "results_v2/figures/F11_augmentation_strength.pdf",
      "results_v2/figures/F11_augmentation_strength.png"
    ],
    "checked_at_utc": "2026-11-23T21:45:49.188176+00:00",
    "TSRD_official_overlap": {
      "shared_sha256_hashes": 80,
      "affected_train_samples": 364,
      "affected_test_samples": 224,
      "test_fraction": 0.1123370110330993,
      "labels_consistent": true,
      "split_policy": "preserve official full 4170/1994 split; no new decontamination or blocking rule",
      "raw_archive_evidence": "logs_v2/support/tsrd_raw_archive_overlap_verification.json",
      "extracted_audit": "logs_v2/support/tsrd_overlap_review.json",
      "interpretation": "Overlapping official benchmark description; not leakage-free generalization evidence"
    }
  }
}
```
