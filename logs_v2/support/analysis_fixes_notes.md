# P1 analysis implementation corrections

The uploaded BelgiumTSC archives have 62 class directories in each split, 62 nonempty training classes, and 53 nonempty test classes. Appendix E already defines Macro-F1 over classes present in test. Training, test evaluation, protocol, seeds, and gate thresholds are unchanged.

After all E13 training completes, apply the reviewed patches and run synthetic regression tests plus existing core/selection tests before evaluating or aggregating P1:

- Preserve predictions into classes absent from test truth when computing bootstrap false negatives; average only the preregistered test-present class set. Save full 62-class confusion matrices so errors are not dropped.
- Mark exploratory BelgiumTSC accuracy contrasts as dataset=btsc; keep inferential quantities unchanged.
- Use the five formal E2 seeds for P1 reference arms, as already required by ruling F04; preserve the separate ten-seed P0 summary.

These are corrections to implementations of existing rules, not changes to metrics, hypotheses, data splits, or candidate selection. No E13 test predictions had been generated when the bugs were identified. Detailed regression logs are saved with the execution logs. P0 primary statistics are checked for numerical equality after P1 recomputation.

The support wrapper prototypes are retained for audit only; the execution chain uses the corrected v2 module entry points directly.

Execution note: scoped code whitespace checks passed; an initial unscoped check encountered pre-existing generated CSV CRLF. The initial commit attempt lacked repository identity; the subsequent commit used the existing Codex <codex@localhost> identity through per-command options. Evaluation had started between these attempts, but v2/evaluate.py, training code, and the frozen protocol were unchanged; early evaluation provenance may therefore refer to the prior commit. Analysis uses the committed corrections.
