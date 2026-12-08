# 致 Astra：补充实验续跑裁定与指令

- 日期：2026-12-05
- 依据：`results_v2/followup/FOLLOWUP_STOP_REPORT.md`、`archive_audit.json`
- 本文件是对 `05_followup_astra_prompt.md` 的补充裁定，不修改冻结计划（sha256 `312c1102…`）中的任何分析定义。开工前请把本文件的 sha256 追加记录到 `results_v2/followup/FOLLOWUP_PLAN_FROZEN.json` 的新字段 `continuation_sha256` 中。

## 1. 对停机事项的裁定

训练 runner 在 `results_v2/runs/` 下创建的 13 个符号链接认定为不影响数据的程序偏离，不重做任何 run。链接目标均位于 `results_v2/followup/runs/`，已完成 run 的配置和 checkpoint 校验通过，且没有测试访问。续跑期间允许保留链接。训练全部完成后，逐个用 `unlink results_v2/runs/<run_id>` 删除。路径末尾不得带 `/`，不得使用 `rm -r`。删除后确认 follow-up checkpoint 仍存在且 SHA-256 不变，并在 summary 的 deviations 中记录此事项。

任务 4c 的 `per_class_f1_V100_V111.csv` 首版被覆盖，裁定接受。现有版本已由 `per_class.csv` 独立复算，结果一致，将此事项记入 deviations。早期的 `FOLLOWUP_REPORT.md` 和 `revision_results_summary.json` 已过时，全部任务完成后重新生成并替换。

## 2. 续跑步骤

1. 从 `E20_mnv3s_V011x3_s2718` 的 `checkpoints/last.pt` 第 51 个 epoch 恢复，确认 `n_resumes` 增加且最终 `epochs_done=90`。
2. 训练 `E20_mnv3s_V011x3_s4242` 和 `E20_mnv3s_V011x3_s8086`。
3. 全部 15 个 run 完成后，先做原计划第 2.2 节口径自检，再测试推理并记录 `followup_eval` 访问，然后完成第 2.3 节 FU1–FU4 和 D1–D3。
4. 训练全部结束且 GPU 空闲后执行原计划第 4 节运行时消融。
5. 按原计划第 6 节重生成 summary 和报告，原样并入任务 2 与任务 4 的结果，删除训练符号链接，并使用 `followup:` 前缀提交。

## 3. 不变约束

原计划第 0 节和第 7 节继续有效。全部训练完成前不得访问测试集，不得更换种子，不得改动已有汇总 CSV。

## 4. 交付回传

完成后将整个 `results_v2/followup/`、`logs_v2/followup/` 和新的 git 提交记录打包到仓库根目录，与上次相同方式回传。
