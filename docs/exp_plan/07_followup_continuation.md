# 致 Astra：补充实验续跑裁定与指令

- 日期：2026-12-05
- 依据：`results_v2/followup/FOLLOWUP_STOP_REPORT.md`、`archive_audit.json`
- 本文件是对 `05_followup_astra_prompt.md` 的补充裁定，不修改冻结计划（sha256 `312c1102…`）中的任何分析定义。开工前请把本文件的 sha256 追加记录到 `results_v2/followup/FOLLOWUP_PLAN_FROZEN.json` 的新字段 `continuation_sha256` 中。

## 1. 对停机事项的裁定

| 事项 | 裁定 |
|---|---|
| 训练 runner 在 `results_v2/runs/` 下创建了 13 个符号链接 | 认定为不影响数据的程序偏离，不需要重做任何 run。理由：<br>• 链接目标位于 `results_v2/followup/runs/`；<br>• 已完成 run 的配置和 checkpoint 均通过校验（主会话已独立复核 12 个 run：`SUCCEEDED`、90 epoch、checkpoint sha256 一致，与 E3 相比只有 `pretrained` 不同）；<br>• 没有发生测试访问。<br><br>续跑期间允许保留链接。训练全部完成后，逐个用 `unlink results_v2/runs/<run_id>` 删除。路径末尾不得带 `/`，不得使用 `rm -r`。删除后确认 `results_v2/followup/runs/<run_id>/checkpoints/final.pt` 仍然存在、sha256 不变。在 summary 的 `deviations` 中记录此事项 |
| 任务 4c 的 `per_class_f1_V100_V111.csv` 首版被覆盖 | 接受。现有版本已由主会话用 `per_class.csv` 独立复算，结果一致。记入 `deviations` 即可 |
| 早期的 `FOLLOWUP_REPORT.md` 和 `revision_results_summary.json` 已过时 | 全部任务完成后重新生成，并替换这两个文件 |

## 2. 续跑步骤（按顺序执行）

1. **`E20_mnv3s_V011x3_s2718`**：用现有断点续训机制，从 `checkpoints/last.pt`（第 51 个 epoch）恢复。按冻结计划第 0.4 条，这属于允许的恢复，不是换种子。确认续训后的 `n_resumes` 增加，最终 `epochs_done=90`。
2. **`E20_mnv3s_V011x3_s4242`、`E20_mnv3s_V011x3_s8086`**：按原计划第 2.1 节训练。
3. **15 个 run 全部完成后**，执行原计划第 2.2 节的测试评估：先做口径自检，再推理并记录 `followup_eval` 访问。然后执行第 2.3 节，完成 FU1–FU4 和 D1–D3。
4. **原计划第 4 节（任务 3，运行时消融）**：在训练全部结束、GPU 空闲时执行。
5. **整理交付物**：
   - 按原计划第 6 节重新生成 `revision_results_summary.json` 和 `FOLLOWUP_REPORT.md`；
   - 任务 2 和任务 4 的结果原样并入，不需要重算；
   - 删除符号链接（见上表）；
   - 用 `followup:` 前缀提交 git。

## 3. 不变的约束

原计划第 0 节、第 7 节全部继续有效。特别强调以下三条：
- 任何 run 在全部训练完成之前都不得访问测试集；
- 不换种子；
- 不改动已有的汇总 CSV。

## 4. 交付物与回传

交付物沿用原计划第 6 节。完成后把整个 `results_v2/followup/`、`logs_v2/followup/` 和新的 git 提交记录打包，与上次一样交回。
