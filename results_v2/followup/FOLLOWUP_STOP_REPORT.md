# 补充实验停机记录

按冻结计划第 0 节停止实验。训练 runner 为 13 个已启动的 run 在 `results_v2/runs/` 下创建了符号链接。虽然链接目标和训练文件位于 `results_v2/followup/runs/`，链接本身超出了第 0.5 节指定的输出目录。此前的任务 4c 导出也覆盖了本轮已生成的 `per_class_f1_V100_V111.csv` 首版。链接与产物原样保留供审计。

## 停机状态

| 训练组 | 已完成并校验 | 中断 | 待启动 |
| --- | --- | --- | --- |
| `E19_mnv3s_V100x3` | 42、2026、3407、1337、9001 | | |
| `E19_mnv3s_V111x3` | 42、2026、3407、1337、9001 | | |
| `E20_mnv3s_V011x3` | 314、1618 | 2718，已保存第 51 个 epoch | 4242、8086 |

已逐项核验 12 个完成 run 的 `summary.json`、`config.yaml` 和 `checkpoints/final.pt`。12 个 run 均为 `SUCCEEDED`、`epochs_done=90`，checkpoint SHA-256 与各自 summary 相符。E19 相对对应 E3 配置只改变 `pretrained`，E20 相对 E3 的 `V011x3` 配置没有变化。中断 run 的 epoch 记录见 [metrics.jsonl](runs/E20_mnv3s_V011x3_s2718/metrics.jsonl#L51)，断点文件保存在同一 run 的 `checkpoints/last.pt`。

新 GTSRB 测试推理次数为 0，`test_access_log.csv` 中 `followup_eval` 记录数为 0。FU 统计分析与任务 3 运行时测量待执行。已有 TSRD 去重表缺少 pp 差值列，计算使用了等价的 sklearn 指标调用。定性阶梯已用符合规则的候选集合重新核对，样本仍为 `01074`。此前的汇总 JSON 和报告保存了当时的部分交付状态，当前状态以本停机记录为准。

工作树中的计划文件和冻结协议 SHA-256 均与 [冻结记录](FOLLOWUP_PLAN_FROZEN.json) 相符。冻结提交为 `91a4b0d`，训练 runner 提交为 `a446ed3`。提交使用单次 `Codex` Git 作者身份。当前断点绑定训练提交，停机记录保存在工作树中。
