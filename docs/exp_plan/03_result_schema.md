# 03 结果记录格式

本文件规定所有结果文件的字段、命名、汇总脚本的要求，以及论文表图所需的原始数据。执行 agent 不得增删字段含义；需要新增字段时只能追加在末尾并在本文件登记。

---

## 1. 通用规范

| 项 | 规定 |
|---|---|
| 编码 | 所有 CSV 为 UTF-8（无 BOM）；`02_run_matrix.csv` 例外，为 UTF-8 带 BOM |
| 数值尺度 | 文件内指标一律为 0–1 的小数，保留全部精度；百分数与 pp 只在表图生成时换算 |
| 缺失值 | 空字符串；不得写 0 或 NaN 代替"未运行" |
| 时间 | UTC，ISO 8601 |
| 追加写入 | 先写 `.tmp` 再 `os.replace`；以 `(run_id, view)` 或 `(run_id, condition)` 为键去重，重复键报错而不是覆盖 |
| 手工编辑 | 禁止。所有 CSV 只能由 `v2/` 下的脚本生成 |
| 版本管理 | `results_v2/aggregate/`、`results_v2/pilot/`、`results_v2/tables/`、`results_v2/reports/`、`logs_v2/` 纳入 git；checkpoint 与预测 npz 不纳入 |

### 1.1 `02_run_matrix.csv` 列说明

| 列 | 含义 | 对应需求中的列名 |
|---|---|---|
| `run_id` | 唯一标识，也是输出目录名 | run_id |
| `step_id` | 所属步骤 | step_id |
| `claim` | 支撑的 claim，多个以 `;` 分隔 | 对应 claim |
| `purpose` | 目的 | 目的 |
| `config_diff` | 相对基础配置的差异，语法见 `01_experiment_plan.md` 附录 A.2；推理与分析任务此列为命令 | config 差异 |
| `seeds` | 训练 seed（每行一个）；批量任务为"全部"或"-" | seeds |
| `est_gpu_h` | 预估 GPU 小时 | 预估 GPU-h |
| `depends_on` | 前置步骤，括号内为必须通过的门 | 依赖 |
| `output_path` | 输出路径 | 输出路径 |
| `priority` | P0 / P1 / P2 | 优先级 |
| `exp_id` | 实验编号 E0–E17 | （附加） |
| `kind` | `train` / `infer` / `analysis` | （附加） |

矩阵规模：294 行；训练 run 为 P0 100、P1 133、P2 53；预估 GPU-h 为 P0 29.1、P1 33.4、P2 8.5。

### 1.2 命名规范

| 对象 | 规则 | 例 |
|---|---|---|
| 正式训练 run | `E<n>_<arch 简称>_<变体>[_附加]_s<seed>` | `E2_mnv3s_V111_s42`，`E3_mnv3s_V000x3_s1337`，`E12_mnv3s_V111_res160_s42` |
| pilot run | `P_S<阶段>_<候选>_s<seed>`、`PB_<arch>_<lr>_s<seed>`、`PM_<组件>_s<seed>` | `P_S1_cos_lr1e-3_s101` |
| 配置臂（arm） | run_id 去掉 `_s<seed>` | `E2_mnv3s_V111` |
| test 预测 | `results_v2/preds/<run_id>__test_clean.npz` | |
| 扰动预测 | `results_v2/robust_preds/<run_id>__<condition>.npz` | `…__blur_1.0.npz`，`…__noise_0.03_seed11.npz` |
| 扰动条件名 | `brightness_<v>`、`contrast_<v>`、`blur_<sigma>`、`noise_<std>_seed<k>`（与 v1 相同） | |
| 表 | `results_v2/tables/T<n>_<名称>.csv` 与同名 `.tex` | `T2_main_factorial.csv` |
| 图 | `results_v2/figures/F<n>_<名称>.pdf`、`.png`（300 DPI）、`_source.csv` | `F3_robustness_curves.pdf` |

---

## 2. 逐 run 文件

### 2.1 `results_v2/runs/<run_id>/summary.json`

| 字段 | 类型 | 含义 |
|---|---|---|
| `schema_version` | int | 固定 2 |
| `run_id`、`arm_id`、`exp_id`、`step_id` | str | 标识 |
| `seed` | int | 训练 seed |
| `status` | str | `SUCCEEDED` / `FAILED` |
| `git_commit` | str | 训练时的 commit |
| `protocol_id` | str | `PROTOCOL_FROZEN.json` 的 sha256 前 12 位；pilot 阶段为 `pilot` |
| `config_sha256` | str | 解析后 `config.yaml` 的 sha256 |
| `config` | object | 完整解析后的配置 |
| `weights` | str | `str(weights)` 或 `none` |
| `bn_momentum_values` | list | 模型中出现的 BN momentum 取值 |
| `params`、`trainable_params` | int | 参数量 |
| `epochs_done` | int | 完成的 epoch 数 |
| `n_resumes` | int | 续训次数 |
| `train_seconds` | float | 累计训练时间 |
| `final_train_loss`、`final_train_acc` | float | 最后 epoch |
| `final_val_loss`、`final_val_acc`、`final_val_macro_f1` | float | 最后 epoch；无 val 时为空 |
| `best_val_macro_f1`、`best_val_epoch` | float、int | 仅作参考，不用于任何选择 |
| `final_ckpt_sha256` | str | `final.pt` 的 sha256 |
| `train_manifest_sha256`、`val_manifest_sha256` | str | 清单哈希 |
| `started_at_utc`、`finished_at_utc` | str | 时间 |

### 2.2 `metrics.jsonl`

每个 epoch 一行：`epoch, lr_end, train_loss, train_acc, val_loss, val_acc, val_macro_f1, epoch_seconds`。

### 2.3 `env.json`

`python`、`torch`、`torchvision`、`numpy`、`cuda`、`gpu_name`、`hostname`、`pip_freeze_sha256`。

---

## 3. 汇总 CSV（`results_v2/aggregate/`）

### 3.1 `runs.csv`（每个训练 run 一行，含 pilot）

`run_id, arm_id, exp_id, step_id, priority, is_pilot, dataset, arch, variant, seed, input_size, epochs, lr, schedule, warmup_epochs, bn_momentum, label_smoothing, pretrained, geometric, photometric, ls_stem, msf_head, class_balanced_sampling, freeze_backbone, label_shuffle, params, status, n_resumes, train_seconds, final_train_loss, final_val_loss, final_val_acc, final_val_macro_f1, best_val_macro_f1, best_val_epoch, config_sha256, final_ckpt_sha256, git_commit, protocol_id`

### 3.2 `test_results.csv`（每个正式 run × 视图一行）

`run_id, arm_id, exp_id, dataset, view, n, accuracy, macro_f1, final_ckpt_sha256, evaluated_at_utc, git_commit`

- `view`：GTSRB 为 `official_full`（n=12630）与 `nonoverlap`（n=12622）；BelgiumTSC 为 `official_full`。
- pilot run 永不出现在此文件。

### 3.3 `per_class.csv`

`run_id, view, class_id, support, precision, recall, f1`

### 3.4 `robustness.csv`（每个 checkpoint × 条件一行）

`run_id, arm_id, condition, family, level, noise_seed, in_range, n, accuracy, macro_f1`

- `family`：`brightness` / `contrast` / `blur` / `noise`；`level`：数值；`in_range`：是否属于集合 I（见 `01_experiment_plan.md` §2.6）。

### 3.5 `robustness_summary.csv`（每个 run 一行）

`run_id, arm_id, clean_macro_f1, mF1_in, mF1_out, rd_out, mF1_brightness, mF1_contrast, mF1_blur, mF1_noise`

### 3.6 `summary_by_arm.csv`（每个配置臂 × 数据视图一行）

`arm_id, exp_id, dataset, view, arch, variant, n_seeds, seeds, val_macro_f1_mean, val_macro_f1_sd, test_macro_f1_mean, test_macro_f1_sd, test_macro_f1_ci_low, test_macro_f1_ci_high, test_acc_mean, test_acc_sd, test_acc_ci_low, test_acc_ci_high, boot_macro_f1_ci_low, boot_macro_f1_ci_high, params, train_seconds_mean`

- `sd` 为样本标准差（ddof=1）；`ci_*` 为 t 分布 95% CI（单位：seed）；`boot_*` 为图片级分层 bootstrap 95% 区间（以已训练模型为条件）。
- `n_seeds` 小于规定值的臂不得写入（守则 R8）。

### 3.7 `contrasts.csv`（每项预注册对比一行）

`contrast_id, family, is_primary, claim, definition, metric, dataset, view, n, diffs, mean_diff, sd_diff, t, df, p_raw, p_holm, ci_low, ci_high, dz, boot_ci_low, boot_ci_high, significant_holm`

- `diffs`：逐 seed 差值，以 `;` 分隔，顺序与 seed 列表一致。
- `family`：`primary` / `module` / `aug_decomp` / `cross_backbone_<arch>` / `btsc` / `exploratory`。
- `exploratory` 行的 `p_holm` 留空。

### 3.8 `efficiency.csv`

`arch, module, input_size, params, gflops, flops_selfcheck_ratio, cpu_ms_median, cpu_ms_iqr, gpu_ms_b1_median, gpu_ms_b1_iqr, gpu_ips_b256_median, cpu_model, gpu_model, torch_version, measured_at_utc`

### 3.9 其他

| 文件 | 字段 |
|---|---|
| `timing.csv` | `arch, input_size, ls_stem, sec_per_epoch_measured, est_gpu_h_per_run, measured_from_run` |
| `confusion_<arm_id>.npy` | 各 seed 合并计数的 K×K 整数矩阵（K 为类数） |
| `results_v2/test_access_log.csv` | `utc, run_id, git_commit, command, mode`（`mode` 为 `eval` / `verify_v1`） |
| `results_v2/registry.json` | 每个 run：`status`（PENDING / RUNNING / SUCCEEDED / FAILED / SKIPPED_BY_GATE / BLOCKED）、`attempts`、时间戳、最近错误 |
| `results_v2/pilot/select_<stage>.json` | 候选、逐 seed 数值、均值、差值、适用规则、结论 |
| `logs_v2/gates/G<n>.md` | 门的输入数值、阈值、判定、后续动作 |
| `logs_v2/incomplete.md` | 未跑齐 seed 的配置与原因 |

---

## 4. 汇总脚本需求

### 4.1 `v2/aggregate.py`

| 需求 | 说明 |
|---|---|
| 输入 | `results_v2/runs/*/summary.json`、`metrics.jsonl`；`results_v2/preds/*.npz`；`results_v2/robust_preds/*.npz`；`02_run_matrix.csv` |
| 输出 | §3.1–§3.6、§3.9 的 `confusion_*.npy` |
| 幂等 | 每次全量重建，结果只取决于输入文件 |
| 完整性检查 | 矩阵中状态为 SUCCEEDED 的正式 run 必须都有 test 行；每个臂的 seed 集合必须等于规定集合，否则该臂不输出并写入 `incomplete.md` |
| 复算一致性 | 由 npz 复算的 Accuracy / Macro-F1 与 `test_results.csv` 中记录值之差 ≤ 1e-9，否则报错 |
| bootstrap | 分析 seed 20261115；2000 次；按类分层；所有臂共用同一组重采样索引 |

### 4.2 `v2/stats.py`

| 需求 | 说明 |
|---|---|
| 检验 | `scipy.stats.ttest_rel`（两配置）或对逐 seed 的线性组合做 `ttest_1samp`（主效应、交互） |
| 配对键 | seed；两臂 seed 集合必须相同，否则报错 |
| Holm | 在 `family` 内对 `p_raw` 做 Holm 校正 |
| CI | `mean_diff ± t(0.975, df) * sd_diff / sqrt(n)` |
| 输出 | `contrasts.csv`；同时打印主家族的摘要表 |
| 对比定义 | 以代码内的显式表登记，与 `01_experiment_plan.md` §2.5 一一对应；不得在运行时根据结果增删 |

### 4.3 `v2/figures.py`

| 需求 | 说明 |
|---|---|
| 输入 | 只读 `results_v2/aggregate/`、`metrics.jsonl`、npz 与（Grad-CAM 用）checkpoint |
| 输出 | §5 的表与图；每张图同时输出 PDF、300 DPI PNG、`_source.csv` |
| 误差线 | 一律为 seed 间 SD 或 t 分布 CI，并在图注字段中写明是哪一种 |
| 定性抽样 | 严格按 `01_experiment_plan.md` §2.7；把抽到的 sample_id 写入 `results_v2/aggregate/qualitative_index.csv` |

---

## 5. 论文表图所需的原始数据清单

### 5.1 表

| 表 | 内容 | Claim | 原始数据 | 阶段 |
|---|---|---|---|---|
| T1 | 协议修复过程：pilot 各候选的 val Macro-F1（2 seeds）与入选结果 | C1 | `runs.csv`（`is_pilot=1`）、`pilot/select_S*.json` | P0 |
| T2 | 主析因：8 个变体的 test Acc / Macro-F1（均值 ± SD，5 seeds）与 val Macro-F1 | C2、C3 | `summary_by_arm.csv`（E2） | P0 |
| T3 | 同协议 backbone 对比（reproduced）：Acc、Macro-F1、Params、GFLOPs、CPU / GPU 延迟 | C1、C5 | `summary_by_arm.csv`（E2 的 V111、E4）、`efficiency.csv` | P0 |
| T4 | 文献对照（reported）：方法、年份、GTSRB Acc、输入尺寸、参数量、是否同协议 | C1 | `00_diagnosis.md` §1.3（数值须对照原文核实后填入；与 T3 分表，不得混排） | P0 |
| T5 | 统计检验：H1–H7 的差值、95% CI、t、原始 p、Holm p、dz | C2–C4 | `contrasts.csv`（`family=primary`） | P0 |
| T6 | 预算对照：V000、V011 在 30 与 90 epoch 的结果及其与 V100、V111 的差值 | C2 | `summary_by_arm.csv`（E2、E3）、`contrasts.csv` | P0 |
| T7 | 模块消融：8 个组合的 val / test 指标、GFLOPs | C6 | `summary_by_arm.csv`（E9 与 E2 的 V111）、`efficiency.csv`、`contrasts.csv`（`family=module`） | P1 |
| T8 | 增强分解：R1、R2、R4、R5、V100、V110、V101、V111 | C3 | `summary_by_arm.csv`（E10、E2）、`contrasts.csv`（`family=aug_decomp`） | P1 |
| T9 | 跨 backbone 析因：ResNet18、MobileNetV2 的 V000 / V011 / V100 / V111 | C7 | `summary_by_arm.csv`（E11、E4） | P1 |
| T10 | BelgiumTSC：各配置的 Acc / Macro-F1 | C8 | `summary_by_arm.csv`（E13）、`contrasts.csv`（`family=btsc`） | P1 |
| T11 | 冻结骨干 | C2 | `summary_by_arm.csv`（E15） | P2 |
| T12 | TSRD | C8 | `summary_by_arm.csv`（E17） | P2 |

### 5.2 图

| 图 | 内容 | Claim | 原始数据 | 阶段 |
|---|---|---|---|---|
| F1 | 训练曲线：V000、V100、V111、V000x3 的 train loss 与 val Macro-F1（均值 ± SD） | C2 | 各 run 的 `metrics.jsonl` | P0 |
| F2 | 主效应与交互：H1–H6 的差值与 95% CI（森林图） | C2、C3 | `contrasts.csv` | P0 |
| F3 | 鲁棒性曲线：四个扰动族下 V100 / V101 / V110 / V111 的 Macro-F1 随强度变化，标出增强范围 | C4 | `robustness.csv` | P0 |
| F4 | 精度–效率散点：Acc 对 Params、对 GFLOPs、对 CPU 延迟 | C5 | `summary_by_arm.csv`、`efficiency.csv` | P0 |
| F5 | 混淆矩阵（V111，行归一化） | 分析 | `confusion_E2_mnv3s_V111.npy` | P0 |
| F6 | 逐类 F1：V100 对 V111，并与 ResNet18 对照，按训练样本数排序 | 分析 | `per_class.csv` | P0 |
| F7 | 失败案例与 Grad-CAM | 分析 | `qualitative_index.csv`、checkpoint | P0 |
| F8 | 模块消融的组件贡献（主效应与 95% CI）；逐类 F1 的变化 | C6 | `contrasts.csv`、`per_class.csv` | P1 |
| F9 | 分辨率敏感性：Acc 与 GFLOPs 随输入尺寸变化，并标出低步幅 stem 的位置 | C1、C6 | `summary_by_arm.csv`（E12、E9）、`efficiency.csv` | P1 |
| F10 | 跨 backbone 的预训练效应与增强效应 | C7 | `contrasts.csv` | P1 |
| F11 | 增强强度敏感性 | C3 | `summary_by_arm.csv`（E14） | P2 |

### 5.3 必须随结果一并披露的事项

| 事项 | 数据来源 |
|---|---|
| v1 阶段测试集已被多次查看；v2 的全部选择只使用 val | `results_v2/test_access_log.csv`；`00_diagnosis.md` D7 |
| 训练集剔除了与测试集重复的一条 track；`nonoverlap` 视图的结果 | `data/manifests_v2/manifest_meta.json`；`test_results.csv` |
| 使用的是 Kaggle 式 PNG 版本的 GTSRB | `00_diagnosis.md` §0.2 |
| 模型取最后一个 epoch，不按 val 选 epoch | `01_experiment_plan.md` §2.2 |
| 无预训练组与预训练组使用同一套为微调选定的超参 | `01_experiment_plan.md` §2.3 |
| 基线只做了 2 个 lr 的检查，主模型做了 3 阶段 pilot | `pilot/select_*.json`、`baseline_lr.json` |
| 文献数字为 reported，协议不同，不可直接比较 | 表 T4 |
| 所有被门终止或未跑齐的实验 | `logs_v2/gates/`、`logs_v2/incomplete.md` |
