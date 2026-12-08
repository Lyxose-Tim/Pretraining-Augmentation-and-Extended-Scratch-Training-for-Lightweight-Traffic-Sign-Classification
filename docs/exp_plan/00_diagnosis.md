# 00 仓库审计与多角度诊断

- 审计日期：2026-11-15。审计方式：只读（未修改代码，未重跑任何会覆盖已有结果的内容）。
- 审计对象：`E:\Lyxose\Documents\Traffic Signs`（云端原路径 `/root/experiments/traffic_signs` 的本地拷贝）。
- 证据分级：`[REPO]` 仓库内已验证（注明文件:行）；`[LIT]` 文献，经检索核实；`[ASSUME]` 假设，方案中设有验证步骤；`UNKNOWN` 查不到。
- "复算"指本次审计用仓库内的原始文件（`summary.json`、`metrics.jsonl`、`predictions/*.jsonl`、manifests）重新计算，未使用任何模型推理。

---

## Phase 0：仓库与现状审计

### 0.1 代码结构

| 模块 | 文件 | 作用 | 依赖 | 证据 |
|---|---|---|---|---|
| 入口 | `pipeline.py` | `--phase audit/prepare/plan/smoke/train`；定义 8 个 AB-1 变体与 R1/R2/R4/R5/R8/T0/T2 | 调用 `scripts/train.py` | [REPO] `pipeline.py:8-17,27-40` |
| 训练 | `scripts/train.py` | 单 run 训练、早停、保存 `best.pt`/`last.pt`/`summary.json`/`metrics.jsonl` | `datasets/gtsrb.py`，`models/models.py` | [REPO] `scripts/train.py:22-48` |
| 数据 | `datasets/gtsrb.py` | 生成 manifests（track 级划分）、Dataset 与增强 | PIL，torchvision | [REPO] `datasets/gtsrb.py:13-41,43-61` |
| 模型 | `models/models.py` | MobileNetV3-Small / ResNet18 / MobileNetV2 / EfficientNet-B0 / 自定义 3 层 CNN | torchvision | [REPO] `models/models.py:5-21` |
| 评测 | `scripts/evaluate_legacy.py` | test 推理、逐样本预测落盘、双视图指标 | 同上 | [REPO] `scripts/evaluate_legacy.py:20-49` |
| Phase 1 调度 | `resume_pipeline.py`，`scripts/foreground_driver.py`，`scripts/manage_overlap_exception.py` | 队列、前台分片、重复样本白名单 | `fcntl`（仅 Linux） | [REPO] `scripts/foreground_driver.py:2` |
| Phase 2 分析 | `scripts/phase2_driver.py`，`scripts/phase2_analysis.py` | 资产审计、bootstrap/置换检验、扰动鲁棒性、Grad-CAM、CPU 延迟 | 同上 | [REPO] `scripts/phase2_analysis.py:68-184` |
| Phase 3/4 调度 | `scripts/phase34_driver.py` | 按 `results/schedule/phase34_registry.json` 逐任务训练 + 评估 | 同上 | [REPO] `scripts/phase34_driver.py:24-57` |

代码总量约 900 行，多为单行压缩写法；`tests/` 为空；不是 git 仓库（`git status` 报 fatal）。

### 0.2 数据

| 项 | 核实结果 | 证据 |
|---|---|---|
| 数据集版本 | GTSRB 的 Kaggle 式 PNG 版本：`train/<类>/*.png` + `Test.csv`（列 `ClassId`、`Path`）；不是官方 INI 的 ppm 包 | [REPO] `datasets/gtsrb.py:16,36-38` |
| 规模 | train 32609 / val 6600 / test 12630，43 类，坏文件 0 | [REPO] `data/manifests/audit.json` |
| 划分方式 | 训练文件名前两段（类_track）为 group，按 group 随机划分，每类 val 目标 15%，split seed 42 | [REPO] `datasets/gtsrb.py:20-31` |
| train–val 泄漏 | train 1087 条 track，val 220 条 track，交集 0；train–val SHA256 重复 0 | [REPO] 用 `data/manifests/*.csv` 复算 |
| train–test 泄漏 | 8 个文件 SHA256 完全相同，全部属于类 14 的同一条 track `00014_00023`（帧 0/3/6/7/10/13/16/19） | [REPO] `results/overlap_allowlist.json` 的 `overlaps` |
| 近重复风险 | 上述 track 共 30 帧，其余 22 帧与 test 中这 8 张是同一物理标志的相邻帧；test 本身无 track 信息，其他近重复 UNKNOWN | [REPO] 同上；[ASSUME] 由 track 结构推断 |
| 重复样本来源 | 是否为官方发布包固有问题 UNKNOWN | [REPO] `PLAN.md:30` |
| val 质量 | 每类 val 占比 15%–28.6%；每类最少 2 条 track（60 张）；类不平衡：train 每类 150–1890 张 | [REPO] 复算 |
| 本地可用性 | 本地拷贝不含图像；manifests 中路径为 `/root/rivermind-data/gtsrb/...` | [REPO] `data/manifests/train.csv` |

### 0.3 配置

| 项 | 值 | 证据 |
|---|---|---|
| 输入 | RGB 128×128，直接 Resize（不保持长宽比，不用 ROI），ImageNet 归一化 | [REPO] `datasets/gtsrb.py:46,58` |
| 优化 | AdamW，lr 3e-4，weight decay 1e-4，batch 64，FP32，无 LR scheduler，无 warmup | [REPO] `configs/base.yaml:7-12,17`，`scripts/train.py:31` |
| 训练长度 | 最多 15 epoch，patience 3，按 val Macro-F1 保存 `best.pt` | [REPO] `configs/base.yaml:9-10`，`scripts/train.py:42-44` |
| 几何增强 A | `RandomAffine(±8°, translate 5%, fill 128)`，以 p=0.5 施加 | [REPO] `datasets/gtsrb.py:47-50` |
| 光度增强 B | `ColorJitter(brightness 0.8–1.2, contrast 0.8–1.2)`，以 p=0.5 施加 | [REPO] `datasets/gtsrb.py:51-54` |
| 随机种子 | 训练 seed [42, 2026, 3407]；DataLoader generator 用 seed+100000；cudnn deterministic | [REPO] `configs/base.yaml:6`，`scripts/train.py:11-13,26` |
| 预训练权重 | torchvision `*_Weights.DEFAULT`（ImageNet-1K） | [REPO] `models/models.py:8` |
| 冻结骨干 | 仅 `classifier`/`fc` 可训练，BN 置 eval | [REPO] `scripts/train.py:28-36` |

### 0.4 已有结果

官方测试集全量视图，3 seeds 均值 ± 样本 SD，单位 %。来源：`results/runs/*/summary.json`（val、epoch）与 `results/aggregate/predictions/*.summary.json`（test），本次复算；AB-1 部分与 `results/aggregate/ablation_summary.csv` 一致。

| 配置 | 模型 | P/A/B 或说明 | test Macro-F1 | test Acc | val Macro-F1 | 实际 epoch |
|---|---|---|---|---|---|---|
| V000 | MobileNetV3-S | 0/0/0 | 84.85±3.93 | 89.64±3.07 | 84.35 | 10,15,15 |
| V001 | MobileNetV3-S | 0/0/1 | 87.53±1.53 | 91.43±0.63 | 87.05 | 15,15,15 |
| V010 | MobileNetV3-S | 0/1/0 | 86.51±5.57 | 90.55±4.01 | 87.12 | 7,15,15 |
| V011 | MobileNetV3-S | 0/1/1 | 88.50±4.18 | 92.37±2.77 | 90.05 | 15,15,9 |
| V100 | MobileNetV3-S | 1/0/0 | 95.17±1.36 | 96.50±1.00 | 95.32 | 8,14,15 |
| V101 | MobileNetV3-S | 1/0/1 | 93.98±1.86 | 96.08±0.83 | 95.24 | 11,6,12 |
| V110 | MobileNetV3-S | 1/1/0 | 96.02±1.02 | 97.43±0.39 | 97.03 | 12,14,13 |
| V111 | MobileNetV3-S | 1/1/1 | 96.35±0.66 | 97.33±0.50 | 96.46 | 12,15,15 |
| R1 | MobileNetV3-S | 预训练 + 仅旋转 | 95.41±0.64 | 97.24±0.55 | 96.79 | 15,15,11 |
| R2 | MobileNetV3-S | 预训练 + 仅平移 | 95.19±0.23 | 97.02±0.15 | 96.20 | 11,10,15 |
| R4 | MobileNetV3-S | 预训练 + 仅亮度 | 95.04±1.35 | 97.00±0.63 | 96.64 | 9,10,12 |
| R5 | MobileNetV3-S | 预训练 + 仅对比度 | 95.47±1.10 | 97.18±0.74 | 97.40 | 15,12,11 |
| R8 | MobileNetV3-S | 预训练 + 几何 + 模糊 | 95.23±0.54 | 96.91±0.47 | 95.63 | 8,15,7 |
| T0 | MobileNetV3-S | 冻结骨干，无增强 | 69.32±0.70 | 76.11±0.33 | 62.35 | 15,15,15 |
| T2 | MobileNetV3-S | 冻结骨干，A+B | 71.31±0.33 | 77.25±0.40 | 63.70 | 15,15,15 |
| PS1_LR0 | MobileNetV3-S | V111，lr 1e-4 | 93.07±1.24 | 95.60±0.71 | 94.50 | 14,15,8 |
| PS1_LR1 | MobileNetV3-S | V111，lr 3e-4（与 V111 逐位相同） | 96.35±0.66 | 97.33±0.50 | 96.46 | 12,15,15 |
| PS1_LR2 | MobileNetV3-S | V111，lr 1e-3 | 96.90±0.67 | 97.92±0.39 | 96.98 | 10,8,15 |
| PS1_G0 | MobileNetV3-S | V111，几何强度 0 | 93.42±1.41 | 95.94±0.80 | 94.56 | 15,8,9 |
| PS1_G1 | MobileNetV3-S | V111，几何强度 0.5 倍 | 94.87±0.88 | 96.76±0.91 | 95.71 | 8,7,15 |
| PS1_G2 | MobileNetV3-S | V111，几何强度 1 倍（与 V111 逐位相同） | 96.35±0.66 | 97.33±0.50 | 96.46 | 12,15,15 |
| PS1_G3 | MobileNetV3-S | V111，几何强度 1.5 倍 | 93.94±1.03 | 96.34±0.49 | 95.60 | 10,8,6 |
| PS1_B0 | MobileNetV3-S | V111，光度强度 0 | 95.29±0.87 | 96.68±0.59 | 96.55 | 12,12,13 |
| PS1_B1 | MobileNetV3-S | V111，光度强度 0.5 倍 | 95.28±1.41 | 97.00±0.99 | 95.62 | 11,14,8 |
| MB1_resnet18_OFF | ResNet18 | 预训练，无增强 | 98.63±0.12 | 99.00±0.08 | 99.11 | 10,11,7 |
| MB1_resnet18_AB | ResNet18 | 预训练，A+B | 98.52±0.13 | 98.88±0.04 | 98.86 | 8,10,8 |
| MB1_efficientnet_b0_OFF | EfficientNet-B0 | 预训练，无增强 | 97.59±0.63 | 98.42±0.38 | 98.29 | 8,9,15 |
| MB1_efficientnet_b0_AB | EfficientNet-B0 | 预训练，A+B | 98.38±0.86 | 98.84±0.39 | 98.75 | 11,12,8 |
| MB1_mobilenet_v2_OFF | MobileNetV2 | 预训练，无增强 | 96.85±0.45 | 97.86±0.52 | 96.97 | 5,14,6 |
| MB1_mobilenet_v2_AB | MobileNetV2 | 预训练，A+B | 97.13±0.95 | 98.02±0.43 | 97.69 | 7,15,6 |
| MB1_cnn_OFF | 自定义 3 层 CNN | 随机初始化，无增强 | 26.63±4.23 | 40.02±4.59 | 24.72 | 10,15,15 |
| MB1_cnn_AB | 自定义 3 层 CNN | 随机初始化，A+B | 27.65±0.66 | 41.91±1.01 | 25.01 | 15,15,15 |

其他已有产物：

| 产物 | 内容 | 来源 |
|---|---|---|
| 配对检验 | 5 项对比的图片级 bootstrap CI 与置换 p（Holm）；V111−V110 = +0.33 pp，p=0.034 | [REPO] `results/aggregate/contrasts.csv` |
| 交互 | 逐 seed 的 I_AB = −0.62 / +4.90 / +0.30 pp | [REPO] `results/aggregate/interaction.csv` |
| 鲁棒性 | V100/V101/V110/V111 × 3 seeds × 26 条件，共 312 行 | [REPO] `results/aggregate/robustness_results.csv` |
| 延迟 | 单线程 CPU FP32 batch 1：V100_s42 4.29 ms，V111_s42 4.38 ms | [REPO] `results/aggregate/latency.csv` |
| 定性 | 4 类案例各 2 张 × 2 模型 × Grad-CAM/遮挡，共 32 张图 | [REPO] `results/figures/qualitative/`，`results/aggregate/case_index.json` |
| 参数量 | MobileNetV3-S 1,561,931；MobileNetV2 2,278,955；EfficientNet-B0 4,062,631；ResNet18 11,198,571；自定义 CNN 99,243 | [REPO] 各 `summary.json` 的 `parameters` |
| 单 run 耗时 | MobileNetV3-S 约 25.9 s/epoch；98 个 run 合计 7.4 GPU-h | [REPO] `results/schedule/compute_budget.csv`；各 `summary.json` 的 `training_seconds` |

### 0.5 环境

| 项 | 值 | 证据 |
|---|---|---|
| 运行平台 | 云端 Linux 5.15，glibc 2.35；本地拷贝在 Windows 11，仅用于阅读 | [REPO] `environment.json` |
| 软件 | Python 3.12.13，torch 2.12.1+cu130，torchvision 0.27.1+cu130，numpy 2.4.4 | [REPO] `environment.json` |
| 硬件 | RTX 3090 24 GB ×1，256 逻辑核 | [REPO] `environment.json` |
| 依赖文件 | `requirements.txt` 仅 torch/torchvision 锁版本，其余未锁 | [REPO] `requirements.txt` |
| 可复现性 | PS1_G2、PS1_LR1 与 V111 三个 seed 的 val/test 指标逐位相同，同配置重跑可复现 | [REPO] 对比各 `summary.json` 与 `predictions/*.summary.json` |
| 可移植性 | 路径硬编码 `/root/...`；调度脚本依赖 `fcntl`，Windows 不可运行 | [REPO] `pipeline.py:7`，`configs/base.yaml:1-2`，`scripts/phase34_driver.py:2` |
| 云端现状 | 用户确认原实例仍在、数据与 ckpt 在位（决策 7A）；执行前仍由 S0.1 探针核实 | 用户确认；[ASSUME] |
| 平台限制 | 历史上后台进程被平台回收，因此采用 ≤12 分钟的前台分片 | [REPO] `EXECUTION_REPORT.md:42-44`，`PLAN.md:109-110` |

### 0.6 进度（无 git，依据报告与注册表时间戳重建）

| 时间（UTC） | 事件 | 状态 | 证据 |
|---|---|---|---|
| 11-07 03:52 | 3 个 legacy run（seed 42 的 V000/V100/V111）完成并评过 test | 已验证，但无 config 快照 | [REPO] `EXECUTION_REPORT.md:3-15,29` |
| 11-07 08:39 | 审计发现 8 个 train–test 重复，训练暂停，随后建立白名单 | 已验证 | [REPO] `RESULTS.md:18-30` |
| 11-07 09:36–16:44 | 前台驱动补完 AB-1 的其余 21 个 run 及双视图评估 | 已验证，已汇总 | [REPO] `results/schedule/chunk_*.json`，`ablation_summary.csv` |
| 11-08 10:22–15:21 | Phase 2 的 317 项分析任务完成 | 已验证，已汇总 | [REPO] `results/schedule/task_registry.json` |
| 11-08 15:59–11-11 10:36 | Phase 3（21 run）与 Phase 4（51 run）训练 + 评估 | 只是跑过：无汇总表，无结论 | [REPO] `results/schedule/phase34_registry.json` |
| 未完成 | PS1_B2 的 s2026/s3407 与 B3×3 未训练；PS1_B2_s42 未评估 | 待办 | [REPO] 同上 |
| 从未执行 | 预算复核 MB-2、BelgiumTSC 迁移 T4.4、可选网格 T4.2x | 计划内但未入注册表 | [REPO] `PLAN.md:92-94` |

---

## Phase 1：多角度诊断

### 1.1 按严重度排序的总表

| # | 维度 | 发现的问题 | 严重度 | 证据 | 修复动作（对应方案步骤） |
|---|---|---|---|---|---|
| D1 | 创新性 | 无方法贡献，仅标准预训练 + 标准增强的 2³ 析因；近年轻量模型报告 98.41%–99.66%，本项目主模型 97.33% | 严重 | [REPO] §0.4；[LIT] §1.3 | 定位为"实证主线 + 有决策门的轻量适配模块"（决策 1C）；E9 |
| D2 | 实验设计 | 主模型被同协议基线全面压制：V111（97.33% acc）低于不加增强的 ResNet18（99.00%）、EfficientNet-B0+AB（98.84%）、MobileNetV2+AB（98.02%）。V111 的 train loss 0.003–0.007 而 val loss 0.10–0.19，val F1 逐 epoch 抖动 2–3 pp | 严重 | [REPO] `results/runs/V111_s42/metrics.jsonl`；§0.4 | E1 协议修复 pilot（S2.1–S2.4）；[ASSUME] BN momentum=0.01 是原因之一，S2.2 验证 |
| D3 | 实验设计 | 训练预算混淆：AB-1 有 12/24 个 run 跑满 15 epoch，无预训练组 9/12 跑满且 val 仍在上升（如 V000_s2026 最后一轮 val 87.7 为最高）。"预训练 +10.32 pp"与"未收敛"无法区分；计划内的 MB-2 未执行 | 严重 | [REPO] 各 `summary.json` 的 `epochs`；`PLAN.md:93`；[LIT] He 2019 | protocol v2 取消早停并延长；E3 给无预训练组 3 倍预算（S5.1） |
| D4 | 结果有效性 | 显著性在 seed 层面不成立：bootstrap/置换只对测试图片重采样，把 3 个 checkpoint 当固定量，忽略 seed 方差。seed 级配对差值见 §1.2，只有 V100−V000 超过 df=2 的临界值 | 严重 | [REPO] `scripts/phase2_analysis.py:68-81`；§1.2；[LIT] Bouthillier 2021 | 5 seeds；主检验改为 seed 级 paired t-test（S9.1）；G3 决定是否扩到 10 seeds |
| D5 | 对比实验 | 自定义 CNN 基线未训练起来：15 epoch 后 train loss 1.35–1.6，F1 约 27% | 中 | [REPO] `results/runs/MB1_cnn_*/metrics.jsonl`；`models/models.py:16-20` | 删除该基线，换 ShuffleNetV2-x1.0 作为轻量对照（E4） |
| D6 | 实验设计 | 超参不是在 val 上选的：lr=1e-3 的 val F1 96.98 高于 3e-4 的 96.46，主协议仍用 3e-4；敏感性扫描在主矩阵之后才做，且只做了 V111 | 中 | [REPO] PS1_LR2 与 V111 的 `summary.json` | pilot 前置，冻结 protocol v2 后才跑主矩阵（S2.4） |
| D7 | 实验设计 | 测试集已暴露：98 个 run 全部评过 test，后续计划在看过 test 后制定 | 中 | [REPO] `PLAN.md:119-120` | v2 所有选择只用 val；test 由带守卫的脚本一次性评估（S8.1）；v1 结果降级为 pilot 并如实披露 |
| D8 | 步骤逻辑 | 依赖链断裂：缺"基线复现到文献水平"；预算复核被跳过即进入机制/跨模型实验；Phase 3/4 的 72 个 run 无汇总 | 中 | [REPO] `results/aggregate/` 无 mechanism/main_benchmark 等文件 | 新依赖链见 §1.4 |
| D9 | 数据 | val 对稀有类很弱（每类最少 2 条 track），叠加 patience=3，早停噪声大；冻结骨干组 val F1 62–64% 而 test 69–71%，差距未解释 | 中 | [REPO] 复算；T0/T2 的 `summary.json` | v2 固定 epoch、取最后一轮 checkpoint，不按 val 挑 epoch |
| D10 | 补充分析 | 效率证据不足：只有 MobileNetV3-S 的单线程 CPU 延迟；无 FLOPs、无 GPU 延迟、无其他 backbone | 中 | [REPO] `results/aggregate/latency.csv` | E7（S8.3） |
| D11 | 补充分析 | 鲁棒性覆盖不足：只有 4 个 MobileNetV3 变体；亮度/对比度 0.8、1.2 落在训练增强 B 的范围内；R8 与其他 backbone 未评扰动；没有汇总性指标 | 中 | [REPO] `scripts/phase2_driver.py:5-6` | E6（S8.2）：区分范围内/范围外，报告相对下降 |
| D12 | 补充分析 | 类级短板明显却无图表：V111 的类 27 F1 77.2%（ResNet18 96.0%）、类 30 89.5%、类 42 89.6%；最多的混淆是限速类 3→5、2→3、8→5、1→5 | 中 | [REPO] 由 `predictions/V111_s*.jsonl` 复算 | 补混淆矩阵与逐类 F1（S9.2）；作为适配模块的设计依据（E9） |
| D13 | 泛化 | 只有单数据集；BelgiumTSC 未执行 | 中 | [REPO] `PLAN.md:94` | E13（决策 5B） |
| D14 | 工程 | 无版本管理；路径硬编码；三处文档互相矛盾（PLAN 写 Phase 3/4 PENDING；docx 写 PS1_B1 未跑而注册表显示完成；allowlist 哈希在 `PLAN.md:29` 与 `RESULTS.md:30` 不同） | 中 | [REPO] 如左 | S0.2 建 git；v2 代码独立成包，输出到 `results_v2/`；以 run matrix + `runs.csv` 为唯一真相源 |
| D15 | 定性分析 | Grad-CAM 只取 seed 42、每类取排序后前 2 张，无代表性；延迟 p95 由 3 个数算出 | 轻 | [REPO] `scripts/phase2_analysis.py:145,183` | 预注册随机抽样；延迟报 median + IQR（S8.3，S9.2） |
| D16 | 数据 | 8 个重复样本对指标影响约 0.002 pp，但训练时未剔除，且同 track 其余 22 帧为近重复 | 轻 | [REPO] `ablation_summary.csv`；`overlap_allowlist.json` | v2 训练集剔除整条 track `00014_00023`（S0.4，决策 8C 的加强版） |
| D17 | 实验设计 | 增强以 p=0.5 施加，实际只有一半样本被增强，强度偏弱；属于设计选择但文档未说明 | 轻 | [REPO] `datasets/gtsrb.py:50,54` | v2 保持 p=0.5 以与 v1 可比，并在协议中写明 |

应保留的做法：track 级划分；逐样本预测全量落盘；checkpoint 哈希；Macro-F1 与 Acc 双指标；确定性训练；双视图敏感性分析。

### 1.2 seed 级配对差值（D4 的证据）

由 `results/aggregate/test_results_extended.csv`（官方全量视图）复算，单位 pp。df=2 时双侧 α=0.05 的临界 |t| 为 4.30。

| 对比 | seed 42 | seed 2026 | seed 3407 | 均值 | SD | t | 是否过临界值 |
|---|---|---|---|---|---|---|---|
| V100 − V000 | +12.59 | +6.98 | +11.39 | +10.32 | 2.95 | 6.06 | 是 |
| V111 − V100 | +2.03 | +0.59 | +0.90 | +1.17 | 0.76 | 2.67 | 否 |
| V111 − V101 | +1.14 | +4.53 | +1.44 | +2.37 | 1.88 | 2.18 | 否 |
| V110 − V100 | +1.76 | −0.37 | +1.14 | +0.84 | 1.09 | 1.33 | 否 |
| V101 − V100 | +0.90 | −3.95 | −0.53 | −1.19 | 2.49 | −0.83 | 否 |
| V111 − V110 | +0.28 | +0.95 | −0.23 | +0.33 | 0.60 | 0.97 | 否 |

现有报告对 V111−V110 给出的 p=0.034（`contrasts.csv`）是在固定这 3 个 checkpoint 的条件下得到的，不能推广到"重新训练也成立"。

### 1.3 创新性：相关工作对照

| # | 工作 | 年份 | 报告结果 | 与本项目的关系 | 链接 |
|---|---|---|---|---|---|
| L1 | Man vs. computer: Benchmarking ML algorithms for traffic sign recognition（Stallkamp 等） | 2012 | GTSRB 基准与人类对照；人类 98.84% 这一数值本次未核实（官方榜单页抓取失败），记 UNKNOWN | 评测协议来源 | https://www.ini.rub.de/upload/file/1470692859_c57fac98ca9d02ac701c/stallkampetal_gtsrb_nn_si2012.pdf |
| L2 | Multi-column deep neural network for traffic sign classification（Cireşan 等） | 2012 | 99.46% | 14 年前即超过本项目主模型 | https://swov.nl/en/publicatie/multi-column-deep-neural-network-traffic-sign-classification |
| L3 | Deep neural network for traffic sign recognition systems: spatial transformers and stochastic optimisation（Arcos-García 等） | 2018 | 99.71%，开源 | 强 CNN 参照 | https://www.pubmed.gov/29427842/ |
| L4 | A Lightweight CNN Architecture for Traffic Sign Recognition in Urban Road Networks（Electronics 12(8):1802） | 2023 | GTSRB 98.41%，BelgiumTS 92.06% | 最接近的轻量化竞品；C1 的可比下限 | https://mdpi.com/2079-9292/12/8/1802 |
| L5 | Traffic Sign Recognition Using Local Vision Transformer（Farzipour 等） | 2023 | 99.66% | 近年高精度参照 | https://arxiv.org/abs/2311.06651v1 |
| L6 | E-MobileViT: a lightweight model for traffic sign recognition | 2025 | GTSRB 99.61%，BTSD 99.26%，TSRD 97.34%；参数量 UNKNOWN | 轻量 + 多数据集的范例 | https://api.crossref.org/works/10.1007%2FS44244-025-00024-2 |
| L7 | Enhancing Traffic Sign Recognition with Tailored Data Augmentation（Alsiyeu 等） | 2024 | 针对类不平衡与实例稀缺的增强 | 增强方向已有专门工作 | https://arxiv.org/abs/2406.03576v1 |
| L8 | Rethinking ImageNet Pre-training（He 等，ICCV） | 2019 | 预训练主要加快收敛，训练足够久时不一定提高最终精度 | 质疑现有"预训练 +10 pp"（D3） | https://openaccess.thecvf.com/content_ICCV_2019/html/He_Rethinking_ImageNet_Pre-Training_ICCV_2019_paper.html |
| L9 | Accounting for Variance in Machine Learning Benchmarks（Bouthillier 等，MLSys） | 2021 | 初始化等方差来源会导致误判改进 | 支撑 D4 的修复 | https://arxiv.org/abs/2103.03098 |
| L10 | Benchmarking Neural Network Robustness to Common Corruptions and Perturbations（Hendrycks & Dietterich，ICLR） | 2019 | 常见扰动鲁棒性评测范式 | 鲁棒性协议参照 | https://arxiv.org/abs/1903.12261 |
| L11 | torchvision `mobilenetv3.py` 源码 | — | 默认 `BatchNorm2d(eps=0.001, momentum=0.01)`；MobileNetV3-Small ImageNet 版 2,542,856 参数、0.057 GFLOPs | D2 假设的依据；换 43 类头后参数量 1,561,931 与仓库一致 | https://raw.githubusercontent.com/pytorch/vision/main/torchvision/models/mobilenetv3.py |

结论：

| 问题 | 判断 | 证据等级 |
|---|---|---|
| 现有贡献点是否被覆盖 | "预训练有用""几何增强有用"是领域常识，已被覆盖 | [LIT] L4–L8 |
| 是否存在可立足的空白 | 检索未发现近年工作在 GTSRB 上以多 seed、seed 级检验隔离"几何 vs 光度 × 预训练 × 训练预算"；可作为实证贡献 | [ASSUME] 基于有限检索；S9.3 汇报前补检 |
| 每个创新点需要的证据 | 实证主线：对等预算 + ≥5 seeds + seed 级检验 + 跨 backbone。适配模块：2³ 消融 + 替代设计（提高输入分辨率）+ 效率代价 | — |
| 最小改动的提升路径 | 在 MobileNetV3-S 上加三件：低步幅 stem、多尺度特征融合头、类别均衡采样；均针对 D12 的类级短板 | [ASSUME] G4 验证 |
| 风险 | 三件都是已知技巧，新颖性有限；若 pilot 无增益则回退到纯实证定位 | — |

待补核（S9.3 前完成，不阻塞实验）：Heliyon 2024 的 ConvNeSe（检索摘要称 99.85%）与一篇 MobileNetV3 + 坐标注意力 + 剪枝的 MDPI 论文（检索摘要称 97.09%→97.37%），本次只见摘要未读原文，不得在核实前引用数值。

### 1.4 步骤逻辑：依赖关系

现状与修复后的依赖链对比：

| 环节 | 现状 | 问题 | 修复后顺序 |
|---|---|---|---|
| 环境与数据探针 | 做过 | 无版本管理 | ① S0 |
| 基线复现到文献水平 | 缺失 | 主模型 97.3% 即开始做消融 | ② S2 协议修复 pilot（门 G1） |
| 超参选择 | 在主矩阵之后 | 顺序颠倒 | ② 同上，并做基线公平性检查 S3（门 G2） |
| 主结果 | 已做（3 seeds） | 预算混淆、seed 不足 | ③ S4 主析因（门 G3） |
| 预算对照 | 被跳过 | D3 | ④ S5 |
| 对比 | 已做，未汇总 | 基线之一无效 | ⑤ S6 |
| 有效性检查 | 仅重复样本敏感性 | 无 sanity check | ⑥ S7 |
| test 评估 | 每个 run 训练完即评 | 暴露 | ⑦ S8.1 一次性评估（门 G5） |
| 鲁棒性 / 效率 | 部分 | D10、D11 | ⑧ S8.2、S8.3 |
| 统计与分析 | 图片级 | D4 | ⑨ S9 |
| 方法模块与消融 | 无 | D1 | ⑩ S10（门 G4） |
| 泛化 | 无 | D13 | ⑪ S11–S14 |

### 1.5 各维度逐项结论

| 维度 | 必查问题 | 结论 | 证据 | 对应修复 |
|---|---|---|---|---|
| 实验设计 | 评测协议是否为领域标准 | 官方 test 12630 张 + Acc 是标准；Macro-F1 为附加指标，合理 | [REPO] §0.2；[LIT] L1 | 保留，Acc 用于与文献对照 |
| 实验设计 | 划分是否泄漏 | train–val 无泄漏；train–test 有 8 个精确重复 + 同 track 近重复 | [REPO] §0.2 | S0.4 |
| 实验设计 | 与 baseline 的预算、增强、backbone、预训练是否一致 | 一致（同一脚本同一配置），但协议本身对 MobileNetV3 不利 | [REPO] `scripts/phase34_driver.py:44` | S2、S3 |
| 实验设计 | 超参是否在 val 上选 | 否（D6） | [REPO] | S2.4 |
| 实验设计 | 指标是否匹配任务 | 匹配；类不平衡下 Macro-F1 有意义 | [REPO] §0.2 | 保留 |
| 实验设计 | 训练与评估设置是否一致 | 一致（同 Resize 与归一化）；鲁棒性评估的扰动在原分辨率上施加后再 Resize | [REPO] `scripts/phase2_analysis.py:103-119` | v2 沿用并写明 |
| 结果有效性 | 多 seed 与均值 ± SD / CI | 3 seeds，有 SD，无 seed 级 CI | [REPO] | 5 seeds + t 分布 CI |
| 结果有效性 | 显著性检验 | 有，但抽样单位选错（D4） | [REPO] | S9.1 |
| 结果有效性 | 提升幅度是否大于波动 | 仅预训练效应大于波动；增强相关效应均在 1–2 个 SD 内 | [REPO] §1.2 | 同上 |
| 结果有效性 | baseline 复现值与原文差距 | 没有复现任何文献方法；torchvision 基线无"原文 GTSRB 数字"可比 | [REPO] | 文献数字单列为 reported，不与 reproduced 混表 |
| 结果有效性 | 训练是否收敛 | 无预训练组未收敛；预训练组 val 抖动大 | [REPO] D2、D3 | S2、S5 |
| 结果有效性 | sanity check | 无标签打乱；随机初始化有（P=0 组）；冻结骨干有（T0/T2） | [REPO] | S7.1 |
| 结果有效性 | cherry-pick 风险 | 低：全部 seed 与配置均落盘并报告；定性案例选取规则固定但无代表性 | [REPO] | 预注册抽样（S9.2） |
| 消融 | 组件级 leave-one-out + 逐步叠加 | 2³ 析因已覆盖 P/A/B；但没有方法组件可消融 | [REPO] | E2；E9 的 2³ 模块消融 |
| 消融 | 替代设计 | 无 | [REPO] | E12（提高分辨率对比低步幅 stem） |
| 消融 | 超参敏感性 | 有但不完整，且在旧协议下 | [REPO] §0.6 | E14（P2） |
| 对比 | baseline 选择标准 | torchvision 标准网络，开源、同设定；缺近 3 年专用方法的复现 | [REPO] | 同协议基线 4 个；文献方法只作 reported 引用 |
| 对比 | reproduced 与 reported 区分 | 现有文档未涉及文献数字 | [REPO] | 见 `03_result_schema.md` 表 T3、T4 |
| 补充分析 | 效率 | 不足（D10） | [REPO] | S8.3 |
| 补充分析 | 跨数据集 / 跨 backbone | 跨 backbone 有数据未汇总；跨数据集无 | [REPO] | E4、E11、E13 |
| 补充分析 | 定性、混淆矩阵、失败案例、训练曲线 | 有 Grad-CAM；无混淆矩阵、无训练曲线图 | [REPO] `results/figures/` | S9.2 |

---

## 用户决策记录（2026-11-15）

| 题 | 决策 | 对方案的影响 |
|---|---|---|
| 1 定位 | C：实证主线 + 有决策门的适配模块 | P0 独立成文；E9 受 G4 约束 |
| 2 协议 | A：允许改协议并重跑，v1 降级为 pilot | 新建 `v2/` 代码与 `results_v2/`，v1 产物只读 |
| 3 主模型 | A：MobileNetV3-Small | 重模型作为精度上界参照 |
| 4 seeds | A：5 个，关键对比按预注册规则扩到 10 | G3 |
| 5 跨数据集 | B：BelgiumTSC 进 P1；TSRD 放 P2 | E13、E17 |
| 6 时间 | 实验在 11-30 至 12-15 之间完成即可 | P0 目标 11-25，P1 目标 12-05，缓冲至 12-15 |
| 7 云端 | A：原实例在位 | S0.1 仍做探针 |
| 8 重复样本 | C：v2 训练集剔除重复 | 加强为剔除整条 track `00014_00023`（30 张），理由见 D16；如只想剔除 8 张，改 S0.4 的一个参数即可 |
