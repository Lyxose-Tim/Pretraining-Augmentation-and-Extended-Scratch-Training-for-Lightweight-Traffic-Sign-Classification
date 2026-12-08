# 01 实验方案（主文件）

- 适用对象：下游执行 agent。本文件给出全部设计决策，执行时不得自行改动任何预注册内容。
- 工程根目录（下文记为 `$ROOT`）：`/root/experiments/traffic_signs`。所有命令在 `$ROOT` 下执行。
- 配套文件：`00_diagnosis.md`（为什么这样做）、`02_run_matrix.csv`（每个 run 一行）、`03_result_schema.md`（结果格式）、`04_risk_and_gates.md`（决策门与风险）。
- 本方案只覆盖实验，不涉及论文撰写。

---

## 0. 执行 agent 守则（必须逐条遵守）

| # | 守则 |
|---|---|
| R1 | **seed 固定并记录**：只使用 §2.4 列出的 seed；每个 run 的 seed 写入 `summary.json` 与 `runs.csv`。不得增删 seed，不得因结果不好换 seed。 |
| R2 | **每步留痕**：每个 Step 结束时在 `logs_v2/steps/<step_id>.md` 写明执行的命令、起止时间、产出路径、验收结果；每个 run 目录保存解析后的 `config.yaml` 快照与 `env.json`。 |
| R3 | **每次代码改动单独 commit**：commit message 以 `[<step_id>]` 开头，例如 `[S1.1] add v2 training package`。训练 run 的 `summary.json` 必须记录当时的 git commit。 |
| R4 | **不得用测试集做任何选择**：超参、checkpoint、组件取舍、是否扩 seed，全部只看 val。test 只能通过 `python -m v2.evaluate` 访问，且只在 S8.1、S15.1 两个时点。 |
| R5 | **决策门未通过立即停止并汇报**：按 `04_risk_and_gates.md` 的规则判定；判定为 STOP 时停止后续所有依赖步骤，写 `logs_v2/gates/<gate_id>.md` 后向用户汇报，不得自行调整阈值、改规则或绕过。 |
| R6 | **v1 产物只读**：不得写入或删除 `results/`、`logs/`、`configs/*.yaml`、`data/manifests/`、`scripts/`、`datasets/`、`models/`、`pipeline.py`。所有新内容只进 `v2/`、`configs/v2/`、`data/manifests_v2/`、`results_v2/`、`logs_v2/`。 |
| R7 | **选择由脚本做，不由人做**：所有"从若干候选里选一个"的动作都通过 `python -m v2.select` 完成，脚本按本文件的规则计算并把依据写入 JSON。 |
| R8 | **不报告不完整的实验**：某个配置若没有跑齐规定的全部 seed，则整个配置不进入任何表格，并在 `logs_v2/incomplete.md` 列出。 |
| R9 | **全部结果都报告**：预注册的每一项对比，无论方向与显著性，都写入 `contrasts.csv`。不得删行。 |
| R10 | **遇到本文件未覆盖的情况**：停止并汇报，不得自行设计。 |

---

## 1. 目录与命名约定

| 路径 | 内容 |
|---|---|
| `v2/` | 新代码包（规格见附录 A） |
| `configs/v2/base.yaml` | pilot 阶段的基础配置（内容见附录 C） |
| `configs/v2/protocol_v2.yaml` | G1 通过后冻结的正式协议，由 `v2.select --stage freeze` 生成 |
| `data/manifests_v2/` | `train_v2.csv`、`val.csv`、`test.csv`（后两者从 v1 复制）、BelgiumTSC 清单 |
| `results_v2/runs/<run_id>/` | 每个训练 run：`config.yaml`、`env.json`、`metrics.jsonl`、`summary.json`、`val_pred.npz`、`checkpoints/{last.pt,final.pt}` |
| `results_v2/pilot/` | 选择结果：`incumbent_S1.yaml`、`incumbent_S2.yaml`、`baseline_lr.json`、`module_final.json` 及各自的决策依据 |
| `results_v2/preds/`、`results_v2/robust_preds/` | test 预测（npz） |
| `results_v2/aggregate/`、`results_v2/figures/`、`results_v2/tables/` | 汇总、图、表 |
| `results_v2/PROTOCOL_FROZEN.json`、`results_v2/test_access_log.csv`、`results_v2/registry.json` | 协议冻结凭证、test 访问日志、run 状态 |
| `logs_v2/` | `<run_id>.log`、`steps/`、`gates/` |

run_id 规则：`<实验ID>_<arch 简称>_<变体>[_附加]_s<seed>`，与 `02_run_matrix.csv` 的 `run_id` 列逐字一致。arch 简称：`mnv3s` = `mobilenet_v3_small`，其余用 torchvision 函数名。

变体记号：`V<P><A><B>`，P=ImageNet 预训练，A=几何增强，B=光度增强；`M<L><M><C>` 表示适配模块的三个组件（低步幅 stem / 多尺度融合头 / 类别均衡采样）。

---

## 2. 预注册（跑之前确定，之后不得更改）

### 2.1 数据与划分

| 项 | 规定 |
|---|---|
| 训练集 | `data/manifests_v2/train_v2.csv` = v1 的 `train.csv` 去掉 track `00014_00023` 的全部 30 张，预期 32579 行 |
| 验证集 | v1 的 `val.csv` 原样，6600 行 |
| 测试集 | v1 的 `test.csv` 原样，12630 行；主视图 `official_full`；附加视图 `nonoverlap`（去掉 `results/overlap_allowlist.json` 中的 8 个 test 样本，12622 行） |
| BelgiumTSC | 官方 Training 全量训练，官方 Testing 评估；不划 val，不调任何超参 |

### 2.2 指标

| 项 | 规定 |
|---|---|
| 主指标 | test `official_full` 上的 Macro-F1（43 类，`zero_division=0`） |
| 次指标 | Top-1 Accuracy（用于与文献对照）；逐类 F1 |
| 模型选择 | 取**最后一个 epoch** 的权重 `final.pt`；不按 val 挑 epoch；不早停 |
| pilot 选择指标 | 最后一个 epoch 的 val Macro-F1，对 2 个 pilot seed 取均值 |
| 鲁棒性指标 | 见 §2.6 |
| 效率指标 | Params、GFLOPs（128×128）、CPU 单线程 batch 1 延迟、GPU batch 1 延迟、GPU batch 256 吞吐 |

### 2.3 协议选择规则（pilot）

pilot 只在 MobileNetV3-Small、V111 配置、2 个 pilot seed 上做，只看 val。

| 阶段 | 候选 | 选择规则 |
|---|---|---|
| S1 学习率与调度 | ① constant lr 3e-4；② cosine lr 3e-4；③ cosine lr 1e-3；④ cosine lr 2e-3（cosine 均带 1 epoch 线性 warmup，全部 30 epoch） | 取 pilot 选择指标最高者；若前两名差距 < 0.10 pp，优先 cosine，再优先较小 lr |
| S2 BN momentum | 在 S1 胜者上比较 0.1 与默认值 | 仅当 0.1 的均值高出 ≥ 0.20 pp **且**两个 seed 都不低于默认值时采用，否则保持默认 |
| S3 label smoothing | 在 S2 胜者上比较 0.1 与 0 | 同 S2 的规则 |
| 基线 lr | 每个基线 arch 在冻结协议下比较 lr 3e-4 与 1e-3 | 取均值较高者；差距 < 0.10 pp 时取 3e-4 |

### 2.4 seeds

| 用途 | seed | 说明 |
|---|---|---|
| pilot（只用于选择，永不评 test） | 101, 202 | 与正式 seed 不重叠，避免选择偏差 |
| 正式 | 42, 2026, 3407, 1337, 9001 | 所有进入论文表格的 run |
| 扩展（G3 触发时） | 314, 1618, 2718, 4242, 8086 | 仅用于 V100/V101/V110/V111 四臂 |
| 分析 | 20261115 | bootstrap、定性抽样 |

### 2.5 统计检验

| 项 | 规定 |
|---|---|
| 抽样单位 | 训练 seed（同一 seed 的两个配置配对） |
| 主检验 | 双侧 paired t-test，α=0.05，df = n−1 |
| 选择理由 | 仓库证据表明 seed 间方差是主导误差源（`00_diagnosis.md` §1.2）；n=5 时符号翻转置换检验的最小双侧 p 为 0.0625，无法达到 0.05；对 5 个 seed 做 bootstrap 覆盖率不可靠 |
| 报告内容 | 差值均值、SD、t、df、原始 p、Holm 校正 p、t 分布 95% CI、效应量 dz = 均值/SD |
| 多重比较 | 每个检验家族内做 Holm 校正；家族定义见下表 |
| 描述性补充 | 图片级分层 bootstrap（2000 次，按类分层，所有配置共用同一组重采样索引）给出 95% 百分位区间；必须标注"以已训练模型为条件，不含训练随机性" |
| 措辞约束 | 只有 Holm 校正后 p < 0.05 才可写"显著"；否则写"未检出显著差异"，并给出 CI |

主检验家族（P0，共 7 项，Holm 校正）：

| ID | 定义（均为 test Macro-F1，单位 pp） | Claim |
|---|---|---|
| H1 | E2 的 V100 − E2 的 V000（同为 30 epoch） | C2 |
| H2 | E2 的 V100 − E3 的 V000x3（无预训练组 90 epoch） | C2 |
| H3 | 几何主效应（P=1）：(V110+V111)/2 − (V100+V101)/2 | C3 |
| H4 | 光度主效应（P=1）：(V101+V111)/2 − (V100+V110)/2 | C3 |
| H5 | 交互（P=1）：V111 − V110 − V101 + V100 | C3 |
| H6 | V111 − V100 | C3 |
| H7 | V111 − V100 在范围外扰动上的平均 Macro-F1（`mF1_out`，见 §2.6） | C4 |

P1 检验家族：

| 家族 | 项 | Claim |
|---|---|---|
| 模块（4 项，Holm） | `@MODULE_FINAL` − M000；2³ 消融中 L、M、C 各自的主效应 | C6 |
| 增强分解（4 项，Holm） | R1、R2、R4、R5 各自 − V100 | C3 |
| 跨 backbone（每个 arch 2 项，Holm） | V100 − V000；V111 − V100 | C7 |
| BelgiumTSC（2 项，Holm） | V111 − V100；`@MODULE_FINAL` − V111（后者仅当 G4 通过） | C8 |

其余对比（Acc 版本、主模型对各基线、分辨率趋势、P=0 层内效应、V111 − V011 与 V111 − V011x3）一律标为"探索性，未校正"。

### 2.6 鲁棒性协议

| 项 | 规定 |
|---|---|
| 扰动实现 | 与 v1 完全一致：逐字复用 `scripts/phase2_analysis.py:106-114` 的 `corrupt` 与 `:119` 的逐样本 seed；扰动施加在原分辨率 PIL 图像上，之后再 Resize |
| 条件（17 个） | brightness {0.6, 0.8, 1.2, 1.4}；contrast {0.6, 0.8, 1.2, 1.4}；blur σ {0.5, 1.0, 1.5}；noise std {0.01, 0.03, 0.05} × 噪声 seed {11, 23} |
| 噪声处理 | 同一 std 的 2 个噪声 seed 先各自算 Macro-F1 再取平均，得到 3 个噪声水平 |
| 范围内集合 I | brightness 0.8、1.2；contrast 0.8、1.2（落在训练增强 B 的范围内） |
| 范围外集合 O | brightness 0.6、1.4；contrast 0.6、1.4；blur 三档；noise 三档；共 10 个水平 |
| 汇总指标 | `mF1_in` = I 上均值；`mF1_out` = O 上均值；相对下降 `rd_out` = 1 − `mF1_out` / clean Macro-F1 |
| 评估对象 | E2 的 P=1 四臂 × 5 seeds，E4 的 4 个 arch × 5 seeds，共 40 个 checkpoint；P1 追加 `@MODULE_FINAL` × 5 seeds |

### 2.7 定性分析抽样规则

| 项 | 规定 |
|---|---|
| 混淆矩阵 | E2 的 V111 五个 seed 的预测合并计数后行归一化 |
| 失败案例 | 取上述合并矩阵中非对角计数最大的 5 个（真实类→预测类）对；每对在 seed 42 的错分样本中用 `numpy.random.default_rng(20261115)` 无放回抽 4 张（不足 4 张则全取） |
| Grad-CAM | 对上述样本，对比 V100_s42 与 V111_s42（P1 再加 `@MODULE_FINAL`_s42）；目标层 `features[12]`；目标类 = 真实类 |
| 训练曲线 | V000、V100、V111、V000x3 的 train loss 与 val Macro-F1，5 seeds 均值 ± SD |

---

## 3. Claim 清单

| ID | Claim | 判据（预注册） | 支撑实验 | 优先级 |
|---|---|---|---|---|
| C1 | 协议修复后，MobileNetV3-Small 在 GTSRB 上达到与文献轻量模型可比的精度 | 门 G1（val）；报告 test Acc 与 Macro-F1 的均值 ± SD，并与 `00_diagnosis.md` L4 的 98.41% 并列（标注 reported、协议不同） | E1、E2、E4 | P0 |
| C2 | 在对等且充分的训练预算下，ImageNet 预训练的增益仍然存在（并量化其随预算的变化） | H1、H2 | E2、E3 | P0 |
| C3 | 几何 / 光度增强的主效应与交互 | H3–H6；P1 的增强分解家族 | E2、E10 | P0 / P1 |
| C4 | 增强对范围外常见扰动的鲁棒性影响 | H7；逐条件曲线 | E6 | P0 |
| C5 | MobileNetV3-Small 在精度–效率平面上的位置 | 描述性：Params / GFLOPs / 延迟 对 Acc 的散点与表 | E4、E7 | P0 |
| C6 | 轻量适配模块有效，且各组件必要 | 门 G4（val）；模块检验家族 | E9、E12 | P1 |
| C7 | C2、C3 的方向在其他 backbone 上成立 | 跨 backbone 检验家族 | E11 | P1 |
| C8 | 结论可迁移到另一数据集 | BelgiumTSC 检验家族 | E13 | P1 |

无论检验结果如何，每条 claim 都按 `04_risk_and_gates.md` §3 的预设措辞如实表述。

---

## 4. 实验清单

GPU-h 取自 `02_run_matrix.csv` 的 `est_gpu_h` 求和；单 run 估计依据：MobileNetV3-S 约 26 s/epoch [REPO `results/schedule/compute_budget.csv`]，其他 arch 由 v1 的 `training_seconds / epochs` 折算；ShuffleNetV2 与低步幅 stem 为 [ASSUME]，S2.1 / S10.2 的首个 run 实测后校准。

| ID | 实验 | Claim | 训练 run 数 | GPU-h | 优先级 | Step |
|---|---|---|---|---|---|---|
| E0 | v1 确定性复现 | 前置 | 1 | 0.10 | P0 | S0.3 |
| E1 | 协议修复 pilot（3 阶段） | C1 | 12 | 2.64 | P0 | S2.1–S2.4 |
| E1b | 基线 lr 公平性检查 | C5 | 16 | 3.28 | P0 | S3.1 |
| E2 | 主析因 2³ × 5 seeds | C1–C4 | 40 | 8.80 | P0 | S4.1 |
| E3 | 无预训练组 3 倍预算 | C2 | 10 | 6.60 | P0 | S5.1 |
| E4 | 同协议 backbone 对比（4 arch × 5 seeds） | C1、C4、C5 | 20 | 4.10 | P0 | S6.1 |
| E5 | sanity：标签打乱 | 有效性 | 1 | 0.08 | P0 | S7.1 |
| E6 | 鲁棒性推理 | C4 | — | 3.00 | P0 | S8.2 |
| E7 | 效率测量 | C5 | — | 0.20 | P0 | S8.3 |
| E8 | test 一次性评估、汇总、检验、图表 | 全部 | — | 0.30 | P0 | S8.1、S9 |
| | **P0 合计** | | **100** | **29.1** | | |
| E9 | 适配模块：pilot 8 run + 2³ 消融 35 run | C6 | 43 | 16.18 | P1 | S10 |
| E10 | 增强分解（旋转/平移/亮度/对比度） | C3 | 20 | 4.40 | P1 | S11.1 |
| E11 | 跨 backbone 析因补臂 | C7 | 30 | 5.55 | P1 | S12.1 |
| E12 | 输入分辨率敏感性 {96, 160, 224} | C1、C6 | 15 | 5.40 | P1 | S13.1 |
| E13 | BelgiumTSC 独立训练 | C8 | 25 | 1.00 | P1 | S14 |
| — | P1 的评估、补测、汇总 | | — | 0.90 | P1 | S15 |
| | **P1 合计** | | **133** | **33.4** | | |
| E14 | 增强强度敏感性 | C3 | 12 | 2.64 | P2 | S16.1 |
| E15 | 冻结骨干 | C2 | 6 | 0.72 | P2 | S17.1 |
| E16 | 关键臂 seeds 扩到 10（G3 触发则升为 P0） | C3、C4 | 20 | 4.40 | P2 | S18.1 |
| E17 | TSRD 独立训练 | C8 | 15 | 0.75 | P2 | S19 |
| | **P2 合计** | | **53** | **8.5** | | |

P1 内部优先顺序（时间不足时按此裁剪，见门 G8）：E9 > E10 > E13 > E11 > E12。

---

## 5. 分步执行步骤

通用约定：
- 训练统一用驱动命令 `python -m v2.matrix --matrix docs/exp_plan/02_run_matrix.csv --step <step_id> --max-minutes <M>`。它按矩阵顺序处理该 step 的 run，支持断点续训，到时限后安全退出并打印 `next_action`。
- 若平台允许长时间前台进程，`<M>` 取 600；若平台有单次调用时限（v1 时期为 12 分钟），`<M>` 取 10 并重复调用，直到输出 `STEP_COMPLETE`。
- "验收"中的全部数值检查由对应脚本自动执行并写入 `logs_v2/steps/<step_id>.md`。

### 5.1 P0

| Step ID | 目标 | 前置依赖 | 具体操作（精确到文件、参数、命令） | 产出（路径+格式） | 验收标准（可量化） | 失败处理/回退 | 预估耗时 |
|---|---|---|---|---|---|---|---|
| S0.1 | 环境与资产探针 | 无 | ⓪ 确认本方案目录已上传到 `$ROOT/docs/exp_plan/`（5 个文件齐全）<br>① `cd /root/experiments/traffic_signs`<br>② `nvidia-smi`；`python -c "import torch,torchvision,scipy,sklearn;print(torch.__version__,torchvision.__version__,scipy.__version__)"`<br>③ `ls /root/rivermind-data/gtsrb/train` 应有 43 个目录；`ls /root/rivermind-data/gtsrb/Test` 应有 12630 个 png<br>④ `sha256sum data/manifests/*.csv`，与 `results/aggregate/phase2_metadata.json` 的 `data_manifest_sha256` 比对<br>⑤ `sha256sum results/runs/V111_s42/checkpoints/best.pt`，应为 `6d8a7562…5abf9`（见 `results/aggregate/ablation_by_seed.csv`）<br>⑥ `df -h /root`<br>⑦ 测试平台时限：前台执行 `sleep 780` 看是否被中断，据此确定 `--max-minutes` 取值 | `logs_v2/steps/S0.1.md`；`results_v2/env_probe.json`（版本、GPU、磁盘、时限结论） | torch=2.12.1、torchvision=0.27.1；GPU 为 RTX 3090；3 个 manifest 哈希全部一致；ckpt 哈希一致；可用磁盘 ≥ 15 GB | 任一哈希不一致或数据缺失：STOP 并汇报（门 G0）。版本不同：记录后继续，但 S0.3 必须通过 | 0.5 h |
| S0.2 | 建立版本管理 | S0.1 | ① `git init`<br>② 写 `.gitignore`：`results/runs/`、`results/aggregate/predictions/`、`results/aggregate/robustness_predictions/`、`results_v2/runs/*/checkpoints/`、`results_v2/preds/`、`results_v2/robust_preds/`、`__pycache__/`、`.ipynb_checkpoints/`、`*.pt`<br>③ `git add -A && git commit -m "[S0.2] snapshot of v1 state"`<br>④ `git tag v1-frozen` | git 仓库；tag `v1-frozen` | `git status` 干净；`git ls-files` 含 `scripts/train.py`、`docs/exp_plan/*`，不含任何 `.pt` | 无 git：`apt-get install -y git` 或 `conda install -y git`；仍失败则 STOP | 0.2 h |
| S0.3 | v1 确定性复现（E0） | S0.2 | `python scripts/train.py --config results/schedule/config_T4.2_PS1_G2_s42.yaml --variant V111 --seed 42 --data-dir data/manifests --out-root results_v2/repro_v1`<br>然后逐 epoch 比对 `results_v2/repro_v1/V111_s42/metrics.jsonl` 与 `results/runs/PS1_G2_s42/metrics.jsonl` 的 `val_macro_f1` | `results_v2/repro_v1/V111_s42/`；`logs_v2/gates/G0.md` | 门 G0：epoch 数同为 12 且每个 epoch 的差值 ≤ 1e-6 为 PASS_EXACT；最大差值 ≤ 0.005 为 PASS_DRIFT | 最大差值 > 0.005 或 epoch 数不同：STOP 并汇报 | 0.2 h |
| S0.4 | 生成 v2 数据清单 | S0.2 | 新建 `v2/make_manifests.py` 并执行 `python -m v2.make_manifests --drop-track 00014_00023`：<br>① 读 `data/manifests/train.csv`，删除 `group_id == "00014_00023"` 的行，写 `data/manifests_v2/train_v2.csv`<br>② 原样复制 `val.csv`、`test.csv`<br>③ 校验：被删行中恰有 8 行的 `sha256` 属于 `results/overlap_allowlist.json` 的 `overlap_hashes`；新 train 与 test 的 sha256 交集为 0<br>④ 写 `data/manifests_v2/manifest_meta.json`（行数、各文件 sha256、被删 sample_id 列表）<br>（若用户改为只删 8 张：参数换成 `--drop-hashes results/overlap_allowlist.json`，预期 32601 行） | `data/manifests_v2/{train_v2,val,test}.csv`、`manifest_meta.json` | train_v2 行数 = 32579；val = 6600；test = 12630；train–test 哈希交集 = 0；类 14 的 train 行数减少 30 | 行数不符：STOP | 0.2 h |
| S1.1 | 实现 v2 代码包 | S0.4 | 按附录 A 新建 `v2/` 下各模块与 `configs/v2/base.yaml`（内容见附录 C）。不得修改 v1 文件。每个模块一个 commit | `v2/*.py`、`configs/v2/base.yaml` | `python -m v2.train --help`、`v2.matrix`、`v2.select`、`v2.evaluate`、`v2.robust`、`v2.efficiency`、`v2.aggregate`、`v2.stats`、`v2.figures` 均能打印帮助 | 实现与规格不一致处：以附录 A 为准；规格有歧义：STOP 并汇报 | 6 h |
| S1.2 | 冒烟与续训测试 | S1.1 | 按附录 B 执行 T1–T6。核心两项：<br>T3：`python -m v2.train --config configs/v2/base.yaml --run-id SMOKE_A --seed 101 --set epochs=2`<br>T4：`python -m v2.train --config configs/v2/base.yaml --run-id SMOKE_B --seed 101 --set epochs=2 --stop-after-epoch 1`，再次执行同一命令（去掉 `--stop-after-epoch`）续训 | `results_v2/smoke/`（冒烟 run 指定 `--out-root results_v2/smoke`）；`logs_v2/steps/S1.2.md` | T1–T6 全部通过；T4：SMOKE_A 与 SMOKE_B 第 2 个 epoch 的 `val_macro_f1` 差值 ≤ 1e-6（≤ 0.002 记为"续训非逐位确定"并继续） | 差值 > 0.002：修复续训逻辑后重测；两次仍失败则 STOP | 1 h |
| S1.3 | v2 评估与 v1 一致性校验 | S1.2 | ① `python -m v2.evaluate --verify-v1 results/runs/V111_s42/checkpoints/best.pt`<br>② `python -m v2.robust --verify-v1 results/runs/V111_s42/checkpoints/best.pt --condition brightness_0.6`<br>（两者只做校验，不写入 `test_results.csv`，但写入 `test_access_log.csv`） | `logs_v2/steps/S1.3.md` | ① Macro-F1 = 0.9564176792419512、Acc = 0.9737925574030087（`results/aggregate/ablation_by_seed.csv`），误差 ≤ 1e-6<br>② 与 `results/aggregate/robustness_results.csv` 中 `V111_s42, brightness_0.6` 的 `macro_f1` 误差 ≤ 1e-6 | 不一致：说明 v2 的预处理或扰动实现与 v1 有差别，修复后重测；仍不一致则 STOP | 0.3 h |
| S2.1 | pilot 阶段 1：lr 与调度 | S1.3 | `python -m v2.matrix --matrix docs/exp_plan/02_run_matrix.csv --step S2.1 --max-minutes <M>`（8 个 run）<br>完成后 `python -m v2.select --stage S1`<br>同时把首个 run 的实测 s/epoch 写入 `results_v2/aggregate/timing.csv` | 8 个 run 目录；`results_v2/pilot/incumbent_S1.yaml`、`select_S1.json` | 8 个 run 的 `summary.json` 状态为 SUCCEEDED 且 `epochs=30`；`select_S1.json` 含 4 个候选各 2 个 seed 的数值与入选理由 | 某 run 失败：重试 1 次；仍失败则 STOP。实测 s/epoch > 估计值 1.5 倍：记录并汇报预算风险，继续 | 1.8 GPU-h |
| S2.2 | pilot 阶段 2：BN momentum | S2.1 | `python -m v2.matrix … --step S2.2`（2 个 run）<br>`python -m v2.select --stage S2` | `incumbent_S2.yaml`、`select_S2.json` | 同上；`select_S2.json` 明确写出"采用 / 不采用"及差值 | 同上 | 0.44 GPU-h |
| S2.3 | pilot 阶段 3：label smoothing | S2.2 | `python -m v2.matrix … --step S2.3`（2 个 run）<br>`python -m v2.select --stage S3` | `incumbent_S3.yaml`、`select_S3.json` | 同上 | 同上 | 0.44 GPU-h |
| S2.4 | 门 G1 与协议冻结 | S2.3 | `python -m v2.select --stage freeze`：读取 `incumbent_S3.yaml` 对应配置在 2 个 pilot seed 上的最后 epoch val Macro-F1 均值，按门 G1 判定；通过则写 `configs/v2/protocol_v2.yaml` 与 `results_v2/PROTOCOL_FROZEN.json`，并 `git commit -m "[S2.4] freeze protocol v2"` | `configs/v2/protocol_v2.yaml`；`results_v2/PROTOCOL_FROZEN.json`；`logs_v2/gates/G1.md` | 门 G1：均值 ≥ 0.975 | 未通过：STOP 并汇报，附 `select_S1/S2/S3.json` 全表。不得追加候选 | 0.1 h |
| S3.1 | 基线 lr 检查与门 G2 | S2.4 | `python -m v2.matrix … --step S3.1`（16 个 run）<br>`python -m v2.select --stage baseline` | `results_v2/pilot/baseline_lr.json`；`logs_v2/gates/G2.md` | 门 G2：各 arch 入选 lr 的 val Macro-F1 均值达到阈值（resnet18 ≥ 0.984，efficientnet_b0 ≥ 0.980，mobilenet_v2 ≥ 0.970，shufflenet_v2_x1_0 ≥ 0.970） | 仅 shufflenet 未达标：从 E4 与 E13 中剔除该 arch，记录后继续。其他 arch 未达标：STOP 并汇报 | 3.3 GPU-h |
| S4.1 | 主析因 E2 | S2.4 | `python -m v2.matrix … --step S4.1`（40 个 run） | 40 个 run 目录 | 40 个 run 全部 SUCCEEDED、`epochs=30`；每个 run 的 `config.yaml` 的 sha256 与 `protocol_v2.yaml` 加矩阵覆盖项解析结果一致（驱动自动校验） | 单 run 失败重试 1 次；同一配置有 seed 始终失败则 STOP | 8.8 GPU-h |
| S4.2 | 门 G3：是否扩 seed | S4.1 | `python -m v2.select --stage seeds`：对 V100、V101、V110、V111 四臂计算 5 seeds 最后 epoch val Macro-F1 的合并 SD | `results_v2/pilot/seed_decision.json`；`logs_v2/gates/G3.md` | 门 G3：合并 SD ≤ 0.40 pp 则保持 5 seeds；> 0.40 pp 则立即执行 S18.1（20 个 run，4.4 GPU-h），之后这四臂按 n=10 分析 | 无（两种结果都继续） | 0.1 h |
| S5.1 | 预算对照 E3 | S2.4 | `python -m v2.matrix … --step S5.1`（10 个 run，各 90 epoch） | 10 个 run 目录 | 全部 SUCCEEDED、`epochs=90` | 同 S4.1 | 6.6 GPU-h |
| S6.1 | backbone 对比 E4 | S3.1 | `python -m v2.matrix … --step S6.1`（20 个 run；`@LR_BASELINE` 由驱动从 `baseline_lr.json` 解析） | 20 个 run 目录 | 全部 SUCCEEDED | 同 S4.1 | 4.1 GPU-h |
| S7.1 | sanity：标签打乱 E5 | S2.4 | `python -m v2.matrix … --step S7.1`（1 个 run，10 epoch） | 1 个 run 目录 | 最后 epoch 的 val Accuracy ≤ 0.10 | > 0.10：存在标签泄漏或数据管线错误，STOP 并汇报 | 0.08 GPU-h |
| S8.1 | test 一次性评估与门 G5 | S4.1、S4.2（含可能触发的 S18.1）、S5.1、S6.1、S7.1 | `python -m v2.evaluate --exp E2,E3,E4`（若 G3 触发则为 `--exp E2,E3,E4,E16`）<br>`python -m v2.aggregate`<br>`python -m v2.select --stage g5` | `results_v2/preds/<run_id>__test_clean.npz`；`results_v2/aggregate/test_results.csv`、`per_class.csv`；`logs_v2/gates/G5.md` | 门 G5 的 5 项检查（见 `04_risk_and_gates.md`）全部通过 | 任一项不通过：STOP 并汇报。不得重新调参后再评 test | 0.2 GPU-h |
| S8.2 | 鲁棒性推理 E6 | S8.1 | `python -m v2.robust --exp E2,E4 --pretrained-only`（G3 触发时为 `--exp E2,E4,E16`；每个 checkpoint 一个进程内循环 17 个条件，可断点续跑） | `results_v2/robust_preds/<run_id>__<condition>.npz`；`results_v2/aggregate/robustness.csv` | 行数 = checkpoint 数 × 17（40 × 17 = 680；G3 触发时为 60 × 17 = 1020）；每行 n = 12630 | 中断：重跑同一命令，已完成的自动跳过 | 3.0 GPU-h |
| S8.3 | 效率测量 E7 | S1.1；GPU 上无其他任务 | `python -m v2.efficiency --archs all` | `results_v2/aggregate/efficiency.csv` | 5 个 arch 各一行；FLOPs 计数器自检通过（224×224、1000 类时与 torchvision 权重元数据 `_ops` 相差 ≤ 5%）；MobileNetV3-S 的 43 类参数量 = 1,561,931 | 自检不通过：修复计数器；不得改用未自检的数值 | 0.2 GPU-h |
| S9.1 | 汇总与统计检验 | S8.1、S8.2、S8.3 | `python -m v2.aggregate`<br>`python -m v2.stats --family primary` | `results_v2/aggregate/{runs,summary_by_arm,contrasts,robustness_summary}.csv` | `contrasts.csv` 含 H1–H7 共 7 行主家族，字段齐全；`summary_by_arm.csv` 中每个配置的 `n_seeds` 等于规定值 | 字段缺失：修复脚本；不得手工编辑 CSV | 0.5 h |
| S9.2 | 图表与定性分析 | S9.1 | `python -m v2.figures --phase P0` | `results_v2/tables/T1–T6.{csv,tex}`；`results_v2/figures/F1–F7.{pdf,png}` 及各自的 `_source.csv`（清单见 `03_result_schema.md` §5） | 清单内 P0 的每个表图文件存在；每张图有同名 `_source.csv` | 缺图：修复后重跑 | 1 h |
| S9.3 | P0 报告 | S9.2 | 写 `results_v2/reports/P0_report.md`：各门的结果、7 项主检验、表 T1–T6 的要点、与 v1 的差异、未完成项；补核 `00_diagnosis.md` §1.3 中待补核的两篇文献 | `results_v2/reports/P0_report.md` | 报告中的每个数字都能在 `results_v2/aggregate/*.csv` 中找到 | — | 1 h |

### 5.2 P1（S9.3 完成且无门处于 STOP 状态后自动继续）

| Step ID | 目标 | 前置依赖 | 具体操作（精确到文件、参数、命令） | 产出（路径+格式） | 验收标准（可量化） | 失败处理/回退 | 预估耗时 |
|---|---|---|---|---|---|---|---|
| S10.1 | 实现适配模块 | S2.4 | 按附录 A.3 在 `v2/models.py` 实现 `ls_stem`、`msf_head`，在 `v2/data.py` 实现 `class_balanced_sampling`；执行附录 B 的 T7–T9 | 代码 commit；`logs_v2/steps/S10.1.md` | T7：`msf_head` 的三个抽头通道数为 576/24/48；T8：`msf_head=true` 且预训练时，初始化后的输出与原模型逐元素差 ≤ 1e-5；T9：`ls_stem` 后 128×128 输入的末级特征图为 8×8，参数量不变 | 通道数与规格不符：STOP 并汇报（规格基于 [ASSUME] 的 torchvision 层结构） | 2 h |
| S10.2 | 模块 pilot 与门 G4 | S10.1 | `python -m v2.matrix … --step S10.2`（8 个 run）<br>`python -m v2.select --stage module_pilot`（基准为冻结协议在 pilot seed 101/202 上的两个 run，即 S2 阶段入选配置的 run） | `results_v2/pilot/module_pilot.json`；`logs_v2/gates/G4.md` | 门 G4：FULL 相对基准的 val Macro-F1 均值提升 ≥ 0.30 pp，且两个 pilot seed 上都高于基准 | 未通过：停止 E9（S10.3 及矩阵中所有含 `@MODULE_FINAL` 的行标为 SKIPPED_BY_GATE），向用户汇报 pilot 全表；其余 P1 步骤继续 | 2.9 GPU-h |
| S10.3 | 模块 2³ 消融 | S10.2（G4 通过） | `python -m v2.matrix … --step S10.3`（35 个 run）<br>`python -m v2.select --stage module_final`：在 8 个组合（M000 取 E2 的 V111）中取 5 seeds 最后 epoch val Macro-F1 均值最高者为 `@MODULE_FINAL`；与最高者差距 < 0.10 pp 的组合中取组件数最少者 | 35 个 run 目录；`results_v2/pilot/module_final.json` | 全部 SUCCEEDED；`module_final.json` 含 8 个组合的 val 均值与 SD | 同 S4.1 | 13.3 GPU-h |
| S11.1 | 增强分解 E10 | S2.4 | `python -m v2.matrix … --step S11.1`（20 个 run） | 20 个 run 目录 | 全部 SUCCEEDED | 同 S4.1 | 4.4 GPU-h |
| S12.1 | 跨 backbone 析因 E11 | S3.1 | `python -m v2.matrix … --step S12.1`（30 个 run） | 30 个 run 目录 | 全部 SUCCEEDED | 同 S4.1 | 5.6 GPU-h |
| S13.1 | 分辨率敏感性 E12 | S2.4 | `python -m v2.matrix … --step S13.1`（15 个 run） | 15 个 run 目录 | 全部 SUCCEEDED | 224 分辨率显存不足：不得改 batch size，STOP 并汇报 | 5.4 GPU-h |
| S14.1 | BelgiumTSC 数据准备与门 G7 | S1.1 | 按附录 E 下载、解压、生成 `data/manifests_v2/btsc_{train,test}.csv` 与 `btsc_meta.json` | 清单文件；`logs_v2/gates/G7.md` | 门 G7：train 与 test 均有 62 个类目录；全部图像可被 PIL 打开；train–test 的 sha256 交集数量已记录 | 30 分钟内无法从附录 E 的地址获得数据，或类数 ≠ 62：E13 标为 BLOCKED 并汇报；不得改用其他来源或数据集 | 1 h |
| S14.2 | BelgiumTSC 训练 E13 | S14.1（G7 通过）；含 `@MODULE_FINAL` 的 5 个 run 另需 S10.3 | `python -m v2.matrix … --step S14.2`（25 个 run；G4 未通过则 20 个） | run 目录 | 全部 SUCCEEDED | 同 S4.1 | 1.0 GPU-h |
| S15.1 | P1 的 test 评估与补测 | S10.3、S11.1、S12.1、S13.1、S14.2 中已完成者 | `python -m v2.evaluate --exp E9,E10,E11,E12,E13`<br>`python -m v2.robust --exp E9 --variants @MODULE_FINAL`<br>`python -m v2.efficiency --archs mobilenet_v3_small --module @MODULE_FINAL` | 追加到 `test_results.csv`、`robustness.csv`、`efficiency.csv` | 每个已训练的正式 run 在 `test_results.csv` 中恰有 2 行（两个视图）；BelgiumTSC 的 run 恰有 1 行 | 同 S8.1 | 0.8 GPU-h |
| S15.2 | P1 汇总、检验、图表、报告 | S15.1 | `python -m v2.aggregate`；`python -m v2.stats --family all`；`python -m v2.figures --phase P1`；写 `results_v2/reports/P1_report.md` | 更新后的 `aggregate/`、`tables/T7–T10`、`figures/F8–F10`、报告 | `contrasts.csv` 含 §2.5 的全部 P1 家族；清单内 P1 的表图齐全 | 同 S9 | 2 h |

### 5.3 P2（有余力再做；每项独立，可单独跳过）

| Step ID | 目标 | 前置依赖 | 具体操作（精确到文件、参数、命令） | 产出（路径+格式） | 验收标准（可量化） | 失败处理/回退 | 预估耗时 |
|---|---|---|---|---|---|---|---|
| S16.1 | 增强强度敏感性 E14 | S2.4 | `python -m v2.matrix … --step S16.1`（12 个 run，seeds 42/2026/3407）；之后 `v2.evaluate --exp E14`、`v2.aggregate`、`v2.figures --phase P2` | run 目录；图 F11 | 全部 SUCCEEDED | 跳过并记录 | 2.6 GPU-h |
| S17.1 | 冻结骨干 E15 | S2.4 | `python -m v2.matrix … --step S17.1`（6 个 run）；评估与汇总同上 | run 目录；表 T11 | 全部 SUCCEEDED | 跳过并记录 | 0.7 GPU-h |
| S18.1 | seeds 扩到 10（E16） | S4.2 | `python -m v2.matrix … --step S18.1`（20 个 run）。G3 触发时在 S8.1 之前执行；未触发时作为 P2，执行后需重跑 `v2.evaluate --exp E16`、`v2.robust --exp E16`、`v2.stats`，并在报告中同时给出 n=5 与 n=10 两版结果 | run 目录 | 全部 SUCCEEDED | 跳过并记录 | 4.4 GPU-h |
| S19.0 | TSRD 数据探针 | S1.1 | 查找 TSRD 的官方下载地址与许可（地址 UNKNOWN，由执行 agent 检索并在 `logs_v2/steps/S19.0.md` 记录来源）；确认类数与 train/test 划分后写清单并把类数填入 `results_v2/pilot/tsrd_meta.json` | 清单；`tsrd_meta.json` | 有官方 train/test 划分；类数与来源已记录 | 找不到官方来源：E17 标为 BLOCKED | 1 h |
| S19.1 | TSRD 训练 E17 | S19.0 | `python -m v2.matrix … --step S19.1`（15 个 run）；评估与汇总同上 | run 目录；表 T12 | 全部 SUCCEEDED | 跳过并记录 | 0.8 GPU-h |

---

## 6. 依赖关系

| 层 | 步骤 | 说明 |
|---|---|---|
| 1 | S0.1 → S0.2 → S0.3（G0）、S0.4 | 环境、版本管理、复现、数据 |
| 2 | S1.1 → S1.2 → S1.3 | 代码与一致性 |
| 3 | S2.1 → S2.2 → S2.3 → S2.4（G1） | 协议修复与冻结 |
| 4 | S3.1（G2）；S4.1 → S4.2（G3）；S5.1；S7.1 | 可交错执行，互不依赖 |
| 5 | S6.1（依赖 S3.1） | |
| 6 | S8.1（G5）→ S8.2；S8.3 | test 只在此处首次访问 |
| 7 | S9.1 → S9.2 → S9.3 | P0 结束 |
| 8 | S10.1 → S10.2（G4）→ S10.3；S11.1；S12.1；S13.1；S14.1（G7）→ S14.2 | P1 训练，可交错 |
| 9 | S15.1 → S15.2 | P1 结束 |
| 10 | S16–S19 | P2 |

单卡串行即可；不要在同一块 GPU 上并行两个训练，以免影响 s/epoch 统计与确定性。S8.3 的延迟测量必须在 GPU 与 CPU 空闲时进行。

---

## 7. 预算与时间线

| 阶段 | GPU-h | 目标日期 | 内容 |
|---|---|---|---|
| S0–S1 | 0.1 | 11-17 | 环境、代码、测试 |
| S2–S3 | 5.9 | 11-18 至 11-19 | pilot、冻结、基线检查 |
| S4–S7 | 19.6 | 11-19 至 11-21 | P0 全部训练 |
| S8–S9 | 3.5 | 11-22 至 11-23 | 评估、鲁棒性、效率、统计、图表 |
| 缓冲 | （G3 触发时 +4.4） | 11-24 至 11-25 | **P0 完成：11-25** |
| S10–S14 | 32.5 | 11-26 至 12-03 | P1 训练 |
| S15 | 0.9 | 12-04 至 12-05 | **P1 完成：12-05** |
| 缓冲与 P2 | 8.5 | 12-06 至 12-15 | 最迟 12-15 结束全部实验 |

时间门 G8 见 `04_risk_and_gates.md`。

---

## 附录 A：v2 代码规格

### A.1 模块与命令行

| 模块 | 命令 | 职责 |
|---|---|---|
| `v2/make_manifests.py` | `python -m v2.make_manifests --drop-track <group_id>` 或 `--drop-hashes <allowlist.json>` | 生成 `data/manifests_v2/` |
| `v2/data.py` | （库） | Dataset、增强、采样器 |
| `v2/models.py` | （库） | `build_model` |
| `v2/train.py` | `python -m v2.train --config <yaml> --run-id <id> --seed <int> [--set k=v ...] [--out-root results_v2/runs] [--max-minutes M] [--stop-after-epoch N]` | 单 run 训练，支持续训 |
| `v2/matrix.py` | `python -m v2.matrix --matrix <csv> --step <step_id> [--max-minutes M] [--status]` | 读矩阵、解析配置、调度训练 |
| `v2/select.py` | `python -m v2.select --stage {S1,S2,S3,freeze,baseline,seeds,g5,module_pilot,module_final}` | 按预注册规则做选择与门判定 |
| `v2/evaluate.py` | `python -m v2.evaluate --exp <E..,E..>` 或 `--verify-v1 <ckpt>` | test 评估（带守卫） |
| `v2/robust.py` | `python -m v2.robust --exp <..> [--pretrained-only] [--variants <..>]` 或 `--verify-v1 <ckpt> --condition <c>` | 扰动评估 |
| `v2/efficiency.py` | `python -m v2.efficiency --archs {all,<arch>} [--module @MODULE_FINAL]` | Params、FLOPs、延迟 |
| `v2/aggregate.py` | `python -m v2.aggregate` | 生成 `03_result_schema.md` 定义的 CSV |
| `v2/stats.py` | `python -m v2.stats --family {primary,all}` | 检验 |
| `v2/figures.py` | `python -m v2.figures --phase {P0,P1,P2}` | 表与图 |

### A.2 配置键（`configs/v2/*.yaml` 与矩阵 `config_diff` 共用）

| 键 | 类型 | 含义 |
|---|---|---|
| `dataset` | str | `gtsrb`（默认）/ `btsc` / `tsrd` |
| `num_classes` | int | 43 / 62 / TSRD 类数 |
| `train_manifest`、`val_manifest`、`test_manifest` | str 或 null | 清单路径；`val_manifest: null` 时跳过 val |
| `arch` | str | `mobilenet_v3_small` / `resnet18` / `mobilenet_v2` / `efficientnet_b0` / `shufflenet_v2_x1_0` |
| `pretrained` | bool | 是否加载 torchvision `<Weights>.DEFAULT` |
| `input_size` | int | 方形输入边长 |
| `geometric`、`photometric` | bool | 增强 A、B 开关 |
| `rotation_enabled`、`translate_enabled`、`brightness_enabled`、`contrast_enabled` | bool | 增强成分开关，默认 true |
| `rotation_degrees`、`translate_fraction`、`brightness_range`、`contrast_range` | 数值 / 列表 | 增强强度；`translate_fraction` 为标量，x、y 同值 |
| `aug_p` | float | 每组增强的施加概率，固定 0.5 |
| `batch_size`、`num_workers` | int | 64、8 |
| `epochs` | int | 训练轮数 |
| `lr`、`weight_decay` | float | AdamW 参数 |
| `schedule`、`warmup_epochs` | str、int | `constant` 或 `cosine`；warmup 轮数 |
| `bn_momentum` | float 或 null | null 表示保持库默认；非 null 时把模型中所有 `BatchNorm2d.momentum` 设为该值 |
| `label_smoothing` | float | 交叉熵的 label smoothing |
| `ls_stem`、`msf_head`、`class_balanced_sampling` | bool | 适配模块三组件，仅 `mobilenet_v3_small` 可用 |
| `cbs_power` | float | 类别均衡采样指数，固定 0.5 |
| `freeze_backbone` | bool | 只训练分类头，BN 置 eval（与 `scripts/train.py:28-36` 相同逻辑） |
| `label_shuffle` | bool | sanity 用：置换训练标签 |

矩阵 `config_diff` 的解析规则（`v2/matrix.py`）：

| 记号 | 解析 |
|---|---|
| `base=<path>` | 以该 yaml 为基础配置 |
| `base=@INCUMBENT_S1` / `@INCUMBENT_S2` | `results_v2/pilot/incumbent_S1.yaml` / `incumbent_S2.yaml` |
| `k=v` | 覆盖项，`v` 用 `yaml.safe_load` 解析；多项以 `;` 分隔 |
| `lr=@LR_BASELINE` | 取 `results_v2/pilot/baseline_lr.json[arch]` |
| `@MODULE_FINAL` | 展开为 `results_v2/pilot/module_final.json` 中入选组合的组件开关 |
| `num_classes=@TSRD_CLASSES` | 取 `results_v2/pilot/tsrd_meta.json` |
| 文件编码 | CSV 为 UTF-8 带 BOM，读取时用 `encoding="utf-8-sig"` |

依赖未就绪（例如 `baseline_lr.json` 不存在）时，驱动必须报错退出，不得使用默认值。

### A.3 模型规格（`v2/models.py`）

```python
def build_model(arch, pretrained, num_classes, bn_momentum=None, ls_stem=False, msf_head=False): ...
```

| 项 | 规定 |
|---|---|
| 权重 | `pretrained=True` 时用 `<Arch>_Weights.DEFAULT`；把 `str(weights)` 写入 `summary.json` |
| 分类头替换 | 与 `models/models.py:10-15` 相同；ShuffleNetV2：`m.fc = nn.Linear(m.fc.in_features, num_classes)` |
| `bn_momentum` | 构建后遍历所有 `nn.BatchNorm2d`，设置 `momentum`；把模型中出现的 momentum 取值集合写入 `summary.json` |
| `ls_stem` | `model.features[0][0].stride = (1, 1)`；权重不变。整体下采样由 32 变为 16 |
| `msf_head` | 见下方参考实现。抽头：`features[3]` 输出（24 通道）、`features[8]` 输出（48 通道）、`features[12]` 输出（576 通道），各做全局平均池化后按 [576, 24, 48] 的顺序拼接成 648 维；`classifier[0]` 换成 `Linear(648, 1024)`，其前 576 列复制原权重，后 72 列置零，bias 复制；其余分类头层不变 |
| 断言 | `ls_stem` 或 `msf_head` 为 true 而 `arch != "mobilenet_v3_small"` 时报错 |

`msf_head` 参考实现（通道数为 [ASSUME]，由 S10.1 的 T7 验证）：

```python
class MNV3MSF(nn.Module):
    TAPS = (3, 8)
    def __init__(self, base):                      # base: 已替换好 43 类头的 mobilenet_v3_small
        super().__init__()
        self.features = base.features
        old = base.classifier[0]                   # Linear(576, 1024)
        new = nn.Linear(576 + 24 + 48, old.out_features)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :576].copy_(old.weight)
            new.bias.copy_(old.bias)
        self.classifier = nn.Sequential(new, base.classifier[1], base.classifier[2], base.classifier[3])
    def forward(self, x):
        taps = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.TAPS:
                taps.append(x.mean((2, 3)))
        z = torch.cat([x.mean((2, 3))] + taps, dim=1)
        return self.classifier(z)
```

### A.4 数据规格（`v2/data.py`）

| 项 | 规定 |
|---|---|
| 增强构造 | 与 `datasets/gtsrb.py:46-58` 的顺序和参数逐行一致：Resize(双线性) → [几何 RandomApply] → [光度 RandomApply] → ToTensor → Normalize；仅把尺寸与概率改为读配置 |
| 评估变换 | Resize((S,S), 双线性) → ToTensor → Normalize([.485,.456,.406],[.229,.224,.225]) |
| `label_shuffle` | 用 `numpy.random.default_rng(seed)` 对训练标签做一次置换；val 不动 |
| `class_balanced_sampling` | `WeightedRandomSampler(weights=[n_c ** -0.5 for 每个样本所属类], num_samples=len(train), replacement=True, generator=gen)`；关闭时用 `shuffle=True, generator=gen` |
| DataLoader | `pin_memory=True`，`drop_last=False`，`persistent_workers=False`，`worker_init_fn` 用 `torch.initial_seed() % 2**32` 设置 `random` 与 `numpy` 的种子 |

### A.5 训练规格（`v2/train.py`）

| 项 | 规定 |
|---|---|
| 精度 | FP32，不用 AMP；`cudnn.deterministic=True`，`cudnn.benchmark=False` |
| 初始化种子 | 建模前 `torch.manual_seed(seed)` |
| 按 epoch 重置种子 | 每个 epoch 开始时令 `s = seed * 1000 + epoch`，依次设置 `random.seed(s)`、`np.random.seed(s)`、`torch.manual_seed(s)`、`torch.cuda.manual_seed_all(s)`、`gen.manual_seed(s + 500)`。这样续训与不中断训练得到相同的数据顺序与增强 |
| 优化器 | `AdamW(可训练参数, lr, weight_decay)` |
| 学习率 | 按 iteration 计算。设每 epoch 迭代数为 `n`，总步数 `T = epochs * n`，warmup 步数 `Tw = warmup_epochs * n`，当前全局步 `t`（从 0 起）。`constant`：恒为 `lr`。`cosine`：`t < Tw` 时为 `lr * (t + 1) / Tw`，否则为 `0.5 * lr * (1 + cos(pi * (t - Tw) / (T - Tw)))` |
| 损失 | `F.cross_entropy(logits, y, label_smoothing=cfg.label_smoothing)` |
| 每 epoch 记录 | `metrics.jsonl` 一行：`epoch, lr_end, train_loss, train_acc, val_loss, val_acc, val_macro_f1, epoch_seconds`（train 指标为该 epoch 内训练模式下的滑动统计；val 为 eval 模式全量） |
| 每 epoch 保存 | `checkpoints/last.pt`：`model`、`optimizer`、`epoch`、`config`、已完成的 metrics 列表、`n_resumes` |
| 续训 | 启动时若 `last.pt` 存在且其 `config` 与当前解析配置一致，则从 `epoch + 1` 继续并令 `n_resumes += 1`；配置不一致则报错退出 |
| 时限 | 提供 `--max-minutes`：每个 epoch 结束后若已用时间加上最近一个 epoch 的耗时超过时限，则保存后以退出码 75 退出 |
| 结束 | 训练满 `epochs` 后写 `checkpoints/final.pt`（仅 `model` 与 `epoch`）、`val_pred.npz`（最后 epoch 的 val `sample_id`、`y_true`、`y_pred`）、`summary.json` |
| `summary.json` 字段 | 见 `03_result_schema.md` §2.1 |
| 不得做的事 | 不早停；不保存"最佳 val"权重用于后续评估；训练进程不得读取 test 清单 |

### A.6 评估守卫（`v2/evaluate.py`）

| 规则 | 说明 |
|---|---|
| 冻结凭证 | `results_v2/PROTOCOL_FROZEN.json` 不存在则拒绝运行（`--verify-v1` 除外） |
| pilot 隔离 | run_id 以 `P_`、`PB_`、`PM_`、`SMOKE` 开头的一律拒绝 |
| 完整性 | 只评估 `summary.json` 状态为 SUCCEEDED 且 `epochs` 等于配置值的 run；加载 `final.pt` |
| 一次性 | 某 run 的预测文件已存在时跳过；不提供覆盖选项 |
| 访问日志 | 每次评估向 `results_v2/test_access_log.csv` 追加一行：UTC 时间、run_id、git commit、调用命令 |
| 输出 | `results_v2/preds/<run_id>__test_clean.npz`（`sample_id`、`y_true`、`y_pred`、`prob` float16）；向 `test_results.csv` 追加两个视图各一行 |

### A.7 效率测量（`v2/efficiency.py`）

| 项 | 规定 |
|---|---|
| Params | `sum(p.numel())`，43 类头 |
| FLOPs | 自带 hook 计数器，只计 `Conv2d`（输出元素数 × 输入通道/groups × 核面积）与 `Linear`（in × out）的乘加次数，单位 GFLOPs；输入 128×128 |
| 计数器自检 | 用 1000 类原始模型、224×224 输入计数，与 `<Weights>.DEFAULT.meta["_ops"]` 比较，相差 ≤ 5% 才算通过 |
| CPU 延迟 | `torch.set_num_threads(1)`，batch 1，eval + `inference_mode`，warmup 100 次，计时 300 次 × 5 轮；报告 5 轮均值的中位数与 IQR（ms） |
| GPU 延迟 | batch 1，warmup 100，计时 300 次 × 5 轮，每次前后 `torch.cuda.synchronize()`；报告中位数与 IQR |
| GPU 吞吐 | batch 256，warmup 20，计时 50 次 × 5 轮；报告 images/s 中位数 |
| 权重 | 随机初始化即可（延迟与权重数值无关）；记录 CPU 型号、GPU 型号、torch 版本 |

### A.8 选择脚本（`v2/select.py`）

每个 stage 读取相关 run 的 `metrics.jsonl` 最后一行的 `val_macro_f1`，按 §2.3 与 `04_risk_and_gates.md` 的规则计算，输出 JSON：候选列表、每个 seed 的数值、均值、差值、适用的规则条文、结论。结论为 STOP 时以非零退出码退出。脚本不得读取 `results_v2/preds/` 或任何 test 相关文件（`--stage g5` 除外，它只读 `test_results.csv` 做完整性检查）。

---

## 附录 B：测试清单

| ID | 测试 | 通过条件 |
|---|---|---|
| T1 | `build_model` 对 5 个 arch 前向 2×3×128×128 | 输出形状 (2, 43)，无报错 |
| T2 | MobileNetV3-S 43 类参数量 | = 1,561,931（与 v1 的 `summary.json` 一致） |
| T3 | 2 epoch 冒烟训练（SMOKE_A） | 生成 `metrics.jsonl` 2 行、`final.pt`、`summary.json` |
| T4 | 中断续训（SMOKE_B）对比 SMOKE_A | 第 2 个 epoch 的 `val_macro_f1` 差值 ≤ 1e-6 |
| T5 | 学习率曲线 | cosine：第 1 个 epoch 末的 lr = 设定 lr；最后一步 lr < 设定 lr 的 0.1%。constant：全程等于设定 lr |
| T6 | 评估守卫 | 无 `PROTOCOL_FROZEN.json` 时 `v2.evaluate --exp E2` 拒绝运行；对 `P_` 开头的 run 拒绝运行 |
| T7 | `msf_head` 抽头通道 | 576 / 24 / 48 |
| T8 | `msf_head` 零初始化等价性 | 预训练模型在 eval 模式下，替换前后对同一随机输入的 logits 最大绝对差 ≤ 1e-5 |
| T9 | `ls_stem` | 128×128 输入时 `features` 输出为 8×8；参数量不变 |

---

## 附录 C：`configs/v2/base.yaml` 内容

```yaml
dataset: gtsrb
num_classes: 43
train_manifest: data/manifests_v2/train_v2.csv
val_manifest: data/manifests_v2/val.csv
test_manifest: data/manifests_v2/test.csv
arch: mobilenet_v3_small
pretrained: true
input_size: 128
geometric: true
photometric: true
rotation_enabled: true
translate_enabled: true
brightness_enabled: true
contrast_enabled: true
rotation_degrees: 8
translate_fraction: 0.05
brightness_range: [0.8, 1.2]
contrast_range: [0.8, 1.2]
aug_p: 0.5
batch_size: 64
num_workers: 8
epochs: 30
lr: 0.0003
weight_decay: 0.0001
schedule: cosine
warmup_epochs: 1
bn_momentum: null
label_smoothing: 0.0
ls_stem: false
msf_head: false
class_balanced_sampling: false
cbs_power: 0.5
freeze_backbone: false
label_shuffle: false
```

`protocol_v2.yaml` 与此结构相同，仅 `lr`、`schedule`、`warmup_epochs`、`bn_momentum`、`label_smoothing` 取 pilot 入选值。

---

## 附录 D：与 v1 协议的差异一览

| 项 | v1 | v2 | 原因 |
|---|---|---|---|
| 训练集 | 32609 张 | 32579 张（去掉一条 track） | D16 |
| 训练长度 | ≤ 15 epoch，patience 3 | 固定 30 epoch（无预训练对照组另有 90） | D3、D9 |
| 模型选择 | val Macro-F1 最优 epoch | 最后一个 epoch | D9 |
| 学习率调度 | 无 | 由 pilot 在 val 上选定 | D2、D6 |
| BN momentum、label smoothing | 库默认、0 | 由 pilot 在 val 上选定 | D2 |
| seeds | 3 | 5（可扩到 10） | D4 |
| 统计检验 | 图片级 bootstrap / 置换 | seed 级 paired t-test | D4 |
| test 访问 | 每个 run 训练后即评 | 全部训练结束后一次性评估 | D7 |
| 基线 | 含未收敛的自定义 CNN | 换为 ShuffleNetV2-x1.0 | D5 |
| 增强定义、输入尺寸、batch size、weight decay、优化器 | — | 与 v1 相同 | 保持可比 |

---

## 附录 E：BelgiumTSC 准备

| 项 | 规定 | 证据等级 |
|---|---|---|
| 下载地址 | `https://btsd.ethz.ch/shareddata/BelgiumTSC/BelgiumTSC_Training.zip` 与 `BelgiumTSC_Testing.zip` | [ASSUME]，S14.1 验证 |
| 预期结构 | `Training/<00000–00061>/*.ppm` 与 `Testing/<00000–00061>/*.ppm`，每个类目录另有一个 `GT-*.csv` | [ASSUME] |
| 预期规模 | 62 类；train 约 4591 张，test 约 2534 张 | [ASSUME]；实际数量写入 `btsc_meta.json`，与预期不同只记录不阻塞 |
| 存放 | `/root/rivermind-data/btsc/` | — |
| 清单 | `data/manifests_v2/btsc_train.csv`、`btsc_test.csv`，列与 GTSRB 清单相同（`sample_id,path,label,group_id,sha256`）；`label` 取类目录名的整数值；`group_id` 留空 | — |
| 校验 | 全部文件可被 PIL 打开；记录 train–test 的 sha256 交集数量；若交集 > 0，从 train 清单中剔除这些文件并记录 | — |
| 训练 | `dataset=btsc`、`num_classes=62`、`val_manifest=null`，其余完全沿用 `protocol_v2.yaml`；不调任何超参 | — |
| 指标 | Accuracy 为主（与文献对照）；Macro-F1 的类集合取 test 中出现的类 | — |
