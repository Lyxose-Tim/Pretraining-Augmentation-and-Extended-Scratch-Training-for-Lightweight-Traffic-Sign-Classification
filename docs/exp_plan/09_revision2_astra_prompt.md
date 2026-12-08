# 致 Astra：第二轮修稿补充实验执行指令（revision 2, post hoc）

- 编写日期：2026-12-08
- 编写人：Claude（实验设计与审计）
- 执行人：Astra
- 仓库根目录：`traffic_signs/`，下文所有路径都相对于它。代码仓库已经公开在 GitHub（SHA-256 仓库），分支 `main`。
- 背景：会议审稿结论为退修。专家给了三条小修意见：
  1. 进一步阐明几何增强与光度增强的交互作用；
  2. 讨论模糊和噪声下性能偏低的原因；
  3. 解释推理运行时对延迟的影响。

  另有三份模拟审稿和一份数值审计。实验方案见 `docs/exp_plan/08_revision2_experiment_plan.md`，各任务所对应的审稿意见编号也写在那里。本文件只写执行细节。

> **定位。** 本轮所有实验和分析都是事后补充（post hoc，revision 2），不属于 2026-11-18 冻结的预注册协议，也不进入 H1–H7 主检验族或 FU1–FU4 族。本文件就是本轮的冻结分析计划：开工前记录它的 sha256，之后不得改动；确需改动时，另写偏离记录。

---

## 0. 硬性约束（违反任何一条就停止并报告）

1. **只读文件。** 不得修改：
   - `configs/v2/protocol_v2.yaml`、`docs/exp_plan/02_run_matrix.csv`、`docs/exp_plan/06_followup_matrix.csv`；
   - `v2/` 下所有已有 `.py` 文件（包括 `v2/followup.py`）；
   - `results_v2/aggregate/` 和 `results_v2/followup/` 下所有已有文件；
   - `results_v2/runs/`、`results_v2/preds/`、`results_v2/robust_preds/`、`results_v2/followup/runs/` 下所有已有文件。

   新代码一律写进新文件 `v2/revision2.py`（需要时可拆成 `v2/revision2_*.py`），通过 `import` 复用现有函数。
2. **不在测试集上调参。** 唯一的调参是任务 B3 的从头训练配方搜索，只看验证集（`data/manifests_v2/val.csv`），选择规则在下文预先写死。其余超参数一律沿用冻结协议：
   - AdamW，lr 0.002，weight decay 1e-4；
   - 1 个 epoch warm-up，之后 cosine 衰减到 0；
   - batch 64，FP32；
   - 取最后一个 epoch 的权重，不早停。
3. **先训练，后测试。** 阶段 B 的所有新 run 训练完成并校验 checkpoint 之后，才统一做一次测试评估（阶段 C）。每次测试访问都调用 `v2.evaluate.log_access(run_id, 'revision2_eval')`。对已有 checkpoint 做新的扰动推理（阶段 D）和运行时一致性评估（阶段 E），也要逐 run 记录。
4. **种子不可替换。** 中断时用断点续训恢复。出现 NaN 或发散时如实记录，停止该 run，不换种子。
5. **输出位置。** 新输出一律写到：
   - `results_v2/revision2/`
   - `logs_v2/revision2/`
   - `docs/exp_plan/10_revision2_matrix.csv`

   不得覆盖任何已有文件。
6. **数值格式。**
   - 指标保存为 0–1 小数，不做四舍五入；差值同时给出 pp 值（×100）。
   - 每个结论性数字都要能追溯到具体文件和行。
   - 分析用的随机种子一律用 `v2.common.ANALYSIS_SEED`（20261115）。
7. **GPU 独占。** 训练、推理、延迟测量都持有 `logs_v2/gpu_train.lock`，彼此串行。延迟测量期间，GPU 上不得有其他进程，记录 `nvidia-smi` 快照。
8. **不做的事。** 见第 9 节。尤其不测 TensorRT、不做 INT8、不换硬件。

---

## 1. 开工前（阶段 0）

1. 计算本文件和 `08_revision2_experiment_plan.md` 的 sha256。和下面这些一起写入 `results_v2/revision2/REVISION2_PLAN_FROZEN.json`，然后提交 git（commit message 前缀 `revision2:`）：
   - 当前 git commit；
   - `configs/v2/protocol_v2.yaml` 的 sha256，必须等于 `results_v2/PROTOCOL_FROZEN.json` 中的值；
   - UTC 时间。
2. 记录环境：CPU 型号与频率调节策略、GPU 型号、驱动、CUDA、cuDNN，以及 torch、torchvision、onnx、onnxruntime 版本。原环境是 AMD EPYC 7742 和 RTX 3090，torch 2.12.1+cu130。硬件不同时继续执行，但要在 summary 中标注。
3. **checkpoint 盘点**：列出下文所有任务需要的已有 run，逐个核对 `checkpoints/final.pt` 的 sha256 是否等于 `summary.json` 中的 `final_ckpt_sha256`。
   - 缺失或不一致的，记入 `results_v2/revision2/checkpoint_inventory.csv`。
   - 涉及的任务跳过这些 run，在报告中列出。不得重训替代。

---

## 2. 执行顺序和优先级

| 阶段 | 内容 | 需要 GPU | 估计耗时 | 优先级 |
|---|---|---|---|---|
| A | 只用已有文件的统计分析（A1–A10） | 否 | CPU 约 2–4 h | P0 |
| D | 已有模型的新扰动推理（D1–D4） | 推理 | 约 4 h | P0 |
| E | 推理运行时机理实验（E1–E7） | 独占 | 约 4 h | P0 |
| B1 | 从头训练 4 个组合扩到 10 个种子（20 run） | 训练 | 约 4.2 h | P1 |
| B2 | 增强强度 × 另一族开关网格（28 run） | 训练 | 约 5.9 h | P1 |
| B3 | 从头训练配方验证集搜索（24 run，90 ep） | 训练 | 约 15 h | P1 |
| B4 | 选中配方的正式训练（10 run，90 ep） | 训练 | 约 6.3 h | P1，有条件执行 |
| B5 | 参照策略 TrivialAugmentWide（5 run） | 训练 | 约 1 h | P2 |
| B6 | 腐蚀感知训练（5 run） | 训练 | 约 1 h | P2 |
| C | 新 run 一次性测试评估，并补齐扰动推理 | 推理 | 约 2 h | 随 B |
| F | 用新数据完成全部分析，写交付物 | 否 | — | — |

- **执行顺序**：0 → A（CPU，可与 D 并行）→ D → E → B1 → B2 → B3 → B4 → B5 → B6 → C → F。
- **P0 先交付**：A、D、E 完成后，先提交一次 `revision2: P0 complete`，并交付 P0 部分的 summary（第 8 节的结构里，未完成的字段留空），然后再继续 B。
- **每个 run 的估时**：MobileNetV3-Small 128 px 约 25 s/epoch，30 ep 约 0.21 h，90 ep 约 0.63 h。

---

## 3. 阶段 A：只用已有文件的分析（不训练，不新增测试访问）

数据来源：
- `results_v2/preds/*__test_clean.npz`、`results_v2/followup/preds/*__test_clean.npz`；
- 各 run 目录的 `val_pred.npz`、`summary.json`、`metrics.jsonl`；
- `results_v2/aggregate/*.csv`、`results_v2/robust_preds/*.npz`、`results_v2/followup/*.csv`。

所有 macro-F1 都用 `v2/aggregate.py` 的现有函数和 labels 口径计算。开工先做口径自检：重算 `E2_mnv3s_V111_s42` 和 `E19_mnv3s_V111x3_s42` 的 official_full macro-F1，结果必须与 `test_results.csv` 和 `test_results_followup.csv` 中的值一致，误差不超过 1e-12。

### A1 全因子效应（30 ep，GTSRB official_full，macro-F1）

- **数据**：`E2_mnv3s_V{pgb}` 的 8 个组合，共同 5 个种子（42、2026、3407、1337、9001）。
- **编码**：每个因子取 ±1/2，每个种子算 7 个对比值：
  - 3 个主效应：p、g、b；
  - 3 个二阶交互：p×g、p×b、g×b；
  - 1 个三阶交互：p×g×b。

  每个效应定义为"高水平均值减低水平均值"，二阶交互定义为"两个简单效应之差"（与论文式 (4) 一致）。对 7 个对比值逐一做种子配对的单样本 t 检验，df = n − 1，给出 95% t 区间和未校正 p 值。
- **简单效应**：同时给出预训练和从头训练两层内各自的 g、b、g×b 简单效应。
- **B1 完成后**：在 10 个种子上重做一遍（共同种子为原 5 个加 314、1618、2718、4242、8086）。从头训练组合的扩展种子取 E21，预训练组合的扩展种子取 E16。
- **输出**：`results_v2/revision2/factorial_effects.csv`，列包括 effect、n、seeds、per_seed_values、mean、sd、ci_low、ci_high、p_unadj、view、metric、seed_basis。

### A2 验证集敏感性分析

用每个 run 的 `val_pred.npz`（最后一个 epoch，6,600 张，验证集 macro-F1 用 43 类 labels 口径），按与测试集完全相同的定义重算下列对比，给出均值差、95% CI，以及与测试集结论方向是否一致：
- H1–H6（H7 是扰动终点，验证集上没有对应数据，跳过）；
- FU1–FU4；
- A1 中的 7 个效应。

另外报告 `E3`、`E19`、`E20` 的 `best_val_epoch` 分布，用来说明最后一个 epoch 与验证集最好的 epoch 之间相差多少。

**输出**：`results_v2/revision2/val_sensitivity.csv`。

### A3 两层 bootstrap 和精确符号翻转检验

- **两层 bootstrap**：B = 10,000。每次重采样先有放回地抽取种子（保持配对），再有放回地抽取测试图像；同一次重采样中，所有组合用同一组图像索引。对 H1–H6、FU1–FU4 给出百分位 95% CI。
- **精确符号翻转检验**：对 n = 10 的检验（H3–H7、FU4），给出全部 2¹⁰ 种符号翻转的精确双侧 p 值；对 n = 5 的检验，给出精确 p 值（最小值 0.0625）。
- **说明**：GTSRB 官方测试集没有轨迹编号，所以只能在图像层面重采样。这一点要在报告中写明。
- **输出**：`results_v2/revision2/bootstrap_ci.csv`。

### A4 最小可检测效应

对 H1–H7、FU1–FU4，以及 BelgiumTSC 的增强对比（`E13_btsc_mnv3s_V111` − `E13_btsc_mnv3s_V100`），用观测到的配对差 SD 和 n，按非中心 t 分布计算 80% 功效、双侧 α = 0.05 下的最小可检测效应（pp）。BelgiumTSC 另外给出检出 0.6 pp 所需的种子数。

**输出**：`results_v2/revision2/mde.csv`。

### A5 FU4 扩展种子单独复现，以及逐种子表

- 只用 5 个扩展种子（314、1618、2718、4242、8086）计算 FU4 的均值差、95% CI 和 p 值，作为对原 5 个种子比较（D3）的独立复现。
- 列出 FU1–FU4 的逐种子差值。

**输出**：`results_v2/revision2/fu_per_seed.csv`。

### A6 配对效率

对 H1–H7 和 FU1–FU4，报告：
- 种子内相关系数；
- 配对差方差与 var(a) + var(b) 之比。

**输出**：`results_v2/revision2/pairing_efficiency.csv`。

### A7 扰动结果按族、按强度分解

**数据**：`results_v2/aggregate/robustness.csv`，包含 E2 + E16 的 V100、V101、V110、V111（各 10 个种子），以及 E4 的四个对比骨干。

**族的划分**：
- `photo_in`：亮度和对比度的 0.8、1.2；
- `photo_out`：亮度和对比度的 0.6、1.4；
- `blur`：0.5、1.0、1.5；
- `noise`：0.01、0.03、0.05。同一强度下两个噪声种子先取平均。

**对每个组合、每个种子，逐族、逐强度计算**：
- 平均 macro-F1；
- 相对退化 RD_family = 1 − ȳ_family / y_clean。

**需要报告的结果**：
1. **增强的效果**：V111 − V100 在每个族、每个强度上的配对差（绝对 macro-F1 和 RD 都要），以及 clean 配对差，n = 10。
2. **几何与光度增强的交互**：在每个族上，用论文式 (3)(4) 计算 g 主效应、b 主效应和 g×b 交互，n = 10。这一项直接回应"几何与光度交互"的意见。
3. **等权敏感性**：H7 改用等权平均，即 photo_out、blur、noise 三族各占 1/3，其余同 H7。
4. **超出干净精度的鲁棒性**：把 4 个预训练组合 × 10 个种子共 40 个点，以 clean macro-F1 为横轴、各族平均 macro-F1 为纵轴，做最小二乘回归。报告斜率、截距和每个组合的残差均值 ± SD；E4 的对比骨干另外标出。

**输出**：
- `results_v2/revision2/robust_by_family.csv`
- `results_v2/revision2/robust_by_level.csv`
- `results_v2/revision2/robust_factorial_by_family.csv`
- `results_v2/revision2/robust_regression.csv`

### A8 按原始图像尺寸分层

1. **取尺寸**：用 `PIL.Image.open(path).size` 读取全部 12,630 张测试图的原始宽高。只读文件头，不解码像素，也不产生预测。记录一次 `log_access('ALL', 'revision2_metadata')`。
2. **分组**：取短边 s，在整个测试集上按三分位切成 small、medium、large 三组，切点写进输出文件。
3. **计算**：对 V100 和 V111（各 10 个种子），在每个尺寸组内计算：
   - clean 的 accuracy；
   - 每个族（photo_out、blur、noise）的 accuracy。

   各尺寸组内类别不全，所以分组指标用 accuracy，不用 macro-F1。
4. **需要报告的结果**：
   - 每组的 RD；
   - V111 − V100 的配对差。

**输出**：
- `results_v2/revision2/test_image_sizes.csv`：`sample_id`、宽、高、短边、组别；
- `results_v2/revision2/robust_by_size.csv`。

### A9 腐蚀引起的误判

1. **样本**：用 V111 的 10 个种子，取 clean 下判对、在 `blur_1.5` 下判错的图像，以及 clean 下判对、在 `noise_0.05_seed11` 下判错的图像。
2. **需要报告的结果**：
   - 不同图像的数量。"被至少 1 个种子判错"和"被至少 6 个种子判错"分开计数。
   - 按种子求和的 top-10 有向误判（真实类 → 预测类），每个方向给出涉及的不同图像数。
   - 这些方向与 clean 下的高频误判（3→5、22→25、11→30）是否重合。
   - 按类别统计 clean → blur_1.5 和 clean → noise_0.05 的 F1 下降，取 10 个种子的均值；列出下降最多的 10 个类。
3. **固定规则选图**（供论文图 5 替换用，不得人工挑选）：
   1. 在"clean 下 10 个种子全对、`blur_1.5` 下至少 6 个种子判错"的图像中，取图像数最多的真实类别。
   2. 在该类内，选原始像素面积最接近该类此类图像面积中位数的一张；并列时取 `sample_id` 最小的。
   3. 用 `v2.robust.corrupt()` 和原有种子推导，导出 clean、`blur_0.5/1.0/1.5`、`noise_0.01/0.03/0.05_seed11` 七个实例，每个实例两张 PNG：原分辨率扰动图、128×128 模型输入图。
   4. 再从 `robust_preds` 中读出 V100 和 V111 各 10 个种子的正确种子数、真实类别平均概率，以及最大误判类别及其平均概率。
4. **输出**：
   - `results_v2/revision2/corruption_confusions.csv`
   - `results_v2/revision2/corruption_class_drop.csv`
   - `results_v2/revision2/qualitative/` 下的选图表和 PNG

### A10 TSRD 共同类别与近重复审计

1. **TSRD 共同类别**：
   - 找出 official（54 类）中有、但去重视图（50 类）中没有的 4 个类别，给出类别编号、名称（若 `tsrd_meta` 中有）和测试图数。
   - 在 50 个共同类别上，重算 official 与 dedup 两个视图的 macro-F1：labels 只取这 50 类，其余类别的样本仍然参与，判错照常计入。
   - 重算 T1、T2 配对差。
2. **近重复审计**：用 numpy/scipy 自己实现 64 位 DCT 感知哈希，不安装新包。步骤如下：
   1. 灰度化，双线性缩放到 32×32；
   2. 做二维 DCT，取左上 8×8，去掉 DC 后求中位数；
   3. 每一位大于中位数记 1。

   对下面三对数据，统计 Hamming 距离 ≤ 4（主口径）和 ≤ 8（敏感性口径）的测试图数，以及按类别的分布：
   - GTSRB：`test.csv` 对 `train_v2.csv` 加 `val.csv`；
   - TSRD：`tsrd_test.csv` 对 `tsrd_train.csv`；
   - BelgiumTSC：`btsc_test.csv` 对 `btsc_train.csv`。

   每个数据集随机抽 20 对达到阈值的图像，拼成对照图存档，用于人工核验，但不据此改变任何口径。
3. **去近重复后重算**：去掉这些测试图，用已有预测重算：
   - GTSRB 的 H6（10 个种子）和 V111 的 macro-F1；
   - TSRD 的 T1、T2；
   - BelgiumTSC 的增强对比。

   字节级重复用已有清单，近重复是在它之外新增的部分，两者分开报告。
4. **输出**：
   - `results_v2/revision2/tsrd_common_class.csv`
   - `results_v2/revision2/near_dup_audit.csv`
   - `results_v2/revision2/near_dup_rescored.csv`
   - `results_v2/revision2/near_dup_examples/`

### A11 文档性整理

1. **Holm 族清单**：从现有代码和 CSV 中整理出全部检验族，写入 `results_v2/revision2/holm_families.csv`。每个族给出：
   - 名称；
   - 成员检验及其定义；
   - m；
   - p 值类型（Holm 或未校正）。

   覆盖范围：主族、FU 族、组件消融族、跨架构族、跨数据集族，以及本轮 RV 族。
2. **run 台账**：从 `results_v2/aggregate/runs.csv` 和 follow-up 生成 `results_v2/revision2/run_ledger.csv`，按 exp_id 统计 GTSRB 模型数，总数应为 188。对不上时列出差异，不得硬凑。
3. **计时边界**：写一段说明，引用 `v2/efficiency.latency` 和 `v2/followup.py` 中对应的代码行。说明内容：
   - 输入是否预先放在设备上；
   - 是否包含预处理、H2D 拷贝；
   - 同步方式；
   - 编译和 graph capture 是否排除在计时之外。

   写入 `results_v2/revision2/timing_boundary.md`。

---

## 4. 阶段 D：已有模型的新扰动推理（只推理）

### D0 实现要求

- **按条件循环**：每个条件下，先对 12,630 张测试图生成扰动图并放进内存，再依次跑所有模型，最后释放内存。
- **生成规则**：
  - 扰动在原始分辨率上施加，然后按模型的 `image_transform(cfg, train=False)` 缩放和归一化。只有 D3 例外，见下文。
  - 每张图的随机量由 `sha256(sample_id|condition)` 前 8 位十六进制推导，与 `v2.robust.CorruptDataset` 相同。
- **保存**：
  - 预测保存到 `results_v2/revision2/robust_preds/<run_id>__<condition>.npz`，字段为 `sample_id`、`y_true`、`y_pred`、`prob`。
  - 汇总追加到 `results_v2/revision2/robustness_revision2.csv`，列与 `robustness.csv` 相同，另加一列 `suite`。
- **自检**：先用新实现对 `E2_mnv3s_V111_s42` 重跑 `blur_1.0` 和 `noise_0.03_seed11`。结果必须与 `robustness.csv` 中的 macro-F1 一致，误差不超过 1e-9；不一致就停止。

### D1 几何扰动套件（suite = geometric）

每张图施加一个确定性的几何变换，空白处用 (128,128,128) 填充，与训练时相同。方向（正负号）由种子推导的随机数决定。

| 条件 | 定义 | 说明 |
|---|---|---|
| `rot_8` | 旋转 ±8° | 训练范围边界，对照 |
| `rot_12`、`rot_16`、`rot_24` | 旋转 ±12°、±16°、±24° | 超出训练范围 |
| `trans_0.05` | 沿随机方向平移图像边长的 5% | 训练范围边界，对照 |
| `trans_0.10`、`trans_0.15` | 平移 10%、15% | 超出训练范围 |
| `scale_0.8`、`scale_1.25` | 以中心缩小或放大 | 训练中没有 |

### D2 未见过的真实退化套件（suite = unseen）

| 条件 | 定义 |
|---|---|
| `motion_5`、`motion_9` | 线性运动模糊，核长 5 和 9 像素（原分辨率），角度在 [0°, 180°) 内由种子推导，核归一化 |
| `jpeg_30`、`jpeg_10` | PIL JPEG 编码，quality 30 和 10，再解码 |
| `lowres_0.5`、`lowres_0.25` | 双线性下采样到原尺寸的 50% 和 25%（最少 8 像素），再双线性上采样回原尺寸 |

### D3 模型输入空间版本的模糊和噪声（suite = input_space）

先按 `image_transform` 把图缩放到 128×128（在归一化之前），再施加模糊或噪声，最后归一化。条件为：
- `in_blur_0.5`、`in_blur_1.0`、`in_blur_1.5`；
- `in_noise_0.01_seed11`、`in_noise_0.03_seed11`、`in_noise_0.05_seed11`。

参数含义与原协议相同，只是施加位置不同。这一项检验"原分辨率上施加导致小图有效强度更大"这一机制。

### D4 补齐原协议扰动套件（suite = protocol）

对目前还没有扰动结果的模型，跑原协议的 17 个条件（`v2.robust.CONDITIONS`）。

### 各套件的模型清单

| 模型 | D1 | D2 | D3 | D4 |
|---|---|---|---|---|
| E2 + E16 的 V100、V101、V110、V111（各 10 个种子，共 40 个） | 是 | 是 | 是 | 已有，不跑 |
| E2 的 V000、V001、V010、V011（各 5 个种子，共 20 个） | 是 | 是 | 是 | 是 |
| E11 的 resnet18_V100、mobilenet_v2_V100（各 5 个种子，共 10 个） | 否 | 否 | 否 | 是 |
| E4 的 resnet18_V111、mobilenet_v2_V111（已有 D4） | 否 | 否 | 否 | 已有 |

### 需要报告的结果

所有对比都是配对的；预训练组合 n = 10，从头训练组合 n = 5。

1. **训练增强族与测试扰动族的交叉表**。对每个套件、每个条件：
   - 4 个预训练组合的 macro-F1 均值 ± SD；
   - 用式 (3)(4) 计算的 g 主效应、b 主效应和 g×b 交互；
   - RD。

   核心问题：几何增强是否主要换来几何扰动下的不变性，光度增强是否主要换来亮度和对比度扰动下的不变性，两者在哪类扰动上表现为协同。
2. **预训练在扰动下的作用**。在 D1、D2、D3、D4 的每个族上，计算 V100 − V000 和 V111 − V011（n = 5），并与 clean 下的对应差值比较 RD。
3. **D3 对比 D4**。同一组参数下，输入空间版本与原分辨率版本的 macro-F1 之差，并按 A8 的尺寸分组给出 accuracy。
4. **跨架构**。对 resnet18 和 mobilenet_v2，计算 V111 − V100 的 H7 型终点（10 个超出训练范围的水平）和各族的配对差（n = 5）。

**输出**：
- `results_v2/revision2/robust_suites_summary.csv`
- `results_v2/revision2/robust_suites_factorial.csv`
- `results_v2/revision2/robust_pretrain_effect.csv`
- `results_v2/revision2/robust_input_vs_native.csv`
- `results_v2/revision2/robust_cross_arch.csv`

---

## 5. 阶段 E：推理运行时机理实验（独占 GPU，不训练）

### 共同设置

- **骨干**：与 follow-up 任务 3 相同的 5 个骨干，模型用 `build_model(arch, False, 43).eval()` 构建。
- **计时**：复用 `v2.efficiency.latency` 和 `v2.efficiency.throughput`。
- **CPU 线程**：CPU 单线程设置与之前相同。
- **结果字段**：每一行都记录测量时的以下信息：
  - GPU 时钟、功耗、温度，用 `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,pstate --format=csv`，测量前后各取一次；
  - CPU 频率；
  - 当前 GPU 上的其他进程。

### E1 GPU 开销分解（回应"运行时为何影响延迟"）

- 对 5 个骨干，在 batch 1 下分别测 `eager_fp32` 和 `compile_fp32`（`reduce-overhead`，即 CUDA graphs）。
- 用 `torch.profiler`（activities=CPU 与 CUDA）记录 50 次前向，各取均值，统计：
  - 每次前向的 CUDA kernel 启动数；
  - GPU kernel 时间总和；
  - CPU 端算子分发时间；
  - wall time；
  - GPU 空闲比例 = 1 − kernel 时间总和 / wall time；
  - 按算子类型（conv、depthwise conv、bn、激活、SE/池化、linear、其他）的 kernel 时间占比。
- profiler 测量不得与 E2 的计时混在同一次运行中。
- **输出**：`results_v2/revision2/runtime_profile.csv`。

### E2 batch 大小扫描

- **网格**：batch ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256}，变体为 GPU 的 `eager_fp32`、`compile_fp32` 和 `ort_cuda_fp32`，5 个骨干全测。
- **测量方式**：
  - batch ≤ 8 用 `latency()`；
  - batch ≥ 16 用 `throughput()`，同时换算成每批延迟。
  - 每个 batch 大小单独编译或导出，并记录编译耗时。
- **报告内容**：
  - 每批延迟和每张图延迟；
  - 每个骨干在 eager 下的时间开始随 batch 增长的拐点，定义为每批延迟首次超过 batch 1 时的 1.5 倍。
- **输出**：`results_v2/revision2/runtime_batch_sweep.csv`。

### E3 CPU 线程扫描与融合

- **线程扫描**：threads ∈ {1, 2, 4, 8}，对 CPU 的 `eager_fp32` 和 `ort_cpu_fp32`，测 MobileNetV3-Small 和 ResNet18 的 batch 1 延迟。线程数在 torch 和 ORT 两边分别设置，并逐一记录。
- **ORT 图优化**：对 ORT CPU，分别记录 `graph_optimization_level` 为 `ORT_DISABLE_ALL` 和 `ORT_ENABLE_ALL` 时的延迟，以及优化后图的节点数。用 `optimized_model_filepath` 导出优化后的模型来统计节点数。
- **eager 的算子数**：对 eager CPU，用 profiler 记录每次前向的算子数。
- **输出**：`results_v2/revision2/runtime_cpu_threads.csv`。

### E4 跨会话稳定性

- **测量内容**：对 5 个骨干 × {GPU `eager_fp32`，GPU `compile_fp32`，CPU `eager_fp32`，CPU `ort_cpu_fp32`}，在 3 个独立会话中重复测量。会话要求如下：
  - 每个会话都是新进程；
  - 会话之间至少相隔 2 小时；
  - 尽量跨两天，并记录每个会话的开始时间。
- **老代码复测**：每个会话内，先用 `v2.efficiency` 的原测量入口，按预注册方式重测 128 px、M000 的 eager 延迟，与 `efficiency.csv` 的旧值比较。这样可以区分漂移来自代码路径还是来自环境。
- **报告内容**：
  - 会话间的中位数和极差；
  - 每个会话的环境记录；
  - 若漂移与 GPU 时钟或 pstate 相关，如实写出；
  - 找不到原因时，写"未查明"。
- **输出**：`results_v2/revision2/runtime_sessions.csv`。

### E5 端到端延迟

在 batch 1 下，对 MobileNetV3-Small 和 ResNet18 的 GPU `eager_fp32` 和 `compile_fp32`，另外测一个端到端变体。计时从一张已解码的 uint8 原始裁剪图开始，依次包括：
1. 缩放到 128；
2. 归一化；
3. H2D 拷贝；
4. 前向；
5. 取 argmax 并拷回 CPU。

输入用测试集中原始尺寸取中位数的那张图，只用于计时，不记录预测。

**输出**：`results_v2/revision2/runtime_end2end.csv`。

### E6 运行时数值一致性（全测试集）

- **对象**：`E2_mnv3s_V111_s42` 的 final checkpoint。
- **变体**：GPU 的 `eager_fp16`、`compile_fp32`、`compile_fp32_default`、`ort_cuda_fp32`，以及 CPU 的 `ort_cpu_fp32`。每个变体在完整 GTSRB 测试集上推理一次（batch 1 或 batch 64 均可，写明用了哪种）。
- **报告内容**，以 `eager_fp32` 的已有预测（`results_v2/preds/E2_mnv3s_V111_s42__test_clean.npz`）为参照：
  - top-1 一致率；
  - 不一致的图像数；
  - macro-F1 差值；
  - logits 最大绝对差。
- 每个变体都记录 `log_access`。
- **输出**：`results_v2/revision2/runtime_fidelity.csv`。

### E7 分辨率与编译后延迟

对 `E12_mnv3s_V111_res96/res160/res224` 和 128 px 的 `E2_mnv3s_V111`，用 `build_model` 构建、对应输入尺寸，测 GPU 的 `eager_fp32` 和 `compile_fp32` 延迟，以及 CPU 的 `ort_cpu_fp32` 延迟。延迟与权重无关，所以不加载 checkpoint。再与已有的各分辨率 macro-F1 合并，形成精度和延迟的对照表。

**输出**：`results_v2/revision2/runtime_resolution.csv`。

---

## 6. 阶段 B：新训练

### 共同规定

- **矩阵文件**：新建 `docs/exp_plan/10_revision2_matrix.csv`，表头与 `02_run_matrix.csv` 完全相同。
  - `claim` 写 `REVISION2`；
  - `purpose` 写明 "post hoc revision 2"；
  - `step_id` 用 `RV-B1` 到 `RV-B6`。
- **运行方式**：仿照 `v2/followup.py` 的做法，在 `v2/revision2.py` 中把 `v2.common.MATRIX` 指向 10 号文件，然后调用 `v2.train`。配置一律用 `v2.matrix.resolve(row)` 解析。
- **run 目录**：`results_v2/revision2/runs/<run_id>/`。
- **run_id 格式**：`<arm_id>_s<seed>`。
- **完成校验**（每个 run 都要满足）：
  - `summary.json` 的 status 为 `SUCCEEDED`，`epochs_done` 符合要求；
  - final.pt 的 sha256 与 summary 一致；
  - `config.yaml` 只在下表列出的键上与基准 run 不同。

### B1 从头训练 4 个组合扩到 10 个种子（20 run，30 ep）

| arm_id | config_diff（base 为 `configs/v2/protocol_v2.yaml`） | seeds |
|---|---|---|
| `E21_mnv3s_V000` | `pretrained=false;geometric=false;photometric=false` | 314, 1618, 2718, 4242, 8086 |
| `E21_mnv3s_V001` | `pretrained=false;geometric=false;photometric=true` | 同上 |
| `E21_mnv3s_V010` | `pretrained=false;geometric=true;photometric=false` | 同上 |
| `E21_mnv3s_V011` | `pretrained=false;geometric=true;photometric=true` | 同上 |

基准 run 为 `E2_mnv3s_V0gb_s42`，除种子外配置必须完全相同。

### B2 增强强度 × 另一族开关（28 run，30 ep，均为预训练）

强度定义沿用 E14：
- 几何 0.5 倍为 `rotation_degrees=4;translate_fraction=0.025`，1.5 倍为 `rotation_degrees=12;translate_fraction=0.075`；
- 光度 0.5 倍为 `brightness_range=[0.9,1.1];contrast_range=[0.9,1.1]`，1.5 倍为 `[0.7,1.3]`。

**新增组合**（另一族关闭）：

| arm_id | config_diff | seeds |
|---|---|---|
| `E22_mnv3s_G0.5B0` | `pretrained=true;geometric=true;photometric=false;rotation_degrees=4;translate_fraction=0.025` | 42, 2026, 3407, 1337, 9001 |
| `E22_mnv3s_G1.5B0` | `pretrained=true;geometric=true;photometric=false;rotation_degrees=12;translate_fraction=0.075` | 同上 |
| `E22_mnv3s_G0B0.5` | `pretrained=true;geometric=false;photometric=true;brightness_range=[0.9,1.1];contrast_range=[0.9,1.1]` | 同上 |
| `E22_mnv3s_G0B1.5` | `pretrained=true;geometric=false;photometric=true;brightness_range=[0.7,1.3];contrast_range=[0.7,1.3]` | 同上 |

**E14 补种子**：E14 现有种子是 42、2026、3407，补到 5 个；配置与 E14 同名 arm 完全相同。

| arm_id | 对应 E14 arm | seeds |
|---|---|---|
| `E23_mnv3s_G0.5` | `E14_mnv3s_G0.5` | 1337, 9001 |
| `E23_mnv3s_G1.5` | `E14_mnv3s_G1.5` | 1337, 9001 |
| `E23_mnv3s_B0.5` | `E14_mnv3s_B0.5` | 1337, 9001 |
| `E23_mnv3s_B1.5` | `E14_mnv3s_B1.5` | 1337, 9001 |

**合并后的强度网格**（5 个共同种子）：
- 几何强度 g ∈ {0, 0.5, 1, 1.5}，与光度开关 b ∈ {0, 1} 交叉；
- 光度强度 b ∈ {0, 0.5, 1, 1.5}，与几何开关 g ∈ {0, 1} 交叉。

0 和 1 倍的格子取 E2 的 V100、V110、V101、V111。

### B3 从头训练配方验证集搜索（24 run，90 ep，只看验证集）

- **组合**：`V000x3` 和 `V011x3`，即从头训练、90 ep。
- **网格**：lr ∈ {0.002, 0.004, 0.008} × weight_decay ∈ {1e-4, 1e-2}，共 6 个配方。
- **种子**：pilot 种子 101 和 202。
- **arm_id 格式**：`E24_mnv3s_V000x3_lr0.004_wd1e-2` 这一类。
- **config_diff**：在 E3 对应组合的配置上，只改 `lr` 和 `weight_decay`。
- **选择规则**（写死）：
  1. 对每个组合，取 2 个 pilot 种子最后一个 epoch 的 `val_macro_f1` 平均值，选最高的配方；
  2. 均值之差小于 0.001 时，视为并列，选 lr 较小的；仍并列时，选 weight decay 较小的。
  3. 结果写入 `results_v2/revision2/scratch_recipe_selection.json`，内容包括全部 12 个配方 × 2 个种子的 `val_macro_f1`、`best_val_epoch`、最终 `train_acc`，以及被选中的配方。
- **禁止事项**：本阶段不得读取任何测试集预测。

### B4 选中配方的正式训练（有条件，最多 10 run，90 ep）

- **何时训练**：某个组合选中的配方不是 (0.002, 1e-4) 时，用选中配方训练 `E25_mnv3s_V000x3T` 或 `E25_mnv3s_V011x3T`，种子为 42、2026、3407、1337、9001。
- **何时不训练**：某个组合选中的就是 (0.002, 1e-4) 时，该组合不训练，直接沿用 `E3` 的 run，并在 summary 中写明"选中原配方，未重训"。
- **说明**：这一设计只给从头训练组合调参，预训练组合不调参。这样对预训练优势的估计是偏保守的（偏向从头训练），在报告中照此表述。

### B5（P2）参照增强策略：TrivialAugmentWide（5 run，30 ep）

- **arm_id**：`E26_mnv3s_TA`，预训练。
- **增强**：用 `torchvision.transforms.TrivialAugmentWide()`（默认参数，fill 为 128）替换几何增强和光度增强两项，即 `geometric=false;photometric=false`，再加上 TA。
- **实现**：在 `v2/revision2.py` 中包装 `v2.data.image_transform`。当 `cfg.get('policy') == 'trivialaugment'` 时，在 Resize 之后、ToTensor 之前插入 TA。不得修改 `v2/data.py`。
- **种子**：正式 5 个种子。

### B6（P2）腐蚀感知训练（5 run，30 ep）

- **arm_id**：`E27_mnv3s_V111CB`，预训练，几何增强和光度增强都开。
- **增强**：在原分辨率上，以 p = 0.5 做高斯模糊，σ 服从 U(0, 1.5)；再独立地以 p = 0.5 加高斯噪声，std 服从 U(0, 0.05)。之后才进入原有的 `image_transform`。
- **实现**：同样在 `v2/revision2.py` 中包装实现。
- **种子**：正式 5 个种子。
- **说明**：这两族的扰动与测试协议中的模糊和噪声族相同，所以只能算作"已见扰动"。评估时必须同时报告 D2 的未见退化套件和 D1 的几何套件。

**B5 和 B6 的共同说明**：`v2.matrix.resolve` 或 `v2.train` 的配置校验可能不接受新键（`policy`、腐蚀增强参数）。遇到这种情况不要修改它们，改为：
1. 由 `v2/revision2.py` 在子进程入口中按 arm_id 注入这些增强；
2. 矩阵的 config_diff 只写已有的键；
3. 把注入方式记入 deviations。

---

## 7. 阶段 C：新 run 测试评估

1. **clean 测试**：B1–B6 全部训练完成后，统一在 `data/manifests_v2/test.csv` 上推理一次。
   - 预测存到 `results_v2/revision2/preds/<run_id>__test_clean.npz`。
   - official_full 和 nonoverlap 两个视图的指标写入 `results_v2/revision2/test_results_revision2.csv`，列与 `test_results.csv` 相同。
2. **扰动推理**：
   - B1 的 20 个 run 跑 D1–D4；
   - B6 跑 D1–D4；
   - B2、B4、B5 只跑 D4（原协议 17 个条件）。

---

## 8. 阶段 F：分析与交付

### 8.1 本轮 Holm 族 RV（预先指定，m = 6）

所有检验都是种子配对的双侧单样本 t 检验，主口径为 official_full 的 macro-F1。只在 RV1–RV6 这六项内做 Holm 校正。

| ID | 定义 | n |
|---|---|---|
| RV1 | 三阶交互 p×g×b，即预训练下的 Δ_GB 减去从头训练下的 Δ_GB，30 ep | 10（B1 未完成时用 5，并注明） |
| RV2 | 从头训练下的 Δ_GB（g×b 交互），30 ep | 同上 |
| RV3 | `E19_mnv3s_V100x3` − 选中配方的 V000x3（E25 或 E3） | 5 |
| RV4 | `E19_mnv3s_V111x3` − 选中配方的 V011x3（E25 或 E3） | 5 |
| RV5 | blur 族 RD 的配对差：V111 − V100 | 10 |
| RV6 | noise 族 RD 的配对差：V111 − V100 | 10 |

其余全部是描述性结果，给出未校正区间，并在文件中标注 `descriptive`。包括：
- A1 的其余效应；
- B2 强度网格中每个格子的配对差，即每个强度下的 g 效应、b 效应和交互；
- D 阶段的交叉表；
- 跨架构结果；
- B5 和 B6 的对比，即 E26 − E2_V111、E27 − E2_V111，按 clean、各族、未见退化套件分别给出。

**输出**：`results_v2/revision2/contrasts_revision2.csv`。列与 `contrasts.csv` 相同，另加 `family`、`n_positive`、`seed_basis` 三列。

### 8.2 `results_v2/revision2/revision2_results_summary.json`

```json
{
  "meta": {"plan_sha256": "...", "experiment_plan_sha256": "...", "git_commit": "...", "protocol_sha256": "...",
           "started_at_utc": "...", "finished_at_utc": "...", "hardware": {}, "versions": {},
           "label": "post hoc revision 2; not part of the 2026-11-18 preregistered protocol"},
  "checkpoint_inventory": {"required": 0, "ok": 0, "missing": []},
  "stage_A": {"selfcheck_passed": true, "files": []},
  "stage_D": {"selfcheck_passed": true, "conditions": [], "models": 0, "files": []},
  "stage_E": {"files": [], "session_times_utc": [], "drift_explained": "yes/no/unknown"},
  "stage_B": {"runs": [{"run_id": "...", "status": "...", "epochs_done": 0, "final_ckpt_sha256": "...", "train_seconds": 0,
                         "final_val_macro_f1": 0, "best_val_epoch": 0}],
              "scratch_recipe_selected": {"V000x3": {"lr": 0, "weight_decay": 0}, "V011x3": {"lr": 0, "weight_decay": 0}},
              "skipped": []},
  "stage_C": {"files": []},
  "RV_family": [{"id": "RV1", "n": 0, "mean_diff": 0, "ci_low": 0, "ci_high": 0, "p_unadjusted": 0, "p_holm_rv": 0, "n_positive": 0}],
  "deviations": [],
  "logs": {}
}
```

### 8.3 其他交付

- **日志**：`logs_v2/revision2/` 下按阶段存放 stdout 和 stderr。
- **报告**：`results_v2/revision2/REVISION2_REPORT.md`，用中文写，不超过 3 页，内容包括：
  - 每个阶段实际执行了什么；
  - 与本文件的偏离及原因；
  - 关键数字表，所有数字都直接取自上面的 CSV 和 JSON。

  报告不得写解释性结论或论文措辞。
- **git**：按阶段提交，commit message 前缀为 `revision2:`。不提交 `*.pt` 和 `robust_preds` 下的 npz；仓库的 `.gitignore` 已经排除了这些文件，新目录也要遵守同样的规则。`results_v2/revision2/preds/*__test_clean.npz` 可以提交。不要 push，由 Claude 审核后再决定是否推送。

---

## 9. 不做的事

- 不测 TensorRT，不做 INT8 量化，不换嵌入式硬件。
- 不为预训练组合调参，也不调整 B3 网格以外的超参数。
- 不做数据量 × 训练预算的实验，也不做跨数据集类别映射的测试。
- 不改动任何已有汇总表，也不重新计算已发表的 H1–H7、FU1–FU4 数值。
- 阶段 B3 不访问测试集；阶段 A 不产生新的模型推理。
