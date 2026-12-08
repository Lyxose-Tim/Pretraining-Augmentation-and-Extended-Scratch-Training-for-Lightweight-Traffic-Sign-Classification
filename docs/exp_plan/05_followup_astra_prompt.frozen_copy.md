# 致 Astra：修稿补充实验执行指令（post hoc follow-up）

- 编写日期：2026-12-04
- 编写人：Claude（实验设计与审计）
- 执行人：Astra
- 仓库根目录：`traffic_signs/`。下文所有路径都相对于它。

> **定位。** 本轮所有实验都是事后补充（post hoc follow-up / sensitivity analysis），在看过 GTSRB 测试结果之后才提出，不属于 2026-11-18 冻结的预注册协议，也不进入 H1–H7 主检验族。本文件就是本轮的冻结分析计划：训练开始前先记录它的 sha256，之后不得改动；确需改动时，另写偏离记录。

---

## 0. 硬性约束（违反任何一条就停止并报告）

1. **只读文件。** 不得修改下列文件：

   - `configs/v2/protocol_v2.yaml`
   - `docs/exp_plan/02_run_matrix.csv`
   - `v2/train.py`、`v2/data.py`、`v2/models.py`、`v2/evaluate.py`、`v2/robust.py`、`v2/efficiency.py`
   - `results_v2/aggregate/` 下所有已有的 CSV
   - `results_v2/runs/`、`results_v2/preds/`、`results_v2/robust_preds/` 下所有已有文件

   如需新代码，写成新文件 `v2/followup.py`，由它 `import` 现有函数。

2. **不调参。** 除第 2 节逐条列出的覆盖项外，超参数一律沿用冻结协议：lr 0.002，1 个 epoch warm-up 后 cosine 衰减到 0，AdamW，weight decay 1e-4，batch 64，FP32，取最后一个 epoch 的权重，不早停。

3. **先训练，后测试。** 第 2 节的 15 个 run 全部训练完成并校验 checkpoint 之后，才统一做一次 GTSRB 测试评估。每次测试访问都调用 `v2.evaluate.log_access(run_id, 'followup_eval')`，写入 `results_v2/test_access_log.csv`。

4. **种子不可替换。** run 中断时，用现有的断点续训机制恢复。如果出现 NaN 或发散，如实记录并停止该 run，不得换种子。

5. **输出位置。** 所有新输出都写到 `results_v2/followup/` 和 `logs_v2/followup/` 下，不得覆盖任何已有文件。

6. **数值格式。**

   - 指标一律保存为 0–1 的小数，与 `contrasts.csv` 一致，不做四舍五入。
   - 差值同时给出 pp 值（×100）。
   - 每个结论性数字都要能追溯到具体文件和行。

---

## 1. 开工前

1. 计算本文件的 sha256。把它与当前 git commit、`configs/v2/protocol_v2.yaml` 的 sha256（必须等于 `results_v2/PROTOCOL_FROZEN.json` 中的 `protocol_sha256`）、UTC 时间一起写入 `results_v2/followup/FOLLOWUP_PLAN_FROZEN.json`，然后提交 git。
2. 记录环境：CPU 型号、GPU 型号、驱动、CUDA、cuDNN，以及 torch、torchvision、onnx、onnxruntime 的版本。原实验环境是 AMD EPYC 7742 和 NVIDIA GeForce RTX 3090，torch 2.12.1+cu130。硬件不同时继续执行，但要在 summary 中标注。

---

## 2. 任务 1：对称训练预算与种子补齐（需 GPU 训练）

### 2.1 需要新增的 15 个 run

| exp_id | arm_id             | config_diff（base 为 `configs/v2/protocol_v2.yaml`）         | seeds                       |
| ------ | ------------------ | ------------------------------------------------------------ | --------------------------- |
| E19    | `E19_mnv3s_V100x3` | `pretrained=true;geometric=false;photometric=false;epochs=90` | 42, 2026, 3407, 1337, 9001  |
| E19    | `E19_mnv3s_V111x3` | `pretrained=true;geometric=true;photometric=true;epochs=90`  | 42, 2026, 3407, 1337, 9001  |
| E20    | `E20_mnv3s_V011x3` | `pretrained=false;geometric=true;photometric=true;epochs=90` | 314, 1618, 2718, 4242, 8086 |

- **run_id 格式**：`<arm_id>_s<seed>`，例如 `E19_mnv3s_V100x3_s42`。
- **E20 的种子**：与 E16 的扩展种子相同，这样 V011x3 和 V111（30 ep）在 10 个种子上配对。
- **为什么要新代码**：`v2/train.py` 通过 `common.run_metadata` 要求 run_id 出现在已批准的矩阵 `02_run_matrix.csv` 中，而这个矩阵不得改动。做法如下：
  1. 新建 `docs/exp_plan/06_followup_matrix.csv`，表头与 02 完全相同。`step_id` 写 `FU1.1`（E19）和 `FU1.2`（E20），`claim` 写 `FOLLOWUP`，`purpose` 写明 "post hoc follow-up"。
  2. `v2/followup.py` 在运行时把 `v2.common.MATRIX` 指向 06，然后调用 `v2.train.train(args)`，或者用子进程调用。配置一律用 `v2.matrix.resolve(row)` 解析，确保与 E3 的解析路径相同。
  3. `--max-minutes` 分段和断点续训的方式与 E3 相同。
- **完成校验**（每个 run 都要满足）：
  - `summary.json` 的 `status` 为 `SUCCEEDED`，`epochs_done` 为 90；
  - `checkpoints/final.pt` 的 sha256 等于 summary 中记录的值；
  - `config.yaml` 只在上表列出的键上与 E3 对应的 run 不同。
- **预计耗时**：E3 每个 run 约 2,276 s，15 个 run 串行约 10 GPU·h。

### 2.2 测试评估（15 个 run 全部完成后统一进行）

- 对每个 run，用 `v2.evaluate.infer` 在 `data/manifests_v2/test.csv`（12,630 张）上推理。预测保存到 `results_v2/followup/preds/<run_id>__test_clean.npz`，字段与现有 npz 相同：`sample_id`、`y_true`、`y_pred`、`prob`。
- 按 `v2/aggregate.py` 的现有规则计算 `official_full` 和 `nonoverlap`（12,622 张）两个视图的 accuracy 和 macro-F1。必须直接调用 aggregate.py 中的函数，不得另写口径。结果写入 `results_v2/followup/test_results_followup.csv`，列与 `test_results.csv` 相同。
- **口径自检**：用同一段代码重算 `E3_mnv3s_V011x3_s42` 现有预测的 macro-F1，结果必须与 `test_results.csv` 中的值一致，误差不超过 1e-12。

### 2.3 统计分析（预先指定，FU 族）

**方法**：

- 每个对比都在种子内配对，对差值做双侧单样本 t 检验，df = n − 1。
- 给出 95% t 区间、未校正 p 值、Holm 校正后的 p 值（只在 FU1–FU4 这四项内做 Holm）、逐种子差值，以及差值为正的种子数。
- 主口径是 `official_full` 的 macro-F1；accuracy 和 `nonoverlap` 视图作为补充，一并给出。

**FU 族（4 项）**：

| ID   | 定义（差值 = 前者 − 后者）                                   | 种子                                      | n    |
| ---- | ------------------------------------------------------------ | ----------------------------------------- | ---- |
| FU1  | `E19_mnv3s_V100x3` − `E3_mnv3s_V000x3`：90 epoch 等预算下预训练的作用，无增强 | 42, 2026, 3407, 1337, 9001                | 5    |
| FU2  | `E19_mnv3s_V111x3` − `E3_mnv3s_V011x3`：90 epoch 等预算下预训练的作用，两类增强都开启 | 同上                                      | 5    |
| FU3  | (FU1 的逐种子差) − (FU2 的逐种子差)：等预算下，预训练的作用是否随增强策略而变 | 同上                                      | 5    |
| FU4  | V111（30 ep）− V011x3（90 ep）。前者取 `E2_mnv3s_V111` 和 `E16_mnv3s_V111`，后者取 `E3_mnv3s_V011x3` 和 `E20_mnv3s_V011x3`，即原 `P_AB_BUDGET` 扩到 10 个种子 | 原 5 个种子加 314, 1618, 2718, 4242, 8086 | 10   |

**描述性对比**（不做 Holm，只报告未校正区间）：

- D1：`E19_mnv3s_V100x3` − `E2_mnv3s_V100`，即预训练模型多训 60 个 epoch 的变化（n = 5）。
- D2：`E19_mnv3s_V111x3` − `E2_mnv3s_V111`（n = 5）。
- D3：FU4 只取原 5 个种子的结果，用于和原 `P_AB_BUDGET`（+0.295 pp，[−0.524, 1.114]）核对，两者应当完全一致。

**训练拟合**：对每个新 run，从 `metrics.jsonl` 读出第 72 和第 90 个 epoch 的 `train_acc` 与 `val_macro_f1`，再按 arm 汇总均值。

**输出**：`results_v2/followup/contrasts_followup.csv`，列与 `contrasts.csv` 相同，并增加 `family=followup` 和 `n_positive` 两列。

---

## 3. 任务 2：TSRD 去重评估（不训练，也不推理）

- **数据来源**：现有预测文件 `results_v2/preds/E17_tsrd_{mnv3s_V100,mnv3s_V111,resnet18_V111}_s{42,2026,3407,1337,9001}__test_clean.npz`，含 `sample_id` 和 `prob`。不需要 checkpoint，也不需要重新推理。
- **去重子集**：`data/manifests_v2/tsrd_test.csv` 中有 224 张图像的 `sha256` 出现在 `tsrd_train.csv` 中。去掉它们，剩下 1,770 张，构成 `dedup` 视图。去重标准只看字节完全相同。另外报告 dedup 视图中出现的类别数。
- **口径自检**：先在 `official_full`（1,994 张）上，用 aggregate.py 对 TSRD 的现有 macro-F1 口径（与 labels 参数的处理方式一致）复现 `summary_by_arm.csv` 中 E17 三个 arm 的均值，即 75.906、83.511、93.538。复现不了就停止并报告。dedup 视图使用同一口径。
- **需要报告的结果**：
  - 每个 arm 在两个视图上的 accuracy 和 macro-F1，给出 mean ± SD（n = 5）。
  - 配对差值（描述性、事后、未校正）：
    - T1：`mnv3s_V111` − `mnv3s_V100`
    - T2：`resnet18_V111` − `mnv3s_V111`
  - 上面两项在 full、dedup 两个视图上都要算，并给出每个 arm 的 full − dedup 偏差。
  - 那 224 张重复图像本身的 accuracy，按 arm 给出均值。
- **输出**：`results_v2/followup/tsrd_dedup.csv`，以及重复图像清单 `results_v2/followup/tsrd_dup_ids.txt`。

---

## 4. 任务 3：推理运行时消融（不训练，需 GPU）

**执行时机**：任务 1 的训练全部结束后，GPU 空闲时再做。持有 `logs_v2/gpu_train.lock`，不得与训练并行。

**模型**：

- 骨干：`mobilenet_v3_small`、`shufflenet_v2_x1_0`、`mobilenet_v2`、`efficientnet_b0`、`resnet18`。
- 与 `v2/efficiency.py` 相同：`build_model(arch, False, 43)` 加 `.eval()`，输入 128×128，batch 1。延迟与权重数值无关，所以不加载训练好的 checkpoint。

**计时方式**：完全复用 `v2.efficiency.latency`，即 100 次 warm-up，然后测 5 个 block，每个 block 300 次前向，取 block 均值的中位数，同时给出 IQR。

- GPU 每次计时前后都要 `synchronize`。
- ONNX Runtime 用 `run()` 计时，输入预先放在对应设备上。CUDA EP 用 IO binding，避免把 H2D 拷贝计入。
- CPU 计时前设置 `OMP_NUM_THREADS=1`、`torch.set_num_threads(1)`；ONNX Runtime 设置 `intra_op_num_threads=1`、`inter_op_num_threads=1`。

**需要测量的运行时**（同一次会话内全部测完，eager 基线也要重新测）：

| 设备 | 变体                                                         |
| ---- | ------------------------------------------------------------ |
| GPU  | `eager_fp32`（重测基线）                                     |
| GPU  | `eager_fp16`（`model.half()`，输入也转为 half）              |
| GPU  | `compile_fp32`：`torch.compile(mode="reduce-overhead")`，使用 CUDA graphs |
| GPU  | `compile_fp32_default`：`torch.compile()`，默认模式          |
| GPU  | `ort_cuda_fp32`：导出 ONNX（opset 17，静态 shape 1×3×128×128），用 CUDAExecutionProvider |
| GPU  | `ort_trt_fp16`：只在 TensorrtExecutionProvider 可用时测；不可用时记录 unavailable，不要另装 |
| CPU  | `eager_fp32`（重测基线）                                     |
| CPU  | `ort_cpu_fp32`：CPUExecutionProvider，`graph_optimization_level=ORT_ENABLE_ALL` |
| CPU  | `compile_fp32`：`torch.compile()`（inductor CPU）。失败时记录错误后跳过 |

**其他要求**：

- **编译开销**：`torch.compile` 的首次编译不计入延迟；在 100 次 warm-up 之前先单独调用 3 次，并另外记录编译耗时（s）。
- **数值一致性**：每个变体都用固定的随机输入（`torch.manual_seed(0)`，形状 1×3×128×128）与 `eager_fp32` 对比，记录 logits 的最大绝对差和 top-1 是否一致。
- **吞吐**：对 GPU 的 `eager_fp32`、`compile_fp32` 和 `ort_cuda_fp32`，另外按 `v2.efficiency.throughput` 测 batch 256 吞吐（images/s）。
- **稳定性**：整套测量重复 3 轮，每轮在新进程中进行，变体顺序随机，并记录打乱用的种子。报告 3 轮中位数的中位数和极差。
- **CPU 基线核对**：把重测的 `eager_fp32` CPU 中位数与 `efficiency.csv` 中 128 输入 M000 的旧值比较，记录比值。

**输出**：`results_v2/followup/runtime_latency.csv`，列为 arch、device、variant、round、median_ms、iqr_ms、ips_b256、compile_s、max_abs_logit_diff、top1_agree、cpu_model、gpu_model、versions、measured_at_utc。不得写入 `efficiency.csv`。

---

## 5. 任务 4：定性可视化素材导出（不训练，也不推理）

所有素材都由现有图像和已保存的预测生成。挑选规则在下文预先固定，不得人工挑图。所有文件写入 `results_v2/followup/qualitative/`。

### 4a 退化阶梯

1. **选图规则**：
   - 在 `data/manifests_v2/test.csv` 中取类别 14（Stop）的全部测试图像。
   - 保留在 clean 条件下被 10 个 V111 run（`E2_mnv3s_V111` 加 `E16_mnv3s_V111`）全部判对的图像。
   - 在其中选原始像素面积最接近这些图像面积中位数的一张；并列时取 `sample_id` 最小的。
2. **生成图像**：用 `v2.robust.CorruptDataset` 中完全相同的 `corrupt()` 和种子推导（`sha256(sample_id|condition)`）生成 clean 和 17 个条件实例。每个实例导出两张 PNG：
   - 原始分辨率的扰动图；
   - 模型实际输入的 128×128 图，即 resize 之后、归一化之前的图像。
3. **预测信息**：对每个条件，从 `results_v2/robust_preds/<run_id>__<condition>.npz`（clean 条件用 `results_v2/preds`）读出这张图在 10 个 V100 run 和 10 个 V111 run 中的结果，记录：
   - 判对的种子数；
   - 真实类别概率的均值；
   - 最大误判类别及其平均概率。
4. **输出**：`degradation_ladder.csv`，以及按 `<condition>_{orig,128}.png` 命名的图像文件。

### 4b 高频误判样本

1. **数据来源**：`E2_mnv3s_V111` 的 5 个种子在 clean 测试集上的预测 npz。

2. **候选样本**：对每个误判方向 3→5、22→25、11→30，候选集是真实类别为 t、且至少被 1 个种子预测为 p 的图像。

3. **排序规则**：

   1. 预测为 p 的种子数，从多到少；
   2. 5 个种子对 p 的平均概率，从高到低；
   3. `sample_id`。

   取前 3 张。

4. **对照样本**：每个误判方向再选一张类别 p 的参照图。条件是被 5 个种子全部判对；取真实类别平均概率最高的一张，并列时取 `sample_id` 最小的。

5. **每张图需要导出**：

   - 原图 PNG 和 128×128 PNG；
   - `sample_id`；
   - 真实标签；
   - 每个种子的预测；
   - 按 5 个种子平均概率排序的 top-2 类别及其概率；
   - 原始尺寸。

6. **输出**：`misclassified.csv` 和相应的图像文件。

### 4c 最差类别的类级 F1

- 从 `results_v2/aggregate/per_class.csv`（`official_full` 视图）计算 V100 与 V111 在全部 43 个类别上的 F1 均值 ± SD，分两种口径：
  - 5 个种子：只用 E2；
  - 10 个种子：E2 加 E16。
- 单独列出类别 22、27、42 以及它们的 support。
- 只做描述性统计，不做检验。
- **输出**：`per_class_f1_V100_V111.csv`。

---

## 6. 交付物

### 6.1 `results_v2/followup/revision_results_summary.json`

结构如下：

```json
{
  "meta": {"plan_sha256": "...", "git_commit": "...", "protocol_sha256": "...", "started_at_utc": "...", "finished_at_utc": "...",
           "hardware": {"cpu": "...", "gpu": "...", "driver": "...", "cuda": "...", "cudnn": "..."},
           "versions": {"torch": "...", "torchvision": "...", "onnx": "...", "onnxruntime": "..."},
           "label": "post hoc follow-up; not part of the 2026-11-18 preregistered protocol"},
  "task1": {"runs": [{"run_id": "...", "status": "...", "epochs_done": 90, "final_ckpt_sha256": "...", "train_seconds": 0,
                       "train_acc_ep72": 0, "train_acc_ep90": 0, "val_macro_f1_ep72": 0, "val_macro_f1_ep90": 0,
                       "test": {"official_full": {"accuracy": 0, "macro_f1": 0}, "nonoverlap": {"accuracy": 0, "macro_f1": 0}}}],
            "arm_summary": [{"arm_id": "...", "n": 5, "macro_f1_mean": 0, "macro_f1_sd": 0, "accuracy_mean": 0, "accuracy_sd": 0}],
            "contrasts": [{"id": "FU1", "definition": "...", "family": "followup", "view": "official_full", "metric": "macro_f1",
                           "n": 5, "seeds": [], "diffs": [], "mean_diff": 0, "sd": 0, "ci_low": 0, "ci_high": 0,
                           "p_unadjusted": 0, "p_holm_followup": 0, "n_positive": 0}],
            "descriptive": [], "check_D3_matches_P_AB_BUDGET": true, "metric_selfcheck_passed": true},
  "task2": {"n_full": 1994, "n_dedup": 1770, "n_dup": 224, "n_classes_dedup": 0, "selfcheck_reproduced_E17": true,
            "arms": [], "paired": [], "dup_subset_accuracy": []},
  "task3": {"rows_file": "results_v2/followup/runtime_latency.csv", "summary": [], "unavailable_variants": [], "baseline_ratio_vs_efficiency_csv": []},
  "task4": {"ladder_sample_id": "...", "files": [], "misclassified": [], "per_class_file": "..."},
  "deviations": [],
  "logs": {"train": [], "eval": [], "runtime": [], "qualitative": []}
}
```

### 6.2 其他交付

- **日志**：`logs_v2/followup/` 下按任务分别存放 stdout 和 stderr。

- **报告**：`results_v2/followup/FOLLOWUP_REPORT.md`，用中文写，不超过 2 页，内容包括：

  - 每个任务实际执行了什么；
  - 与本文件的偏离及原因；
  - 关键数字表，所有数字都直接取自上面的 CSV 和 JSON。

  报告不得写任何解释性结论或论文措辞。

- **git**：分任务提交，commit message 前缀为 `followup:`。

---

## 7. 不做的事

- 不对新 run 做扰动评估（H7 类评估）。
- 不训练其他新 arm，也不调整学习率。
- 不改动任何已有的汇总表。
- 任务 2 和任务 4 不访问模型权重。任务 4 的 4a 与 4b 只读取已有的预测文件，不产生新的测试访问。