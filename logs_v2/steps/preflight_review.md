# 开工前方案审阅

- 记录时间（UTC）：2026-11-17T19:12:41Z。
- 起始时间：未单独记录，不能补称为已精确计时。
- 状态：等待方案歧义裁定；S0.1 尚未启动，任何决策门均未判定。
- 本记录不是 G0 失败报告。尚未进行环境、数据或 checkpoint 哈希验收。
- 未启动训练、推理、测试集评估，未改动 v1 文件或预注册文件。

## 已完成阅读

严格按以下顺序读完全部内容，没有仅抽样读取矩阵：

1. `docs/exp_plan/01_experiment_plan.md`：539 行。
2. `docs/exp_plan/04_risk_and_gates.md`：124 行。
3. `docs/exp_plan/02_run_matrix.csv`：295 行，含表头；UTF-8 BOM。
4. `docs/exp_plan/03_result_schema.md`：231 行。
5. `docs/exp_plan/00_diagnosis.md`：259 行。

## 只读核对结果

- 工作目录确为 `/root/experiments/traffic_signs`。
- `/AGENTS.md`、`/root/AGENTS.md`、`/root/experiments/AGENTS.md`、项目根目录 `AGENTS.md` 均未发现；`docs/` 下未发现 `AGENTS.md`。
- `git status --short --branch` 返回 `fatal: not a git repository (or any of the parent directories): .git`，与诊断文件一致。
- `v2/`、`logs_v2/` 在本次记录创建前不存在。
- 标准库 `csv.DictReader(..., encoding="utf-8-sig")` 核对矩阵：294 条记录，无重复 run_id。
- P0：105 条记录，其中训练 100，预算合计 29.10 GPU-h。
- P1：136 条记录，其中训练 133，预算合计 33.43 GPU-h。
- P2：53 条记录，均为训练，预算合计 8.51 GPU-h。
- 上述数量和四舍五入后的预算与方案一致。
- E13 和 E17 合计 40 个训练行均没有显式覆盖 `train_manifest`。
- 只读检查 `scripts/train.py`：CLI 没有 `--max-minutes`，`run()` 没有加载已有 checkpoint 续训的分支；训练只建立 train/val Dataset，没有发现 test 推理调用。未执行该脚本。
- 未验证 GPU、软件版本、数据数量、资产哈希、磁盘空间、平台 780 秒时限、模型抽头或外部数据下载地址；不能据本次阅读宣称这些检查通过。

## 待裁定事项

### F01：测试集访问边界与具体步骤冲突

- 主文件 R4（第 17 行）及用户约束：只允许在 S8.1、S15.1 通过 `v2.evaluate` 访问 test。
- S1.3（第 216 行）要求在此前调用 `v2.evaluate --verify-v1` 和 `v2.robust --verify-v1`，以旧 test 指标做一致性校验。
- S8.2（第 228 行）要求 `v2.robust` 对 test 做 17 条件推理；S9.2 的失败案例和 Grad-CAM 也需要原图访问。
- S16–S19（第 253–257 行）还规定了两个许可时点之外的 P2 test 评估。
- 结果规格第 178 行将 figures 输入限定为 aggregate、metrics、npz 和 checkpoint，未列入定性图片所需的原图。
- 需要明确允许的例外、阶段及访问日志要求；当前不能自行放行这些操作。

### F02：S0.3 不具备统一训练时限与续训接口

- 用户要求时限实测后所有训练通过带 `--max-minutes` 的驱动执行。
- S0.3（主文件第 212 行）指定直接运行只读的 v1 `scripts/train.py`，该脚本无时限或续训参数。
- v2 驱动计划到 S1.1 才实现，晚于 S0.3。
- 需要确定 S0.3 是否有明确例外或另行指定执行方式；不能修改 v1 脚本来消除冲突。

### F03：G0 自动判定存在实现顺序缺口

- 风险文件第 4 行要求所有门由 `v2.select` 判定。
- G0 位于 S0.1/S0.3，而 `v2.select` 到 S1.1 才实现；该实现又依赖 S0.4。
- 风险文件第 14 行要求 G0 通过后才继续 S0.4；主文件步骤表则只给 S0.4 列 S0.2 为前置。
- A.1 的 select stage 枚举也未包含 G0、G7、G8。
- 需要指定这些门的实现入口与依赖顺序。

### F04：G3 扩 seed 与配对检验及 arm 汇总不兼容

- G3 触发后只有 V100/V101/V110/V111 扩为 10 seeds，并要求其后一律按 n=10 分析。
- H1/H2 的另一臂 V000/V000x3 保持 5 seeds；P1 模块和增强分解也与这些扩展臂形成不等 seed 集合。
- 结果规格第 168 行要求配对双方 seed 集合完全相同，否则报错；不能自行取交集或增加其他臂的 seed。
- E16 的 arm_id 按第 42 行命名规则与 E2 不同，但没有规定如何合并到 n=10 的汇总及表图。
- 主文件 §2.4 将扩展 seeds 限定为 G3 触发时使用，S18.1 又允许未触发时作为 P2 运行。
- 需要明确不同对比使用的 seed 集合、E2/E16 合并规则及未触发时是否允许 E16。

### F05：选择规则尚不能保证唯一结果

- 主文件第 76 行：S1 的“前两名差距 <0.10 pp，优先 cosine，再优先较小 lr”未明确只在前两名中执行还是对最高值容差带内全部候选执行。
- 第 240 行：module_final 在距最高值 <0.10 pp 的候选中选择组件最少者，但未指定多个候选组件数相同时的后续规则。
- G3 的“合并 SD”没有给出计算公式；未明确按臂内方差合并还是直接对 20 个观测值求标准差。
- 需要补充确定性定义；执行者不能自行采用矩阵顺序、额外排序或统计公式。

### F06：跨数据集配置缺少清单解析规则

- `protocol_v2.yaml` 结构沿用 base，其中三条 manifest 路径均指向 GTSRB。
- E13（矩阵第 215–239 行）只覆盖 dataset、类数、模型等，不覆盖三条清单路径，也不设置 `val_manifest=null`。
- 附录 E 却要求使用 BelgiumTSC train/test 清单且不划 val。
- A.2 只规定基础配置加显式覆盖，没有规定 dataset 自动切换清单；E17 同样缺少路径覆盖。
- 需要确定以何种预注册规则解析路径，不能默默替换或直接继承错误数据路径。

### F07：G5 输入权限不足以执行规定检查

- A.8（主文件第 448 行）规定 g5 只读 `test_results.csv`。
- 风险文件第 19 行明确 G5 输入还包括 `runs.csv`；检查 c 需要 val 指标，检查 d 需要 E5 最后 epoch val Accuracy。
- `test_results.csv` 没有这些字段。
- 需要明确 g5 允许读取的输入集合。

### F08：aggregate 完整性规则会拒绝正常的 E5

- 结果规格第 159 行要求每个 SUCCEEDED 正式 run 都有 test 行。
- E5 是矩阵中的正式 E5 run，run_id 也不是 pilot 前缀，但 S8.1 只评 E2/E3/E4（及可能的 E16）。
- E5 的验收仅使用 val，不在任一 test 评估命令中。
- 按当前字面规则，完成 E5 后正常执行 S8.1 的 aggregate 会报缺失 test。
- 需要明确完整性检查的适用实验集合；不能擅自给 sanity run 追加 test 评估。

### F09：pilot 发散的状态与验收规则冲突

- 风险 K8（第 106 行）要求非有限 loss 以 `FAILED_DIVERGED` 结束，pilot 候选剔除后继续。
- S2.1 要求 8 个 run 全部 SUCCEEDED，并规定失败重试一次后仍失败则 STOP。
- 结果规格第 62、143 行的 summary/registry 状态枚举均未包含 `FAILED_DIVERGED`。
- 需要明确发散异常的规则优先级、状态表示与相应验收条件。

### F10：要求的效率产物没有对应测量步骤

- 结果规格 T7（第 197 行）需要 8 个模块组合的 GFLOPs。
- F9（第 216 行）需要各输入分辨率的 GFLOPs，以及低步幅 stem 的位置。
- S8.3 仅测 5 个默认 arch；S15.1 仅追加 `@MODULE_FINAL`，A.7 输入固定 128，CLI 未定义分辨率参数。
- 没有覆盖全部模块组合和 96/160/224 分辨率的测量步骤，需要补足具体执行规格。

### F11：MODULE_FINAL=M000 的后续路径未定义

- S10.3 允许 M000 入选，风险文件也明确考虑该结果。
- M000 复用 E2 V111，没有 E9 M000 run。
- S15.1 固定使用 `v2.robust --exp E9 --variants @MODULE_FINAL`，此时在 E9 中没有匹配 run。
- 需要规定结果复用/别名及相同配置对比的输出处理，避免自行补跑或静默遗漏。

### F12：新增内容允许目录与个别步骤不一致

- R6 和用户约束将所有新增内容限定到六个 v2 目录。
- S0.2 明确要求创建根目录 `.gitignore` 和 Git 元数据；风险文件 §6 要求变更登记到 `docs/exp_plan/CHANGELOG.md`。
- 附录 E 还要求把下载数据存到 `/root/rivermind-data/btsc/`。
- 这些具体步骤需要明确列为目录约束例外；本次只写入获准的 `logs_v2/`。

## 命令及环境限制

实际执行了 `pwd`、父目录 AGENTS.md 存在性及内容检查、`wc -l -c`、顺序分段 `sed -n` 阅读五文件、只读 `scripts/train.py` 阅读、`git status --short --branch`、`find`、标准库 CSV 核对、`grep -nE` 定位条款及 `date -u`。

- 首次沙箱命令失败：`bwrap: No permissions to create new namespace, likely because the kernel does not allow non-privileged user namespaces.` 随后通过工具的 require_escalated 机制执行获准命令。
- `rg` 不可用：`/bin/bash: line 1: rg: command not found`；后续使用 `find`、`grep` 和 `sed`。
- 当前尚无 Git 仓库，本次没有代码改动或 commit；没有提前执行 S0.2。

## 下一步

按用户“规格有歧义时停止并询问”和 R10 暂停实验执行。由用户或方案设计者裁定以上条款后，按获准版本从 S0.1 开始。未将任何实验步骤标为完成，也未将尚未运行的门写成 PASS 或 STOP。
