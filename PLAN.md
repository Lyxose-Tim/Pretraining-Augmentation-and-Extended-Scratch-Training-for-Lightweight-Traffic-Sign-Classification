# GTSRB 交通标志识别：项目计划与事实台账

## 0. 接手入口与证据规则

- 工程根目录：`/root/experiments/traffic_signs`。
- 项目状态：`PARTIAL`；Phase 1：`DONE`（依据交付报告；接手时核验本地24组产物）。
- 当前阶段：Phase 2，免重训分析、鲁棒性推理与解释性分析；当前仍为PARTIAL。
- 下一任务：T2.0 资产索引与分析配置冻结，然后T2.1干净集统计及T2.2a亮度0.6推理。
- 本文件初始化依据：用户提供的Phase 1截图、Project Plan & Ledger.md；不是对云端磁盘的实时审计。
- 更新时刻：由云端更新器写入真实UTC时间；初始化版本尚未填入。
- 最近成功任务、当前任务、剩余任务、恢复命令：由每次微批次提交更新。
- 证据状态与任务状态分开保存：`reported / verified / conflict / unknown`；当前Phase 1为`reported`，云端核验后转`verified`。

本文件是跨会话接手的唯一项目入口；数值事实来自原始运行及CSV，任务状态来自持久队列。禁止手工维护三个相互独立的真相源。更新器从原始产物生成CSV、队列状态和本文件的摘要；发现冲突先标记，不用文字报告覆盖原始证据。

## 1. Metadata

| 项目 | 当前值/取证规则 |
|---|---|
| 任务 | GTSRB 43类单图分类，迁移学习×几何增强×光度增强 |
| 主模型 | MobileNetV3-Small；不修改原网络SE等结构 |
| GPU | 单卡RTX 3090，24 GB；每次环境变化重新记录 |
| 依赖 | 已报告PyTorch 2.12.1+cu130；Python/torchvision/CUDA驱动实际版本从environment.json读取，不猜测 |
| CPU/内存 | 历史配置20 vCPU、100 GB RAM；接手核对实际分配 |
| 数据规模 | train=32609，val=6600，official test=12630 |
| 训练种子 | [42,2026,3407]；划分种子42 |
| 数据清单哈希 | test=54491bfcf664678091a087da25539737907bad2367ceb277d9b2cd66ea4186e8；train=ff2d653332f954e2879c418188b4079385a111fd331a0cd395d184684a4bd5db；val=a89d185f06eb6160cc8a049c916414509f57a709d5a7e823958772e6cd251dea |
| 代码/依赖指纹 | UNKNOWN：接手记录commit、相关diff、锁定依赖与训练语义版本 |
| 白名单 | results/overlap_allowlist.json；SHA256=bcaab3b02c98f86f507fe9da88f722b6c5d3e2df942351df44053cc33adc3f47 |
| 已知重叠 | 8个不同原始文件SHA256、8个匹配对、8个独立测试样本，全部类别14；来源尚未独立核验为官方固有问题 |
| 其他审计 | 已报告val-test精确重复0；train-val轨迹交叉0 |
| 评估视图 | test_official_full：12630；test_nonoverlap_sensitivity：12622（本地核验） |
| 已有主CSV | results/aggregate/test_results_extended.csv |
| 已有预测 | results/aggregate/predictions/；逐运行具体文件用索引记录 |
| 执行约束 | 前台同步微批次；禁止后台daemon/nohup/&/disown |

冻结训练协议默认：RGB 128×128、ImageNet归一化、AdamW lr=3e-4、weight decay=1e-4、batch=64、最多15轮、patience=3、验证Macro-F1选模。以上必须与真实运行配置核对；旧运行缺失项保留unknown，不追填虚构历史配置。纯调度脚本变化不使旧实验自动失效。

## 2. Executive Summary：Phase 1描述性结论

本节是可追溯的版本化摘要，不是不可更正的结论。报告三种子均值与样本标准差；未完成显著性检验，不能使用“统计显著”“全局最优”“每个种子均最好”。

| 变体 | P预训练 | A几何 | B光度 | 官方测试Macro-F1均值% | SD（百分点） | 证据 |
|---|---|---|---|---:|---:|---|
| V000 | 关 | 关 | 关 | 84.854682 | 3.932402 | 报告值 |
| V001 | 关 | 关 | 开 | 87.530931 | 1.534488 | 已报告运行完成 |
| V010 | 关 | 开 | 关 | 86.506432 | 5.568729 | 已报告运行完成 |
| V011 | 关 | 开 | 开 | 88.497544 | 4.180895 | 已报告运行完成 |
| V100 | 开 | 关 | 关 | 95.173005 | 1.359335 | 报告值 |
| V101 | 开 | 关 | 开 | 93.979294 | 1.859350 | 报告值 |
| V110 | 开 | 开 | 关 | 96.015294 | 1.016832 | 报告值 |
| V111 | 开 | 开 | 开 | 96.347874 | 0.661663 | 报告值 |

五项核心发现：
1. 本协议下预训练贡献最大：V100−V000约+10.32 pp；仅支持当前结构和协议的结论。
2. V111在已比较配置中报告了最高均值与最低种子SD；须由全8变体CSV确认排序。其均值不等于全局最优。
3. A在预训练条件下平均有益，报告约+0.84 pp；B单独加入约−1.19 pp。在已有A时增加B约+0.33 pp。+0.33 pp是条件增益，不是因子交互效应。
4. V111并非逐种子必胜：seed=42/2026/3407报告Macro-F1约95.64/96.45/96.95%；V110在seed=3407高于V111。不能仅凭3种子SD推广为普遍稳定性。
5. 精确重复敏感性分析报告排名不变、Macro-F1变化约1e-5～1e-4（0～1指标尺度，即约0.001～0.01 pp）。精确最大差值须由CSV计算；不能写成已证明严格小于1e-4，也不能据此排除近重复或轨迹相关性。

固定P=1的交互定义：
`I_AB = M111 - M110 - M101 + M100`。
用已舍入均值计算约+1.52 pp；正式值从未舍入逐种子指标配对计算，CI尚未完成。A的+0.84与舍入均值相减约+0.85并不必然矛盾，所有正式差值以原始精度为准。

## 3. Task Registry

状态只用：DONE / IN_PROGRESS / PENDING / BLOCKED。表为模块级看板；每个variant×seed×condition子任务写入results/schedule/task_registry.json并关联同一ID前缀。输出路径为计划路径，DONE前必须核验实际文件。

| ID | 模块/配置 | 依赖 | 状态 | 产物路径 | 关键指标/验收 |
|---|---|---|---|---|---|
| T1.000 | AB-1 V000×3种子 | 原协议 | DONE | results/aggregate/test_results_extended.csv | 双视图；84.85%均值，待磁盘复核 |
| T1.001 | AB-1 V001×3 | 原协议 | DONE | 同上 | 从CSV提取 |
| T1.010 | AB-1 V010×3 | 原协议 | DONE | 同上 | 从CSV提取 |
| T1.011 | AB-1 V011×3 | 原协议 | DONE | 同上 | 从CSV提取 |
| T1.100 | AB-1 V100×3 | 原协议 | DONE | 同上 | 95.17±1.36% |
| T1.101 | AB-1 V101×3 | 原协议 | DONE | 同上 | 93.98±1.86% |
| T1.110 | AB-1 V110×3 | 原协议 | DONE | 同上 | 96.02±1.02% |
| T1.111 | AB-1 V111×3 | 原协议 | DONE | 同上 | 96.35±0.66% |
| T2.0 | 24组资产索引、哈希、分析计划冻结 | T1全部 | PENDING | results/aggregate/asset_index.csv; configs/phase2_analysis.yaml | 不重训；预测可追溯 |
| T2.1 | 干净集4项主要对比，Bootstrap 2000、置换10000；交互为探索性 | T2.0 | PENDING | results/aggregate/contrasts_clean.csv | 配对差值、CI、原始p |
| T2.2a | V100/V111×3种子，brightness=0.6 | T2.0 | PENDING | results/aggregate/robustness_results.csv | 第5项主要对比所需预测 |
| T2.1b | 亮度对比及五项Holm合并 | T2.1,T2.2a | PENDING | results/aggregate/contrasts.csv | 同一5项家族，不分批校正 |
| T2.2b | RG-1至少V100/V110/V101/V111×3种子×全部扰动 | T2.0 | PENDING | results/aggregate/robustness_results.csv | F1、Accuracy、下降幅度 |
| T2.3 | 同图成功/失败、Grad-CAM、16×16 stride8遮挡；seed42 | T2.0,T2.2a | PENDING | results/figures/qualitative/; results/aggregate/case_index.csv | 同层同目标类、固定抽样 |
| T2.4 | MobileNetV3-Small CPU FP32 batch1延迟 | T2.0 | PENDING | results/aggregate/latency.csv | 单线程；warmup100/timing300×3 |
| T2.5 | Phase 2论文表图、检查与汇总 | T2.1b,T2.2b,T2.3,T2.4 | PENDING | results/tables/; results/figures/; results/reports/phase2_validation.json | PDF/300DPI PNG/源数据 |
| T3.1 | AB-2 R1旋转/R2平移/R4亮度/R5对比度，各3种子 | T2.0 | PENDING | results/runs/; results/aggregate/mechanism.csv | 12次新训练；复用R0/R3/R6/R7 |
| T3.2 | AB-3 T0无增强/T2 A+B，仅训练既定classifier；冻结backbone和BN | T2.0 | PENDING | results/aggregate/frozen_backbone.csv | 6次；不是默认从GTSRB微调权重初始化 |
| T3.3 | R8：P+A+模糊(p=.5,k5,sigma .1～1)，替换B | T2.2b | PENDING | results/aggregate/blur_training.csv | 3次；对比干净/亮度/模糊 |
| T4.1 | MB-1 CNN随机，ResNet18/MobileNetV2/EfficientNet-B0预训练；各无增强/A+B×3 | T2.0 | PENDING | results/aggregate/main_benchmark.csv | 24次；主模型复用。不能据此证明跨架构预训练独立贡献 |
| T4.2 | PS-1 lr[1e-4,3e-4,1e-3],g[0,.5,1,1.5],b[0,.1,.2,.3]单因素 | T2.0 | PENDING | results/aggregate/sensitivity.csv | 去重后通常18次；验证集选参 |
| T4.2x | 可选g[.5,1,1.5]×b[.1,.2,.3]交互网格×3 | T4.2 | PENDING | results/aggregate/sensitivity_grid.csv | 可选；复用5点，通常新增4点×3=12次 |
| T4.3 | MB-2：预定验证触发，双方统一max45/patience7 | 相关训练验证日志 | PENDING | results/aggregate/budget_review.csv | 条件性；无触发可记DONE(no_trigger及证据) |
| T4.4 | BelgiumTSC公共语义映射，V100/V111×3直接推理 | T2.0,可靠映射/数据 | PENDING | data/mappings/; results/aggregate/transfer.csv | 43类argmax；目标不微调；无可靠映射则BLOCKED |

AB-3使用原始ImageNet预训练初始化。若classifier包含隐藏层，则称“冻结骨干分类头训练”，不能误称严格线性探测。严格线性头需另建变体。

## 4. Phased Roadmap与算力预算

- Phase 2：免重训，不等于零显存。已有预测的统计使用CPU；RG-1使用GPU推理；Grad-CAM需要梯度、低批量GPU或CPU；CPU延迟在无其他CPU重负载时执行。
- Phase 2顺序：T2.0 → T2.1 → T2.2a → T2.1b → T2.4 → T2.2b → T2.3 → T2.5。可在无资源争用时提前执行独立项，但默认串行前台。
- Phase 3：共21次新训练。先R4/R5定位光度成分，再R1/R2、冻结与R8；报告选择全部种子，不能只补表现最好的点。
- Phase 4：基础24次跨模型＋18次单因素扫描=42次新训练；可选交互网格及MB-2另计。BelgiumTSC直接迁移免重训，归在Phase 4是语义映射依赖而非重算力；映射整理可提前。
- 预算基线：已报告MobileNetV3单次15轮约380.9秒；不外推到其他模型、推理或CPU统计。每模块首个真实任务测时后更新保守ETA。
- MB-2触发必须依据冻结规则及验证日志，不能因测试排名决定延长训练。现有模型可先做预算问题筛查，正式长预算任务放Phase 4。

## 5. Execution Protocol

1. 仅前台同步微批次。默认每次工具调用1个任务/分片，软预算10分钟，调用内总目标不超过12分钟且受真实平台上限约束；预留保存时间。不能保证固定计算一定在12分钟完成，超预算安全分片续跑。
2. 禁用后台daemon/nohup/&/disown；禁止单次调用执行跨数小时无限循环。由智能体在当前会话内连续发起独立前台调用。
3. 先核对现有入口及--help，增量修改。已完成24组不重训、不覆盖；缺预测只补评估。
4. 数据白名单精确匹配，禁止全局忽略泄漏。原测试集完整保留，补充视图只过滤评估索引。
5. 实际进程锁与PID/start_time核验；不因锁文件存在而认为锁活跃，不unlink活跃锁。中断项核验后恢复，不批量改DONE或READY。
6. 配置、数据、checkpoint和评估代码指纹决定复用。纯文档变更不触发重算；训练协议变更必须新protocol_id。
7. 每片完成：写原子产物 → 校验 → 合并CSV → 更新任务状态 → 生成PLAN摘要。使用锁和generation_id，产物manifest为提交依据；中断后可重放，不能伪称多文件replace天然原子。
8. 每次CSV提交同步刷新：results/aggregate/task_status.csv、results/schedule/task_registry.json、PLAN.md、RESULTS.md、EXECUTION_REPORT.md、对应LaTeX表格及figure_manifest.json（受影响图标记stale，随后重绘，不能作为最新图交付）。
9. 子任务失败保存Traceback、资源快照和恢复点，转PENDING(retry≤1)或BLOCKED；继续独立项。没有READY不等于全部DONE。
10. DONE条件：配置匹配、依赖完成、必需样本/种子齐全、指标可复算、路径存在且哈希可核验；模块DONE要求所有必需子项通过验收。
11. Phase 2默认只执行分析任务，不启动Phase 3/4训练。总体仍PARTIAL，不能以Phase 2完成替代完整研究完成。
12. 已查看Phase 1测试结果；新增机制分析为后续探索性分析，不追称预注册。检验家族的冻结时间和依据须记录。

## 6. 统计、扰动与可视化固定规则

- 主指标Macro-F1；类别固定43；内部0～1，输出百分数；差值pp=100×内部差。
- 主要检验家族5项：clean V100−V000、V111−V100、V111−V101、V111−V110；brightness .6 V111−V100。全部产生原始p后共同Holm校正，α=.05。补充非重叠视图独立标为敏感性分析，不挑显著视图。
- Bootstrap 2000次，统计量为3个种子指标配对差的均值。可靠轨迹信息则按轨迹抽样；无可靠测试轨迹则按类别分层图片抽样并披露限制，不从测试文件名臆造轨迹。所有模型、种子、条件绑定同一抽样索引；不是种子×图片的独立样本。
- 配对置换10000次：同一交换单元的掩码在三个训练种子间共享；交换预测后重新计算统计量；双侧加1修正。逐种子SD与测试重采样CI分开报告。交互及其他比较标为探索性；CI并非自动同时置信区间。
- 重采样按统计种子+全局replicate_id生成，分片重启不改变抽样。保存分片范围及hash，防止重复计数。
- RG-1：brightness/contrast [.6,.8,1.2,1.4]；blur sigma[.5,1,1.5],k5；noise std[.01,.03,.05]、5个固定噪声种子。统一[0,1]像素域与处理顺序。共26个扰动实例/训练运行，不含clean。12个必需训练运行对应312个评估实例；全24个对应624个。重复条件复用。
- 噪声由sample_id、扰动类型/强度、扰动seed确定；同图不同模型共享，5份噪声不能当5倍独立测试样本。先分别计算每份指标，再明确报告平均规则。
- Grad-CAM：固定seed42、V100/V111、同层同真实类别；四类结果样本固定抽取且含退步案例。遮挡16×16、stride8、均值填充，记录目标logit变化。热图不是因果证明。
- CPU延迟：FP32，batch1，单线程，eval/inference_mode；warmup100、timing300、3轮；只计预加载输入的前向。共享结构无需24个checkpoint都测；代表性权重与测量顺序入配置。未来新架构再补测。
- 图输出PDF和300DPI PNG及源数据。均值±SD、CI分别标注；早停后不填充；缺种子不伪造误差带。

## 7. 会话交接与Decision Log

每次结束填写：
- 最近提交generation_id / UTC更新时间：待云端填。
- 本次完成任务与证据：待填。
- 当前IN_PROGRESS及恢复分片：待填。
- 下一可执行任务及精确命令：待确认真实CLI后填，不臆造既有接口。
- 阻塞原因/重试次数/失败日志：无新增；以现场为准。
- 当前是否存在受管理前台进程：待现场核验；会话结束不得宣称后台仍在运行。

决策记录：
| 决策 | 依据 | 影响 |
|---|---|---|
| 保留原划分和精确白名单 | 用户已授权且历史模型保护 | 双视图报告；官方来源尚未核验 |
| 前台同步分片 | 后台任务被回收的历史证据 | 每次调用持久化，跨调用恢复 |
| 修正交互表述 | 二因素差分定义 | +.33pp是条件增益；交互约+1.52pp，待精确重算 |
| 限定最优范围 | 仅8变体、3种子 | 不写全局最优或逐种子必胜 |
| 免重训不等于零显存 | 推理和梯度需求不同 | 统计CPU，RG/Grad-CAM受控使用GPU |

## Generated Phase 2 Status

Updated UTC: 2026-11-08T15:21:53.473518+00:00

- Phase 1: 24/24 training and 24/24 dual-view evaluations verified from local artifacts.
- Phase 2 task registry: DONE=317, IN_PROGRESS=0, BLOCKED=0, total=317.
- Current task: none
- Phase 1 test results were viewed before this analysis; Phase 2 analyses are exploratory.
- No new training is dispatched by the Phase 2 driver.
