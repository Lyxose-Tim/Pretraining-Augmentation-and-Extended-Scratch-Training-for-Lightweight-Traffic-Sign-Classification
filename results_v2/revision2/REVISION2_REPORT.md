# 第二轮修稿实验执行记录

事后补充（post hoc revision 2）；不属于 2026-11-18 预注册协议。

- 核验资产：70/70 个既有 checkpoint 一致（来源：`checkpoint_inventory.csv`）。
- 阶段 A：本机完成原预测统计和图像审计；归档产物 100 个。
- 阶段 D：两项 D0 检查通过，核验 70 个模型的登记扰动输出。
- 阶段 E：独立会话起点（UTC）：2026-12-09T04:51:35.623091+00:00、2026-12-09T06:51:54.292505+00:00、2026-12-09T10:09:15.622158+00:00。
- 阶段 B：未启动；当前只交付 P0。
- 阶段 C/F：尚未执行。

## 偏离与实施说明

- E1 was restarted after excluding Kineto's duplicate GPU projections from the host wall-time annotations. The failed attempt produced no measurements; the registered 50-forward profiling protocol was unchanged.
- E6 logs one separate eager FP32 pass for the logits reference because the archived NPZ does not contain logits.
- E7 uses the common five formal seeds across resolutions.
- Stage A image decoding and image analyses used the verified assets copied to the local controller.
- A10 example sampling uses sensitivity-threshold pairs to reach 20 examples where the primary pool is smaller than 20.
