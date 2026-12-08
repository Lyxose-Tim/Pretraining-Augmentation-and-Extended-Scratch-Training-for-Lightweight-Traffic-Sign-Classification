# 自动接续配置记录

用户要求：估计训练剩余时间，并在完成时自动接续；检查可并行工作。

- 触发方式：每 30 秒读取 pilot 状态；PILOT_COMPLETE、G1 通过、协议冻结、原 pilot 锁释放后接续。
- 后续顺序：S3.1 → G2 → S4.1 → G3 →（触发时 S18.1）→ S5.1 → S6.1 → S7.1。
- 终点：P0_TRAINING_COMPLETE / READY_FOR_S8.1；本监控不启动测试集评估或自行修改实验规则。
- 异常处理：任一驱动失败或门未通过即停止，保存状态和日志；不放宽阈值，不增添 seed。
- 当前训练保护：接续代码暂存 /tmp/traffic_signs_followup_20261118；原 pilot 结束并释放锁后才安装到 v2/，各模块单独提交。
- 本次并行完成：预取 ShuffleNet 官方权重并验证哈希；接续脚本语法与 5 项决策/顺序测试通过；均未使用 GPU。
- 权重：~/.cache/torch/hub/checkpoints/shufflenetv2_x1-5666bf0f80.pth；SHA256=5666bf0f80d1e7f8fb61f6a65742b9c27c37f3208c1f087cdcd7c1ec1aa8b848。
- 监控状态：results_v2/auto_continuation.json。
- 后续训练状态：results_v2/training_execution.json（启动后生成）。
- 这是服务器进程按状态接续，不依赖 AI 定时唤醒；不承诺在实例停止后继续运行。

## 本次耗时估计快照

```json
{
  "pilot_status": "RUNNING",
  "stage": "S2.3",
  "runs_complete": 11,
  "runs_total": 12,
  "running": [
    {
      "run_id": "P_S3_ls0.1_s202",
      "epochs_done": 5,
      "epochs_total": 30
    }
  ],
  "epochs_complete": 335,
  "epochs_total": 360,
  "recent_median_seconds_per_epoch": 24.216813461040147,
  "remaining_minutes": 10.090338942100061,
  "post_pilot_P0_training_budget_gpu_hours": 22.86
}
```
