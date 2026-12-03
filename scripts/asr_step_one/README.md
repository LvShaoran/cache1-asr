# ASR 第一阶段证据实验

当前运行通过 `evidence/capacity/asr_step_one/latest.json` 定位。此入口独立于现有生产归因器。

文本输入保留完整原句及争议区间，匿名 A/B 不携带来源映射、金标或 q0 分数。GPT 返回 `semantic_attributes` 和 `context_support`；引文必须逐字定位且避开争议区间。唯一引文可用于修复模型字符偏移，保留原偏移与修复标记。引文定位成功不自动认证语义推断。

`step_one.py` 提供文本形式、q0 偏好和独立证据裁决；`step_one_context.py` 提供完整轮次窗口扩展。短句实际实验不包含会议全文，不能据此宣称会议窗口效果已验证。声学支持后端未接入，q0 不产生绝对支持标签。人审金标仅作评估，不输入预测路径。

运行命令（均在 `/data/lsr`）：

```bash
# 按 latest 断点续跑；已保存付费响应不重发。总预算 20 CNY。
/data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/asr_step_one/run.py text
# 复用分数/文本响应导出，无模型调用
/data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/asr_step_one/run.py export
# 完成断点续跑后，核对产物并刷新报告及台账，无模型调用
/data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/asr_step_one/finalize.py
# 重建离线盲核页面，无模型调用
/data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/asr_step_one/build_blind_review.py
# 标注人在页面填写姓名并下载 JSON 后，验证及统计
/data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/asr_step_one/evaluate_blind.py /data/lsr/step_one_blind_annotations.json
```

`prepare` 会重新冻结协议并改变 latest；复核现有批次时不要执行。实际推理或网络账单查询失败保留 stop 与费用预留，不能删除 ledger 强行重试。只读元数据允许有限重试；任何不确定的付费请求禁止重发。调整账单查询策略有单独 amendment，不改变提示词或裁决规则。

盲核覆盖全部新样本，须在查看预测前完成。未听音/草稿不入金标，需要第二人复核的最终标签留待定；上下文错误须有可定位的争议外引文和 ASR 可见性。导入程序只评估冻结预测，不用评估金标反过来改写本次预测。精确率同时给出已明确判断分母与所有筛出分母，并分列明确否定、仍不确定、未复核数量。
