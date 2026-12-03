# 文本上下文 v2

当前报告：`evidence/capacity/asr_text_context_v2/report.md`。已完成120条文本量化输出；最新离线融合评估为`fusion_evaluation/report.md`。下面保留历史试跑说明与运行记录。

- `prepare.py`：准备120条匿名请求；不调用模型。重新运行会更新准备时间，已有冻结运行不变。
- `pilot.py`：固定8条，冻结提示词、schema、请求、映射、代码与预算来源。默认只准备；`--execute`才执行，使用已有配置的gpt-5.6-sol。
- `test_pilot.py`：离线输出校验。不会把失败改成INSUFFICIENT。
- `summarize.py`：读取当前冻结运行，推理后对照旧文本结果和q0，生成报告；无网络调用。

执行环境：`PYTHONDONTWRITEBYTECODE=1 /data/lsr/envs/dataflow/bin/python`，项目根工作目录。所有文件在/data/lsr。

本次累计预算20元，旧账本11.013344元，新调用只使用剩余额度。串行保守预留、只读对账，付费请求零重试；失败/不完整请求停止。只有同一冻结运行中的完整缓存可自动复用，改变请求或代码会形成新运行，不能将重跑当作免费缓存。

A/B取旧文本请求顺序，与人工页面可能不同，真实映射只保存在本地。引用可以包含目标，但强结论至少要有目标外内容；这项校验不能认证推理有效。新24、人工标签和NLL不进入模型输入。

当前待执行契约为v2.3：A/B各0—4分，程序派生delta与|delta|>=2的明显偏向；纯重复分差上限1，有独立内容约束需引文和理由。输出去掉judgment/preference/confidence，保留语义属性、引文、reason、audio_check。校验器兼容v2.1/v2.2历史响应；不得把旧输出伪装为新分数。scoring_rules.json记录规则，26项测试通过。

v2.1已执行的8条与报告保持原样；v2.3尚未运行。新执行前须更新预算来源，计入这8条0.178020元，累计11.191364元，不能直接用旧pilot.py只计144请求的预算基数。summarize.py仍只汇总旧v2.1运行，新评分批次需要对应分数汇总。

2026-11-24 v2.3已实际试跑8条：515e8d84e6c0adf44550，summarize_scores.py输出量化报告；旧summarize.py仅用于v2.1历史。pilot.py预算来源已计入原144条和v2.1八条，本轮全部对账0.163876元，累计11.355240/20元。后续不同新批次需将本轮费用再计入；不要重复运行旧汇总覆盖当前报告。


当前全120条运行：`2865ce7d43b601cd6dc9`。入口`batch.py`：默认只冻结/核验，`--execute`执行剩余请求，`--reconcile-only`只查账；只复用同请求完整缓存，付费不重试。已完成8复用+112新请求，全部对账。新批次不能重置累计预算，当前已花13.628024/20元。

`summarize_batch.py --publish`从全120运行生成当前报告、CSV、JSON和离线`results_review.html`；不调用模型。页面可筛选冲突/重复/校验失败，展示匿名候选、分数、映射、q0、引用和原答。旧`summarize_scores.py`及`summarize.py`只用于历史试跑，避免用它们覆盖当前120条报告。新测试`test_batch.py`和`test_summary.py`验证复用/预算/分母/转义。合计39测试通过。

`evaluate_consensus.py`复用全120结果，按用户指定的双ref/双hyp规则生成consensus_evaluation，关联人工综合、局部发音、上下文与澄清。`test_consensus.py`核对规则、阈值、分母与人审映射。该步骤无模型调用，旧final_verdict不变。

`evaluate_single_direction.py`为用户指定的组合规则v2：单路有方向时采用该方向，双路冲突单列，双拒选导出52条。输出single_direction_evaluation，旧consensus_evaluation不覆盖。test_single_direction.py包含5项规则/分母测试。

2026-11-29：`evaluate_fusion.py`与`fusion_report.py`实现两路平等、q0优先两方法，对同120条比较原阈值及各自开发F1最优阈值。入口只依赖Python标准库，不导入模型/生产代码；无需恢复删除的生产模块，无网络请求。第37条人工综合H→R使用独立`human_corrections.json`，原导出不改。`evaluation_plan.json`先固定4×9网格、九种组合、F1选优与并列规则；各设置预测仅使用模型分数，再关联人工答案。主评价综合有错53/无错45/不确定22，另列第一阶段及暂缓11条敏感性，空项保留在FN/TN中。

从项目根复现：

```bash
PYTHONDONTWRITEBYTECODE=1 /data/lsr/envs/dataflow/bin/python -m unittest discover -s scripts/asr_text_context_v2 -p test_fusion.py -v
PYTHONDONTWRITEBYTECODE=1 /data/lsr/envs/dataflow/bin/python scripts/asr_text_context_v2/evaluate_fusion.py
PYTHONDONTWRITEBYTECODE=1 /data/lsr/envs/dataflow/bin/python scripts/asr_text_context_v2/audit_fusion.py
```

已有`protocol.json`会拒绝输入或代码哈希改变；若要换规则应创建新版本，不能覆盖冻结协议后悄悄重算。已有报告措辞修订留有`reporting_amendment.json`及修订前协议/代码/报告，网格、预测和指标逐字相同。交付包含`threshold_grid.csv`、`selected_metrics.json`、`per_difference.json`、`prediction_changes.csv`、`cases.md`及四组设置各自的全120/误报/漏报/空项CSV。`test_fusion.py`11项测试覆盖规则、边界、分母、A/B映射、显式更正与选优。

`audit_fusion.py`独立按规则表复算8640条预测，从原始人工A/B答案重建二分类，核对72组四格与指标、最优F1和逐条CSV分组。最后冻结代码快照与进程结束后的产物哈希，写入`delivery_verification.json`；不依赖被核验的预测/指标函数。
