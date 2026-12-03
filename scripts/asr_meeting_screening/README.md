# 两场中文会议筛错

当前入口：`evidence/capacity/asr_meeting_screening/report.md`。复用原Qwen3-ASR-1.7B转写，模型预测与人审分开。旧120条及其融合比较保留。

- `prepare.py`：按原生产计划时长，各取AISHELL-4、AliMeeting最短一场及全部说话人轨；提取全部1167差异、8轮邻近语境和固定160处片段对照，冻结输入/来源。不要在运行过程中重跑准备覆盖输入。
- `score_q0.py --lane 0/1`：使用现有`qwen3-tts`环境和冻结CPU评分器，每进程2线程，无下载/合成。1153处可用，14处跨片段或空位置边界留为不可用；按原ASR片段缓存编码与hypothesis基线。
- `text.py --preflight/--execute/--reconcile-only`：已有gpt-5.6-sol配置，最多4并发；累计70元含旧账13.628024元，付费零重试。完整响应缓存，校验失败留原答。请求不完整或传输不明会停止，不能盲目重发。
- `export.py`：冻结36组阈值×两方法；正式组合缺失证据时记NOT_EVALUATED，独立的有效文本/音频方向仍保存。无人工金标时所有效果指标null，只报告报警量与语义变化。
- `semantic_analysis.py`：按会议与文本阈值汇总方向、依据类型、重复标记及固定160处对照的新增/收回/反向。只整理已返回分数，不改提示词、预测规则或阈值；`semantic_profile.json`保留完整迁移计数。
- `build_audio.py`：原完整单声道WAV逐字节副本，只供听音；没有重新跑ASR。离线打开HTML时需保留相邻audio目录。
- `build_pages.py`：`review.html`隐藏真实来源和模型结果；`results.html`查看模型报警和阈值。审核选项直接显示，支持部分保存、自动保存、导出及导入。自动保存只在当前浏览器，不自动回传。
- `evaluate_review.py <导出JSON>`：人审后评价已冻结预测，不重选阈值；不完整记录不当正确，空/证据缺失仍作为未报警进入已审子集FN/TN。单列第一阶段发音和“已看过模型结果”敏感性。
- `verify.py`：模型完成、账单全部对账后，核验原始来源、A/B、引文、q0逐帧均值、84024条组合预测、原120条保护、费用与可追溯性。
- `static_check.py`：检查两个HTML的内嵌数据及JS语法，并在Node中逐条核对结果页与84024条冻结预测相同；不启动浏览器，不测试真实播放/刷新/文件导入。
- `bundle_review.py`：只打包人工审核页、5条原音WAV副本及离线说明；`meeting_blind_review.zip`不包含模型结果。若审核页有改动，须重新打包。

从项目根使用已有环境运行离线汇总及检查：

```bash
PYTHONDONTWRITEBYTECODE=1 /data/lsr/envs/dataflow/bin/python scripts/asr_meeting_screening/export.py
PYTHONDONTWRITEBYTECODE=1 /data/lsr/envs/dataflow/bin/python scripts/asr_meeting_screening/build_pages.py
PYTHONDONTWRITEBYTECODE=1 /data/lsr/envs/dataflow/bin/python scripts/asr_meeting_screening/static_check.py
PYTHONDONTWRITEBYTECODE=1 /data/lsr/envs/dataflow/bin/python -m unittest discover -s scripts/asr_meeting_screening -p test_meeting.py -v
PYTHONDONTWRITEBYTECODE=1 /data/lsr/envs/dataflow/bin/python scripts/asr_meeting_screening/verify.py
```

用户已明确暂停浏览器测试，`browser_check.py`保持未完成状态，不得自行重启。当前只做静态JS/页面数据核验，不声称真实播放、刷新、导出导入流程已验收。此前一次压缩音频尝试未成功，交付改用字节一致WAV副本；不使用失败副本。

这两场是会议流程试验，未有人审真值。当前片段对照可能含多句话，不称严格单句实验。邻近参考转录与Qwen转录均可能错且非独立证据；ASR可见性未知，后文线索标为事后线索。q0采用hypothesis共同上下文的整ASR片段，与旧120条参考共同上下文不同，不声称阈值已校准迁移。`semantic_review_notes.json`为事后排查提示，不是新增人工金标。

`protocol.json`的`methods`完整存档了旧120条评估计划。此处仅复用其中的阈值网格与融合规则；旧计划中“120条”“人工金标选F1最优”等字段描述其来源，会议范围和评价政策以本轮顶层`case_count`、`metrics`为准。本轮无金标，不执行旧计划中的选优。

第1055次已发请求（页面1167）因服务端用量回报2785超过请求2048触发停止。完整响应、严格结构/引文校验和0.081124元账单均核对后，直接复用缓存，没有付费重试。`cached_response_recovery.json`记录该例，`transport_recovery/`保留原代码、原协议和原账本。随后实际并发从4降为2，仍在最大4并发与累计70元约束内；仅调度一行改变，所有1327个请求哈希相同，推理与预算函数AST不变，见`transport_dispatch_amendment.json`。自动停止不是整批任务最终状态，最终完成度以export_status.json为准。

交付中`cost_summary.json`区分已对账费用与保守预留，`invalid_text_outputs.csv`保留格式/引文校验失败，不用失败结果冒充无方向。审核页切换条目时重置播放器，保留首次答案及提交后修改日志；这些修改通过静态检查，未替代暂停中的真实浏览器测试。
