# ASR 差异与音频证据归因

一个 DataFlow operator，内部由可独立调用的 `AttributionEngine` 编排。输入为**已有**音频—发布参考—ASR 输出；不部署模型、不重跑 SED/ASR、不改参考或 hypothesis。原有上游语音处理仍遵守 SED 开启约定。目标为逐字转写，语义相似不等于正确。

## 安装和调用

在仓库环境安装 `pip install -e '.[asr-attribution]'`。导入算子和创建对象都不会加载大模型。

```python
from dataflow.asr_attribution import AttributionConfig
from dataflow.asr_attribution.judges import TextJudge, AudioJudge, OpenAICompatibleAudioClient
from dataflow.operators.core_speech import ASRAttributionEvaluator

# existing_text_service 为已有 generate_from_input 服务。revision 必须标识实际权重和解码配置。
text = TextJudge(existing_text_service, revision='YOUR_TEXT_MODEL_REVISION',
                 settings={'temperature': 0, 'max_tokens': 2048})
# 默认仅配置文本分类器；不要求部署音频模型。
op = ASRAttributionEvaluator(
    output_dir='/data/lsr/dataflow/evidence/capacity/asr_attribution',
    text_judge=text, config=AttributionConfig())
op.run(storage, audio_key='audio_path', reference_key='reference',
       hypothesis_key='transcript', sample_id_key='sample_id')
```

`YOUR_*` 是占位符，不是已部署模型。当前实现未选择或验证真实音频裁判。也可传自定义 adapter（以下接口），或用 `AttributionEngine.evaluate_sample(Sample(...))` 脱离 DataFlowStorage 使用。

`python -m dataflow.asr_attribution --help` 提供串行 JSONL 入口。没有模型参数时执行规则/文本编辑分析，音频证据明确为 `NOT_EVALUATED`；正常完成当前配置的步骤时，处理状态为 `COMPLETE`，**不代表完成声学裁决**。显式传 endpoint/model/revision 后才发模型请求。CLI 使用串行、无内层重试的 chat-completions 客户端；文本/音频端均从 `ATTRIBUTION_API_KEY`（或 `--key-env` 指定的变量）读取可选密钥。服务自身应限制请求超时并避免叠加自动重试。

## 样本和上游来源

每条输入只评价一个明确的音频范围；支持中文/英文、单声道、默认最长 120 秒、每侧最长 12000 字符。超过限制报输入失败，不悄悄截断或下混。长录音应由上游提供有完整参考的评测单元。空字符串参考/输出允许，缺失值不允许。空参考 CER 分母为 0 时 rate 为 null，同时保留插入计数。

```json
{
  "sample_id": "recording001_qwen3_run1",
  "audio_path": "/data/lsr/path/to/mono.wav",
  "reference": "我们联系张莉",
  "hypothesis": "我们联系张力",
  "metadata": {
    "domain": "MEETING",
    "asr_system": {"system_id": "qwen3-asr", "revision": "actual_revision"},
    "reference_source": "published_reference",
    "external_evidence_obtainable": false
  },
  "context": {"previous_text": null, "next_text": null},
  "alignments": {},
  "processing_provenance": {"source_audio": "original-path", "source_range_sec": [10, 15], "sed_status": "valid", "asr_input_ranges_sec": [[0, 5]]}
}
```

所有本样本时间均相对于 `audio_path` 开头，以秒表示半开区间。上游原录音偏移另外放在 `processing_provenance`，不得混用坐标。研究 ASR 本身时应传模型真正接收到的同一音频范围及对应参考；研究完整 pipeline 时可以传原评测范围，但 SED/切分导致的遗漏必须依赖上游来源解释，当前引擎不自动推断因果。

已有对齐格式：`alignments.reference/hypothesis` 均为数组，每项 `{text, char_range:[a,b], time_range_sec:[s,e]}`。字符坐标指**原文 Unicode code point**。`ForcedAlignmentAdapter(existing_aligner, revision)` 可转换现有 Qwen 对齐服务结果。强制对齐仅用于定位，绝不作为文本正确性的证据。没有可靠对齐时回退完整片段听音。

## 默认分析策略

1. 保留原音频/参考/输出及来源；`raw_metrics` 与 `normalized_metrics` 的 CER/WER 均使用项目共享计分函数去除标点，CER另排除空白。`raw_metrics` 表示尚未进行可选归一化的基础计分，不表示把标点算作错误。中文 WER 默认 jieba（HMM=False），英文空白分词；保存 tokenizer 定义。启用数字归一化时沿用共享规则保留有意义的数值符号。`scoring_inputs.cer` 保存实际计分字符串，`scoring_inputs.wer` 保存词序列；metrics 中的 alignment 区间分别索引这些计分输入，不索引原文或音频。差异的 `span.*_char_range` 仍索引未经修改的原文。
2. 在计分副本上进行对称规则处理，保存逐规则日志及原文位置映射。默认统一 ASCII 全角、处理空白/标点，保留数字内部的符号；数字表达转换默认关闭，可配置开启（复用已有工具）。归一化配置是明确任务政策，不能自动决定所有格式能力都不评价。
3. RapidFuzz 最短编辑路径固定版本；默认合并间隔不超过 1 字符的编辑，数值表达适度扩展。每个底层编辑仅归入一个差异片段，不从片段长度重复制造错误。
4. 拼音、声母韵母声调是规范读音特征，不是测得的声学音素。多音字、不支持字符、专名读音不确定保留 UNKNOWN；不随意选第一读音。实体/复杂风险主要由文本裁判补充。
5. 文本裁判描述关系和证据需求；所有残余内容差异都需音频证据。`IDENTICAL_PRONUNCIATION` 不直接变成 `BOTH_COMPATIBLE`，语义等价不免错。
6. 音频证据由规则映射为最终评价。默认自评分阈值 0.8 仅为开发路由阈值，未经人工校准，不是正确概率。调用最多尝试 2 次，失败与不确定分开记录。
7. 完整音频一致性审计默认 `off`，仅在参考审核或共同错误抽检时显式配置 `all/sample`；音频后端还须实现 `check_consistency`。抽样固定 seed+sample_id；未检查显式标记，不能当作正确。一致性发现不能与重叠的编辑错误相加当作 CER。

当前标准标签沿用 idea1 三轴两属性；`evaluation` 是 `differences.predicted.jsonl` 的自动评价，保持 11.2 布局；不再同时复制一份 `predicted_evaluation`。人工金标应独立存放，不被引擎自动创建或覆盖。`provenance` 按字段路径存来源、版本、证据 ID；确定性规则 confidence 为 null，不冒充正确概率 1。

## 可替换模块接口

每个 adapter 声明 `cache_identity={"revision": "nonempty revision", ...}`，不得包含密码/密钥。改变权重、模型、解码参数、外部资源内容时必须更新 identity。默认适配器支持现有 DataFlow 文本服务和 OpenAI-compatible `input_audio` 服务；后者协议不支持的厂商需实现客户端适配器，不会回退成只发文本。

- 文本：`classify(case, features, context, policy)`，返回 prompts.json 定义的有限字段；多余字段拒绝，不能填写音频支持关系。
- 音频：`compare_candidates(audio, reference, hypothesis, context)` → `{audio_support, confidence, reason}`。
- 一致性：`check_consistency(audio, transcript, context)` → `{status, confidence, reason, issues}`。issues 每项 `{audio_time_range_sec, description}`，时间相对实际附件；定位不确定用 null，不捏造第三种转写。
- 对齐：`align(audio, text, language)` → 原文字符—时间数组。
- 可选外部证据：`collect(sample, case, required_evidence_types)` → `{external_support, application_fidelity, evidence_ids, reason, available_types}`。调用方负责提供可核验资源和版本；不会访问互联网猜人物身份。没有明确 format_requirement_id 时，应用 PASS/FAIL 不成立。

初版优先保留冲突：音频与上下文反向支持、同音却声学单侧支持、全音频检查与候选比较矛盾都进入复核。REFERENCE_ERROR 只用于音频支持 hypothesis；两者均不符单列 BOTH_REFERENCE_AND_ASR_WRONG。音频模糊与模型低置信属于未决，不自动变成“原则上不可唯一确定”。没有专用转写规范验证器时，不仅凭 LLM 猜测生成 VALID_VARIANT 或 DETERMINISTIC_EQUIVALENCE 裁决。

## 持久化与复核

```
output_dir/
├── cache/                    # 模型请求、版本、提示词、验证器哈希定位缓存
└── runs/<protocol_hash>/
    ├── manifest.json
    ├── records/<sample_hash>.json
    ├── samples.jsonl
    ├── differences.predicted.jsonl
    ├── audio_checks.predicted.jsonl
    ├── normalization_log.jsonl
    ├── evidence.jsonl
    ├── review_queue.jsonl
    ├── summary.json
    ├── difference.schema.json
    ├── label_definitions.json
    └── review.html / review_*.html
```

模型成功结果才进入可复用缓存，失败下次会重试。样本以原子文件提交，JSONL 从样本文件重建，不追加重复行。规则/阈值变化创建新的 run；不影响请求的规则变化可以复用模型证据。同 run 下 sample_id 对应不同文本或音频时拒绝覆盖。保留完整模型请求、有效结果和可序列化的无效响应；异常仅记类型，避免将认证信息写入日志。

算子原表增加一个结果摘要列，原行及原列保留。批次使用锁串行提交，默认不开多线程。断电后原子样本可恢复；正在处理的单样本未提交时，可重跑并复用完成阶段缓存。

复核页每页最多 40 个播放器且 `preload=none`，使用现有静态服务访问。手工意见保存在浏览器 localStorage，可导出/导入 JSON；不会自动当作 adjudicated gold 或修订发布参考。运行目录和音频需处在静态服务可访问根下。输出含原文和模型证据，与源数据使用相同访问权限。

## 验证范围

运行：`python -B -m unittest discover -s test/asr_attribution -v`。
测试验证标签规则、候选双方错误、文本一致共同漏词、归一化位置映射、故障恢复、缓存失效、operator 导入和输出保留。测试使用受控模型响应及合成 WAV，不证明真实音频裁判准确率。首次真实试跑可仅配置文本分类器；只有需要音频事实时才选择并核验可选音频证据后端，再进行少量人工核对。本实现阶段没有启动新服务、GPU 进程或付费调用。

本机测试环境为 `/data/lsr/envs/dataflow/bin/python`。2026-11-13 恢复核验时，`/data/lsr/dataflow/.venv/bin/python` 指向 qwen3-asr 环境，运行测试因缺少 `rapidfuzz` 在导入阶段失败；尚未验证其余可选依赖。未修改该模型环境，不能把上述测试结果视为 `.venv` 验证通过。

## LLM 与音频后端约束（2026-11-13）

唯一默认 LLM 角色为文本差异分类器（仍需调用者配置实际文本服务）；它只接收文本、读音与规则特征、上下文。结构化音频路径、时间及来源字段会从文本请求移除，输出严格禁止 audio_support 和最终归因。文本提示词不能提供音频事实。

后端必须声明 `backend_type` 与布尔型 `supports_audio_input`：文本分类使用 `TEXT_LLM/False`；音频证据允许 `ACOUSTIC_MODEL/True`、`AUDIO_TEXT_MODEL/True`、`HUMAN_ANNOTATOR/True`。构造及阶段调用前验证能力，声明参与缓存和来源记录。能力声明是接入方契约，不代表已实测该模型准确率。

`AudioJudge` 的两份音频 prompt 仅用于可选 `AUDIO_TEXT_MODEL` 客户端。`OpenAICompatibleAudioClient(..., supports_audio_input=True)` 必须在确认所选模型支持真实音频后显式设置；CLI 对应 `--audio-supports-input`。客户端读取 WAV/MP3 并发送真实 `input_audio`，不会将路径作为听音证据。未确认能力时拒绝调用。

候选声学打分、独立 ASR 证据或人工听音可通过自定义 `compare_candidates` 后端接入，不必使用这些 prompt，也不必实现完整音频审计。当前仅提供这些接口，未部署或验证实际声学/人工后端。独立 ASR 的转写需经后端明确解释为候选证据，不能直接当真值。

接口声明分别为 `AudioCandidateJudgeProtocol` 和 `FullAudioConsistencyAuditorProtocol`；原 `AudioJudgeProtocol` 名称保留为候选比较接口。当前 engine 使用所配置音频后端的可选 `check_consistency` 方法；显式选择审计但后端不提供该方法时，记录 `AUDIO_AUDITOR_NOT_CONFIGURED/NOT_EVALUATED`，候选比较仍可正常完成。

无音频后端或调用失败时 `audio_support=NOT_EVALUATED`；失败另外记录 `PROCESSING_FAILED`，未配置则进入复核并保留文本结果。`UNCERTAIN` 只用于音频后端实际分析后的不确定观察。拼音关系不能生成音频支持结论。

`processing_status` 只描述执行情况：输入不合法为 `INPUT_FAILED`；已配置阶段调用失败，或显式选中完整审计但无可用后端/方法时为 `PARTIAL`；其余正常完成为 `COMPLETE`。关闭审计、未抽中审计、未配置可选音频裁判均不阻塞完成；音频支持和最终归因仍独立保留 `NOT_EVALUATED`、`UNRESOLVED` 等状态，需要人工复核的样本也可以是 `COMPLETE`。
