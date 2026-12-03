# Core Speech：五条语音 Pipeline

五条流程均在 `__init__()` 中配置输入、输出、服务和算子，在 `forward()` 中按顺序调用 `operator.run(storage=self.storage.step(), ...)`。每个执行阶段通过 `FileStorage` 保存 JSONL；可选阶段关闭后，后续 step 编号会前移。

五条 pipeline 的正式入口位于 [`dataflow/statics/pipelines/api_pipelines/`](../../dataflow/statics/pipelines/api_pipelines/)，随 DataFlow 初始化工具一起复制。下表和运行命令均指向正式入口；服务、算子参数和可选开关在对应文件的 `__init__()` 中修改。本目录原有测试 pipeline 保持原样，`benchmark_jsonl.py` 和本 README 继续保留，不附带输入 JSONL、音频或运行结果。

每条正式 pipeline 接受可选的 `base_dir`：默认以正式脚本所在目录为基准查找 `inputs/`、写入 `outputs/`。也可传入自己的数据目录，或修改 `first_entry_file_name`、`self.out` 和 RAG 的 `output_index_path` / `input_index_path`。这些目录不随代码提供；已有测试数据位于 `test/core_speech/` 时，可将 `base_dir` 指向该目录，沿用原输入、输出和索引路径。

## Pipeline 总览

下表中的“录音字段”指 `dataset`、`recording_id`、`audio_path`、`language`、`split`，详细格式见下一节。

| Pipeline | 作用及主要输出 | 算子顺序（括号内可选） | input.jsonl 必需字段 | 常用配置 |
|---|---|---|---|---|
| [ASR benchmark](../../dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py) | 评测 ASR；保存录音级 `scores` 和块级 `blocks[].scores`，不按分数过滤 | 准备 →（SED）→ 切分 → ASR → CER/WER →（时间映射） | 录音字段；参考用 `text` 或带时间的 `references` | 声道、识别范围、切分方式、`enable_sed`、ASR 模型/语言 |
| [ASR generate](../../dataflow/statics/pipelines/api_pipelines/core_speech_asr_generate_pipeline.py) | 生成转写；可增加时间对齐、说话人、筛选、翻译及独立阅读稿 | 准备 →（SED）→ 切分 → ASR →（对齐）→（说话人）→ 评分 →（过滤）→（翻译）→（翻译评分）→（润色）→（时间映射） | 录音字段；评分/过滤时提供源语言参考；翻译评分另需 `translation_references` | `enable_alignment`、`enable_diarization`、`enable_filter`、`enable_translation`、`evaluate_translation`、`enable_smoothing` |
| [TTS generate](../../dataflow/statics/pipelines/api_pipelines/core_speech_tts_pipeline.py) | 合成音频，回听 ASR 后按内容一致性筛选；保留原始 TTS 音频 | TTS → 音频元数据 → 音频规范化 → ASR → CER/WER → GeneralFilter | `text`、`language` | TTS 模型、`voice`、`speed`、`instructions`、过滤阈值 |
| [RAG build](../../dataflow/statics/pipelines/api_pipelines/core_speech_rag_build_pipeline.py) | 将语音内容及可选声音事件建成检索库，输出 `index.json` | 准备 →（SED）→ 切分 → ASR →（对齐）→（说话人）→ 文本切块 → 文档组织 → embedding → 索引写入 | 录音字段；不需要参考文本 | `enable_sed`、`enable_alignment`、`enable_diarization`、`max_chars`、embedding 配置 |
| [RAG query](../../dataflow/statics/pipelines/api_pipelines/core_speech_rag_query_pipeline.py) | 从已有索引检索证据，生成带引用的 `rag_answer` | 召回候选 →（重排）→ 语音去重/选取 → 回答 | `question`；索引路径在 pipeline 中设置 | `input_index_path`、`candidate_k`、`top_k`、`enable_rerank`、回答模型 |

ASR generate 在关闭对齐、说话人、过滤、翻译和润色后，使用相同输入、模型、SED 及评分配置，可采用与 benchmark 相同的处理口径。重新请求外部 ASR 服务不保证转写逐字一致。

## input.jsonl 字段

JSONL 每行是一个 JSON 对象。录音输入支持直接写字段，也支持 `{"source_record": {...}}` 包装；同一输入文件统一使用一种结构。准备阶段后，每个录音/声道任务保留一行，片段、参考、评分等存入嵌套的 `speech_result`。

| 字段 | 类型 / 是否必需 | 含义 |
|---|---|---|
| `dataset` | 字符串；录音输入必需 | 数据集名称；不能为 `ALL`，不能包含 `/` |
| `recording_id` | 字符串；录音输入必需 | 录音 ID；同一批次的 `(dataset, recording_id)` 不可重复 |
| `audio_path` | 字符串；录音输入必需 | 可读取的本地音频路径；建议使用绝对路径 |
| `language` | 字符串；录音输入和 TTS 必需 | 当前准备/评分支持 `zh`、`en`、`fr`；ASR serving 的语言需与本批数据一致 |
| `split` | 字符串；录音输入必需 | 当前只接受 `development` 或 `test`；这是任务标签，不会自动筛选数据；`train` 不能直接传给 preparer |
| `text` | 字符串；整段参考或 TTS 必需 | 录音输入中表示整个输入音频的参考；TTS 中表示要朗读的原文 |
| `references` | 对象列表；分时参考时必需 | 每项包含 `reference_id`、`start_seconds`、`end_seconds`、`text`；与整段 `text` 二选一；允许空参考文本 |
| `channel_config` | 对象；可选 | 例如 `{"mode":"select","indices":[0]}`；行内配置覆盖 preparer 的声道默认值 |
| `recognition_scope` | 对象；可选 | `{"mode":"full_audio"}` 识别全音频；`{"mode":"target"}` 使用已分配参考的时间并集 |
| `segmentation` | 字符串；可选 | `preserve` 保留识别范围，不按停顿再分；`pauses` 根据 VAD 停顿切分长录音 |
| `evaluation` | 字符串；可选 | `reference` 计算参考评分，`none` 不评分；pipeline 中 preparer 的显式值会覆盖各行值 |
| `translation_references` | 非空字符串列表；可选 | 整条录音任务的目标语言参考译文；例如 `["Hello."]`。过滤丢弃部分片段后，不再用整条参考为剩余译文评分 |
| `source_mapping` | 对象；已裁剪输入按需提供 | 记录输入裁剪文件与原始音频的关系，供时间映射校验使用；普通完整文件可省略，不能只靠文件名推断偏移 |
| `question` | 非空字符串；RAG query 必需 | 用户问题，不需要录音字段 |
| `id` 等自定义列 | 可选 | 可用于业务关联；TTS、query 可添加。不要预先填入 `speech_result`、`scores` 等处理结果字段 |

参考时间以**当前输入音频起点**为 0，单位为秒，区间为 `[start, end)`，须满足 `0 <= start < end <= 音频时长`。音频重采样到 16 kHz 不改变时间起点。`target` 会使用参考时间限定识别范围，不使用参考文字提示 ASR，也不等于自动分离说话人。

多个声道分别评分时，使用 `channel_inputs` 给每个所选声道提供参考；只有参考确实共享时才设置 `channel_reference_policy="shared"`。`mix` 则需提供与混音内容对应的参考。

### 最小输入示例

ASR benchmark：一条有参考的中文短音频。将 preparer 的 `evaluation` 设为 `"reference"`。

```jsonl
{"dataset":"demo","recording_id":"utt_001","audio_path":"/absolute/path/utt.wav","language":"zh","split":"test","text":"你好，欢迎参加会议。","channel_config":{"mode":"select","indices":[0]},"recognition_scope":{"mode":"full_audio"},"segmentation":"preserve"}
```

会议评分可将 `text` 替换成下面的 `references`，并设置 `segmentation="pauses"`。时间须与实际音频对应。

```json
{"references":[{"reference_id":"ref_001","start_seconds":0.5,"end_seconds":2.0,"text":"大家好。"},{"reference_id":"ref_002","start_seconds":2.5,"end_seconds":5.0,"text":"我们开始开会。"}]}
```

无参考 ASR generate / RAG build：将 preparer 的 `evaluation` 设为 `"none"`；ASR generate 同时关闭 `enable_filter`。只翻译无需源语言或目标语言参考。

```jsonl
{"dataset":"demo","recording_id":"meeting_001","audio_path":"/absolute/path/meeting.wav","language":"zh","split":"test","recognition_scope":{"mode":"full_audio"},"segmentation":"pauses"}
```

TTS：当前示例按中文批次配置；`language` 不会自动切换 serving 或 Filter。

```jsonl
{"id":"tts_001","text":"你好，这是语音合成测试。","language":"zh"}
```

RAG query：先完成建库，再让查询 pipeline 的 `input_index_path` 指向该索引。

```jsonl
{"id":"q_001","question":"会议讨论了哪些事项？"}
```

## 常用参数

参数直接在各 pipeline 的 `__init__()` 或 `.run()` 调用处修改；当前脚本没有统一的命令行参数解析器。

| 参数 / 设置位置 | 含义与使用方式 |
|---|---|
| `first_entry_file_name` / `FileStorage` | 输入 JSONL 路径；相对路径从启动命令所在目录解析 |
| `self.out`、`cache_path` | 本次输出目录及阶段文件目录；切换数据、模型或配置时使用新目录 |
| `preserve_json_types=True` | 保留嵌套字典、列表及 `null`；这些语音流程应保持开启 |
| `self.resume` | benchmark、ASR generate、RAG build 可复用已落盘阶段及 SED/切分/ASR 进度；仅用于同一输入、配置和输出目录。TTS、RAG query 当前需新目录 |
| `channel_mode`、`channel_indices` / preparer | `select` 选择指定声道，序号从 0 开始；`all` 分别处理全部声道；`mix` 混为单声道，配 `channel_indices=None` |
| `recognition_scope` / preparer 或输入行 | `full_audio`：全音频；`target`：已有参考的目标范围；`provided_intervals`：显式区间，另须 `intervals` 和 `provenance` |
| `segmentation`、`backend` | 短句常用 `preserve`，长会议常用 `pauses`；当前 VAD 默认 `backend="silero"`。pauses 保留范围内时间覆盖，不是只提取有声部分 |
| `enable_sed`、`threshold` | 开启声音事件检测；当前示例阈值为 `0.3`，供 SED 路由及 RAG 事件检索使用。开启前须准备 SED 服务 |
| `merge_events` | RAG build 的 SED 设置为 `True`，合并同标签事件供文档组织使用；不改变 benchmark 原始事件的路由口径 |
| `model_name`、`language` / ASR serving | 选择实际可用的转写模型和本批音频语言；仅改变 JSONL 的语言不会更新此 serving 参数 |
| `validate_inputs` / Speech2TextGenerator | 开启平铺输入与输出冲突检查；四条使用 ASR 的 speech pipeline 显式设为 True |
| `retry_on_abnormal` / Speech2TextGenerator | 算子默认关闭，上述四条 pipeline 显式开启；异常转写判定与条件重试；不是 HTTP 500/502/503 的通用网络重试 |
| `enable_alignment` | 使用独立对齐服务，将已生成的转写对应到音频时间，不生成新的转写 |
| `enable_diarization`、`num_speakers` | 使用独立服务标注说话人区间；`num_speakers=None` 由服务估计，可与对齐独立开关 |
| `evaluation` / preparer | 有参考设 `reference`；无参考设 `none`。`none` 时 ASR generate 仍组织 blocks，但 `scores=null`，不是评分失败 |
| `chinese_script` / 评分算子 | `none` 保留当前 benchmark 默认口径；`simplified` 仅在中文 normalized 评分中繁转简。TTS 当前显式使用 `simplified`，不改写原始转写 |
| `enable_filter`、`max_error_rate` | ASR generate 可选开启整行筛选，当前阈值 `0.05`；TTS 阈值 `0.1`。两者均使用 GeneralFilter，包含等号，阈值按数据要求分别设置 |
| `metric`、`score_variant` | 在 Filter 初始化位置选择 `cer`/`wer` 和 `basic`/`normalized`；当前均为 normalized CER。ASR 读取 `speech_result.scores[score_variant][metric].rate`，TTS 读取 `scores[score_variant][metric].rate`，只使用已有评分 |
| `enable_translation`、`direction` | 翻译保留的 ASR 文本，例如 `zh-en`；源语言必须与录音匹配。译文写入 `speech_translation` |
| `evaluate_translation` | 同时启用翻译并提供匹配的 `translation_references` 后，计算 BLEU/chrF，写入 `translation_summary.json` |
| `enable_smoothing` | 生成独立 `smoothed_transcript` 阅读稿；原始转写、评分、对齐和翻译来源保持原样 |
| `voice`、`speed`、`instructions` / TTS serving | 音色、语速、语气/情绪提示；当前适配器接受 `speed` 范围 0.25–4.0，具体支持由服务决定。这些设置作用于整批输入，JSONL 同名列不会自动生效 |
| `response_format` / TTS serving | `wav`、`flac` 或 `mp3`；保留服务原始音频，ASR 使用另存的 16 kHz 单声道副本 |
| `protocol` / TTS serving | 默认 `openai` 使用完整 `api_url`，保持现有 TTS 调用；`qwen_gradio` 使用 `base_url` 对接 CustomVoice 的 `run_instruct`，只支持 WAV，不接受 `speed` |
| `max_chars`、`embedding_batch_size` / RAG build | 文本块大小和每条录音内向量请求批量；当前分别为 200 字符、32 条 |
| `embedding_id` | 标识 embedding 模型及部署版本；建库和查询必须一致，不能仅以向量维度相同作为兼容依据 |
| `candidate_k`、`top_k`、`enable_rerank` | 召回数量、语音去重后最终证据数、是否重排，满足 1 <= top_k <= candidate_k；重排服务只在独立 Reranker 中调用 |

可选润色使用现有 `core_text.PromptedGenerator` 加 `TranscriptSmoothingPrompt`；`utils/speech/smoothing.py` 负责选取片段、构造请求和校验 JSON。每条录音按 `smoothing_batch_size`（默认 8）分批，通过 `DummyStorage` 在内存中运行，全部成功后只写一个阶段。结果另存片段的 `smoothed_transcript`、`smoothing_details`；默认关闭，空文本不请求模型，服务或数量异常时终止且不写入部分结果。

可选翻译复用 `core_text.PromptedGenerator` 加原 `TranslationPrompt`。pipeline 中的 `TranslationConfig` 设置 `direction`、`model_revision`、`batch_size`（当前为 1）、`response_format`（默认 json）；通用 `utils/translation.py` 负责分批和响应校验，`utils/speech/translation.py` 负责拼接选中片段及匹配参考。录音模式仍每条有效录音单独请求一次，保留 `speech_translation`、片段 ID、状态及原始转写；参考译文不发给模型。单条坏回复记为 `invalid_response` 并继续；服务失败或回复数量异常则终止，全部批次完成后才写一个阶段，临时提示词/回复列不落盘。重复翻译输出会报错，避免覆盖已有译文。

配置优先级：行内 `channel_config`、`recognition_scope`、`segmentation` 优先于 preparer 默认值；preparer 显式设置的 `evaluation` 统一覆盖各行。需要逐行决定评分时才将构造参数设为 `None`。不要同时保留互相冲突的旧 `strategy` 和新范围/切分配置。

## Operator 一览

所有算子各自读取、处理并写出；音频处理、切分、评分等公用算法位于 `dataflow/utils/speech/`。表中的“可选”表示 pipeline 中已有对应开关。

`Speech2TextGenerator` 沿用原默认字段 `raw_content` → `generated_content` 和提示词 `You are a helpful assistant`；默认保留所有行及空转写、允许覆盖输出列，不创建重试服务。当前四条 ASR 流程显式使用空提示词并开启校验、严格模式、空转写保留和异常重试，保留原 benchmark 的请求、重试及进度缓存规则。

| Operator | 作用 | 在哪里使用 |
|---|---|---|
| `SpeechInputPreparer` | 读取录音、声道及参考，提取元数据，规范化音频，组织识别范围 | benchmark、ASR generate、RAG build |
| `AudioFormatNormalizer` | 选择/混合声道，生成 16 kHz 单声道 PCM WAV，不构建参考和评分任务 | TTS；与 preparer 共用底层音频工具 |
| `AudioMetadataEvaluator` | 记录音频时长、采样率、声道等信息 | TTS |
| `SoundEventDetectionGenerator` | 检测声音事件，映射窗口时间；可合并同标签事件 | benchmark、ASR generate、RAG build（可选） |
| `SpeechSegmentGenerator` | 切分音频；统一提供 preserve、pauses、window、vad 处理入口 | benchmark、ASR generate、RAG build |
| `Speech2TextGenerator` | 语音转写，可选输入校验、异常重试及录音进度保存；保留原算子接口 | benchmark、ASR generate、TTS、RAG build，以及原 GPU pipeline |
| `SpeechForcedAlignmentGenerator` | 将已有转写对齐到音频时间 | ASR generate、RAG build（可选） |
| `SpeakerDiarizationGenerator` | 标注各时间段的说话人 ID | ASR generate、RAG build（可选） |
| `BenchmarkErrorRateEvaluator` | 用统一规则计算 basic/normalized CER、WER 及替换/删除/插入计数；录音模式同时汇总本行全部评分块 | benchmark、ASR generate、TTS |
| `GeneralFilter` | 按 pipeline 提供的 CER/WER 规则保留整行，复用已有评分，不重新计算 | ASR generate（可选）、TTS；复用 core_text 算子 |
| `SpeechTimelineMapper` | 将裁剪输入上的结果时间映射回原始音频，另存映射结果 | benchmark、ASR generate（按 source_mapping 自动判断） |
| `PromptedGenerator`（复用 core_text） | 配合 `TranslationPrompt` 翻译原始转写；或配合 `TranscriptSmoothingPrompt` 生成独立阅读稿 | ASR generate（两个独立可选步骤） |
| `TranslationQualityEvaluator` | 对有匹配参考的译文计算 BLEU/chrF | ASR generate（可选）；位于 translation 类别 |
| `TTSGenerator` | 将输入文本合成并保存音频 | TTS |
| `TranscriptChunkGenerator` | 将转写拆成文本块；有对齐信息时使用更细的时间，否则保留片段级时间 | RAG build |
| `SpeechRAGDocumentGenerator` | 为已有文本块和事件组织文档、说话人及引用字段，不再次切块或合并事件 | RAG build |
| `EmbeddingGenerator`（复用 core_text） | 为文档批量生成向量；录音结构由 utils 适配 | RAG build |
| `VectorIndexGenerator`（core_text） | 保存通用文档、向量和 embedding 标识，保留附加 metadata | RAG build |
| `RetrievalGenerator`（复用 core_text） | 调用 LocalVectorRetrievalServing，保存带分数和 metadata 的候选列表 | RAG query |
| `Reranker`（core_text） | 独立重排全部候选，保留 metadata；不执行时间去重或 top_k 截断 | RAG query（可选） |
| `PandasOperator`（复用 core_text） | 调用 speech utils，按来源/文本/时间重叠去重，再选取 top_k | RAG query |
| `SpeechRAGAnswerGenerator` | 根据证据生成回答，并校验引用 ID | RAG query |
| `ASRQualityEvaluator` | 独立检查转写过长、重复等异常 | 保留的诊断入口，当前五条 pipeline 不直接调用 |

## RAG 的通用能力与语音适配

建库保留一录音一行：`SpeechRAGDocumentGenerator` 组织文档，utils 将文本按录音内顺序分批送入内存表，pipeline 显式调用已有 `EmbeddingGenerator`，校验后写回 `chunks[].embedding`。`VectorIndexGenerator` 接收内存中的 `document`（完整字典）和 `embedding` 两列，保存索引；文档适配和向量批次不额外产生阶段文件。通用 writer 不要求音频字段，语音 pipeline 在适配时校验来源和时间。

查询使用已有 `RetrievalGenerator` 加 `LocalVectorRetrievalServing`：后者只生成问题向量并搜索本地索引，不调用回答 LLM，也不重排，不需要新端口。输出 `candidates`，可选经独立 `Reranker` 写出 `ranked_candidates`，再由 `PandasOperator` 调用 speech utils 完成时间去重和 top_k 选择，写入 `hits`，最后生成回答及校验引用。新增候选/选择阶段后 step 编号会变化；原同步 `forward()` 和命令行入口保留。

原来注入 `LightRAGServing` 的 `RetrievalGenerator` 调用无需修改，仍得到原输出；语音场景不增加 speech 模式参数。通用索引只识别 document_id/text/向量，其余字段完整保留；现有 schema_version=1 的索引仍可读取，语音查询额外检查音频 metadata。空库跳过问题 embedding、重排及回答模型；无效向量或数量错位会报错，不能当作空检索。两端 embedding_id 必须一致。

各阶段通过 FileStorage 保存，候选和重排结果可用于复核或单独重跑；当前 query 每次使用新的输出目录，不自动复用旧结果。手动复用须匹配问题、候选内容、模型及参数。建库的阶段布局版本已更新，旧输出目录不能直接接着续跑；使用新目录，历史结果不改写。

## 算子输入输出参数命名

单输入/输出使用 `input_key` / `output_key`；多字段使用 `input_*_key` / `output_*_key`。这是 Python 参数名约定，JSONL 的字段值与嵌套结构保持原样。构造时注入的 `llm_serving`、`embedding_serving` 等服务对象，以及 `storage`、`resume`、`policy`、`progress_dir` 等运行参数保持语义名称。

| 用途 | 当前参数示例 |
|---|---|
| 录音结构 | `input_record_key="speech_result"`；更新同一字段，不复制另一份录音 |
| 音频、文本、语言 | `input_audio_key`、`input_text_key`、`input_language_key` |
| 参考与预测 | `input_reference_key="text"`、`input_prediction_key="transcript"` |
| RAG 问题与证据 | `input_question_key="question"`、`input_hits_key="hits"` |
| 元数据与处理详情 | `output_metadata_key="normalization"`、`output_details_key` |
| 派生音频及翻译汇总 | `output_window_dir`、`output_clip_dir`、`output_transport_dir`、`output_summary_path` |
| RAG 索引 | writer 构造参数 `output_index_path`，LocalVectorRetrievalServing 构造参数 `input_index_path` |

原关键字调用须同步改名，例如 `record_key=` 改为 `input_record_key=`；旧关键字不保留别名。原有位置参数的顺序、默认字段值、评分和续跑缓存规则保持。`Speech2TextGenerator.run(storage, input_key, output_key)` 原接口继续可用。

`SpeechSegmentGenerator.run()` 的窗口字段均为显式、仅限关键字的参数：`input_source_id_key` 读取业务录音 ID，`output_source_audio_id_key`、`output_window_id_key`、`output_start_key`、`output_end_key` 指定输出列。它们默认 `None`：普通窗口沿用音频哈希和 `source_audio_id`、`window_id`、`window_start_seconds`、`window_end_seconds` 列。自定义窗口字段只用于 `mode="window", context_seconds=None`；其他模式传入非 None 的窗口字段会报错。上下文窗口保留 `core_*` / `input_*` 样本边界结构。

## 提示词位置

当前流程使用的三类文本提示词统一放在 `dataflow/prompts/`，继承 `PromptABC` 并注册到 `PROMPT_REGISTRY`。`build_system_prompt()` 返回系统指令，`build_prompt()` 构建输入消息；分批、模型调用、响应校验和保存仍由 operator/utils 处理。

| Prompt | 文件 | 用途 |
|---|---|---|
| `TranscriptSmoothingPrompt` | [core_speech/smoothing.py](../../dataflow/prompts/core_speech/smoothing.py) | ASR generate 可选阅读稿；输入原始 transcript |
| `TranslationPrompt` | [translation.py](../../dataflow/prompts/translation.py) | ASR generate 可选翻译；按语言方向和 json/text 格式构建指令，仅发送 source |
| `SpeechRAGAnswerPrompt` | [core_speech/rag.py](../../dataflow/prompts/core_speech/rag.py) | RAG query；构建问题、检索证据及引用要求 |

本次整理保留原提示词内容、换行、JSON 字段顺序及已有 prompt 哈希。五条 pipeline 的调用参数不变。ASR 当前显式传入空 prompt，TTS 未启用固定语气提示，因此没有新增 ASR/TTS 模板。输入数据、评分参考和 HTTP 请求参数不作为模板搬入本目录。

## 环境与运行

推荐 Python 3.10。在 DataFlow 仓库根目录安装项目，并补齐语音依赖；FFmpeg 和 ffprobe 须已安装且可从 PATH 调用。

```bash
python -m pip install setuptools wheel
python -m pip install --no-build-isolation -e .
python -m pip install "silero-vad==6.2.3" "jieba==0.42.1" "opencc-python-reimplemented==0.1.7"
# 只有启用翻译参考评分时才需要：
python -m pip install "sacrebleu==2.5.1"

ffmpeg -version
ffprobe -version
```

当前 `requirements.txt` 尚未包含 `silero-vad`，所以需上面的补充安装。PyTorch/torchaudio 应安装相互匹配的版本；本地 CPU 可完成音频准备、Silero VAD、评分和检索组织，模型推理由配置的服务承担。API serving 是客户端，不会自动启动模型服务器；LocalVectorRetrievalServing 读取本地索引，也不启动服务器。

| 启用功能 | 需要配置的环境变量 |
|---|---|
| ASR | `DF_ASR_API_URL`（完整转写 endpoint）、`DF_ASR_API_KEY`；模型和语言在 pipeline 中设置 |
| TTS | `DF_TTS_API_URL`（完整语音合成 endpoint）、`DF_TTS_API_KEY` |
| SED | `DF_SED_API_URL`，须符合 `APISEDServing` 协议；默认指向本机 8015，不代表服务已启动 |
| 强制对齐 / 说话人 | `DF_ALIGNMENT_API_URL` / `DF_DIARIZATION_API_URL`；分别需符合对应 serving 协议 |
| RAG embedding | `DF_RAG_EMBED_API_URL`、`DF_RAG_EMBED_MODEL`；可选 `DF_RAG_EMBED_ID`。若需认证，`DF_RAG_EMBED_KEY_ENV` 填保存密钥的环境变量名 |
| RAG rerank | `DF_RAG_RERANK_API_URL`、`DF_RAG_RERANK_MODEL`；认证变量名由 `DF_RAG_RERANK_KEY_ENV` 指定 |
| RAG 回答 / ASR 翻译和润色 | `DF_RAG_LLM_API_URL`、`DF_RAG_LLM_API_KEY`；RAG 回答另需 `DF_RAG_LLM_MODEL`，翻译/润色模型在 ASR generate 中直接设置；可用 `DF_RAG_LLM_KEY_ENV` 指定其他密钥变量名 |

Embedding 必须使用返回向量的模型及接口；rerank 必须符合重排序接口，不能直接填写聊天模型代替。若 embedding 服务区分查询/文档角色，可分别设置 `DF_RAG_EMBED_QUERY_INPUT_TYPE=query`、`DF_RAG_EMBED_DOCUMENT_INPUT_TYPE=document`；不支持时省略。

### Serving 配置

语音客户端按功能命名并继承 `LLMServingABC`，模型由 endpoint 或显式参数选择。任务专用接口保持如下约定；SED、说话人、对齐、embedding/rerank 的 `generate_from_input()` 仅补齐基类形式，调用会抛出提示使用专用方法的 `NotImplementedError`。

| Serving | 使用接口 | 当前服务协议 |
|---|---|---|
| `APIASRServing` | `generate_from_input()` | multipart 转写；`plain` 原样读取 text，`qwen` 清理响应前缀 |
| `APITTSServing` | `generate_from_input()` | `openai` 直接返回音频；`qwen_gradio` 提交任务、等待事件并下载 WAV |
| `APISEDServing` | `get_labels()`、`detect()` | 现有 ATST 兼容 `/v1/labels`、`/v1/audio/events` |
| `APIDiarizationServing` | `diarize()` | 现有 pyannote 兼容 `/v1/audio/diarize` |
| `APIForcedAlignerServing` | `align()` | 现有 Qwen 兼容对齐 JSON：音频 data URI、文本和语言 |
| `APIEmbeddingServing` | `generate_embedding_from_input()` | 返回带 index 的向量列表 |
| `APIRerankServing` | `rerank()` | 返回每个候选的分数，客户端恢复到输入顺序 |
| `LocalVectorRetrievalServing` | 异步 `generate_from_input()` | 问题向量化后搜索本地索引，返回完整候选列表；不调用回答模型 |

功能名称不代表任意同类服务都兼容；服务端仍需满足上述请求/响应协议。客户端不会自动启动模型或重试 HTTP 请求。

原 `QwenASRServing` 已移除，其行为可直接配置通用客户端：

```python
from dataflow.serving import APIASRServing, APITTSServing

asr_serving = APIASRServing(
    api_url="http://your-asr-service/v1/audio/transcriptions",
    model_name="your-qwen-model",
    key_name_of_api_key=None,  # 无认证服务；否则填写密钥环境变量名
    response_protocol="qwen",
    language="zh",
)
```

原 `QwenTTSServing` 已合入 `APITTSServing`。现有 TTS pipeline 无需修改即可继续走默认协议；切换到 Qwen CustomVoice Gradio 时，将其 serving 配置替换为：

```python
self.tts_serving = APITTSServing(
    protocol="qwen_gradio",
    base_url="http://your-tts-service:8003",
    key_name_of_api_key=None,
    voice="Vivian",              # 对应原 speaker
    language="Chinese",
    instructions="请用温柔的语气说话。",  # 对应原 instruction；无提示时省略
    response_format="wav",
    read_timeout=180.0,           # 与原 Qwen 客户端一致
)
```

此分支使用服务端已加载的模型，不发送 `model_name`；`voice` 使用服务支持的说话人名称。`api_url` 属于默认协议，Gradio 使用 `base_url`；不支持的 `speed` 或非 WAV 格式会在请求前报错。

运行前，在 `dataflow/statics/pipelines/api_pipelines/` 对应的正式入口中修改服务模型、语言及可选开关。输入按本文字段要求自行准备；已有结果需要继续运行时，再显式设置 `resume=True` 并使用原配置。将密钥导出到运行进程的环境中，然后从仓库根目录执行其中一条命令。默认输入、输出在正式脚本所在目录下，初始化工具复制出的脚本也使用各自所在目录：

```bash
python dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py
python dataflow/statics/pipelines/api_pipelines/core_speech_asr_generate_pipeline.py
python dataflow/statics/pipelines/api_pipelines/core_speech_tts_pipeline.py
python dataflow/statics/pipelines/api_pipelines/core_speech_rag_build_pipeline.py
python dataflow/statics/pipelines/api_pipelines/core_speech_rag_query_pipeline.py
```

需要指定其他数据目录时，可以在 Python 中实例化，例如 `SpeechBenchmarkPipeline(base_dir="/path/to/data").forward()`。RAG build 与 query 使用相同的 `base_dir`，默认即可共享 `outputs/rag_build/index.json`。本目录原有测试 pipeline 独立保留，修改正式入口的配置不会自动同步到这些测试文件。

以上命令依赖前面的 `pip install -e .`，须使用安装了本项目的同一个 Python 环境；临时直接运行源码时，也可在仓库根目录先执行 `export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"`。RAG query 的 `input_index_path` 须对应本次 build 输出；建库和查询使用同一 embedding 模型/配置。索引内的音频引用路径也须保持可访问。

## Benchmark 输入与结果转换

[`benchmark_jsonl.py`](benchmark_jsonl.py) 使用 Python 标准库，不调用模型。`input` 从交付的 `asr.jsonl` 提取参考、音频和声道信息，构建 pipeline 输入；`output` 将评分后的 `speech_result` 转成与历史 `asr.jsonl` 对应的比较文件，保留本轮转写和已保存的 normalized 计数。

在仓库根目录执行，示例路径替换为自己的文件路径：

```bash
python test/core_speech/benchmark_jsonl.py input \
  --asr /path/to/benchmark/asr.jsonl \
  --audio-root /path/to/extracted \
  --dataset seniortalk_test \
  --split test --limit 1 \
  --output ./input.jsonl

# 使用包含 blocks[].scores 的评分阶段；实际 step 编号随可选步骤变化。
python test/core_speech/benchmark_jsonl.py output \
  --asr /path/to/benchmark/asr.jsonl \
  --steps /path/to/run/steps/speech_step4.jsonl \
  --run-label gpt-4o-mini-transcribe-no-sed \
  --output ./output.jsonl
```

| 参数 | 适用子命令 | 含义 |
|---|---|---|
| `--asr` | input / output；必填 | 交付的参考 `asr.jsonl`，schema 为 `source-asr-reference-v1`；不是任意 ASR 文本文件 |
| `--output` | input / output；必填 | 新建 JSONL 路径；已有文件会被拒绝覆盖 |
| `--audio-root` | input；必填 | 音频解压根目录，下面保留 `audio/<dataset>/...` 结构；脚本核验音频 SHA-256 |
| `--dataset` | input；必填 | 选择内置 benchmark 数据集策略；`input --help` 列出支持的 11 个名称 |
| `--split` | input；默认 test | pipeline 标签，不用于筛选记录；传 `test` 或 `development`，当前 preparer 不接受 `train` |
| `--limit` / `--record-id` | input；可选 | 前 N 条记录，或指定 ID（可重复传入）；两者互斥。1 条记录不一定包含一场会议的全部音轨 |
| `--available-only` | input；可选 | 明确跳过尚未下载的音频；默认缺文件即报错 |
| `--details` | input；可选 | `benchmark_details.jsonl` 路径，仅补充会话及官方 split 标签 |
| `--steps` | output；必填 | 包含原始 `speech_result` 和块级评分的阶段文件；不能只含映射后的结果 |
| `--run-label` | output；必填 | 本轮模型及配置的人工说明，用于比较身份；不是自动读取的完整模型配置 |

声道来自交付的 `preprocessing`，范围和切分来自脚本内置的数据集策略；参考只读 `references`，不使用历史预测作为参考。输入行已带这些配置，可按正常 benchmark pipeline 运行。该脚本只支持完整源文件的 benchmark，不接收裁剪交付，也不自动构建 `source_mapping`。输出用于历史对照，不重新计算分数、不保证模型重新生成完全相同的文本，也不是新的正式交付包。

## 结果和复现口径

- **每条录音的分数**：读取 `speech_result.scores.basic.cer.rate` / `wer.rate` 或 `speech_result.scores.normalized.cer.rate` / `wer.rate`。`rate=0.1` 表示 10%；同级保存替换、删除、插入、总错误数及参考字/词数。范围是本行录音/声道任务的全部评分块，`scope="all_scoring_blocks"`；`evaluation="none"` 时 `scores=null`。原块级分数仍在 `speech_result.blocks[].scores`。
- **阶段文件**：查看 `self.out/steps/`；以字段和阶段内容判断结果，不依赖固定 step 编号。TTS 的第 5 步保存过滤前评分，第 6 步为保留样本。
- **评分**：`basic` 做基础文本清理；`normalized` 增加数字、字形等规则。两者都保留原文；繁转简只在显式设置 `chinese_script="simplified"` 时启用。汇总 CER/WER 使用 `sum(errors) / sum(reference_units)`，不平均各块 rate；空参考产生的插入仍计入错误数。
- **过滤**：ASR generate 根据本行全部评分块的总错误数／总参考单位数筛选整行录音或声道任务；通过时保留全部已有片段，不再生成块级 `selection`，后续翻译/润色使用全部片段。TTS 按合成样本整行筛选。两者均保留筛选前的评分步骤，不重算分数，不删除音频。跨行的多音轨会议不自动分组，整行筛选不等于整场会议筛选。过滤后的数据不能当作完整 benchmark 汇总。
- **过滤边界**：无参考评测的 ASR 行（`evaluation=none`）直接通过；有参考但评分缺失会报错，错误率为 `null`、非数值、非有限值或负数时不通过。若所有 ASR 行都被排除，输出空 JSONL，结束本次流程，不再执行翻译、翻译评分、润色或时间映射，也不生成本轮翻译汇总。筛选阈值或口径改变时使用新输出目录。
- **时间**：benchmark/ASR generate 仅在输入需要来源映射时生成 `mapped_speech_result`。RAG 当前引用规范化输入音频的时间，不自动映射到裁剪前的文件。
- **恢复**：有 `resume` 的流程只在原输入、模型、参数、开关和目录都一致时继续；保留规范化音频、片段和 `progress/`。评分及部分下游工作可能重新执行，resume 不保证所有阶段均跳过，也没有完整配置指纹检查。
- **指标边界**：TTS 的回听 CER/WER 衡量内容一致性，包含 ASR 自身误差，不衡量自然度或音色相似度；说话人标注也不会自动把普通 CER/WER 变成说话人归属指标。
