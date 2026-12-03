# idea1 原120条：局部发音 → 上下文复标 v2

入口：`evidence/capacity/asr_audio_evidence_feasibility/reannotation_v2/human_annotation_v2.html`。音频、历史和代码全部内嵌，复制这一个 HTML 到本机后用 Chrome/Edge 打开即可离线标注。无需启动服务、TTS 或文本 LLM。

## 开始与续标

1. 已内置原 `idea1_annotations_1-120.json` 全部120条历史，114 confirmed、6 draft。首次进入新版120条全部“尚未复标”，旧答案不预填。
2. 如需重新载入原文件，点击顶部“导入旧 JSON / v2 进度”。旧文件经样本、差异范围、音频哈希和 A/B 映射校验后只更新历史，不覆盖新版作答；此前历史仍归档保存。
3. 从第1条开始，点击“播放局部音频”，直接勾选 A/B 两侧发音、定位质量及本阶段置信度。保存第一阶段后开放整句。第二阶段填写上下文结论、证据来源、置信度及综合判断。听感可直接多选，补充文字可选。支持在原句点击线索起始字和结束字、确认蓝色片段后添加引文，也可输入原句片段；争议文字不能给自身作证。
4. 历史资料默认折叠。提前查看或播放整段可以继续标注，但会留下时点和实际播放区间。全部选项均直接展示，无下拉选择框。
5. 顶部分别显示两阶段和整条完成进度。刷新恢复同一浏览器、同一路径下的新版进度；“从下一条未完成继续”定位待标项。
6. 定期点“导出 v2 标注 JSON”。文件名为 `idea1_reannotation_v2_1-120_<时间>.json`，只完成第一阶段也能导出。换设备、移动HTML或清理浏览器存储后，用此JSON恢复。浏览器本地存储不替代导出备份。

新版独立自动保存键：`idea1-two-stage-reannotation-v2:<dataset_id>`。原页面、原JSON、旧自动保存键和实验快照不改。导入v2替换已有新版进度前提示备份。检测另一标签页写入时停止覆盖，允许导出当前进度。

118条有现存局部窗口，直接从原WAV按样本切取、保留既有160ms邻近声音。第65、74条时间范围不可用，不伪造裁剪；可标“局部不可判断”，或手动完整播放辅助。插入/删除位置采用已有邻字定位，显示可靠性提醒，须由听音者检查是否截断目标。原数据仅有单句，ASR线索可见性元数据为UNKNOWN，不补造会议上下文。

## 数据分层与比较

JSON `schema_version=2.0.0`，同一 `candidate_id` 对应：

| 字段 | 含义 |
|---|---|
| `cases` | 原样本/差异ID、真实A/B映射、原句/范围、音频哈希、局部窗口来源和ASR可见性；真实角色只供程序使用 |
| `history` / `history_archive` | 当前及历次导入的完整旧标注；原114 confirmed不计新版金标 |
| `reannotations[id].stage1` | 本轮发音draft、submitted、首次first、每次提交revisions |
| `reannotations[id].stage2` | 上下文判断、引文及坐标、听音依据、置信度和独立integrated综合判断 |
| `reannotations[id].edits` | 首次提交后的改动、改动前答案及当时是否已看上下文 |
| `history_views` / `context_views` / `playback`（每条内） | 查看时点与范围；播放请求范围、实际听到区间、跳转/倍速；两阶段首次提交保存当时快照 |
| `descriptive_metadata[id]` | 沿用与补充的备注、口音、拼音、风险等描述；旧整段置信度和新版两阶段置信度分列 |
| `analysis[id]` | 根据首次答案及首次暴露快照派生的比较标记，不是自动最终裁决 |

两侧原始选择为 YES / NO / UNCERTAIN；独立保留后才按真实映射派生 REFERENCE_ONLY / HYPOTHESIS_ONLY / BOTH_COMPATIBLE / NEITHER_COMPATIBLE / UNCERTAIN。任何一侧无法确定，派生结果为UNCERTAIN；另一侧原答不会丢失。`analysis.stage1_audio_support`来自首次发音，`analysis.integrated_support`来自首次完整信息综合判断；后者不得作为纯声学金标。

区分“局部即可判断”和“获得更多信息后才判断”时：

- `classification=LOCAL_PRONUNCIATION_RESOLVED`：首次两侧均能明确判断，定位有效；提交前未查看历史/全文、未播放整段。`local_only=true`只表示本轮页面轨迹满足这些条件，不保证完全没有听到相邻语义。
- `classification=RESOLVED_AFTER_CONTEXT`：符合上述局部条件，但首次至少一侧不确定；第二阶段综合判断两侧明确。这可能来自文字或整段听音，应再按`stage2.first.answer.evidence_source`及播放记录拆分。
- `candidate_disambiguated_after_context=true`：首次两者发音均相容，综合判断才仅支持一侧。此时局部发音关系本身已可判断，分类仍可能是LOCAL_PRONUNCIATION_RESOLVED；该布尔字段单独识别“上下文才选定具体候选”。
- `STAGE1_EXPOSURE_OR_LOCALIZATION_LIMIT`：提前看历史、听整段或定位不可靠等，不能列入严格局部子集。相关`*_before_stage1`布尔字段和实际区间可逐条核对。
- `STILL_UNCERTAIN_OR_PARTIAL`、`NOT_REANNOTATED`保留不确定及未完成。`progress`和每条`status`判断是否完成，不能只看分类。

`analysis`固定比较两阶段各自首次提交；修订后的当前答案在draft和revisions中另取。纠正第一阶段会使第二阶段待重新确认，旧首次答案不变。旧备注完整保留，沿用只影响描述字段；历史置信度明确标为“旧版整段判断置信度”。

标注者过去已听过这120段，页面无法消除记忆；此设计是分阶段复标，不宣称首次接触录音的独立盲测。新24条仍使用`asr_step_one/blind_review.html`；实验B仍使用`asr_screening_supplement/agreement_blind.html`。

## 生成与验证

在 `/data/lsr` 下：

```bash
python -B dataflow/scripts/asr_attribution_annotation/v2/build_page.py
node dataflow/scripts/asr_attribution_annotation/v2/test_core.cjs
node dataflow/scripts/asr_attribution_annotation/v2/test_browser.cjs
```

`build_page.py`复用原页面core校验、源音频、有效SED记录与q0旧运行中已存定位，只生成独立产物。`core.js`负责验证、版本化状态、导入导出和比较；`app.js`负责交互；`page.html`是离线模板。构建哈希和原文件未改变检查在`build_verification.json`、`protected_files.json`。

浏览器测试使用本机现有Chromium和Node原生CDP，独立临时profile位于`/data/lsr/tmp/reannotation_v2_browser/`，不读写用户真实进度。测试填写的是合成操作答案，不是人工标注，未嵌入交付页。已完成的真实浏览器操作明细在`browser_failure.json`的results中，共10项通过，包含用户要求的完整导入→播放→两阶段保存→刷新→导出再导入流程；同音、空候选、无时间戳、旧draft与提前查看历史也已检查。最后的修订次数断言因测试复用第1条同音样本而出现3次对预期2次的失败，已修正测试样本选择，但受当前沙箱禁止浏览器进程限制未完成最终复跑，也未生成截图。首次答案与修订的独立逻辑测试通过。`delivery_verification.json`如实汇总交付核验范围，不将整个浏览器测试套件记为全通过。

可在导出后只读校验并查看分组计数：

```bash
node dataflow/scripts/asr_attribution_annotation/v2/validate_export.cjs /完整路径/idea1_reannotation_v2_1-120_时间.json
```

这不会导入旧实验金标或改动任何输入；分析采用首次提交，修订记录仍保留供单独检查。

2026-11-19：修复保存反馈只在页顶不可见的问题。两阶段保存按钮旁直接显示校验缺项或完成提示；原句引文添加也就地反馈；明确文字引文、听音依据与必填项。原校验规则、dataset_id、独立自动保存键保持不变，草稿与旧v2导入兼容。17项逻辑测试、JS语法、提示节点与原文件哈希检查通过；本次界面改动未重新执行真实浏览器测试。

2026-11-19交互简化：原句证据改为点击起始字、结束字，蓝色预览后添加；争议字不可选，仍校验引文不可跨争议。听感增加方言/口音、多人重叠、模糊不清、噪声、连读、口吃、截断、清楚、其他多选，保留原有文字作为可选补充。audio_evidence.tags是可选新增字段；旧v2不含tags也可导入，首次答案不迁写。线索不足或双方各有解释时，听音依据允许仅勾听感；单侧支持或双方冲突仍需具体线索/位置，标签不充当方向证据。20项逻辑测试、JS语法、HTML节点及旧下载JSON导入通过；本次未重新执行真实浏览器交互测试。自动保存键及dataset_id不变。
