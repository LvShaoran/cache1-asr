# 方法一会议446处：原120条布局的两阶段复核

入口：[human_annotation_v2.html](/data/lsr/dataflow/evidence/capacity/asr_meeting_screening/reannotation_v2/human_annotation_v2.html)。离线包：[meeting_equal_review_v2.zip](/data/lsr/dataflow/evidence/capacity/asr_meeting_screening/reannotation_v2/meeting_equal_review_v2.zip)。打开HTML时保留同目录audio_assets文件夹；压缩包先解压再打开。

用户明确纠正为方法一、冲突留空，阈值文本1、q0 0.03。只从冻结prediction_comparison/per_case.json选会议的CORRECT/ERROR共446处：AISHELL正确91/错误95，AliMeeting正确160/错误100。不是语义优先的497处，也不包含原120条、冲突/双拒选/缺失条目。

源码以scripts/asr_attribution_annotation/v2的page.html/app.js/core.js为基础独立复制修改，原文件保留。保持原两阶段卡片、直接显示的勾选项、证据点击、首次答案/修订、保存按钮旁错误提示、独立综合判断、自动保存及进度导入导出。会议新增相邻发言及不同近讲轨播放，空候选、无有效窗口和先前查看信息均保留。

页面不内嵌模型方向/分数/理由；真实A/B映射存在数据中供导出评估，但不在人工界面显示。review_manifest.json在页面外单独保留冻结预测与原序号连接。该清单是按模型明确输出预选的子集，其人工复核不能代替全部会议差异的召回评估。

本页没有历史人审答案预填，使用schema_version=meeting-review-2.0.0；自动保存键为idea1-meeting-equal-review-v2加dataset_id；导出文件前缀idea1_meeting_equal_review_v2_446_。不接受原120或旧会议审核JSON。保存仅在当前浏览器，导出JSON后需用户交回，不自动上传。

所有音频使用原16kHz、单声道、PCM16内容，162个30秒块以本地JS中的base64保存，按需载入、组合成限定时间范围的WAV Blob。播放局部时播放器无法通过拖动进度访问整场音频；完整本段和相邻发言单独操作并记录。没有HTTP音频链接、fetch或网络模型调用。关闭页面不会有后台音频任务。

局部时间是原双侧逐字对齐的并集，加前后0.4秒、最短1.2秒。非逐字映射、缺失/零时长目标、无法锚定的空候选或并集超过12秒时明确不可用；374处可用、72处不可用。强制对齐仅供定位，仍需标注者确认目标完整。坐标统一为各轨会议录音秒数，跨轨物理同步未重新测量。

在/data/lsr/dataflow下生成及核验：

```bash
PYTHONDONTWRITEBYTECODE=1 python scripts/asr_meeting_screening/reannotation_v2/build_page.py
PYTHONDONTWRITEBYTECODE=1 python scripts/asr_meeting_screening/reannotation_v2/verify.py
```

只读校验用户导出：

```bash
node scripts/asr_meeting_screening/reannotation_v2/validate_export.js /path/to/idea1_meeting_equal_review_v2_446_export.json
```

verify.py运行15项Node核心/DOM与媒体事件模拟检查，覆盖保存、局部PCM、证据、刷新恢复、JSON导入导出、空候选、无定位、身份篡改、跨轨听音和首次答案保留；另核对全部样本、文件SHA、162音频块与原PCM、ZIP完整性。测试作答只在进程内，不进入交付页面或金标。

真实浏览器测试按用户此前指示保持暂停。本轮没有声称实际浏览器渲染、播放、下载或file://运行已通过；实际范围见交付目录delivery_verification.json。
