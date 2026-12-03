# idea1补充实验：报警与一致区域盲核

固定报告：evidence/capacity/asr_screening_supplement/report.md。latest.json指向冻结运行。原120为开发差异，24为额外新差异，不是已有金标。

规则和预测已冻结，无网络或新模型调用。freeze投影不含金标/人工回放/备注的证据；predict只读投影；evaluate才载入人工标签。不要修改冻结rules.py或按金标反选阈值；下一版应重新版本化。原final_verdict保留，预测未报警不代表正确。

## 人审导入

实验B打开agreement_blind.html，先听音再看文字。填写逐片段相符/共同错/不确定；另逐录音检查共同漏词。两类片段可能重叠，分别统计。新24仍使用asr_step_one/blind_review.html，先盲核再看预测；已有120无需重标。

填写标注人并下载JSON，保存到/data/lsr下。blinded仅在标注前未看模型预测/分数/分组时使用；exposed表示看过，unknown表示无法确认，后二者不称独立盲测。

    /data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/asr_screening_supplement/review.py agreement /data/lsr/agreement_blind_annotations.json --exposure blinded
    /data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/asr_screening_supplement/review.py differences /data/lsr/step_one_blind_annotations.json --exposure blinded

结果写入本run/human_reviews，原件与哈希保留，不修改预测。导入上下文错误需独立上下文判断、可定位引文和ASR可见性，不能由音频YES直接推导上下文无错。当前报告B为待核验null，导入结果另存metrics.json，不覆盖历史审阅。

## 离线核验

    /data/lsr/envs/dataflow/bin/python -B -m unittest discover -s /data/lsr/dataflow/scripts/asr_screening_supplement -p test_supplement.py

若需刷新冻结产物展示，可运行run.py evaluate及finalize.py，不触发模型。当前第76的文本去重复导致完整规则漏报，保留失败不修改本版。新24无人审时不可宣称独立验证通过。
