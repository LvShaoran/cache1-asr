# idea1 v2 复标后的冻结规则评价

报告：`evidence/capacity/asr_audio_evidence_feasibility/reannotation_v2/evaluation/report.md`。

`evaluate.py`验证用户v2原件及澄清来源哈希，重放旧screening-v1的144条无金标特征并与冻结预测逐项比对，只对原120条做新版发音评估。模型调用0，不修改旧结果、用户标注或冻结规则。输出8个明确标注分母的统计口径、逐差异CSV/JSON及46条NLL开关变化。

主口径采用当前第一阶段原始答案；首次答案与99条满足页面局部条件的子集另列。12条澄清记录统一暂缓的分析是保守敏感性检查，不把12条都认定为误标，不选择性删误报，也不生成新人工金标。上下文与综合判断不混入音频真值。旧114对照及原6草稿现有v2结果单列，禁止把旧0/56当新分母结论。

`report.py`只从本轮机器产物生成详细报告和63条双方发音相容的上下文候选清单。上下文真实ASR可见性全部UNKNOWN，独立认证的上下文精确率/召回率留空；保留已有人工上下文判断，提供描述性对照而非准确率。原24新差异和实验B无本轮导入标签，不填造结果。

复现（工作目录`/data/lsr`）：

```bash
python -B dataflow/scripts/asr_reannotation_evaluation/evaluate.py
python -B dataflow/scripts/asr_reannotation_evaluation/report.py
python -B -m unittest discover -s dataflow/scripts/asr_reannotation_evaluation -p 'test_*.py'
```

8项测试覆盖A/B映射、未核实报警分母、暂缓保留样本与预测、待定计漏检、零报警精确率null、双错单列、上下文未评估以及真实产物分母和综合判断不得替代音频金标。`protocol.json`保存原导出时间（不以评估时重新派生的exported_at冒充）、来源哈希及评价定义；`verification.json`保存冻结重放/旧指标复现/原件未改核验。
