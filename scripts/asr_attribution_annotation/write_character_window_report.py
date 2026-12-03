#!/usr/bin/env python3
"""Render the character-window experiment without modifying frozen inputs."""
import json
from pathlib import Path
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parents[2]
OUT = BASE/'evidence/capacity/asr_audio_evidence_feasibility/q0_character_window'
NAMES = {'full':'整句', 'char1':'差异＋前后各1字', 'char2':'差异＋前后各2字'}


def read(name):
    return json.loads((OUT/name).read_text())


def pct(x):
    return 'null' if x is None else f'{x:.2%}'


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |',
                      *['| '+' | '.join(str(x) for x in row)+' |' for row in rows]])


def confusion(summary, group, field):
    return table(['范围','TP','FP','FN','TN','精确率','召回率','F1'],
        [[NAMES[v],*[summary[group][v][field][k] for k in ('TP','FP','FN','TN')],
          *[pct(summary[group][v][field][k]) for k in ('precision','recall','f1')]] for v in NAMES])


def main():
    s=read('summary.json');rows=read('per_case.json');preds=read('predictions.json');changes=read('changes_at_003.json')
    coverage=table(['范围','预测错','预测对','待定','有方向/共同118条','覆盖率','两路冲突'],[
        [NAMES[v],*[s['fixed_003'][v]['common_integrated']['prediction_counts'].get(k,0) for k in ('ERROR','CORRECT','EMPTY')],
         str(sum(s['fixed_003'][v]['common_integrated']['prediction_counts'].get(k,0) for k in ('ERROR','CORRECT')) )+'/118',
         pct(s['fixed_003'][v]['common_integrated']['coverage']),s['fixed_003'][v]['common_integrated']['conflict_count']] for v in NAMES])
    best=table(['范围','q0阈值','TP/FP/FN/TN','精确率','召回率','F1','覆盖率'],[
        [NAMES[v],s['best_development'][v]['q0_threshold'],
         '/'.join(str(s['best_development'][v]['common_integrated'][k]) for k in ('TP','FP','FN','TN')),
         *[pct(s['best_development'][v]['common_integrated'][k]) for k in ('precision','recall','f1','coverage')]] for v in NAMES])
    ranking=table(['范围','单侧发音标签中选对','比例'],[
        [NAMES[v],str(s['audio_single_sided_ranking'][v]['correct'])+'/49',pct(s['audio_single_sided_ranking'][v]['accuracy'])] for v in NAMES])
    added=table(['范围','原待定→有方向','与人工综合一致','与人工综合相反','人工综合不确定'],[
        [NAMES[v],*[s['transitions'][v][k] for k in ('newly_directed','matches','contradicts','unknown')]] for v in ('char1','char2')])
    selected_examples=[]
    label={'REFERENCE_ONLY':'仅R','HYPOTHESIS_ONLY':'仅H','BOTH_COMPATIBLE':'双方相容','UNCERTAIN':'不确定','NEITHER_COMPATIBLE':'双方不符'}
    for r in rows:
        if r['page_index'] not in (26,34,55,81,82,86,107):continue
        selected_examples.append([r['page_index'],(r['reference'] or '∅')+'／'+(r['hypothesis'] or '∅'),
            *[f"{r['scores'][v]['reference_context']['delta']:+.6f}" for v in NAMES],
            label[r['human']['human_audio']],label[r['human']['human_integrated']]])
    examples=table(['页','R／H','整句delta','±1字delta','±2字delta','人工发音','人工综合'],selected_examples)
    detailed=[]
    for c in changes:
        if c['variant']=='char1' and c['newly_directed']:
            detailed.append([c['page_index'],(c['reference'] or '∅')+'／'+(c['hypothesis'] or '∅'),
                {'ERROR':'预测错误','CORRECT':'预测正确'}[c['prediction']],label[c['human_audio']],label[c['human_integrated']],
                '尚无法核实' if c['new_direction_matches_human'] is None else '一致' if c['new_direction_matches_human'] else '相反'])
    newcases=table(['页','R／H','新增方向','人工发音','人工综合','综合对照'],detailed)
    report=f'''**idea1：原120条“差异＋相邻字符”局部q0平均实验**

更新：{datetime.now(timezone.utc).isoformat()}。**局部平均能增加方向，但尚未证明改善筛错：固定0.03时，±1字覆盖率从55.93%升到63.56%，错误正类F1从68.97%降到64.29%。调整局部阈值到0.05后，开发F1为69.05%，与整句68.97%近似持平。保留原规则，局部版本作为实验结果。**

[逐条分数与人工对照CSV](per_case.csv) · [完整JSON](per_case.json) · [预测变化CSV](changes_at_003.csv) · [全部阈值CSV](threshold_grid.csv) · [指标JSON](metrics.json) · [摘要JSON](summary.json) · [预先记录的方案](evaluation_plan.json) · [来源协议](protocol.json) · [核验](verification.json)。

**数据与对照范围**

复用q0运行`38f2197be41b3186ba02`的120条完整前向逐帧NLL、文本运行`2865ce7d43b601cd6dc9`的120条量化输出，以及用户的两阶段v2复标。没有模型推理、重新编码、音频合成或新增费用；没有改写原始标注、冻结分数、旧报告或当前筛错规则。会议和新增24条独立样本没有参与。

第65条hypothesis对齐无效；第74条对齐包含“2016”等多字符项，无法按一字一个时间段索引。两条仍导出，局部结果为NOT_EVALUATED，不猜时间戳，也不自动回退整句。因此主表在**相同118条**上比较三种范围，不能把局部118与原整句120直接比较。

118条中人工综合可裁决96条：有错52、无错44；另22条未知。发音可裁决112条：仅R23、仅H26、双方相容63；另6条未知。原120条全部完成v2复标，旧版114 confirmed／6 draft状态仍保留，但不再决定新版分母。第37条人工综合更正为R沿用；其余澄清原话保留，未擅自改标签。

整句120条的原结果也重新核对：TP31/FP5/FN22/TN40、F1 69.66%，与原冻结结果完全相同；主表整句118条为TP30/FP5/FN22/TN39，差别仅来自共同可评范围。

**窗口与评分定义**

每侧按原差异字符范围定位，去除标点和空白后向前后各扩1字或2字；在两侧既有强制对齐上分别取范围，再以两侧时间并集形成一个连续音频窗口。R和H使用完全相同的帧集合。空候选使用插入位置相邻字符，并与非空侧范围合并；句首句尾按实际可用字符截断。未额外加入固定秒数padding。

保留原完整候选、原始音频编码和全部历史条件，只对已存逐帧NLL重新取平均：`delta = mean(NLL_H[t] - NLL_R[t])`。主分析沿用reference其余文字作为共同上下文；hypothesis共同上下文另作敏感性分析。平均NLL单位仍为nat/token。

字符时间范围映射至名义80ms帧网格，取与窗口相交的帧，浮点边界容差1e-9个帧。±1字窗口时长中位数0.72秒／9帧；±2字1.12秒／14帧；原120完整音频时长中位数5.22秒。这只是完整前向的局部聚合，不是重新裁音频评分，也不是字级概率。

118条是对齐格式和边界可用，**不表示对齐已由人工认证**。两种局部范围各有25条包含零时长对齐字符，逐条保留提示；没有为这些字编造时长。tokenizer感受野／延迟、强制对齐拟合误差仍未校准，尤其可能影响空候选、重复和起音。

所有窗口和全部阈值预测先保存，然后关联人工标签评价。之前已经看过120条开发数据，因此这里的方案冻结不构成独立测试预注册。

**固定阈值：方法一，文本1、q0 0.03**

文本方向按delta≥1偏R、≤−1偏H；q0按delta>0.03偏R、<−0.03偏H。两路相反留空；只有一路有方向则跟随该路；两路均无方向留空。R对应疑似ASR错误，H对应预测正确，均为待检验的相对偏好。

{coverage}

按人工综合判断，以ASR错误为正类：

{confusion(s,'fixed_003','common_integrated')}

TP是报警且人工有错；FP是报警但人工支持ASR；FN是人工有错但规则判对或留空；TN是人工支持ASR且规则未报警。留空仍按未报警计入FN/TN，不变成“确认正确”。人工综合未知的22条不进四格；三版报警中分别有5、7、7条尚无法核实。

±1字增加的方向并未同步增加真错召回：两路冲突从11条升至21条，部分原文本报警被反向q0抵消。局部信号更强，也可能让原来较弱的不一致越过阈值。

以明确ASR正确为正类，另列同一96条的结果；只将CORRECT视为预测正类，EMPTY与ERROR均为非正类：

{confusion(s,'fixed_003','common_correct_positive')}

因此±1字提高了“预测正确”的召回和F1，但精确率从75.00%降至70.97%，且错误正类F1下降。不能只用覆盖率或其中一个F1判断整体改进。

**单看q0与第一阶段发音是否更一致**

不使用文本，按q0偏R报警、偏H判对、未过阈值留空；用第一阶段发音核对，正类是人工仅支持R，双方相容属于ASR发音被支持。三个版本均在同一118条／112条可裁决发音标签上：

{confusion(s,'q0_only_003','common_audio')}

q0单独有方向从46/118增至83/118（±1字）、73/118（±2字），同时FP由7增至17、12。63条双方发音相容记录中，强行偏一侧的数量为11、32、27，其中偏R的数量为5、13、9；相对偏好不能据此否定H的音频相容性。

完全不设门槛，仅在49条人工发音单侧标签上看较低NLL能否排对：

{ranking}

这49条来自新版发音标签，不能与旧版37条单侧整段标注直接混比。此前11条未彻底澄清的发音／语义转写口径也没有被模型分数反向修改。

按现有审计，99条满足首次局部独立判断标志；只看该子集的q0单独筛错F1为54.05%／55.32%／53.66%，对应TP/FP分别10/6、13/13、11/9。±1字多找到3条发音错误，也多报7条；这仍不足以证明局部窗口整体更可靠。详见metrics.json的strict_first_local_audio。

**哪些原待定项获得了方向**

{added}

±1字新增19条方向，同时10条原有方向变为留空，净增9条；±2字新增15条、7条原有方向变为留空，净增8条。这里均只计共同118条，不把65／74的不可评混入留空。新方向的综合判断一致率为8/14=57.14%和6/10=60.00%，其余5条各自尚无法核实。

±1字全部19条新增方向如下，发音与综合标签分列：

{newcases}

部分有解释价值的分数对照，正值偏R、负值偏H：

{examples}

第55条“不／空”和第86条“只／是”获得了与两层人工答案一致的方向。第81条“已经／空”在±1字时错误偏R，±2字又偏H，说明窗口长度能改变方向。第82条“啊／空”人工认为双方相容，±1字却跨过报警阈值。第34条“践／验”的局部偏H与第一阶段发音一致，却与综合R相反；保留用户“听音更像yan4”的澄清，不将其简单归为发音模型错误。第26条也存在方言与层次分歧；第107条发音双方相容、综合支持R，局部q0偏H不能替代上下文核验。

**阈值探索：文本固定1，仅比较预先记录的q0网格**

网格为0、0.01、0.02、0.03、0.05、0.08、0.10、0.15、0.20。每种范围按共同118条的综合错误F1选最高点；并列先选FP少，再选接近0.03、较小阈值。q0单独也完整计算相同网格，但没有用发音标签另选一个“最佳”阈值来替代主表。

{best}

±1字在0.05时F1 69.05%，比整句68.97%只高约0.08个百分点：少1个TP、少2个FP；不能认定更优。±2字最高点位于本次网格上界0.20，F1与整句相同，不表示已经找到全局最优。本轮没有看到结果后继续扩展网格。

全部27组融合结果和27组q0单独结果见threshold_grid.csv。阈值在开发集上选择，不能把这些最高分当作独立测试成绩，也没有据此更新会议规则或生成新版会议预测。

**敏感性、限制与后续建议**

暂缓已有11条澄清样本，仅改变人工评价分母、不改变预测，固定0.03的综合错误F1依次为71.79%、66.67%、70.27%，仍没有显示±1字改善筛错。名单保存在summary.json。第37条明确更正保留参与。

改用hypothesis共同上下文，固定0.03下整句／±1字／±2字各有2／4／4条融合预测变化；页码分别[48,99]、[26,77,78,99]、[26,69,77,99]。同一窗口的分数仍可能受其余文本影响，详细指标保存在alternate_common_context。

本轮支持的结论是：局部聚合可以放大分差、减少待定，但也放大误报并改变冲突；没有足够证据直接替换当前整句评分。可保留±1字、阈值0.05为后续候选，优先检查第81条等窗口敏感例与零时长／重复定位问题。会议片段更长，短音频结果不能直接否定或证明会议中的效果；若继续到会议，应固定候选方案后在小批会议上比较，并核验新增方向。

**复现与核验**

代码：[计算脚本](/data/lsr/dataflow/scripts/asr_attribution_annotation/compare_character_windows.py)、[边界测试](/data/lsr/dataflow/scripts/asr_attribution_annotation/test_character_windows.py)、[独立核验](/data/lsr/dataflow/scripts/asr_attribution_annotation/verify_character_windows.py)。从项目根运行`PYTHONDONTWRITEBYTECODE=1 python3 scripts/asr_attribution_annotation/compare_character_windows.py`，然后运行write_character_window_report.py与verify_character_windows.py。固定协议拒绝输入或评分代码变化，避免静默覆盖不同实验。

11项边界测试通过，覆盖空候选、标点坐标、句边界、多字符对齐、坏时间戳、零时长提示、帧边界、窗口外分数扰动不影响局部均值、阈值冲突及缺失/未知分母。独立核验重新计算窗口帧集合、逐帧均值、全网格方向与四格；核对源记录、音频、原120预测和原指标。代码与来源哈希随产物保存。本次未进行新听音、模型调用或真实浏览器测试。
'''
    (OUT/'report.md').write_text(report)
    (OUT/'write_character_window_report.snapshot.py').write_bytes(Path(__file__).read_bytes())
    print(OUT/'report.md')


if __name__=='__main__':
    main()
