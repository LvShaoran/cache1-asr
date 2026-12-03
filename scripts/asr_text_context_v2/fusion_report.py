"""Readable report for the frozen offline fusion comparison."""
from collections import Counter
from pathlib import Path


def pct(value):
    return 'null' if value is None else f'{value*100:.2f}%'


def esc(value):
    return str(value).replace('|', '／').replace('\n', ' ').replace('\r', '')


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |'] + [
        '| ' + ' | '.join(esc(x) for x in row) + ' |' for row in rows]


def write_report(out, protocol, summary, selected, grid, detailed, changes):
    from evaluate_fusion import LABELS, METHODS, PRED, exact_f1, selection_key
    names = {'baseline_equal':'方法一·原阈值', 'baseline_q0_first':'方法二·原阈值',
             'best_equal':'方法一·开发最优', 'best_q0_first':'方法二·开发最优'}
    baseline_a, baseline_b = selected['baseline_equal'], selected['baseline_q0_first']
    best_a, best_b = selected['best_equal'], selected['best_q0_first']
    main = best_a['integrated']
    a, b = baseline_a['integrated'], baseline_b['integrated']
    f1_gap_pp = abs(best_a['integrated']['f1'] - best_b['integrated']['f1']) * 100
    lines = ['# idea1：两路平等与q0优先的筛错比较', '',
             f"更新：{protocol['started_at']}。完成120条开发差异、两方法各36组阈值的离线计算。**开发集最优F1：方法一{pct(best_a['integrated']['f1'])}，方法二{pct(best_b['integrated']['f1'])}，相差仅{f1_gap_pp:.2f}个百分点；不足以认定泛化优劣，尚未进行独立测试。**", '',
             '[完整阈值表](threshold_grid.csv) · [所选四组指标](selected_metrics.json) · [全量逐差异JSON](per_difference.json) · [预测变化CSV](prediction_changes.csv) · [误报漏报与空项入口](cases.md) · [规则和冻结来源](protocol.json) · [核验](verification.json)', '',
             '## 1. 数据与人工更正', '',
             '复用文本运行`2865ce7d43b601cd6dc9`全部120条量化输出及q0运行`38f2197be41b3186ba02`整句NLL。没有重跑LLM、TTS、ASR或q0，没有新增费用。所需实验代码和证据仍在；本轮使用独立的标准库分析入口，无需恢复被删除的生产代码。', '',
             '第37条“七年级嘞／一年级的”，用户明确更正“这个改一下，人工综合是R”。本轮通过[更正记录](human_corrections.json)将综合判断由H改为R；原始复标JSON、旧报告及首次答案保持原样，逐条结果同时保存更正前后标签。它现在属于真实错误，基线方法一对它的报警由FP变为TP。', '',
             f"综合判断：**有错{main['positives']}、无错{main['negatives']}、不确定{main['unknown']}，可裁决{main['labeled']}/120**。原综合R50/H37/双方相容9/双方不符2/不确定22，更正后R51/H36/双方相容9/双方不符2/不确定22。错误正类=R+双方不符；无错负类=H+双方相容。", '',
             '120条均已完成v2复标，所以本次不再使用旧版114条分母；旧6条draft的历史状态不妨碍其已完成的v2答案进入本次对照。第一阶段发音标签为R24/H27/双方相容63/不确定6，另列诊断。综合判断可能包含语义与口语转写口径，不等于纯发音真值。', '',
             '此前12条澄清中第37条已有明确更正。其余11条的原答案与澄清原话同时保存；主表不擅自改标签，并提供暂缓这11条的敏感性结果。暂缓集合：'+str(summary['unresolved_clarification_pages'])+'。', '',
             '## 2. 两种预测规则', '',
             'R/H代表相对偏向reference/hypothesis，NONE代表没有达到方向门槛。输出“预测错误／预测正确／空”均为待验证预测，不修改已有final_verdict；相对偏好不能证明候选绝对正确，也不能独立识别双方都错。', '']
    lines += table(['文本','q0','方法一：两路平等','方法二：q0优先'],
                   [(r['text'],r['q0'],PRED[r['equal']],PRED[r['q0_first']]) for r in protocol['plan']['rule_table']])
    lines += ['', '同一阈值下，两方法仅在两个明确反向的组合不同。方法一留空；方法二跟随q0。两路均无方向时都留空。', '',
              '文本delta=reference得分−hypothesis得分，delta≥t偏R、delta≤−t偏H；q0 delta=hypothesis NLL−reference NLL，delta>q偏R、delta<−q偏H。其余无方向。文本包含等号，q0不包含等号；q0=0时也不会把严格零分差强行选边。', '',
              '## 3. 阈值选择与指标口径', '',
              '在本轮计算前保存[evaluation_plan.json](evaluation_plan.json)：文本阈值[1,2,3,4]，q0阈值[0,0.01,0.02,0.03,0.05,0.08,0.10,0.15,0.20]。每方法36组，共72组。先生成全部模型预测，再关联人工标签计算；阈值选优明确使用开发标签。之前已经看过开发案例，此冻结不是独立测试预注册。', '',
              '以综合判断的错误F1最高为目标；并列先取FP较少，再依次取文本阈值最接近2、q0阈值最接近0.03、较小文本阈值、较小q0阈值。所有F1并列组合保存在summary.json，不在看到结果后扩展网格。这里的“最优”仅指这个有限网格中的开发最优。', '',
              '人工不确定不进入TP/FP/FN/TN，但报警和空项数量仍按全部120条报告。空项按未报警参与筛错统计：人工有错时为FN、人工没错时为TN；这只评价报警行为，不能把空项改写成模型确认正确。FN/TN进一步拆分为“预测正确”和“空”两种来源。', '',
              'Precision=TP/(TP+FP)；Recall=TP/(TP+FN)；F1=2TP/(2TP+FP+FN)；Accuracy=(TP+TN)/(TP+FP+FN+TN)；FPR=FP/(FP+TN)；Specificity=TN/(FP+TN)。分母为0时记null；有真实正类但零报警时F1=0。覆盖率=(预测错误+预测正确)/120，空项率=空/120。', '',
              '## 4. 主结果：综合判断', '']
    lines += table(['设置','文本阈值','q0阈值','预测错/对/空','精确率','召回率','F1','误报率'], [
        (names[name], e['text_threshold'], e['q0_threshold'], '/'.join(str(e['integrated']['prediction_counts'][k]) for k in PRED),
         *[pct(e['integrated'][k]) for k in ('precision','recall','f1','fpr')]) for name,e in selected.items()])
    lines += ['', '四格数量与覆盖：', '']
    lines += table(['设置','TP','FP','FN','TN','准确率','特异度','覆盖率','空项率','报警中人工不确定'], [
        (names[name], *[e['integrated'][k] for k in ('TP','FP','FN','TN')],
         *[pct(e['integrated'][k]) for k in ('accuracy','specificity','coverage','empty_rate')], e['integrated']['unknown_alarms']) for name,e in selected.items()])
    lines += ['', '预测正确与留空的分开核对：', '']
    lines += table(['设置','预测正确但有错：FN','空项中的错误：FN','预测正确且无错：TN','空项中的无错：TN','预测正确中人工不确定','空项中人工不确定'], [
        (names[name], *[len(e['integrated']['pages'][k]) for k in ('FN_correct','FN_empty','TN_correct','TN_empty','unknown_correct','unknown_empty')]) for name,e in selected.items()])
    lines += ['', f"原阈值下，方法二相对方法一：TP变化{b['TP']-a['TP']:+d}、FP变化{b['FP']-a['FP']:+d}，F1从{pct(a['f1'])}变为{pct(b['f1'])}。这是固定阈值下只改变冲突处理的比较。本次两方法选出的最优阈值也恰好相同，因此最优两行之间仍仅是冲突处理不同；各方法从原阈值到最优阈值的变化才来自阈值调整。", '',
              '## 5. 阈值结果及相同召回点', '']
    for method in METHODS:
        ranked = sorted((e for e in grid if e['method']==method), key=selection_key)
        lines += [f"{METHODS[method]}：F1并列最优组合为`{summary['all_f1_ties'][method]}`。排名前5组：", '']
        lines += table(['文本阈值','q0阈值','TP','FP','精确率','召回率','F1','空项'], [
            (e['text_threshold'],e['q0_threshold'],e['integrated']['TP'],e['integrated']['FP'],
             *[pct(e['integrated'][k]) for k in ('precision','recall','f1')],e['integrated']['prediction_counts']['EMPTY']) for e in ranked[:5]])
        lines.append('')
    # Exact same TP => exact same recall, using the same 53 positive cases.
    per_method = {}
    for method in METHODS:
        by_tp = {}
        for e in grid:
            if e['method'] != method:
                continue
            tp = e['integrated']['TP']
            if tp not in by_tp or (e['integrated']['FP'], selection_key(e)) < (by_tp[tp]['integrated']['FP'], selection_key(by_tp[tp])):
                by_tp[tp] = e
        per_method[method] = by_tp
    common = sorted(set(per_method['equal']) & set(per_method['q0_first']), reverse=True)
    lines += ['以下仅比较**完全相同召回数**的网格点，每方法在该召回数下取最低FP。它们是开发集对照，不是独立测试结论。', '']
    lines += table(['TP/真实错误','方法一阈值(t,q)','方法一FP','方法二阈值(t,q)','方法二FP'], [
        (f"{tp}/{main['positives']}", f"({per_method['equal'][tp]['text_threshold']},{per_method['equal'][tp]['q0_threshold']})",per_method['equal'][tp]['integrated']['FP'],
         f"({per_method['q0_first'][tp]['text_threshold']},{per_method['q0_first'][tp]['q0_threshold']})",per_method['q0_first'][tp]['integrated']['FP']) for tp in common])
    lines += ['', '文本阈值降到1时会接纳原来仅差1分的弱偏好；原提示词允许纯重复/磕绊相差至多1分，因此这也可能让带重复标记的记录获得文本方向。本轮保留这些原始标记，没有临时添加按词、按页或按人工答案的豁免规则。分差更小不等于证据已被核实。', '',
              '## 6. 第一阶段发音对照', '',
              '以下使用同一四组预测。开发最优仍按综合判断选出，未针对发音标签重新调阈值。发音口径有错24、无错90、不确定6；其中双方相容63也属于音频允许的ASR输出。综合判断的上下文错误可能在这里表现为发音误报，所以这张表用于诊断，不与主表混为一项成绩。', '',
              f"第一阶段记录也不保证全部严格只听局部：按既有复标审计，仅{summary['local_only_first_count']}/120满足首次局部独立判断标志，其余含定位或信息暴露限制；本表使用当前保存的stage1答案，不冒充新的严格局部听音金标。", '']
    lines += table(['设置','TP','FP','FN','TN','精确率','召回率','F1','误报率','报警中不确定'], [
        (names[name],*[e['audio'][k] for k in ('TP','FP','FN','TN')],*[pct(e['audio'][k]) for k in ('precision','recall','f1','fpr')],e['audio']['unknown_alarms']) for name,e in selected.items()])
    lines += ['', '## 7. 暂缓11条澄清的敏感性分析', '',
              '暂缓只影响人工评价分母，不改任何预测，也不重新选阈值。第37条已明确更正，保留参与。以下是综合判断口径；第一阶段对应结果见clarification_sensitivity.json。', '']
    lines += table(['设置','有错/无错/不确定','TP/FP/FN/TN','精确率','召回率','F1','报警中不确定'], [
        (names[name],'/'.join(str(e['integrated_hold11'][k]) for k in ('positives','negatives','unknown')),
         '/'.join(str(e['integrated_hold11'][k]) for k in ('TP','FP','FN','TN')),
         *[pct(e['integrated_hold11'][k]) for k in ('precision','recall','f1')],e['integrated_hold11']['unknown_alarms']) for name,e in selected.items()])
    lines += ['', '## 8. 原阈值的七条冲突：q0优先改变了什么', '']
    conflicts = [r for r in detailed if r['page_index'] in summary['fixed_threshold_conflict_pages']]
    lines += table(['页','reference／hypothesis','文本R/H分','q0 delta','方法一','方法二','人工综合','人工发音'], [
        (r['page_index'],(r['reference'] or '∅')+'／'+(r['hypothesis'] or '∅'),f"{r['score_reference']}/{r['score_hypothesis']}",f"{r['q0_delta']:+.6f}",
         r['predictions']['baseline_equal']['prediction_cn'],r['predictions']['baseline_q0_first']['prediction_cn'],LABELS[r['human_integrated']],LABELS[r['human_audio']]) for r in conflicts])
    best_conflicts = [r for r in detailed if r['predictions']['best_equal']['conflict']]
    added_alarms = [r for r in best_conflicts if r['predictions']['best_q0_first']['prediction']=='ERROR']
    accepted = [r for r in best_conflicts if r['predictions']['best_q0_first']['prediction']=='CORRECT']
    def pages_for(rows, labels):
        return [r['page_index'] for r in rows if r['human_integrated'] in labels]
    positive = ('REFERENCE_ONLY','NEITHER_COMPATIBLE')
    negative = ('HYPOTHESIS_ONLY','BOTH_COMPATIBLE')
    lines += ['', f'最优阈值下共有{len(best_conflicts)}条明确冲突，方法一全部留空，方法二全部跟随q0：', '']
    lines += table(['页','reference／hypothesis','文本方向','q0方向','q0优先预测','人工综合','人工发音'], [
        (r['page_index'],(r['reference'] or '∅')+'／'+(r['hypothesis'] or '∅'),r['predictions']['best_equal']['text_direction'],
         r['predictions']['best_equal']['q0_direction'],r['predictions']['best_q0_first']['prediction_cn'],
         LABELS[r['human_integrated']],LABELS[r['human_audio']]) for r in best_conflicts])
    lines += ['', f"新增报警{len(added_alarms)}条：真实错误{pages_for(added_alarms,positive)}，误报{pages_for(added_alarms,negative)}，人工不确定{pages_for(added_alarms,('UNCERTAIN',))}。因此q0优先多找到1条真错，同时增加2条误报及1条待核报警。", '',
              f"另外{len(accepted)}条由空变成预测正确：人工有错{pages_for(accepted,positive)}，人工无错{pages_for(accepted,negative)}，人工不确定{pages_for(accepted,('UNCERTAIN',))}。前一组仍是FN，并没有因输出更明确而变好。", '',
              '若当前更在意少误罚，可以把方法一作为下一轮独立验证的候选；若更看重额外召回，也应同时保留方法二。两者开发F1近似持平，不宜据此宣布q0优先普遍有效或无效。']
    lines += ['', '所有原阈值→最优阈值、方法一→方法二的预测变化见[prediction_changes.csv](prediction_changes.csv)，含两路方向、规则来源及人工对照。第92条的“发音听不出来，哪个都能解释过去”仍作为澄清保留，不能借其强q0偏好认证候选；第50条人工综合双方不符也未被相对分数抹掉。', '',
              '## 9. 交付、核验及适用范围', '',
              '每个设置目录提供all_120.csv、tp.csv、fp.csv、fn.csv、tn.csv、fn_correct.csv、empty.csv、conflicts.csv、unknown_error.csv。FN保留所有未报警的真实错误，不因空项删除。全量JSON还包含原句、候选范围、两套A/B映射、模型理由与引文、三层人工记录、原始NLL及更正记录。', '',
              '程序逐条核对文本原答与A/B映射、原q0分数、样本ID/差异ID、历史音频哈希记录和两侧候选；重新从原始复标答案派生人工标签并对照既有审计。此次复用既有音频哈希记录，没有重新解码或重新哈希音频文件。方法一原阈值的120条预测与上一轮结果完全一致，变化仅来自第37条人工更正及新增评价口径。测试覆盖九种组合、阈值边界、未知标签、空项FN/TN、映射、更正和选优；测试日志见[tests.log](tests.log)。', '',
              '新24条和实验B没有参与本轮拟合或评价。本轮未导入新盲核结果，也不据文件缺失推断其一定未揭盲；正式验证前仍需核实其独立性。120条来自预选差异、多个样本可能同说话人，不能将本批精确率/误报率直接外推到全量语音。', '',
              '下一步可冻结选中的设置，在独立样本上检查F1、误报和漏报能否保持，再决定大规模筛查。相对得分的同向或q0优先都不是绝对音频支持校准，筛出的仍是待人工核验的疑似错误。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')

    cases = ['# 两种方法的误报、漏报与空项', '', '[返回完整报告](report.md)。人工综合R/双方不符计有错，H/双方相容计无错；不确定单列。表中＊表示仍有后续澄清，第37条已按明确更正采用R。', '']
    for name,e in selected.items():
        cases += [f'## {names[name]}：文本{e["text_threshold"]}，q0 {e["q0_threshold"]}', '',
                  f'[全120条]({name}/all_120.csv) · [误报FP]({name}/fp.csv) · [漏报FN]({name}/fn.csv) · [预测正确但人工有错]({name}/fn_correct.csv) · [空项]({name}/empty.csv) · [两路冲突]({name}/conflicts.csv) · [报警尚不能核实]({name}/unknown_error.csv)', '']
        for cell,title in [('FP','误报：规则报错，人工综合允许ASR'),('FN','漏报：人工综合有错，规则没有报错')]:
            pages=e['integrated']['pages'][cell]
            cases += [f'**{title}，{len(pages)}条**', '']
            cases += table(['页','reference／hypothesis','预测','文本方向','q0方向','人工综合','人工发音','人工依据或澄清'], [
                (str(r['page_index'])+('＊' if r['clarification'] and not r['explicit_correction'] else ''),
                 (r['reference'] or '∅')+'／'+(r['hypothesis'] or '∅'),r['predictions'][name]['prediction_cn'],
                 r['predictions'][name]['text_direction'],r['predictions'][name]['q0_direction'],LABELS[r['human_integrated']],LABELS[r['human_audio']],
                 r['clarification'] or r['human_integrated_note'] or r['human_context_reason']) for r in detailed if r['page_index'] in pages])
            cases.append('')
        cases += ['空项页：'+str([r['page_index'] for r in detailed if r['predictions'][name]['prediction']=='EMPTY'])+'。', '',
                  '报警中人工不确定页：'+str(e['integrated']['pages']['unknown_error'])+'。', '']
    (out/'cases.md').write_text('\n'.join(cases)+'\n')
