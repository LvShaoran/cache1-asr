"""Offline lists and denominators for text-only direction and context changes."""
from collections import Counter
import csv
import json
from datetime import datetime
from pathlib import Path
import re
from zoneinfo import ZoneInfo
from prepare import ROOT, BASE, read, save, sha
from semantic_analysis import direction

OUT = ROOT / 'semantic_groups'


def csv_out(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def table(headers, rows):
    escape = lambda value: str(value).replace('|', '／').replace('\n', ' ')
    return ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] + [
        '| ' + ' | '.join(escape(x) for x in row) + ' |' for row in rows]


def ratio(n, d):
    return f'{n}/{d}（{n/d:.2%}）' if d else 'null'


def link(page):
    return f'[{page}](../results.html#case={page})'


def main():
    OUT.mkdir(exist_ok=True)
    source_names = ['per_difference.json', 'semantic_context_comparison.json', 'grid_predictions.csv',
                    'semantic_cases.md', 'semantic_profile.json', 'verification.json']
    source_hashes = {name: sha(ROOT / name) for name in source_names}
    frozen = read(ROOT / 'verification.json')['delivered_sha256']
    assert all(sha(ROOT / name) == expected for name, expected in frozen.items())
    rows = read(ROOT / 'per_difference.json')
    pairs = read(ROOT / 'semantic_context_comparison.json')
    paired = {p['candidate_id']: p for p in pairs}
    by_id = {r['candidate_id']: r for r in rows}
    assert len(rows) == len(by_id) == 1167 and len(pairs) == len(paired) == 155
    planned = sum(r['single_context_control'] for r in rows)
    assert planned == 160
    both_valid = [r for r in rows if r['text_meeting']['status'] == r['q0']['status'] == 'VALID']
    assert len(both_valid) == 1128
    assert all(type(r['text_meeting']['score_' + side]) is int for r in rows
               if r['text_meeting']['status'] == 'VALID' for side in ('reference', 'hypothesis'))
    groups = {}
    counts = []
    for threshold in (1, 2):
        selected = [r for r in both_valid if abs(r['q0']['delta']) <= .03 and abs(r['text_meeting']['delta']) >= threshold]
        exported = []
        for r in selected:
            t, q = r['text_meeting'], r['q0']
            td = direction(t['delta'], threshold)
            p = paired.get(r['candidate_id'])
            pred = 'ERROR' if td == 'R' else 'CORRECT'
            for method in ('equal', 'q0_first'):
                saved = r['predictions'][f'{method}_t{threshold}_q0.03']
                assert saved['text_direction'] == td and saved['q0_direction'] == 'NONE' and saved['prediction'] == pred
            exported.append(dict(page_index=r['page_index'], candidate_id=r['candidate_id'], meeting_id=r['meeting_id'],
                reference=r['reference'], hypothesis=r['hypothesis'], text_threshold=threshold, q0_threshold=.03,
                q0_direction='NONE', q0_delta=q['delta'], q0_reference_nll=q['reference_nll'], q0_hypothesis_nll=q['hypothesis_nll'],
                text_direction=td, text_reference_score=t['score_reference'], text_hypothesis_score=t['score_hypothesis'],
                text_delta=t['delta'], method1_prediction=pred, method2_prediction=pred,
                context_control_planned=r['single_context_control'], context_pair_valid=p is not None,
                target_only_text_direction=p[f'direction_t{threshold}_before'] if p else None,
                context_direction_changed=p[f'changed_t{threshold}'] if p else None,
                text_basis=t['basis'], repetition_check=t['audio_check'], text_reason=t['reason'], text_evidence=t['evidence'],
                reference_full=r['reference_full'], hypothesis_full=r['hypothesis_full'],
                audio_start=r.get('audio_start', r['block_start']), audio_end=r.get('audio_end', r['block_end']),
                recording_id=r['recording_id'], results_link=f'../results.html#case={r["page_index"]}',
                human_review='PENDING', confirmed_correctness=None))
        groups[threshold] = exported
        csv_out(f'q0_none_text_direction_t{threshold}.csv', exported)
        save(OUT / f'q0_none_text_direction_t{threshold}.json', exported)
        changed = [p for p in pairs if p[f'changed_t{threshold}']]
        a_ids = {r['candidate_id'] for r in exported}
        b_ids = {p['candidate_id'] for p in changed}
        for meeting in ['ALL'] + sorted({r['meeting_id'] for r in rows}):
            rs = [r for r in rows if meeting == 'ALL' or r['meeting_id'] == meeting]
            ids = {r['candidate_id'] for r in rs}
            ps = [p for p in pairs if p['candidate_id'] in ids]
            aa, bb = a_ids & ids, b_ids & ids
            transitions = Counter(p[f'direction_t{threshold}_before'] + '->' + p[f'direction_t{threshold}_after']
                                  for p in changed if p['candidate_id'] in ids)
            counts.append(dict(meeting_id=meeting, text_threshold=threshold, q0_threshold=.03,
                all_differences=len(rs), both_valid=sum(r['text_meeting']['status'] == r['q0']['status'] == 'VALID' for r in rs),
                paired_planned=sum(r['single_context_control'] for r in rs), paired_valid=len(ps),
                q0_none_text_direction=len(aa), q0_none_text_R=sum(r['candidate_id'] in aa and r['text_direction'] == 'R' for r in exported),
                q0_none_text_H=sum(r['candidate_id'] in aa and r['text_direction'] == 'H' for r in exported),
                q0_none_text_direction_fraction_all=len(aa)/len(rs),
                context_changed=len(bb), context_changed_fraction_all_observed=len(bb)/len(rs),
                context_changed_fraction_valid_pairs=len(bb)/len(ps),
                transitions=dict(transitions), intersection=len(aa & bb), union=len(aa | bb),
                intersection_pages=sorted(by_id[cid]['page_index'] for cid in aa & bb)))
    changed_union = [p for p in pairs if p['changed_t1'] or p['changed_t2']]
    union_ids = {p['candidate_id'] for p in changed_union}
    existing_md_pages = {int(n) for n in re.findall(r'^\| \[(\d+)\]\(results\.html#case=\d+\)', (ROOT / 'semantic_cases.md').read_text(), re.M)}
    assert existing_md_pages == {p['page_index'] for p in changed_union}
    b_rows = []
    for p in sorted(changed_union, key=lambda p: p['page_index']):
        r = by_id[p['candidate_id']]
        q = r['q0']
        qd = direction(q['delta'], .03, strict=True) if q['status'] == 'VALID' else 'MISSING'
        b_rows.append(dict(**p, q0_status=q['status'], q0_direction_at_003=qd, q0_delta=q.get('delta'),
                           in_q0_none_text_direction_t1=p['candidate_id'] in {x['candidate_id'] for x in groups[1]},
                           in_q0_none_text_direction_t2=p['candidate_id'] in {x['candidate_id'] for x in groups[2]}))
    csv_out('context_changed_t1_or_t2.csv', b_rows)
    save(OUT / 'context_changed_t1_or_t2.json', b_rows)
    union_overlap = {str(t): sorted(p['page_index'] for p in changed_union if p['candidate_id'] in {x['candidate_id'] for x in groups[t]}) for t in (1, 2)}
    summary = dict(version='meeting-semantic-groups-v1', updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        primary_text_threshold=1, q0_threshold=.03, secondary_text_threshold=2, threshold_1p5_equals_2=True,
        all_differences=1167, both_evidence_valid=1128, missing_evidence=39, planned_control=160, valid_pairs=155,
        pair_unusable=5, no_control=1007, context_changed_union_t1_t2=len(changed_union),
        context_changed_union_fraction_all_observed=len(changed_union)/len(rows),
        context_changed_union_fraction_valid_pairs=len(changed_union)/len(pairs),
        overlap_with_context_changed_union_pages=union_overlap, by_meeting_and_threshold=counts,
        human_gold_available=False, accuracy_precision_recall_f1=None, new_model_calls=0, new_cost_cny=0,
        interpretation='GroupA is q0 abstention plus expanded-text direction; groupB is change between target-only and expanded-text runs. '
                       'Only160 of1167 received control calls,155 valid. Observed groupB count/all is not its estimated prevalence in all1167.')
    save(OUT / 'summary.json', summary)
    csv_out('counts.csv', counts)
    with (ROOT / 'grid_predictions.csv').open(encoding='utf-8-sig') as handle:
        grid = list(csv.DictReader(handle))
    for threshold in (1, 2):
        from_grid = {r['candidate_id'] for r in grid if r['method'] == 'equal' and float(r['text_threshold']) == threshold
                     and float(r['q0_threshold']) == .03 and r['text_direction'] in ('R', 'H') and r['q0_direction'] == 'NONE'}
        assert from_grid == {r['candidate_id'] for r in groups[threshold]}
    main = [c for c in counts if c['meeting_id'] == 'ALL']
    lines = ['# 两组语义数据：q0无方向的补充判断与扩展语境的方向变化', '',
        f"更新：{summary['updated_at']}。本页只整理已冻结的两场会议1167处差异，没有重新调用模型或改分数。主阈值为文本1、q0 0.03。", '',
        '## 数据在哪里', '',
        '- 第一组：q0无方向、扩展语境文本有方向。此前已在逐条总表中，本次单独导出[201处可读列表](q0_none_text_direction.md)、[CSV](q0_none_text_direction_t1.csv)、[完整证据JSON](q0_none_text_direction_t1.json)。',
        '- 第二组：只给当前片段与追加会议语境后，文本方向发生变化。原入口[semantic_cases.md](../semantic_cases.md)保留，本次另导出[31处合集CSV](context_changed_t1_or_t2.csv)，新增q0方向及是否属于第一组的列。',
        '- 文本阈值2（也等效于1.5）的第一组有[110处CSV](q0_none_text_direction_t2.csv)；所有计数见[counts.csv](counts.csv)和[summary.json](summary.json)。', '',
        'q0无方向指有效NLL绝对分差≤0.03，不代表人工听不清，也不包括q0分数缺失；文本有方向指有效R/H分差绝对值≥对应阈值。第一组里两方法同向：文本R→疑似ASR错误，文本H→预测正确。这些都是待审核的预测。', '',
        '## 数量与占比', '',
        '全部分母1167是局部差异数，不是音频条数；其中1128处两路均有效，39处缺少有效文本或q0。两种文本输入只在预先抽取的160处上各运行一次，其中155处形成有效配对，5处结果不可用；其余1007处没有做当前片段对照。', '']
    lines += table(['文本阈值', '第一组：q0无方向/文本有方向', '其中偏R/偏H', '第二组：文本方向变化', '占全部差异（已观察）', '占有效配对'], [
        [c['text_threshold'], ratio(c['q0_none_text_direction'],1167), f"{c['q0_none_text_R']}/{c['q0_none_text_H']}",
         c['context_changed'], ratio(c['context_changed'],1167), ratio(c['context_changed'],155)] for c in main])
    lines += ['', '第一组按两路有效的1128处作分母：阈值1为201/1128（17.82%），阈值2为110/1128（9.75%）。主占比仍使用全部1167处，保留无效证据的缺口。', '',
        '**第二组的25/1167或16/1167仅表示已观察到的案例占全表多少，不是全量语境变化率。** 未做对照的1007处不能当作“没有变化”。同样，这些比例不是正确率或语义增益的准确率。', '',
        '你当前打开的semantic_cases.md同时收录阈值1或2发生变化的条目，去重后31处：31/1167（2.66%）为已观察占比，31/155（20.00%）为有效对照中至少一个阈值发生变化的比例。不能把两个阈值的25和16直接相加。', '',
        '文本阈值1的25处变化：16处无方向→有方向、9处有方向→无方向、0处R/H反转；阈值2的16处变化：13处无方向→有方向、3处有方向→无方向、0处反转。第一组不要求“扩展语境才产生方向”，只给当前片段时可能已有同样方向，也可能没有做过对照。', '',
        '## 两组有交集，不能相加', '']
    lines += table(['文本阈值', '第一组', '第二组（同阈值）', '交集', '去重并集'], [
        [c['text_threshold'], c['q0_none_text_direction'], c['context_changed'], c['intersection'], c['union']] for c in main])
    for c in main:
        lines += ['', f"阈值{c['text_threshold']}下交集页：" + '、'.join(link(p) for p in c['intersection_pages']) + '。']
    lines += ['', '若第二组按当前semantic_cases.md的31处跨阈值合集计算，与主阈值第一组201处重合11处，去重并集221处。与同阈值的7处交集口径不同。', '',
        '## 按会议拆分', '']
    lines += table(['会议', '总差异', '文本阈值', '第一组/全部', '第二组/全部（已观察）', '第二组/有效对照'], [
        [c['meeting_id'], c['all_differences'], c['text_threshold'], ratio(c['q0_none_text_direction'], c['all_differences']),
         ratio(c['context_changed'], c['all_differences']), ratio(c['context_changed'], c['paired_valid'])]
        for c in counts if c['meeting_id'] != 'ALL'])
    lines += ['', '## 解释与核验', '',
        '第一组衡量文本在q0拒选时提供了多少方向；第二组衡量增加附近会议语境后，文本模型输出发生了多少改变。两种输入各调用一次，变化也可能包含模型生成波动。引用真实存在仍不证明推断正确，暂无这两场会议的人工复核结论，不能把201处称为201处成功补判。', '',
        '可读列表按模型文本偏向分为疑似错误101处和预测正确100处，每条链接到原模型结果页并保留证据原文。列表中的“原片段方向未做对照/配对无效”不会改写为NONE。', '',
        '文本分数均为整数，会议中1.5也与2等效；这里提供两种现有阈值的统计，没有变更会议的主阈值或重新选优。原报告、semantic_cases.md及冻结预测不变；输出与原84024行网格独立对照，来源哈希见verification.json。', '']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    listing = ['# q0无方向、文本有方向：201处差异', '',
        '[统计与分母说明](report.md) · [CSV](q0_none_text_direction_t1.csv) · [完整证据JSON](q0_none_text_direction_t1.json)。文本阈值1、q0阈值0.03，所有条目两路分数有效。文本偏R仅表示疑似错误，偏H仅表示预测正确，均待人审。点击页码查看音频与模型原始依据。', '',
        '“当前片段→会议语境”只在有效配对存在时显示；未做对照或配对无效不能解释为原本没有文本方向。表内“重复标记”由模型给出。', '']
    for side, title in [('R','文本偏R：疑似ASR错误101处'), ('H','文本偏H：预测正确100处')]:
        listing += ['## '+title, '']
        listing += table(['页','会议','reference／hypothesis','q0分差','文本R/H分','当前片段→会议语境','依据类型','理由'], [
            [link(r['page_index']), 'AISHELL-4' if r['meeting_id'].startswith('2020') else 'AliMeeting',
             (r['reference'] or '∅')+'／'+(r['hypothesis'] or '∅'),f"{r['q0_delta']:+.6f}",
             f"{r['text_reference_score']}/{r['text_hypothesis_score']}",
             r['target_only_text_direction']+'→'+side if r['context_pair_valid'] else '未做对照' if not r['context_control_planned'] else '配对无效',
             r['text_basis'],r['text_reason']] for r in groups[1] if r['text_direction']==side])
        listing += ['']
    listing += ['## 逐条可定位引文', '']
    for r in groups[1]:
        listing += [f"### 第{r['page_index']}处", '', f"文本依据：{r['text_basis']}；重复/磕绊标记：{r['repetition_check']}。", '']
        if not r['text_evidence']:
            listing += ['模型没有提供引文；保留其原始弱偏好及理由。', '']
        for e in r['text_evidence']:
            s=e['source']
            listing += [f"- {e['turn_id']} 字符{e['range']}：{e['quote']}；来源{s['kind']}，时间{s.get('start_sec','当前片段')}–{s.get('end_sec','当前片段')}，ASR可见性{e['asr_visible']}。"]
        listing += ['']
    (OUT/'q0_none_text_direction.md').write_text('\n'.join(listing)+'\n')
    assert all(sha(ROOT/name)==h for name,h in source_hashes.items())
    assert all(sha(ROOT/name)==h for name,h in frozen.items())
    (OUT/'semantic_groups.snapshot.py').write_bytes(Path(__file__).read_bytes())
    save(OUT/'verification.json',dict(updated_at=summary['updated_at'],source_sha256=source_hashes,
         frozen_deliverables_unchanged=True,candidates=1167,both_valid=1128,planned_control=160,paired_valid=155,
         subset_matches_frozen_grid=True,context_union_matches_existing_markdown=True,model_calls=0,new_cost_cny=0,
         output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='verification.json'}))
    print('group A:',len(groups[1]),len(groups[2]),'; group B union:',len(changed_union),'; report:',OUT/'report.md')


if __name__ == '__main__':
    main()
