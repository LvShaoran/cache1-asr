#!/usr/bin/env python3
"""Semantic-first attributes for the original 120 and both cached meetings."""
import csv
import itertools
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from analyze import DOMAIN_NAMES, LABELS, prediction as equal_prediction
from compare_predictions import BASE, EXAMPLES, GROUPS, ROOT, SOURCES, cell, describe, read, sha, table

OUT = BASE / 'prediction_comparison/text_first'
OLD_TEXT_FIRST = ROOT / 'evidence/capacity/asr_text_context_v2/fusion_evaluation/text_first'
DISPLAY = [
    ('语言功能', 'linguistic_functions', ['CONTENT_WORD', 'FUNCTION_WORD', 'DISFLUENCY', 'QUANTIFIER',
                                       'MODALITY', 'TEMPORAL_RELATION', 'NEGATION', 'STATUS_CHANGE']),
    ('实体', 'entity_type', ['SPECIFIC_TOTAL', 'PERSON', 'LOCATION', 'PRODUCT', 'ORGANIZATION', 'EVENT', 'MIXED', 'OTHER_ENTITY']),
    ('数值', 'quantitative_type', ['SPECIFIC_TOTAL', 'NUMBER', 'MONEY', 'DATE', 'TIME', 'MEASUREMENT',
                                  'PERCENTAGE', 'PHONE_OR_IDENTIFIER', 'MIXED']),
    ('形式', 'format_type', ['DISFLUENCY_STYLE', 'PUNCTUATION', 'WHITESPACE', 'CAPITALIZATION', 'SCRIPT_VARIANT', 'NUMERAL_STYLE']),
    ('领域／粗主题', 'context_domains', ['REAL_ESTATE', 'DIGITAL_TECH', 'UNKNOWN']),
]


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in r.items()})


def text_first(text_delta, q0_delta):
    t, q, baseline, origin = equal_prediction(text_delta, q0_delta)
    conflict = t in ('R', 'H') and q in ('R', 'H') and t != q
    pred = ('ERROR' if t == 'R' else 'CORRECT') if conflict else baseline
    return dict(text_direction=t, q0_direction=q, prediction=pred,
                decision_origin='CONFLICT_FOLLOW_TEXT' if conflict else origin,
                conflict=conflict, equal_prediction=baseline, equal_decision_origin=origin)


def verify_decision_boundary():
    # Explicit policy matrix, independent of frozen sample distributions.
    expected = {('R', 'R'): 'ERROR', ('R', 'H'): 'ERROR', ('R', 'NONE'): 'ERROR',
                ('H', 'R'): 'CORRECT', ('H', 'H'): 'CORRECT', ('H', 'NONE'): 'CORRECT',
                ('NONE', 'R'): 'ERROR', ('NONE', 'H'): 'CORRECT', ('NONE', 'NONE'): 'EMPTY'}
    for (td, qd) in itertools.product((('R', 1), ('H', -1), ('NONE', 0)),
                                      (('R', .030001), ('H', -.030001), ('NONE', .03))):
        assert text_first(td[1], qd[1])['prediction'] == expected[td[0], qd[0]]
    assert text_first(0, -.03)['prediction'] == 'EMPTY'
    assert text_first(.999, 0)['prediction'] == 'EMPTY'
    assert text_first(-.999, 0)['prediction'] == 'EMPTY'
    for t, q in ((None, .04), (1, None), (None, None)):
        assert text_first(t, q)['prediction'] == 'NOT_EVALUATED'


def tags(row, dim):
    value = row['context_domains'] if dim == 'context_domains' else row['semantic_attributes'][dim]
    return (value or ['NO_LABEL']) if isinstance(value, list) else [value]


def compare(correct, error, groups, label, dimension):
    a, b = len(correct), len(error)
    na, nb = len(groups['CORRECT']), len(groups['ERROR'])
    return dict(dimension=dimension, label=label, correct_count=a, correct_denominator=na,
                correct_share=a / na, error_count=b, error_denominator=nb, error_share=b / nb,
                correct_minus_error_pp=100 * (a / na - b / nb),
                correct_case_keys=[r['case_key'] for r in correct], error_case_keys=[r['case_key'] for r in error],
                by_source={s: {'correct_count': sum(r['source'] == s for r in correct),
                               'correct_denominator': sum(r['source'] == s for r in groups['CORRECT']),
                               'error_count': sum(r['source'] == s for r in error),
                               'error_denominator': sum(r['source'] == s for r in groups['ERROR'])} for s in SOURCES})


def main():
    verify_decision_boundary()
    OUT.mkdir(parents=True, exist_ok=True)
    preserved = {}
    for folder in (BASE, BASE / 'pronunciation', BASE / 'accepted_lexical_errors',
                   BASE / 'prediction_comparison', OLD_TEXT_FIRST):
        manifest = folder / 'verification.json'
        for name, digest in read(manifest)['output_sha256'].items():
            path = folder / name
            assert sha(path) == digest, path
            preserved[str(path.relative_to(ROOT))] = digest
        preserved[str(manifest.relative_to(ROOT))] = sha(manifest)
    inputs = read(BASE / 'all_differences.json')
    phon = {r['case_key']: r for r in read(BASE / 'pronunciation/all_differences.json')}
    frozen = {r['candidate_id']: r for r in read(OLD_TEXT_FIRST / 'predictions.json')['text_first']}
    assert len(inputs) == len({r['case_key'] for r in inputs}) == len(phon) == 1287
    predictions = []
    for r in inputs:
        result = text_first(r['text_delta'], r['q0_delta'])
        assert (result['text_direction'], result['q0_direction'], result['equal_prediction'], result['equal_decision_origin']) == (
            r['text_direction'], r['q0_direction'], r['prediction'], r['decision_origin'])
        if r['source'] == 'original120':
            f = frozen[r['candidate_id']]
            assert all(result[k] == f[k] for k in ('text_direction', 'q0_direction', 'prediction', 'decision_origin', 'conflict'))
        else:
            assert r['source'] in SOURCES
        predictions.append({**{k: r[k] for k in ('case_key', 'candidate_id', 'source', 'page_index', 'reference',
                                                'hypothesis', 'text_delta', 'q0_delta', 'text_status', 'q0_status')}, **result})
    # Predictions use only cached scores, before joining any descriptive labels.
    write('all_predictions.json', predictions)
    assert Counter(r['prediction'] for r in predictions) == {'CORRECT': 294, 'ERROR': 282, 'EMPTY': 672, 'NOT_EVALUATED': 39}
    assert sum(r['source'] == 'original120' for r in predictions) == len(frozen) == 120
    source_rows = {r['case_key']: r for r in inputs}
    rows = []
    for prediction in predictions:
        if prediction['prediction'] not in ('CORRECT', 'ERROR'):
            continue
        r = source_rows[prediction['case_key']]
        p = phon[r['case_key']]
        assert all(r[k] == p[k] for k in ('reference', 'hypothesis', 'source', 'page_index'))
        rows.append({**prediction, **{k: r[k] for k in ('semantic_attributes', 'context_domains', 'text_reason', 'text_basis')},
                     'reference_pinyin': p['reference_reading']['pinyin'], 'hypothesis_pinyin': p['hypothesis_reading']['pinyin'],
                     **describe(p)})
    groups = {g: [r for r in rows if r['prediction'] == g] for g in ('CORRECT', 'ERROR')}
    changes = [r for r in rows if r['prediction'] != r['equal_prediction']]
    assert len(changes) == sum(r['conflict'] for r in predictions) == 63
    assert all(r['conflict'] and r['equal_prediction'] == 'EMPTY' for r in changes)
    assert all(r['prediction'] == r['equal_prediction'] for r in predictions if not r['conflict'])
    previous_rows = {r['case_key']: r for r in read(BASE / 'prediction_comparison/per_case.json')}
    current_rows = {r['case_key']: r for r in rows}
    assert len(previous_rows) == 513 and set(previous_rows) < set(current_rows)
    for key, old in previous_rows.items():
        current = current_rows[key]
        assert all(current[k] == old[k] for k in ('prediction', 'semantic_attributes', 'context_domains', 'toneless_relation'))

    pronunciation = []
    for key, label in GROUPS.items():
        subsets = {g: [r for r in group if r['toneless_relation'] == key] for g, group in groups.items()}
        m = compare(subsets['CORRECT'], subsets['ERROR'], groups, label, 'toneless_relation')
        m.update(group=key, example=EXAMPLES[key],
                 correct_remaining_ambiguous=sum(r['multiple_toneless_readings'] for r in subsets['CORRECT']),
                 error_remaining_ambiguous=sum(r['multiple_toneless_readings'] for r in subsets['ERROR']))
        pronunciation.append(m)
    for side, g in (('correct', 'CORRECT'), ('error', 'ERROR')):
        assert sum(r[side + '_count'] for r in pronunciation) == len(groups[g])
    attributes = []
    for dim in ('entity_type', 'quantitative_type', 'linguistic_functions', 'format_type', 'context_domains'):
        for label in sorted({v for r in rows for v in tags(r, dim)}):
            m = compare(*[[r for r in groups[g] if label in tags(r, dim)] for g in ('CORRECT', 'ERROR')], groups, label, dim)
            m['label_cn'] = (DOMAIN_NAMES if dim == 'context_domains' else LABELS)[label]
            attributes.append(m)
    for dim, excluded, label in [('entity_type', {'NONE', 'UNKNOWN'}, '具体实体类型（合计）'),
                                  ('quantitative_type', {'NOT_QUANTITATIVE', 'UNKNOWN'}, '具体数值类型（合计）')]:
        m = compare(*[[r for r in groups[g] if r['semantic_attributes'][dim] not in excluded]
                      for g in ('CORRECT', 'ERROR')], groups, 'SPECIFIC_TOTAL', dim)
        m['label_cn'] = label
        attributes.append(m)
    idx = {(m['dimension'], m['label']): m for m in attributes}
    main_attrs = [(title, idx[dim, label]) for title, dim, labels in DISPLAY for label in labels]
    summaries = {}
    for group, subset in groups.items():
        ordinary = [r for r in subset if r['ordinary_comparison']]
        same = [r for r in ordinary if r['toneless_relation'] == 'SAME_TONELESS']
        old_multi = [r for r in subset if r['previous_multiple_readings']]
        summaries[group] = dict(count=len(subset), by_source=dict(Counter(r['source'] for r in subset)),
            origins=dict(Counter(r['decision_origin'] for r in subset)),
            ordinary_count=len(ordinary), default_same_count=len(same),
            default_same_with_segment_ambiguity=sum(r['multiple_toneless_readings'] for r in same),
            same_for_all_dictionary_choices=sum(r['same_sequence_for_all_dictionary_choices'] for r in ordinary),
            previous_multiple_readings=len(old_multi),
            tone_only_ambiguity_removed=sum(not r['multiple_toneless_readings'] for r in old_multi),
            by_source_pronunciation={s: dict(Counter(r['toneless_relation'] for r in subset if r['source'] == s)) for s in SOURCES})
    source_counts = {s: dict(Counter(r['prediction'] for r in predictions if r['source'] == s)) for s in SOURCES}
    transitions = {s: dict(Counter(r['prediction'] for r in changes if r['source'] == s)) for s in SOURCES}
    metrics = dict(method='text_first', text_threshold=1, q0_threshold=.03,
        all_prediction_counts=dict(Counter(r['prediction'] for r in predictions)), source_counts=source_counts,
        groups=summaries, changes_from_equal=transitions, pronunciation=pronunciation, content=attributes,
        new_human_evaluation=False, meeting_precision_recall_f1=None)
    write('metrics.json', metrics)
    write('per_case.json', rows)
    write_csv('per_case.csv', rows)
    write('changes_from_equal.json', changes)
    write_csv('changes_from_equal.csv', changes)
    write_csv('pronunciation_comparison.csv', pronunciation)
    write_csv('content_comparison.csv', attributes)
    write('protocol.json', dict(version='text-first-attribute-comparison-v1', created_at=datetime.now(timezone.utc).isoformat(),
        selection='original120 and both meetings; fixed thresholds; text-first; explicit CORRECT/ERROR only',
        directions='text R at delta>=1, H at delta<=-1; q0 R at delta>.03, H at delta<-.03',
        decision='Valid paired scores: follow text if directed, else q0; both NONE remain EMPTY',
        missing_policy='Keep 39 records with any missing/invalid score NOT_EVALUATED, identical paired population as baseline; missing is not NONE',
        group_denominators={g: len(v) for g, v in groups.items()},
        pronunciation='Unchanged cached default TONE3 minus tone digits; alternatives retained; special/empty/unresolved separated',
        content='Unchanged cached LLM semantic_attributes and existing coarse context_domains',
        human_labels_used=False, original120_frozen_predictions_matched=120,
        previous_equal_outputs_unchanged=True, preserved_source_sha256=preserved,
        implementation_sha256={str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__),
            ROOT/'scripts/asr_content_attributes/compare_predictions.py', ROOT/'scripts/asr_content_attributes/analyze.py')}))
    na, nb = len(groups['CORRECT']), len(groups['ERROR'])
    phon_table = table(['去掉声调后的候选读音关系', f'判正确组／{na}', f'判错误组／{nb}', '占比差（正确−错误）', '例子'],
        [[m['label'], cell(m, 'correct'), cell(m, 'error'), f"{m['correct_minus_error_pp']:+.2f}个百分点", m['example']] for m in pronunciation])
    content_table = table(['维度', '属性', f'判正确组／{na}', f'判错误组／{nb}', '占比差（正确−错误）'],
        [[title, m['label_cn'], cell(m, 'correct'), cell(m, 'error'), f"{m['correct_minus_error_pp']:+.2f}个百分点"] for title, m in main_attrs])
    get = lambda dim, label: idx[dim, label]
    describe_attr = lambda dim, label: f"{cell(get(dim, label), 'correct')}对{cell(get(dim, label), 'error')}"
    added_content = sum('CONTENT_WORD' in r['semantic_attributes']['linguistic_functions'] for r in changes if r['prediction'] == 'ERROR')
    same = next(m for m in pronunciation if m['group'] == 'SAME_TONELESS')
    a, b = summaries['CORRECT'], summaries['ERROR']
    report = f'''# idea1：语义优先的正确／错误属性对照

更新：2026-11-30。在原120条短音频和两场会议的全部1287处局部差异上，使用**语义优先，文本阈值1、q0阈值0.03**。文本有方向时采用文本；文本无方向时采用q0；两路都无方向留空。冲突时文本偏R判错误、偏H判正确。这与[原120条语义优先评估](../../../asr_text_context_v2/fusion_evaluation/text_first/report.md)的规则相同，120条预测逐条复现。

得到**判正确{na}处、判错误{nb}处、留空672处、未评估39处**。两组名称表示模型规则的预测，没有新增人工审核。为与上一轮保持同一有效范围，缺失/失败的39处仍不评估；缺失分数不当作“无方向”。文本门槛含等号，q0门槛不含等号，没有重新优化阈值。

按来源：原120条正确30、错误49、留空41；AISHELL正确93、错误100、留空485、未评估28；AliMeeting正确171、错误133、留空146、未评估11。单位是一处局部差异，不是完整音频是否全部转对。

相对[方法一冲突留空的两表](../report.md)，原先正确277、错误236的513处全部保留原分组。63处冲突现在按文本给出方向：**17处新增判正确、46处新增判错误**。其中短音频新增正确4/错误8，AISHELL新增2/5，AliMeeting新增11/33。仅改变证据冲突时的裁决，没有重新生成模型分数或属性标签。

[发音表CSV](pronunciation_comparison.csv) · [内容完整细分CSV](content_comparison.csv) · [{na+nb}处逐条CSV](per_case.csv) · [逐条JSON](per_case.json) · [63处变化CSV](changes_from_equal.csv) · [全部1287处预测](all_predictions.json) · [机器指标](metrics.json) · [协议](protocol.json) · [核验](verification.json)。

**表一：发音相关属性，忽略声调。** 与上一张表同口径，复用完整文本视图生成的词典默认读音，仅去掉TONE3声调数字；保留音节顺序及边界，v/ü与u不混。六行互斥，各列相加等于对应组总数。含语气字/儿和未转换文字仍单列。

{phon_table}

去调后默认读音相同为{cell(same, 'correct')}对{cell(same, 'error')}；仅以普通音节可比较子集为分母，分别为{a['default_same_count']}/{a['ordinary_count']}（{a['default_same_count']/a['ordinary_count']:.2%}）和{b['default_same_count']}/{b['ordinary_count']}（{b['default_same_count']/b['ordinary_count']:.2%}）。两组都包含不少候选读音不同的情况，不能把规则判正确等同于同音宽免。

相同默认序列中的正确{a['default_same_with_segment_ambiguity']}处、错误{b['default_same_with_segment_ambiguity']}处仍存在去调后的备选读法。若要求词典所有备选选择均为相同序列，则分别为{a['same_for_all_dictionary_choices']}处和{b['same_for_all_dictionary_choices']}处。原普通多读音组正确{a['previous_multiple_readings']}处中{a['tone_only_ambiguity_removed']}处、错误{b['previous_multiple_readings']}处中{b['tone_only_ambiguity_removed']}处的歧义只来自声调，去调后消除；其余备选仍逐条保存。这里描述候选文字的读音，不是录音的声学测量。

**表二：内容属性。** 完全沿用既有LLM标签，未按人工答案纠正。允许多标签，实体/数值合计与子类有重叠，因此本表不能相加至100%；分母始终是本列{na}或{nb}。完整其他类别、无标签及领域细分见CSV。

{content_table}

最明显的构成差异仍是：**判正确组更集中于虚词和重复／磕绊，判错误组实词更多**。虚词为{describe_attr('linguistic_functions', 'FUNCTION_WORD')}，重复／磕绊为{describe_attr('linguistic_functions', 'DISFLUENCY')}，实词为{describe_attr('linguistic_functions', 'CONTENT_WORD')}。63处冲突中的新增错误46处有{added_content}处带实词标签，使错误组实词占比从原方法一的149/236（63.14%）增加到{get('linguistic_functions', 'CONTENT_WORD')['error_count']}/{nb}（{get('linguistic_functions', 'CONTENT_WORD')['error_share']:.2%}）。这些新增项是否真错，需要人工审核，不将报警增加当作召回提升。

标签限制继续保留：PRODUCT可能标记“它”等产品指代，LOCATION可能是同一表达反复出现；数字标签可能涵盖价格语境，MONEY标签不能代表所有价格。领域来自会议粗主题或原120的关键词命中，不能把某领域占比当作领域出错概率。相同会议内重复提及不是独立语言现象。

原120条此前的TP35、FP7、FN18、TN38、F1=73.68%是已有人工综合标签上的开发结果。这里仅复现相同预测并扩展属性统计；没有会议金标评估，不能将该F1推广为两场会议或全部数据的效果。

复现代码：[compare_text_first.py](/data/lsr/dataflow/scripts/asr_content_attributes/compare_text_first.py)。在/data/lsr/dataflow运行 `PYTHONDONTWRITEBYTECODE=1 python scripts/asr_content_attributes/compare_text_first.py`。核验包括九种方向组合、阈值边界与缺失处理、原120冻结预测、原1287两路方向、旧513分组及属性不变、63冲突去向、发音分组与分母闭合、来源哈希。无新LLM/q0/ASR/TTS调用、无新增费用、无新增听音或人工标签。
'''
    (OUT / 'report.md').write_text(report)
    (OUT / 'compare_text_first.snapshot.py').write_bytes(Path(__file__).read_bytes())
    assert all(sha(ROOT / name) == digest for name, digest in preserved.items())
    write('verification.json', dict(verified_at=datetime.now(timezone.utc).isoformat(), input_rows=1287,
        correct=na, error=nb, selected=len(rows), empty=672, not_evaluated=39,
        all_original120_predictions_match_frozen=True, unchanged_previous_selected=513,
        conflict_changes=63, added_correct=17, added_error=46,
        nine_direction_combinations_and_boundaries_verified=True, source_files_unchanged=len(preserved),
        predictions_before_attribute_join=True, human_labels_used=False,
        new_model_calls=0, new_cost_cny=0, actual_audio_measurement=False,
        output_sha256={p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != 'verification.json'}))
    print(json.dumps({'counts': metrics['all_prediction_counts'], 'sources': source_counts,
                      'changes': transitions, 'groups': summaries, 'output': str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
