#!/usr/bin/env python3
"""Compare frozen CORRECT/ERROR outputs; ignore dictionary tone, never infer audio."""
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from analyze import DOMAIN_NAMES, LABELS, prediction

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'evidence/capacity/asr_content_attributes'
OUT = BASE / 'prediction_comparison'
SOURCES = ('original120', 'aishell4', 'alimeeting')
GROUPS = {
    'EMPTY_CANDIDATE': '一侧为空：有无语音成分的差异',
    'SAME_TONELESS': '默认读音去调后相同',
    'DIFFERENT_SAME_LENGTH': '默认读音去调后不同，音节数相同',
    'DIFFERENT_LENGTH': '默认读音的音节数不同',
    'SPECIAL_READING': '两侧非空，含语气字／儿等特殊读法',
    'UNRESOLVED_TEXT': '两侧非空，含未转换文字',
}
EXAMPLES = {
    'EMPTY_CANDIDATE': '嗯／空',
    'SAME_TONELESS': '县／线→xian／xian；如／入→ru／ru',
    'DIFFERENT_SAME_LENGTH': '现／像→xian／xiang',
    'DIFFERENT_LENGTH': '谋利／毛利率→mou li／mao li lv',
    'SPECIAL_READING': '啊／嗯，仍单列',
    'UNRESOLVED_TEXT': '你们／ah；cpu／C P U，未猜读音',
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                        for k, v in r.items()})


def no_tone(value):
    assert re.fullmatch(r'[a-zv]+[1-5]', value), value
    return value[:-1]  # Keep v (ü) distinct from u; remove only the tone digit.


def describe(phon):
    readings = [phon['reference_reading'], phon['hypothesis_reading']]
    seqs = [[no_tone(s) for s in r['pinyin']] for r in readings]
    variants = [[sorted({no_tone(v) for v in s['alternatives']}) for s in r['syllables']]
                for r in readings]
    remaining = any(len(v) > 1 for side in variants for v in side)
    special = any(r['special_chars'] or r['contains_er'] for r in readings)
    if any(not r['normalized'] for r in readings):
        assert not all(not r['normalized'] for r in readings)
        group = 'EMPTY_CANDIDATE'
    elif any(r['unresolved_text'] for r in readings):
        group = 'UNRESOLVED_TEXT'
    elif special:
        group = 'SPECIAL_READING'
    else:
        assert all(seqs)
        group = ('SAME_TONELESS' if seqs[0] == seqs[1] else
                 'DIFFERENT_SAME_LENGTH' if len(seqs[0]) == len(seqs[1]) else 'DIFFERENT_LENGTH')
    ordinary = group in ('SAME_TONELESS', 'DIFFERENT_SAME_LENGTH', 'DIFFERENT_LENGTH')
    possible = (len(variants[0]) == len(variants[1]) and
                all(set(a) & set(b) for a, b in zip(*variants))) if ordinary else None
    guaranteed = (len(variants[0]) == len(variants[1]) and
                  all(len(a) == len(b) == 1 and a == b for a, b in zip(*variants))) if ordinary else None
    return dict(reference_toneless=seqs[0], hypothesis_toneless=seqs[1],
                reference_toneless_alternatives=variants[0], hypothesis_toneless_alternatives=variants[1],
                toneless_relation=group, ordinary_comparison=ordinary,
                multiple_toneless_readings=remaining,
                previous_multiple_readings=phon['conservative_reading_relation'] == 'MULTIPLE_DICTIONARY_READINGS',
                same_sequence_possible_in_dictionary=possible,
                same_sequence_for_all_dictionary_choices=guaranteed)


def compare(correct, error, label, dimension=None):
    a, b = len(correct), len(error)
    return dict(dimension=dimension, label=label, correct_count=a, correct_denominator=277,
                correct_share=a / 277, error_count=b, error_denominator=236, error_share=b / 236,
                correct_minus_error_pp=100 * (a / 277 - b / 236),
                correct_case_keys=[r['case_key'] for r in correct], error_case_keys=[r['case_key'] for r in error],
                by_source={s: {'correct_count': sum(r['source'] == s for r in correct),
                               'error_count': sum(r['source'] == s for r in error)} for s in SOURCES})


def table(headers, rows):
    def esc(s):
        return str(s).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(esc(v) for v in r) + ' |' for r in rows])


def cell(r, side):
    return f"{r[side + '_count']}（{r[side + '_share']:.2%}）"


def main():
    OUT.mkdir(exist_ok=True)
    preserved = {}
    for folder in (BASE, BASE / 'pronunciation', BASE / 'accepted_lexical_errors'):
        manifest = folder / 'verification.json'
        for name, digest in read(manifest)['output_sha256'].items():
            path = folder / name
            assert sha(path) == digest, path
            preserved[str(path.relative_to(ROOT))] = digest
        preserved[str(manifest.relative_to(ROOT))] = sha(manifest)
    content = read(BASE / 'all_differences.json')
    phon = {r['case_key']: r for r in read(BASE / 'pronunciation/all_differences.json')}
    old_accepted = read(BASE / 'accepted_lexical_errors/all_277_metric_correct.json')
    lexical_keys = {r['case_key'] for r in read(BASE / 'accepted_lexical_errors/selected_cases.json')}
    assert len(content) == len(phon) == len({r['case_key'] for r in content}) == 1287
    assert Counter(r['prediction'] for r in content) == {'CORRECT': 277, 'ERROR': 236, 'EMPTY': 735, 'NOT_EVALUATED': 39}
    rows = []
    for r in content:
        t, q, pred, origin = prediction(r['text_delta'], r['q0_delta'])
        assert (t, q, pred, origin) == (r['text_direction'], r['q0_direction'], r['prediction'], r['decision_origin'])
        if pred not in ('CORRECT', 'ERROR'):
            continue
        p = phon[r['case_key']]
        assert all(r[k] == p[k] for k in ('reference', 'hypothesis', 'prediction', 'source', 'page_index'))
        rows.append({**{k: r[k] for k in ('case_key', 'source', 'page_index', 'reference', 'hypothesis',
                                         'prediction', 'decision_origin', 'text_direction', 'q0_direction',
                                         'text_delta', 'q0_delta', 'semantic_attributes', 'context_domains')},
                     'previous_pronunciation_group': p['conservative_reading_relation'],
                     'reference_pinyin': p['reference_reading']['pinyin'],
                     'hypothesis_pinyin': p['hypothesis_reading']['pinyin'],
                     'accepted_and_cer_wer_disagree': r['case_key'] in lexical_keys if pred == 'CORRECT' else None,
                     **describe(p)})
    groups = {g: [r for r in rows if r['prediction'] == g] for g in ('CORRECT', 'ERROR')}
    assert {r['case_key'] for r in groups['CORRECT']} == {r['case_key'] for r in old_accepted}
    assert {r['case_key'] for r in groups['ERROR']} == {r['case_key'] for r in read(BASE / 'selected_cases.json')}
    assert len(lexical_keys) == 276 and lexical_keys < {r['case_key'] for r in groups['CORRECT']}

    # Real regression cases: tone-only ambiguity, retained segment ambiguity,
    # empty candidate, and non-Chinese text must not collapse into false sameness.
    get = lambda source, index: next(r for r in rows if r['source'] == source and r['page_index'] == index)
    pu = get('alimeeting', 766)
    assert pu['reference_toneless'] == pu['hypothesis_toneless'] == ['pu', 'bu', 'ping']
    assert pu['hypothesis_toneless_alternatives'][0] == ['pu']
    assert pu['reference_toneless_alternatives'][-1] == ['bing', 'ping']
    assert pu['multiple_toneless_readings'] and not pu['same_sequence_for_all_dictionary_choices']
    assert get('original120', 25)['toneless_relation'] == 'SAME_TONELESS'
    assert get('original120', 118)['toneless_relation'] == 'EMPTY_CANDIDATE'
    assert get('alimeeting', 765)['toneless_relation'] == 'SPECIAL_READING'
    assert get('alimeeting', 746)['toneless_relation'] == 'UNRESOLVED_TEXT'
    assert no_tone('lv4') != no_tone('lu4')

    pronunciation = []
    for key, label in GROUPS.items():
        subsets = {g: [r for r in group if r['toneless_relation'] == key] for g, group in groups.items()}
        m = compare(subsets['CORRECT'], subsets['ERROR'], label, 'toneless_relation')
        m.update(group=key, example=EXAMPLES[key],
                 correct_remaining_ambiguous=sum(r['multiple_toneless_readings'] for r in subsets['CORRECT']),
                 error_remaining_ambiguous=sum(r['multiple_toneless_readings'] for r in subsets['ERROR']))
        pronunciation.append(m)
    assert sum(x['correct_count'] for x in pronunciation) == 277
    assert sum(x['error_count'] for x in pronunciation) == 236

    def tags(r, dim):
        val = r['context_domains'] if dim == 'context_domains' else r['semantic_attributes'][dim]
        return (val or ['NO_LABEL']) if isinstance(val, list) else [val]

    attributes = []
    for dim in ('entity_type', 'quantitative_type', 'linguistic_functions', 'format_type', 'context_domains'):
        for tag in sorted({v for r in rows for v in tags(r, dim)}):
            m = compare(*[[r for r in groups[g] if tag in tags(r, dim)] for g in ('CORRECT', 'ERROR')], tag, dim)
            m['label_cn'] = (DOMAIN_NAMES if dim == 'context_domains' else LABELS)[tag]
            attributes.append(m)
    for dim, excluded, label in [('entity_type', {'NONE', 'UNKNOWN'}, '具体实体类型（合计）'),
                                  ('quantitative_type', {'NOT_QUANTITATIVE', 'UNKNOWN'}, '具体数值类型（合计）')]:
        m = compare(*[[r for r in groups[g] if r['semantic_attributes'][dim] not in excluded]
                      for g in ('CORRECT', 'ERROR')], 'SPECIFIC_TOTAL', dim)
        m['label_cn'] = label
        attributes.append(m)
    idx = {(m['dimension'], m['label']): m for m in attributes}
    display_specs = [
        ('语言功能', 'linguistic_functions', ['CONTENT_WORD', 'FUNCTION_WORD', 'DISFLUENCY', 'QUANTIFIER',
                                           'MODALITY', 'TEMPORAL_RELATION', 'NEGATION', 'STATUS_CHANGE']),
        ('实体', 'entity_type', ['SPECIFIC_TOTAL', 'PERSON', 'LOCATION', 'PRODUCT', 'ORGANIZATION', 'MIXED', 'OTHER_ENTITY']),
        ('数值', 'quantitative_type', ['SPECIFIC_TOTAL', 'NUMBER', 'MONEY', 'DATE', 'TIME', 'MEASUREMENT',
                                      'PERCENTAGE', 'PHONE_OR_IDENTIFIER', 'MIXED']),
        ('形式', 'format_type', ['DISFLUENCY_STYLE', 'PUNCTUATION', 'WHITESPACE', 'CAPITALIZATION', 'SCRIPT_VARIANT']),
        ('领域／粗主题', 'context_domains', ['REAL_ESTATE', 'DIGITAL_TECH', 'UNKNOWN']),
    ]
    main_attributes = [(title, idx[dim, tag]) for title, dim, labels in display_specs for tag in labels]
    summaries = {}
    for group, subset in groups.items():
        old = [r for r in subset if r['previous_multiple_readings']]
        ordinary = [r for r in subset if r['ordinary_comparison']]
        same = [r for r in ordinary if r['toneless_relation'] == 'SAME_TONELESS']
        summaries[group] = dict(count=len(subset), by_source=dict(Counter(r['source'] for r in subset)),
            previous_multiple_readings=len(old),
            tone_only_ambiguity_removed=sum(not r['multiple_toneless_readings'] for r in old),
            remaining_segment_ambiguity=sum(r['multiple_toneless_readings'] for r in old),
            ordinary_count=len(ordinary), default_same_count=len(same),
            default_same_with_segment_ambiguity=sum(r['multiple_toneless_readings'] for r in same),
            same_for_all_dictionary_choices=sum(r['same_sequence_for_all_dictionary_choices'] for r in ordinary),
            possibly_same_in_dictionary=sum(r['same_sequence_possible_in_dictionary'] for r in ordinary),
            by_source_details={s: dict(count=sum(r['source'] == s for r in subset),
                pronunciation=dict(Counter(r['toneless_relation'] for r in subset if r['source'] == s))) for s in SOURCES})
    supplemental_276 = dict(count=276,
        pronunciation=dict(Counter(r['toneless_relation'] for r in groups['CORRECT'] if r['case_key'] in lexical_keys)),
        content=[{'dimension': m['dimension'], 'label': m['label'],
                  'count': len(set(m['correct_case_keys']) & lexical_keys), 'denominator': 276,
                  'share': len(set(m['correct_case_keys']) & lexical_keys) / 276} for m in attributes])
    metrics = dict(method='equal', text_threshold=1, q0_threshold=.03, source_counts=dict(Counter(r['prediction'] for r in content)),
                   groups=summaries, pronunciation=pronunciation, content=attributes,
                   previous_276_cer_wer_disagreement_subset=supplemental_276)
    write('metrics.json', metrics)
    write('per_case.json', rows)
    write_csv('per_case.csv', rows)
    write_csv('pronunciation_comparison.csv', pronunciation)
    write_csv('content_comparison.csv', attributes)
    write('protocol.json', dict(version='prediction-attributes-toneless-v1', created_at=datetime.now(timezone.utc).isoformat(),
        method='Method 1, text abs(delta)>=1, q0 abs(delta)>0.03, conflicts abstain',
        groups={'CORRECT': 'H/H, H/NONE, NONE/H', 'ERROR': 'R/R, R/NONE, NONE/R'},
        excluded=['EMPTY', 'NOT_EVALUATED'], correct_denominator=277, error_denominator=236,
        toneless_rule='Remove trailing TONE3 tone digit 1-5, preserve syllable order, boundaries and v (ü)',
        default_policy='Use cached first dictionary readings; do not choose alternatives to maximize agreement',
        special_policy='Keep empty, unresolved and interjection/er groups separate in that order',
        ambiguity_policy='Retain per-character sets after tone removal; never assert acoustic compatibility',
        pinyin_source='existing pypinyin 0.55.0 full-transcript-context cache; no new conversion',
        content_source='existing semantic_attributes and coarse context_domains unchanged',
        human_labels_used=False, preserved_source_sha256=preserved,
        code_sha256=sha(Path(__file__)), attribute_helper_sha256=sha(ROOT/'scripts/asr_content_attributes/analyze.py')))

    phon_table = table(['去掉声调后的候选读音关系', '判正确组／277', '判错误组／236', '占比差（正确−错误）', '例子'],
        [[m['label'], cell(m, 'correct'), cell(m, 'error'), f"{m['correct_minus_error_pp']:+.2f}个百分点", m['example']]
         for m in pronunciation])
    content_table = table(['维度', '属性', '判正确组／277', '判错误组／236', '占比差（正确−错误）'],
        [[title, m['label_cn'], cell(m, 'correct'), cell(m, 'error'), f"{m['correct_minus_error_pp']:+.2f}个百分点"]
         for title, m in main_attributes])
    report = f'''# idea1：方法判正确与判错误的发音、内容属性对照

更新：2026-11-30。固定**方法一（文本阈值1、q0阈值0.03），冲突留空**。本次对照全部明确判正确的277处与判错误的236处；原120、AISHELL、AliMeeting分别为正确26/91/160、错误41/95/100。735处留空、39处未评估不混入。两组名称都是规则预测，未新增人工核验。

这次按“方法判正确”使用全部277处，包括AliMeeting第746条cpu／C P U；之前[与CER/WER分歧的276处](../accepted_lexical_errors/report.md)额外排除了该格式等价条目。旧276口径的重算结果另存metrics.json，原报告及所有模型结果保留。

[发音表CSV](pronunciation_comparison.csv) · [内容完整细分CSV](content_comparison.csv) · [513处逐条CSV](per_case.csv) · [逐条JSON](per_case.json) · [机器指标](metrics.json) · [协议](protocol.json) · [核验](verification.json)。

**表一：发音相关属性，去掉声调。** 从缓存拼音删去声调数字，保留音节边界及顺序；例如ru2／ru4归为ru／ru相同，lv与lu仍不同。主表使用词典默认读音，不根据预测结果挑选备选读法。六行互斥，各列相加等于本组总数。

{phon_table}

“瀑布屏／铺不平”按默认读音去调后都是**pu bu ping**，现计入“默认读音去调后相同”。“铺”的pu1／pu4去调后合并为pu；但“屏”还有ping／bing两类无调读音，这种声母差异不会因去调而消失。逐条表同时保留所有备选读音，因此上述“相同”描述默认序列，不是认证同音。

原来多读音单列的正确组101处中，11处的歧义只在声调，去调后消除；90处仍有不同的音节主体。错误组93处中，相应为16处消除、77处仍有差异。现在不再把这194处全放进“多读音”一行，而按默认无调序列分入主表，并保留歧义标记。

主表相同的36处正确项中28处仍有无调备选读法，37处错误项中14处仍有备选；若要求词典给出的所有备选选择都得到相同序列，则分别只有8处和23处。这是更保守的词典口径，不代表其余实际读音必然不同。“他／它”在正确组反复出现22处，默认同为ta，但词典给“他”另列的读法仍被保留。

去调后相同在正确组占36/277=13.00%，错误组37/236=15.68%；在可直接作普通音节比较的子集内分别为36/134=26.87%、37/137=27.01%，也很接近。**当前样本不支持“方法判正确的一组明显更集中于无调同音”**。更大的构成差异是一侧为空：正确组40.07%，错误组27.97%。这里统计的是候选读音关系，不是实际声学发音，不据此自动宽免近音或声调错误。

**表二：内容属性。** 沿用缓存LLM标签；语言功能、形式、领域可以多标签，实体/数值合计与其子类也重叠，因此本表不能相加至100%。比例分母始终为本列277或236。主表列主要类别与关键实体、数值细类，含其他小类、无标签及全部粗主题的完整细分见CSV。

{content_table}

正确组比错误组更集中于**重复／磕绊（45.85%对29.66%）和虚词（54.51%对38.56%）**；错误组实词占比更高（63.14%对48.74%）。重复标签在两场会议内也是同方向：AISHELL正确54/91、错误30/95；AliMeeting正确67/160、错误35/100。这些是规则选择的构成差异，不能当作各属性的真实出错概率。

具体实体的总占比接近（11.91%对11.86%），但标签组成不同：正确组PRODUCT 21处中15处只是“它”等产品指代；错误组LOCATION 12处中8处来自同一会议反复“下县”的表达。因此不能解释为21个产品名称被正确转写或12个独立地名识别错误。数值/金额等也沿用模型原标签，例如某些价格被标成NUMBER，MONEY=0不代表没有价格语境。

领域是既有粗主题：会议中的每处沿用该会议主题，旧120按关键词归类，未知保留。因此房地产/消费电子占比主要反映两场会议在两组中的权重，不能据此推出哪个领域更难。未知实体标签正确0/错误4，未知数值正确0/错误1，均保留在完整表中。

复现：在/data/lsr/dataflow运行 `PYTHONDONTWRITEBYTECODE=1 python scripts/asr_content_attributes/compare_predictions.py`。只做本地缓存聚合，未重跑q0、LLM或ASR；没有调整阈值、预测或人工标注。核对了两组逐条ID、原1287处预测和源文件哈希，六类读音分组闭合，旧276集合恰比277少cpu格式例。
'''
    (OUT / 'report.md').write_text(report)
    (OUT / 'compare_predictions.snapshot.py').write_bytes(Path(__file__).read_bytes())
    assert all(sha(ROOT / name) == digest for name, digest in preserved.items())
    write('verification.json', dict(verified_at=datetime.now(timezone.utc).isoformat(),
        input_rows=1287, correct=277, error=236, compared=513, previous_276_subset_verified=True,
        all_1287_predictions_recomputed_match=True, all_cached_pronunciation_ids_match=True,
        old_outputs_preserved=len(preserved), two_group_partitions_verified=True,
        real_case_checks=['pu_tone_merge_but_ping_bing_retained', 'ru2_ru4_merge', 'empty_candidate_priority',
                          'interjection_separate', 'latin_not_treated_as_empty_or_equal', 'v_distinct_from_u'],
        new_model_calls=0, new_cost_cny=0, human_labels_used=False, actual_audio_measurement=False,
        output_sha256={f.name: sha(f) for f in sorted(OUT.iterdir()) if f.is_file() and f.name != 'verification.json'}))
    print(json.dumps({'groups': summaries, 'output': str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
