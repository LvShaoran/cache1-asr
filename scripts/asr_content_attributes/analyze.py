#!/usr/bin/env python3
"""Offline descriptive attributes of Method-1 alerts; no human labels/models used."""
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'evidence/capacity'
OLD = EVIDENCE / 'asr_text_context_v2'
MEET = EVIDENCE / 'asr_meeting_screening'
OUT = EVIDENCE / 'asr_content_attributes'
KEY = 'equal_t1_q0.03'
SOURCES = ['original120', 'aishell4', 'alimeeting']
SOURCE_NAMES = {'original120': '原120条', 'aishell4': 'AISHELL-4会议', 'alimeeting': 'AliMeeting会议'}
ORIGINS = ['TEXT_ONLY', 'Q0_ONLY', 'BOTH_AGREE']
ORIGIN_NAMES = {'TEXT_ONLY': '仅文本触发', 'Q0_ONLY': '仅q0触发', 'BOTH_AGREE': '两路一致'}
DIM_NAMES = {'entity_type': '实体类型', 'quantitative_type': '数值类型',
             'linguistic_functions': '语言功能', 'format_type': '形式类型'}
LABELS = {
    'NONE': '无实体标签', 'PERSON': '人名／人物实体', 'LOCATION': '地点／地域',
    'ORGANIZATION': '机构', 'PRODUCT': '产品', 'EVENT': '事件', 'WORK': '作品',
    'OTHER_ENTITY': '其他实体', 'MIXED': '混合类型', 'UNKNOWN': '未知',
    'NOT_QUANTITATIVE': '非数值', 'NUMBER': '数量／数字', 'MONEY': '金额',
    'DATE': '日期', 'TIME': '时间', 'PERCENTAGE': '比例', 'MEASUREMENT': '计量',
    'PHONE_OR_IDENTIFIER': '电话／编号', 'NEGATION': '否定', 'MODALITY': '情态',
    'STATUS_CHANGE': '状态变化', 'TEMPORAL_RELATION': '时间关系', 'QUANTIFIER': '量词／量化表达',
    'DISFLUENCY': '重复／磕绊等不流畅表达', 'FUNCTION_WORD': '虚词', 'CONTENT_WORD': '实词',
    'CODE_SWITCHING': '语码切换', 'ABBREVIATION': '缩略语', 'OTHER': '其他',
    'NUMERAL_STYLE': '数字书写', 'PUNCTUATION': '标点相关', 'CAPITALIZATION': '大小写',
    'WHITESPACE': '空白', 'FULL_HALF_WIDTH': '全半角', 'URL': '网址', 'EMAIL': '邮箱',
    'UNIT_STYLE': '单位书写', 'SCRIPT_VARIANT': '字形变体',
    'DISFLUENCY_STYLE': '不流畅表达的转写形式', 'NO_LABEL': '未返回该维度标签（空列表）',
}
# Supplemental context topics, not additions/corrections to cached LLM attributes.
# Both original transcript views are searched; unmatched text remains UNKNOWN.
DOMAIN_RULES = {
    'REAL_ESTATE': ('房地产／房屋装修', ['楼盘', '购房', '房价', '房屋', '买房', '商铺', '精装房', '户型']),
    'DIGITAL_TECH': ('信息技术／消费电子', ['手机', '智能语音', '电子终端', '电子端', '计算机', '软件', '屏幕']),
    'HEALTH': ('医疗／健康／身体', ['医院', '伤肝', '上感', '食材', '胸部', '文胸', '牙套', '人流', '医生', '手术']),
    'BEAUTY': ('美妆／护肤', ['化妆', '爽肤水', '肌底液', '基底液', '精华液']),
    'EDUCATION': ('教育／写作', ['学校', '学术', '学生', '年级', '教育', '段环境描写', '段、环境描写', '大学生']),
    'SPORT': ('体育', ['连胜', '挥杆', '击球', '门将', '滑雪', '篮球', '足球']),
    'BUSINESS_FINANCE': ('商业／金融／职场', ['企业', '客户', '股东', '债券', '毛利率', '谋利', '锁仓', '集团', '财务', '出差']),
    'PUBLIC_POLICY': ('公共管理／法律／就业政策', ['税务', '扶持', '就业', '创业', '警卫队', '法律', '法院']),
    'TRANSPORT': ('汽车／交通／运载工程', ['乘员舱', '起亚', '开车', '费油', '船上', '汽车', '航班']),
    'ELECTRICAL': ('电力／电气工程', ['变电所', '绝缘', '电网', '电压']),
    'GEOGRAPHY_TRAVEL': ('地理／旅游', ['圣湖', '亚丁', '敦煌', '会宁', '地域', '瑞士', '人口']),
    'CULTURE_RELIGION': ('文化／民俗／宗教', ['文化', '貔貅', '财运', '业力', '佛教']),
    'PHOTOGRAPHY': ('摄影／图像处理', ['照片', '摄影', '裁剪']),
}
DOMAIN_NAMES = {k: v[0] for k, v in DOMAIN_RULES.items()} | {'UNKNOWN': '无法据现有短句明确归类'}
MEETING_TOPIC = {'aishell4': 'REAL_ESTATE', 'alimeeting': 'DIGITAL_TECH'}
TOPIC_PROBES = {'aishell4': ['楼盘', '资金回笼', '精装房'], 'alimeeting': ['手机', '屏幕', '售后']}
INPUT_HASHES = {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    path = Path(path)
    INPUT_HASHES[str(path.relative_to(ROOT))] = sha(path)
    return json.loads(path.read_text())


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def csv_write(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                        for k, v in r.items()})


def ratio(a, b):
    return a / b if b else None


def pct(a, b):
    return f'{100*a/b:.2f}%' if b else '—'


def table(headers, rows):
    def escape(x):
        return str(x).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(map(escape, headers)) + ' |',
                      '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(map(escape, r)) + ' |' for r in rows])


def unique(rows):
    d = {r['candidate_id']: r for r in rows}
    assert len(d) == len(rows)
    return d


def validate_manifest(root, manifest, key):
    entries = read(root / manifest)[key]
    for rel, digest in entries.items():
        assert sha(root / rel) == digest, f'frozen output changed: {root / rel}'
    return len(entries)


def prediction(td, qd):
    t = 'MISSING' if td is None else 'R' if td >= 1 else 'H' if td <= -1 else 'NONE'
    q = 'MISSING' if qd is None else 'R' if qd > .03 else 'H' if qd < -.03 else 'NONE'
    if 'MISSING' in (t, q):
        return t, q, 'NOT_EVALUATED', 'MISSING_EVIDENCE'
    if t == q == 'NONE':
        return t, q, 'EMPTY', 'BOTH_ABSTAIN'
    if t != q and 'NONE' not in (t, q):
        return t, q, 'EMPTY', 'CONFLICT_ABSTAIN'
    side = t if t != 'NONE' else q
    origin = 'BOTH_AGREE' if t == q else 'Q0_ONLY' if t == 'NONE' else 'TEXT_ONLY'
    return t, q, 'ERROR' if side == 'R' else 'CORRECT', origin


def validate_attrs(attrs, enums):
    assert set(attrs) == set(enums)
    for dim, allowed in enums.items():
        value = attrs[dim]
        assert isinstance(value, list) == (dim in ('linguistic_functions', 'format_type'))
        labels = value if isinstance(value, list) else [value]
        assert set(labels) <= set(allowed)
        assert len(labels) == len(set(labels)), 'duplicate labels must not inflate counts'


def has(row, dimension, label):
    v = row['semantic_attributes'][dimension]
    if label == 'NO_LABEL':
        return v == []
    return label in v if isinstance(v, list) else label == v


def topic_for_old(views):
    matches = []
    for domain, (_, words) in DOMAIN_RULES.items():
        for view in views:
            for word in words:
                start = view['text'].find(word)
                if start >= 0:
                    matches.append(dict(domain=domain, turn_id=view['turn_id'], quote=word,
                                        range=[start, start+len(word)], text=view['text']))
    return sorted({m['domain'] for m in matches}) or ['UNKNOWN'], matches


def build_rows(enums):
    old_path = OLD / 'runs/2865ce7d43b601cd6dc9/comparison.pretty.json'
    old = read(old_path)
    raw_old = unique(read(OLD / 'runs/2865ce7d43b601cd6dc9/results.json'))
    old_grid = unique(read(OLD / 'fusion_evaluation/grid_predictions.json')[KEY])
    meetings = read(MEET / 'per_difference.json')
    rows = []
    topic_evidence = {}
    for dataset, probes in TOPIC_PROBES.items():
        quotes = []
        for needle in probes:
            r = next(r for r in meetings if r['dataset'] == dataset and needle in r['reference_full'])
            txt = r['reference_full']; i = txt.index(needle)
            start, end = max(0, i-16), min(len(txt), i+len(needle)+25)
            quotes.append(dict(candidate_id=r['candidate_id'], page_index=r['page_index'],
                               field='reference_full', quote=txt[start:end], range=[start, end]))
        topic_evidence[dataset] = dict(domain=MEETING_TOPIC[dataset], scope='meeting_topic',
                                       method='coarse_topic_from_cached_transcript', quotes=quotes)
    for source, inputs in [('original120', old), ('meetings', meetings)]:
        for r in inputs:
            cid = r['candidate_id']
            is_old = source == 'original120'
            source_id = source if is_old else r['dataset']
            p = old_grid[cid] if is_old else r['predictions'][KEY]
            t = r if is_old else r['text_meeting']
            q = None if is_old else r['q0']
            attrs = t.get('semantic_attributes') if t['status'] == 'VALID' else None
            raw_path = OLD / 'runs/2865ce7d43b601cd6dc9/results.json' if is_old else MEET/'text/meeting'/f'{cid}.json'
            raw = raw_old[cid] if is_old else read(raw_path)
            assert raw['status'] == t['status']
            if attrs is not None:
                validate_attrs(attrs, enums)
                assert attrs == raw['parsed']['semantic_attributes']
                mapped = {r['mapping'][ab]: raw['parsed']['context_support'][f'score_{ab}'] for ab in ('A', 'B')}
                assert mapped['reference'] == t['score_reference'] and mapped['hypothesis'] == t['score_hypothesis']
                td = t['score_reference'] - t['score_hypothesis']
            else:
                td = None
            qvalid = is_old or q['status'] == 'VALID'
            qref = r['q0_reference_nll'] if is_old else q.get('reference_nll')
            qhyp = r['q0_hypothesis_nll'] if is_old else q.get('hypothesis_nll')
            qd = qhyp - qref if qvalid else None
            if qvalid:
                assert all(math.isfinite(v) for v in (qref, qhyp, qd))
                assert qd == (r['q0_delta'] if is_old else q['delta'])
            tdirection, qdirection, predicted, origin = prediction(td, qd)
            assert (tdirection, qdirection, predicted, origin) == (
                p['text_direction'], p['q0_direction'], p['prediction'],
                p['decision_origin'] if is_old else p['origin'])
            if is_old:
                views = r['context_views']
                domains, domain_evidence = topic_for_old(views)
            else:
                # Full original R/H texts are kept separately from LLM's wider context.
                views = [dict(turn_id='reference_full', text=r['reference_full'], target_range=r['reference_range']),
                         dict(turn_id='hypothesis_full', text=r['hypothesis_full'], target_range=r['hypothesis_range'])]
                domains, domain_evidence = [MEETING_TOPIC[source_id]], topic_evidence[source_id]['quotes']
            rows.append(dict(
                case_key=f'{source_id}:{cid}', source=source_id, page_index=r['page_index'], candidate_id=cid,
                meeting_id=r.get('meeting_id'), recording_id=r.get('recording_id'), block_id=r.get('block_id'),
                reference=r['reference'], hypothesis=r['hypothesis'], mapping=r['mapping'],
                context_views=views, source_result=str((old_path if is_old else MEET/'per_difference.json').relative_to(ROOT)),
                raw_model_result=str(raw_path.relative_to(ROOT)), model_request_id=raw['request_id'],
                audio_path=r.get('audio_path'), audio_start=r.get('audio_start'), audio_end=r.get('audio_end'),
                result_page=None if is_old else f'../asr_meeting_screening/results.html#case={r["page_index"]}',
                text_status=t['status'], q0_status='VALID' if qvalid else q['status'],
                score_reference=t.get('score_reference'), score_hypothesis=t.get('score_hypothesis'), text_delta=td,
                q0_reference_nll=qref, q0_hypothesis_nll=qhyp, q0_delta=qd,
                text_direction=tdirection, q0_direction=qdirection, prediction=predicted, decision_origin=origin,
                selected=predicted == 'ERROR', evaluable=predicted != 'NOT_EVALUATED',
                text_basis=t.get('basis'), audio_check=t.get('audio_check'), text_reason=t.get('reason'),
                text_evidence=t.get('evidence'), semantic_attributes=attrs,
                context_domains=domains, context_domain_scope='sentence_topic' if is_old else 'meeting_topic',
                context_domain_method='keyword_v1' if is_old else 'coarse_topic_from_cached_transcript',
                context_domain_evidence=domain_evidence, attributes_human_verified=False, error_human_verified=False,
            ))
    # A second frozen prediction artifact must match the selected grid, by ID, never by list order.
    with (MEET/'grid_predictions.csv').open(encoding='utf-8-sig', newline='') as f:
        grid = {p['candidate_id']: p for p in csv.DictReader(f)
                if p['method'] == 'equal' and float(p['text_threshold']) == 1 and float(p['q0_threshold']) == .03}
    INPUT_HASHES[str((MEET/'grid_predictions.csv').relative_to(ROOT))] = sha(MEET/'grid_predictions.csv')
    assert len(grid) == len(meetings) == 1167
    for row in rows:
        if row['source'] != 'original120':
            frozen = grid[row['candidate_id']]
            for field in ('prediction', 'text_direction', 'q0_direction'):
                assert row[field] == frozen[field]
    assert len({r['case_key'] for r in rows}) == len(rows) == 1287
    assert sum(r['text_status'] == 'VALID' for r in rows) == 1262
    assert sum(r['selected'] and r['semantic_attributes'] is not None for r in rows) == 236
    assert not any(r['selected'] and r['decision_origin'] == 'CONFLICT_ABSTAIN' for r in rows)
    return rows, topic_evidence


def measure(rows, enums):
    selected = [r for r in rows if r['selected']]
    evaluated = [r for r in rows if r['evaluable']]
    counts = {}
    for source in SOURCES + ['TOTAL']:
        pool = rows if source == 'TOTAL' else [r for r in rows if r['source'] == source]
        chosen = [r for r in pool if r['selected']]
        counts[source] = dict(total=len(pool), evaluable=sum(r['evaluable'] for r in pool), selected=len(chosen),
                              predictions=dict(Counter(r['prediction'] for r in pool)),
                              conflicts=sum(r['decision_origin'] == 'CONFLICT_ABSTAIN' for r in pool),
                              origins={k: sum(r['decision_origin'] == k for r in chosen) for k in ORIGINS})
    assert [counts[s]['selected'] for s in SOURCES] == [41, 95, 100]
    assert counts['TOTAL']['evaluable'] == 1248 and len(selected) == 236
    distribution = []
    for dim, labels in enums.items():
        for label in labels + (['NO_LABEL'] if dim in ('linguistic_functions', 'format_type') else []):
            sels = [r for r in selected if has(r, dim, label)]
            base = [r for r in evaluated if has(r, dim, label)]
            share = ratio(len(sels), len(selected)); background = ratio(len(base), len(evaluated))
            d = dict(dimension=dim, label=label, label_cn=LABELS[label], selected_count=len(sels),
                     selected_denominator=len(selected), selected_share=share,
                     background_count=len(base), background_denominator=len(evaluated), background_share=background,
                     rule_alarm_rate_within_tag=ratio(len(sels), len(base)),
                     share_ratio=ratio(share, background) if background else None,
                     **{f'{s}_selected': sum(r['source'] == s for r in sels) for s in SOURCES},
                     **{f'{s}_background': sum(r['source'] == s for r in base) for s in SOURCES},
                     **{f'{origin}_selected': sum(r['decision_origin'] == origin for r in sels) for origin in ORIGINS},
                     case_keys=[r['case_key'] for r in sels])
            distribution.append(d)
    # Exclusive dimensions include every case exactly once; multi-label dimensions need not add to 100%.
    for dim in ('entity_type', 'quantitative_type'):
        assert sum(d['selected_count'] for d in distribution if d['dimension'] == dim) == len(selected)
        assert sum(d['background_count'] for d in distribution if d['dimension'] == dim) == len(evaluated)
    aggregate_filters = {
        'specific_entity': lambda r: r['semantic_attributes']['entity_type'] not in ('NONE', 'UNKNOWN'),
        'specific_quantity': lambda r: r['semantic_attributes']['quantitative_type'] not in ('NOT_QUANTITATIVE', 'UNKNOWN'),
        'content_and_function': lambda r: has(r, 'linguistic_functions', 'CONTENT_WORD') and has(r, 'linguistic_functions', 'FUNCTION_WORD'),
        'disfluency_and_function': lambda r: has(r, 'linguistic_functions', 'DISFLUENCY') and has(r, 'linguistic_functions', 'FUNCTION_WORD'),
        'disfluency_or_style': lambda r: has(r, 'linguistic_functions', 'DISFLUENCY') or has(r, 'format_type', 'DISFLUENCY_STYLE'),
        'audio_repetition_flag': lambda r: r['audio_check'] in ('REPETITION_OR_RESTART', 'REPETITION_WITH_CONTENT_CONSTRAINT'),
    }
    aggregates = {k: dict(selected=sum(f(r) for r in selected), background=sum(f(r) for r in evaluated),
                          origins={o: sum(f(r) and r['decision_origin'] == o for r in selected) for o in ORIGINS})
                  for k, f in aggregate_filters.items()}
    domains = [dict(domain=k, name=DOMAIN_NAMES[k], selected=sum(k in r['context_domains'] for r in selected),
                    **{s: sum(k in r['context_domains'] and r['source'] == s for r in selected) for s in SOURCES})
               for k in DOMAIN_NAMES]
    bases = []
    for origin in ORIGINS:
        pool = [r for r in selected if r['decision_origin'] == origin]
        bases.append(dict(origin=origin, total=len(pool), basis=dict(Counter(r['text_basis'] for r in pool)),
                          audio_check=dict(Counter(r['audio_check'] for r in pool))))
    pairs = []
    for source in SOURCES:
        pool = [r for r in selected if r['source'] == source]
        for (ref, hyp), n in Counter((r['reference'], r['hypothesis']) for r in pool).most_common():
            if n > 1:
                group = [r for r in pool if (r['reference'], r['hypothesis']) == (ref, hyp)]
                pairs.append(dict(source=source, reference=ref, hypothesis=hyp, count=n,
                                  pages=[r['page_index'] for r in group],
                                  origins=dict(Counter(r['decision_origin'] for r in group))))
    return dict(counts=counts, distributions=distribution, aggregates=aggregates, domains=domains,
                origin_details=bases, repeated_pairs=pairs)


def flat(row):
    attrs = row['semantic_attributes'] or {k: None for k in DIM_NAMES}
    return {k: v for k, v in row.items() if k != 'semantic_attributes'} | attrs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old_before = validate_manifest(OLD/'fusion_evaluation', 'verification.json', 'output_sha256')
    meetings_before = validate_manifest(MEET, 'verification.json', 'delivered_sha256')
    schema = read(MEET/'output.schema.json')['properties']['semantic_attributes']['properties']
    enums = {k: v.get('enum', v.get('items', {}).get('enum')) for k, v in schema.items()}
    protocol = dict(version='content-attributes-v1', generated_at=datetime.now(timezone.utc).isoformat(),
                    method='equal', prediction_key=KEY, text_threshold=1, text_comparison='abs(score_R-score_H) >= 1',
                    q0_threshold=.03, q0_comparison='abs(NLL_H-NLL_R) > 0.03',
                    selected='at least one R, no H, both score sources valid', conflicts='not selected; EMPTY',
                    both_abstain='EMPTY, not verified correct', human_labels_read=False, human_labels_used=False,
                    unit='one original local difference', background='all differences with both valid score sources',
                    attribute_origin='cached GPT-5.6-sol output, unchanged, not human verified',
                    domain_origin='supplemental coarse text topics; not technical-term annotation',
                    domain_rules={k: dict(name=n, keywords=w) for k, (n, w) in DOMAIN_RULES.items()},
                    domain_unknown='no matched keyword', meeting_topics=MEETING_TOPIC,
                    domains_are_multilabel=True, scalar_dimensions=['entity_type', 'quantitative_type'],
                    multilabel_dimensions=['linguistic_functions', 'format_type'],
                    mixed_not_expanded=True, new_model_calls=0, new_cost_cny=0)
    # Write the rules before generating selections and statistics.
    write('protocol.json', protocol)
    rows, topic_evidence = build_rows(enums)
    metrics = measure(rows, enums)
    selected = [r for r in rows if r['selected']]
    write('selected_cases.json', selected)
    csv_write('selected_cases.csv', [flat(r) for r in selected])
    write('all_differences.json', rows)
    write('metrics.json', metrics)
    csv_write('attribute_counts.csv', metrics['distributions'])
    write('domain_provenance.json', dict(rules=protocol['domain_rules'], meetings=topic_evidence,
                                        original120=[dict(case_key=r['case_key'], page_index=r['page_index'],
                                                          selected=r['selected'], domains=r['context_domains'],
                                                          evidence=r['context_domain_evidence'])
                                                     for r in rows if r['source'] == 'original120']))
    write('sources.sha256.json', INPUT_HASHES)
    render_tables(metrics)
    render_cases(selected)
    # Confirm no frozen inputs changed while reading/writing the new directory.
    assert all(sha(ROOT/p) == h for p, h in INPUT_HASHES.items())
    assert validate_manifest(OLD/'fusion_evaluation', 'verification.json', 'output_sha256') == old_before
    assert validate_manifest(MEET, 'verification.json', 'delivered_sha256') == meetings_before
    (OUT/'analyze.snapshot.py').write_bytes(Path(__file__).read_bytes())
    write('verification.json', dict(
        verified_at=datetime.now(timezone.utc).isoformat(), old_frozen_files_unchanged=old_before,
        meeting_frozen_files_unchanged=meetings_before, input_files_hashed=len(INPUT_HASHES),
        predictions_recomputed_and_matched=1287, meeting_csv_predictions_also_matched=1167,
        valid_text_attributes_matched_raw_output=1262, selected_attributes_matched_raw_output=236,
        selection_counts=[41, 95, 100], unique_case_keys=1287, conflicts_selected=0,
        scalar_attribute_denominators_verified=True, duplicate_multilabel_values=0,
        human_labels_read=False, human_label_filter_applied=False, model_calls=0, added_cost_cny=0,
        analysis_code_sha256=sha(Path(__file__)),
        output_sha256={p.name: sha(p) for p in sorted(OUT.iterdir())
                       if p.is_file() and p.name not in ('verification.json', 'run.log')},
    ))
    print(json.dumps(dict(counts=metrics['counts'], aggregates=metrics['aggregates'],
                          domains=metrics['domains'], origin_details=metrics['origin_details']),
                     ensure_ascii=False, indent=2))


def render_tables(metrics):
    sections = ['# 属性完整统计表', '', '本表由 analyze.py 生成。筛出集合236处；背景为两路分数有效的1248处差异。',
                '多标签按每处去重计数，比例可相加超过100%；背景不是全部语音中的属性出现次数。', '']
    for dim, title in DIM_NAMES.items():
        sections += [f'## {title}', '', table(
            ['标签', '原120筛出/41', 'AISHELL筛出/95', 'AliMeeting筛出/100', '筛出/236', '占筛出',
             '背景/1248', '占背景', '该标签差异的规则报警率'],
            [[f'{d["label_cn"]} ({d["label"]})', d['original120_selected'], d['aishell4_selected'],
              d['alimeeting_selected'], d['selected_count'], pct(d['selected_count'], 236),
              d['background_count'], pct(d['background_count'], 1248),
              f'{d["selected_count"]}/{d["background_count"]} ({pct(d["selected_count"], d["background_count"])})']
             for d in metrics['distributions'] if d['dimension'] == dim]), '']
    sections += ['## 属性与报警来源', '', table(
        ['维度/标签', '合计', '仅文本/125', '仅q0/90', '两路一致/21'],
        [[f'{DIM_NAMES[d["dimension"]]}/{d["label"]}', d['selected_count']] +
         [d[f'{o}_selected'] for o in ORIGINS] for d in metrics['distributions'] if d['selected_count']]), '']
    sections += ['## 粗粒度语境领域（补充标记）', '',
                 '会议项继承会议主题；原120项按两份原句关键词标记，允许多领域。没有断言争议片段本身是术语。', '',
                 table(['语境领域', '原120筛出', 'AISHELL筛出', 'AliMeeting筛出', '合计/236'],
                       [[d['name'], d['original120'], d['aishell4'], d['alimeeting'],
                         f'{d["selected"]} ({pct(d["selected"],236)})'] for d in metrics['domains']]), '']
    (OUT/'attribute_tables.md').write_text('\n'.join(sections))


def render_cases(rows):
    sections = ['# 方法一(1, 0.03)：236处筛出项', '',
                '这些是未在本轮人工核验的规则预测；R=reference，H=ASR hypothesis。原标签原样保留。',
                '[详细CSV](selected_cases.csv) · [完整JSON](selected_cases.json) · [报告](report.md)', '']
    for source in SOURCES:
        sections += [f'## {SOURCE_NAMES[source]}', '', table(
            ['原序号', 'R / H', '报警来源', '文本差/R−H', 'q0差/H−R', '实体', '数值', '语言功能', '形式', '语境领域'],
            [[f'[{r["page_index"]}]({r["result_page"]})' if r['result_page'] else r['page_index'],
              f'{r["reference"] or "∅"} / {r["hypothesis"] or "∅"}', ORIGIN_NAMES[r['decision_origin']],
              r['text_delta'], f'{r["q0_delta"]:+.6f}', r['semantic_attributes']['entity_type'],
              r['semantic_attributes']['quantitative_type'], ', '.join(r['semantic_attributes']['linguistic_functions']) or '—',
              ', '.join(r['semantic_attributes']['format_type']) or '—',
              '；'.join(DOMAIN_NAMES[d] for d in r['context_domains'])] for r in rows if r['source'] == source]), '']
    (OUT/'cases.md').write_text('\n'.join(sections))


if __name__ == '__main__':
    main()
