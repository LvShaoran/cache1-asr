#!/usr/bin/env python3
"""Dictionary pronunciation descriptors, never inferred acoustic ground truth."""
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import pypinyin
from pypinyin import Style, pinyin
from pypinyin.contrib.tone_convert import to_finals, to_initials, to_normal

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT/'evidence/capacity/asr_content_attributes'
OUT = PARENT/'pronunciation'
SOURCE_NAMES = {'original120': '原120条', 'aishell4': 'AISHELL-4', 'alimeeting': 'AliMeeting'}
RELATIONS = {
    'EMPTY_CANDIDATE': '一侧为空候选',
    'UNRESOLVED_TEXT': '含未转换文字，读音未定',
    'SPECIAL_READING': '语气音节／儿等特殊读法，单列',
    'SAME_DEFAULT_PINYIN': '词典默认带调拼音相同',
    'TONE_ONLY_DEFAULT': '默认音节主体相同，仅声调不同',
    'SEGMENT_DIFFERENCE': '音节数相同，默认声母／韵母有差异',
    'LENGTH_DIFFERENCE': '默认音节数不同',
    'NO_PRONOUNCEABLE_TEXT': '双方均无可转换文本',
}
# These are descriptive reading-risk flags, not acoustic event labels.
SPECIAL = set('啊嗯哦呃唉哎诶噢额欸唔哼哟呦嗨嘿哈呵喔')
INITIAL_PAIRS = {
    'RETROFLEX_PAIR': {frozenset(p) for p in [('z','zh'),('c','ch'),('s','sh')]},
    'N_L_PAIR': {frozenset(('n','l'))},
    'F_H_PAIR': {frozenset(('f','h'))},
    'ASPIRATION_PAIR': {frozenset(p) for p in [('b','p'),('d','t'),('g','k'),('j','q'),('zh','ch'),('z','c')]},
}
NASAL_PAIRS = {frozenset(p) for p in [('an','ang'),('en','eng'),('in','ing'),('ian','iang'),('uan','uang'),('uen','ueng')]}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')


def write_csv(name, rows):
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list,dict)) else v for k,v in r.items()})


def clean(text):
    return ''.join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith('P'))


@lru_cache(maxsize=None)
def convert(text):
    # Phrase dictionary gets the complete available transcript view before target extraction.
    result = pinyin(text, style=Style.TONE3, heteronym=True, strict=True,
                    neutral_tone_with_five=True, errors=lambda x: list(x))
    assert len(result) == len(text), ('dictionary character mapping is not 1:1', text)
    return result


def candidate(row, side):
    views = [v for v in row['context_views'] if v['text'][slice(*v['target_range'])] == row[side]]
    assert len(views) == 1, (row['case_key'], side)
    view = views[0]
    start, end = view['target_range']
    sequence = []
    unresolved = []
    special_chars = []
    for i in range(start, end):
        char = view['text'][i]
        if not clean(char):
            continue
        variants = list(dict.fromkeys(convert(view['text'])[i]))
        if not variants or not all(re.fullmatch('[a-zv]+[1-5]', v) for v in variants):
            unresolved.append(dict(char=char, offset=i, dictionary_output=variants))
            continue
        default = variants[0]
        if char in SPECIAL:
            special_chars.append(char)
        sequence.append(dict(char=char, offset=i, pinyin=default, alternatives=variants,
                             initial=to_initials(default, strict=True), final=to_finals(default, strict=True),
                             tone=int(default[-1]), toneless=to_normal(default)))
    return dict(raw=row[side], normalized=clean(row[side]), view_id=view['turn_id'], target_range=[start,end],
                pinyin=[s['pinyin'] for s in sequence], syllables=sequence,
                unresolved_text=unresolved, has_context_reading_alternatives=any(len(s['alternatives'])>1 for s in sequence),
                special_chars=special_chars, contains_er='儿' in row[side],
                actual_audio_pronunciation=None, dictionary_reading_verified=False)


def characterize(row):
    r, h = candidate(row, 'reference'), candidate(row, 'hypothesis')
    a, b = r['syllables'], h['syllables']
    if not r['normalized'] and not h['normalized']:
        relation = 'NO_PRONOUNCEABLE_TEXT'
    elif not r['normalized'] or not h['normalized']:
        relation = 'EMPTY_CANDIDATE'
    elif r['unresolved_text'] or h['unresolved_text']:
        relation = 'UNRESOLVED_TEXT'
    elif r['special_chars'] or h['special_chars'] or r['contains_er'] or h['contains_er']:
        relation = 'SPECIAL_READING'
    elif r['pinyin'] == h['pinyin']:
        relation = 'SAME_DEFAULT_PINYIN'
    elif [x['toneless'] for x in a] == [x['toneless'] for x in b]:
        relation = 'TONE_ONLY_DEFAULT'
    elif len(a) == len(b):
        relation = 'SEGMENT_DIFFERENCE'
    else:
        relation = 'LENGTH_DIFFERENCE'
    simple = len(a) == len(b) == 1 and relation in ('SAME_DEFAULT_PINYIN','TONE_ONLY_DEFAULT','SEGMENT_DIFFERENCE')
    features = []
    if simple:
        x, y = a[0], b[0]
        for dim in ('initial','final','tone'):
            if x[dim] != y[dim]:
                features.append(dim.upper()+'_DIFFERENT')
        # Named segment comparisons require the other segment part to stay identical.
        if x['final'] == y['final']:
            for label, pairs in INITIAL_PAIRS.items():
                if frozenset((x['initial'],y['initial'])) in pairs:
                    features.append(label)
        if x['initial'] == y['initial'] and frozenset((x['final'],y['final'])) in NASAL_PAIRS:
            features.append('FRONT_BACK_NASAL_PAIR')
    alternates = r['has_context_reading_alternatives'] or h['has_context_reading_alternatives']
    conservative = 'MULTIPLE_DICTIONARY_READINGS' if alternates and relation in (
        'SAME_DEFAULT_PINYIN','TONE_ONLY_DEFAULT','SEGMENT_DIFFERENCE','LENGTH_DIFFERENCE') else relation
    return dict(case_key=row['case_key'],source=row['source'],page_index=row['page_index'],candidate_id=row['candidate_id'],
                selected=row['selected'],evaluable=row['evaluable'],prediction=row['prediction'],
                reference=row['reference'],hypothesis=row['hypothesis'],reference_reading=r,hypothesis_reading=h,
                default_reading_relation=relation,conservative_reading_relation=conservative,
                has_context_reading_alternatives=alternates,
                single_syllable_comparison_available=simple,single_syllable_features=features,
                decision_origin=row['decision_origin'],text_direction=row['text_direction'],q0_direction=row['q0_direction'],
                text_delta=row['text_delta'],q0_delta=row['q0_delta'],
                result_page='../'+row['result_page'] if row['result_page'] else None,
                cached_audio_check=row['audio_check'],context_views=row['context_views'],
                measured_acoustic_features=None,actual_audio_pronunciation=None,human_labels_used=False)


def measure(rows):
    selected=[r for r in rows if r['selected']]
    baseline=[r for r in rows if r['evaluable']]
    groups=[]
    for label in RELATIONS:
        subset=[r for r in selected if r['default_reading_relation']==label]
        groups.append(dict(relation=label,label_cn=RELATIONS[label],selected=len(subset),
                           background=sum(r['default_reading_relation']==label for r in baseline),
                           multiple_readings=sum(r['has_context_reading_alternatives'] for r in subset),
                           sources={s:sum(r['source']==s for r in subset) for s in SOURCE_NAMES},
                           origins=dict(Counter(r['decision_origin'] for r in subset)),case_keys=[r['case_key'] for r in subset]))
    simple=[r for r in selected if r['single_syllable_comparison_available']]
    one_reading=[r for r in simple if not r['has_context_reading_alternatives']]
    labels=['INITIAL_DIFFERENT','FINAL_DIFFERENT','TONE_DIFFERENT',*INITIAL_PAIRS,'FRONT_BACK_NASAL_PAIR']
    features=[dict(feature=label,selected=sum(label in r['single_syllable_features'] for r in simple),
                   single_reading_subset=sum(label in r['single_syllable_features'] for r in one_reading),
                   case_keys=[r['case_key'] for r in simple if label in r['single_syllable_features']]) for label in labels]
    empty=[r for r in selected if r['default_reading_relation']=='EMPTY_CANDIDATE']
    empty_pairs=Counter((r['reference'],r['hypothesis']) for r in empty)
    return dict(total=len(rows),evaluable=len(baseline),selected=len(selected),relations=groups,
                conservative_relations=dict(Counter(r['conservative_reading_relation'] for r in selected)),
                single_syllable_count=len(simple),single_syllable_single_context_reading_count=len(one_reading),
                single_syllable_features=features,
                single_syllable_tone_pairs=[dict(reference_tone=x,hypothesis_tone=y,count=n)
                    for (x,y),n in Counter((r['reference_reading']['syllables'][0]['tone'],r['hypothesis_reading']['syllables'][0]['tone'])
                        for r in simple if 'TONE_DIFFERENT' in r['single_syllable_features']).most_common()],
                empty_reference=sum(not r['reference_reading']['normalized'] for r in empty),
                empty_hypothesis=sum(not r['hypothesis_reading']['normalized'] for r in empty),
                empty_top_pairs=[dict(reference=a,hypothesis=b,count=n) for (a,b),n in empty_pairs.most_common(12)],
                flags=dict(any_context_reading_alternatives=sum(r['has_context_reading_alternatives'] for r in selected),
                           special_chars=sum(bool(r['reference_reading']['special_chars'] or r['hypothesis_reading']['special_chars']) for r in selected),
                           contains_er=sum(r['reference_reading']['contains_er'] or r['hypothesis_reading']['contains_er'] for r in selected),
                           unresolved_text=sum(bool(r['reference_reading']['unresolved_text'] or r['hypothesis_reading']['unresolved_text']) for r in selected)))


def md_table(headers,rows):
    esc=lambda x:str(x).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(esc,headers))+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(esc,r))+' |' for r in rows])


def render(rows,m):
    selected=[r for r in rows if r['selected']]
    text=['# 236处筛出项：候选读音逐条表','',
          '拼音由现有pypinyin词典在完整转写视图中生成，只是候选读音。没有听音认定、没有改变预测。',
          '语气词、儿、多音字及未转换文字均保留风险标记；5表示词典轻声标签，不是测得的声调。',
          '[发音属性报告](report.md) · [CSV](selected_cases.csv) · [JSON](selected_cases.json)','']
    for source,name in SOURCE_NAMES.items():
        text += [f'## {name}','',md_table(
            ['原序号','R / H','R默认拼音','H默认拼音','默认比较结果','词典仍有多读音','单音节默认差异','原报警来源'],
            [[f'[{r["page_index"]}](../../asr_meeting_screening/results.html#case={r["page_index"]})' if r['result_page'] else r['page_index'],
              f'{r["reference"] or "∅"} / {r["hypothesis"] or "∅"}',
              ' '.join(r['reference_reading']['pinyin']) or '—', ' '.join(r['hypothesis_reading']['pinyin']) or '—',
              RELATIONS[r['default_reading_relation']], '是' if r['has_context_reading_alternatives'] else '否',
              ', '.join(r['single_syllable_features']) or '—',r['decision_origin']] for r in selected if r['source']==source]),'']
    (OUT/'cases.md').write_text('\n'.join(text))
    tables=['# 候选读音统计','',md_table(
        ['候选读音关系','原120/41','AISHELL/95','AliMeeting/100','合计/236','占筛出','其中词典仍有多读音','有效背景/1248'],
        [[x['label_cn'],*[x['sources'][s] for s in SOURCE_NAMES],x['selected'],f"{x['selected']/236:.2%}",x['multiple_readings'],x['background']] for x in m['relations']]),'',
        f"普通单音节对应的可比较子集为{m['single_syllable_count']}处，词典在给定文本中只列一种读音的子集为{m['single_syllable_single_context_reading_count']}处。后者仍不是人工认证读音。",'',
        md_table(['差异项','单音节子集计数','其中只列一种读音'],[[x['feature'],x['selected'],x['single_reading_subset']] for x in m['single_syllable_features']]),'']
    (OUT/'tables.md').write_text('\n'.join(tables))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    before=read(PARENT/'verification.json')['output_sha256']
    assert all(sha(PARENT/k)==v for k,v in before.items())
    source=PARENT/'all_differences.json'; source_hash=sha(source)
    pkg=Path(pypinyin.__file__).parent
    assert pypinyin.__version__=='0.55.0', 'review dictionary/version changes before reusing the description'
    protocol=dict(version='candidate-pronunciation-v1',generated_at=datetime.now(timezone.utc).isoformat(),
                  selection='unchanged Method 1 (text>=1, abs(q0)>.03), ERROR only',
                  input_file=str(source),input_sha256=source_hash,source_prediction_modified=False,
                  pypinyin_version=pypinyin.__version__,dictionary_sha256={n:sha(pkg/n) for n in ['pinyin_dict.json','phrases_dict.json']},
                  input_scope='complete transcript view for phrase lookup, then exact original target character range',
                  normalization='remove Unicode punctuation and whitespace only; do not guess number/Latin readings',
                  defaults='first dictionary reading; alternatives preserved; strict initials/finals, TONE3, neutral=5',
                  relation_priority=list(RELATIONS),special_chars=sorted(SPECIAL),er_handling='flag all 儿; do not infer erhua',
                  comparison='no arbitrary near-sound threshold; single-syllable component comparisons only',
                  initial_pairs={k:[sorted(p) for p in sorted(v,key=lambda s:sorted(s))] for k,v in INITIAL_PAIRS.items()},
                  nasal_pairs=[sorted(p) for p in sorted(NASAL_PAIRS,key=lambda s:sorted(s))],
                  limits=['dictionary Mandarin readings, not observed pronunciation','phrase dictionaries may mix lexical and sandhi readings',
                          'tone sandhi, actual neutral tones, dialects, nasalized interjections and speaker overlap not acoustically measured',
                          'reference text is not a phonetic gold standard','pinyin components are not IPA phones'],
                  new_model_calls=0,new_cost_cny=0,human_labels_used=False)
    write('protocol.json',protocol)
    raw=read(source);rows=[characterize(r) for r in raw];m=measure(rows)
    assert (m['total'],m['evaluable'],m['selected'])==(1287,1248,236)
    assert sum(x['selected'] for x in m['relations'])==236
    assert sum(x['background'] for x in m['relations'])==1248
    assert sum(m['conservative_relations'].values())==236
    for row in rows:
        for side in ('reference','hypothesis'):
            value=row[side+'_reading']
            assert len(value['normalized'])==len(value['syllables'])+len(value['unresolved_text'])
    selected=[r for r in rows if r['selected']]
    write('selected_cases.json',selected);write('all_differences.json',rows);write('metrics.json',m)
    flat=[]
    for r in selected:
        flat.append({k:v for k,v in r.items() if k not in ('reference_reading','hypothesis_reading','context_views')} |
                    {f'{side}_{key}': r[f'{side}_reading'][key] for side in ('reference','hypothesis')
                     for key in ('pinyin','syllables','unresolved_text','special_chars','contains_er')})
    write_csv('selected_cases.csv',flat)
    render(rows,m)
    assert sha(source)==source_hash and all(sha(PARENT/k)==v for k,v in before.items())
    (OUT/'pronunciation.snapshot.py').write_bytes(Path(__file__).read_bytes())
    write('verification.json',dict(verified_at=datetime.now(timezone.utc).isoformat(),rows=1287,selected=236,
        source_and_frozen_content_analysis_unchanged=True,exact_target_view_matches=2574,
        all_target_characters_mapped_one_to_one=True,all_nonpunctuation_characters_accounted_for=True,
        relation_partition_verified=True,
        human_labels_used=False,actual_audio_listening_or_acoustic_measurement=False,new_model_calls=0,
        code_sha256=sha(Path(__file__)),output_sha256={p.name:sha(p) for p in sorted(OUT.iterdir())
            if p.is_file() and p.name not in ('verification.json','run.log')}))
    print(json.dumps(m,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
