#!/usr/bin/env python3
"""Method-1 explicit acceptance versus lexical CER/WER, using cached evidence."""
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'DataFlow'))
import jieba
from dataflow.utils.speech.benchmark import score_pair
from dataflow.utils.speech.error_rates import SCORING_RULE_VERSION, character_tokens, normalize_text
from dataflow.utils.speech.metrics import token_counts
from analyze import DIM_NAMES, LABELS, DOMAIN_NAMES, SOURCES, SOURCE_NAMES, has, table, pct

PARENT = ROOT/'evidence/capacity/asr_content_attributes'
PHON = PARENT/'pronunciation'
OUT = PARENT/'accepted_lexical_errors'
ORIGINS = ['TEXT_ONLY','Q0_ONLY','BOTH_AGREE']
ORIGIN_NAMES = {'TEXT_ONLY':'仅文本偏H','Q0_ONLY':'仅q0偏H','BOTH_AGREE':'两路都偏H'}
RELATION_NAMES = {
    'EMPTY_CANDIDATE':'一侧为空候选','MULTIPLE_DICTIONARY_READINGS':'普通候选仍有多读音',
    'SPECIAL_READING':'语气字／儿等特殊读法','SAME_DEFAULT_PINYIN':'带调拼音相同',
    'TONE_ONLY_DEFAULT':'音节主体相同，仅调不同','SEGMENT_DIFFERENCE':'音节数相同，音段不同',
    'LENGTH_DIFFERENCE':'音节数不同','UNRESOLVED_TEXT':'含未转换文字','NO_PRONOUNCEABLE_TEXT':'双方无可转换文本',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(name, obj):
    (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')


def csv_write(name, rows):
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader()
        for r in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def verify_parent(folder):
    hashes=read(folder/'verification.json')['output_sha256']
    for name,digest in hashes.items():
        assert sha(folder/name)==digest,(folder,name)
    return hashes


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    content_hashes=verify_parent(PARENT);phon_hashes=verify_parent(PHON)
    content=read(PARENT/'all_differences.json');phon={r['case_key']:r for r in read(PHON/'all_differences.json')}
    assert len(content)==len(phon)==1287
    shortlist=[r for r in content if r['prediction']=='CORRECT']
    errors=[r for r in content if r['prediction']=='ERROR']
    background=[r for r in content if r['evaluable']]
    assert len(shortlist)==277 and len(errors)==236 and len(background)==1248
    tokenizer=jieba.Tokenizer();cache=Path('/data/lsr/.cache/jieba_benchmark');cache.mkdir(parents=True,exist_ok=True)
    tokenizer.tmp_dir=str(cache);tokenizer.initialize()
    dictionary=Path(jieba.__file__).parent/'dict.txt'
    score_modules=[ROOT/'DataFlow/dataflow/utils/speech'/name for name in ('benchmark.py','error_rates.py','metrics.py','glyphs.py')]
    protocol=dict(version='accepted-lexical-errors-v1',created_at=datetime.now(timezone.utc).isoformat(),
        rule='equal_t1_q0.03',metric_acceptance='explicit CORRECT: H/H, H/NONE, NONE/H; exclude EMPTY and NOT_EVALUATED',
        lexical_disagreement='basic CER and WER edit counts > 0 in both controlled full-text contexts',
        controls='reference full view with only target replaced by H; hypothesis full view with only target replaced by R',
        observed_full_scores='also saved, but never use full-sentence errors elsewhere to classify the target',
        local_character_counts='standalone normalized highlighted pair; insertion errors retained even with zero reference units',
        score_rule_version=SCORING_RULE_VERSION,language='zh',chinese_script='none',
        basic='lowercase, remove punctuation, no number/glyph canonicalization; CER removes whitespace; WER fixed jieba HMM=False',
        normalized='same project scorer with number/glyph normalization, saved as sensitivity analysis',
        jieba_version=jieba.__version__,jieba_dictionary_sha256=sha(dictionary),
        score_code_sha256={str(p.relative_to(ROOT)):sha(p) for p in score_modules},
        sources_sha256={str(p.relative_to(ROOT)):sha(p) for p in (PARENT/'all_differences.json',PHON/'all_differences.json')},
        attributes='reuse cached semantic_attributes and context_domains unchanged',
        phonetics='reuse prior dictionary readings and uncertainty fields unchanged; not measured speech',
        human_labels_used=False,new_model_calls=0,new_cost_cny=0,
        rate_aggregation='do not sum controlled full-sentence denominators or subtract local counts from corpus WER')
    write('protocol.json',protocol)

    @lru_cache(maxsize=None)
    def score(ref,hyp):
        return score_pair(ref,hyp,'zh',tokenizer)

    checked=[]
    for row in shortlist:
        assert 'H' in (row['text_direction'],row['q0_direction']) and 'R' not in (row['text_direction'],row['q0_direction'])
        assert row['text_status']==row['q0_status']=='VALID'
        p=phon[row['case_key']]
        assert (p['reference'],p['hypothesis'],p['prediction'])==(row['reference'],row['hypothesis'],row['prediction'])
        views={side:next(v for v in row['context_views'] if v['text'][slice(*v['target_range'])]==row[side])
               for side in ('reference','hypothesis')}
        pairs={}
        for common in ('reference','hypothesis'):
            v=views[common];start,end=v['target_range']
            ref=v['text'][:start]+row['reference']+v['text'][end:]
            hyp=v['text'][:start]+row['hypothesis']+v['text'][end:]
            assert (ref if common=='reference' else hyp)==v['text']
            pairs[common+'_context']=dict(reference=ref,hypothesis=hyp,scores=score(ref,hyp))
        local_texts={side:normalize_text(row[side],normalize_numbers=False,normalize_glyphs=False,language='zh')
                     for side in ('reference','hypothesis')}
        local_count=token_counts(*[character_tokens(local_texts[s]) for s in ('reference','hypothesis')])
        statuses={variant:{context:all(pair['scores'][variant][metric]['errors']>0 for metric in ('cer','wer'))
                           for context,pair in pairs.items()} for variant in ('basic','normalized')}
        selected=all(statuses['basic'].values())
        assert selected==(local_count['errors']>0)
        copied={k:v for k,v in row.items() if k not in ('selected','result_page')}
        copied.update(selected_for_this_analysis=selected,prior_error_subset_member=row['selected'],
                      result_page='../'+row['result_page'] if row['result_page'] else None,
                      pronunciation={k:v for k,v in p.items() if k in (
                          'reference_reading','hypothesis_reading','default_reading_relation','conservative_reading_relation',
                          'has_context_reading_alternatives','single_syllable_comparison_available','single_syllable_features',
                          'actual_audio_pronunciation','measured_acoustic_features')},
                      lexical_evidence=dict(local_basic_normalized=local_texts,local_character_counts=local_count,
                          controlled_pairs=pairs,positive_edit_status=statuses,
                          original_full_view_scores=score(views['reference']['text'],views['hypothesis']['text'])),
                      exclusion_reason=None if selected else 'basic lexical normalization already removes the difference')
        checked.append(copied)
    selected=[r for r in checked if r['selected_for_this_analysis']]
    excluded=[r for r in checked if not r['selected_for_this_analysis']]
    assert len(selected)==276 and len(excluded)==1
    assert (excluded[0]['source'],excluded[0]['page_index'])==('alimeeting',746)
    assert all(all(r['lexical_evidence']['positive_edit_status']['normalized'].values()) for r in selected)
    assert all(not any(r['lexical_evidence']['positive_edit_status']['normalized'].values()) for r in excluded)
    metrics=summarize(selected,errors,background,phon,checked)
    write('all_277_metric_correct.json',checked);write('selected_cases.json',selected);write('excluded_cases.json',excluded)
    write('metrics.json',metrics)
    csv_write('selected_cases.csv',[flatten(r) for r in selected]);csv_write('excluded_cases.csv',[flatten(r) for r in excluded])
    csv_write('attribute_counts.csv',metrics['content_distribution'])
    csv_write('pronunciation_counts.csv',metrics['pronunciation_distribution'])
    render(selected,metrics)
    assert content_hashes==verify_parent(PARENT) and phon_hashes==verify_parent(PHON)
    for rel,digest in protocol['sources_sha256'].items():assert sha(ROOT/rel)==digest
    (OUT/'analyze_accepted.snapshot.py').write_bytes(Path(__file__).read_bytes())
    write('verification.json',dict(completed_at=datetime.now(timezone.utc).isoformat(),
        explicit_metric_correct=277,selected_basic_disagreement=276,normalized_disagreement=276,
        exclusion='AliMeeting 746 cpu / C P U',sources=[26,91,159],
        controlled_common_contexts_agree_on_selection=True,local_character_disagreement_matches_selection=True,
        content_and_pronunciation_originals_unchanged=True,source_artifacts_unchanged=len(content_hashes)+len(phon_hashes),
        phonetics_recomputed=False,human_labels_used=False,new_model_calls=0,new_cost_cny=0,
        scoring_fixture_checks=fixture_checks(score),
        output_sha256={p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name not in ('verification.json','run.log')},
        analysis_code_sha256=sha(Path(__file__))))
    print(json.dumps({k:v for k,v in metrics.items() if k not in ('content_distribution','pronunciation_distribution')},ensure_ascii=False,indent=2))


def fixture_checks(score):
    # Boundary cases that would silently put format-equivalent or empty-reference rows in the wrong cohort.
    assert score('CPU','C P U')['basic']['cer']['errors']==0
    assert score('CPU','C P U')['basic']['wer']['errors']==0
    insertion=score('','嗯')['basic']['cer']
    assert insertion['errors']==insertion['insertions']==1 and insertion['reference_units']==0 and insertion['rate'] is None
    assert score('他','它')['basic']['cer']['errors']==1
    assert score('他','它')['basic']['wer']['errors']==1
    numeric=score('十五万','15万')
    assert numeric['basic']['cer']['errors']>0 and numeric['normalized']['cer']['errors']==0
    return ['case_and_space_equivalence','empty_reference_insertion_not_discarded','homophone_still_lexical_error','number_normalization_separate']


def summarize(rows,errors,background,phon,checked):
    counts={}
    for source in SOURCES+['TOTAL']:
        keep=lambda r:source=='TOTAL' or r['source']==source
        group=[r for r in rows if keep(r)]
        counts[source]=dict(metric_correct=sum(keep(r) for r in checked),lexical_disagreement=len(group),
            previous_error_count=sum(keep(r) for r in errors),
            origins={o:sum(r['decision_origin']==o for r in group) for o in ORIGINS})
    content=[]
    for dim in DIM_NAMES:
        vals=set()
        for r in background:
            v=r['semantic_attributes'][dim];vals.update(v if isinstance(v,list) else [v])
        if dim in ('linguistic_functions','format_type'):vals.add('NO_LABEL')
        for label in sorted(vals):
            a=sum(has(r,dim,label) for r in rows);b=sum(has(r,dim,label) for r in errors);c=sum(has(r,dim,label) for r in background)
            content.append(dict(dimension=dim,label=label,label_cn=LABELS[label],accepted_lexical_error_count=a,
                accepted_denominator=len(rows),accepted_share=a/len(rows),rule_error_count=b,error_denominator=len(errors),error_share=b/len(errors),
                background_count=c,background_denominator=len(background),background_share=c/len(background),
                **{source:sum(r['source']==source and has(r,dim,label) for r in rows) for source in SOURCES},
                case_keys=[r['case_key'] for r in rows if has(r,dim,label)]))
    for dim in ('entity_type','quantitative_type'):
        assert sum(x['accepted_lexical_error_count'] for x in content if x['dimension']==dim)==276
    pd=[]
    for field in ('conservative_reading_relation','default_reading_relation'):
        for label in RELATION_NAMES:
            a=[r for r in rows if r['pronunciation'][field]==label]
            pd.append(dict(representation=field,relation=label,label_cn=RELATION_NAMES[label],accepted_count=len(a),
                accepted_share=len(a)/len(rows),rule_error_count=sum(phon[r['case_key']][field]==label for r in errors),
                background_count=sum(phon[r['case_key']][field]==label for r in background),
                **{s:sum(r['source']==s for r in a) for s in SOURCES},
                origins={o:sum(r['decision_origin']==o for r in a) for o in ORIGINS}))
        assert sum(x['accepted_count'] for x in pd if x['representation']==field)==276
    groups={
        'specific_entity':lambda r:r['semantic_attributes']['entity_type'] not in ('NONE','UNKNOWN'),
        'specific_quantity':lambda r:r['semantic_attributes']['quantitative_type'] not in ('NOT_QUANTITATIVE','UNKNOWN'),
        'disfluency_or_style':lambda r:has(r,'linguistic_functions','DISFLUENCY') or has(r,'format_type','DISFLUENCY_STYLE'),
        'ordinary_repetition_audio_check':lambda r:r['audio_check']=='REPETITION_OR_RESTART',
        'repetition_with_constraint_audio_check':lambda r:r['audio_check']=='REPETITION_WITH_CONTENT_CONSTRAINT',
    }
    aggregates={k:dict(count=sum(f(r) for r in rows),error_count=sum(f(r) for r in errors),
        origins={o:sum(f(r) and r['decision_origin']==o for r in rows) for o in ORIGINS}) for k,f in groups.items()}
    pairs=Counter((r['reference'],r['hypothesis']) for r in rows)
    repeated=[]
    for (ref,hyp),count in pairs.most_common():
        if count<2:continue
        group=[r for r in rows if (r['reference'],r['hypothesis'])==(ref,hyp)]
        repeated.append(dict(reference=ref,hypothesis=hyp,count=count,
            origins=dict(Counter(r['decision_origin'] for r in group)),
            cases=[dict(source=r['source'],page_index=r['page_index']) for r in group]))
    ordinary=[r for r in rows if r['pronunciation']['single_syllable_comparison_available']]
    single=[r for r in ordinary if not r['pronunciation']['has_context_reading_alternatives']]
    feature_labels=sorted({x for r in ordinary for x in r['pronunciation']['single_syllable_features']})
    return dict(counts=counts,content_distribution=content,pronunciation_distribution=pd,aggregates=aggregates,
        repeated_pairs=repeated,
        domains=[dict(domain=d,name=n,count=sum(d in r['context_domains'] for r in rows),
            **{s:sum(d in r['context_domains'] and r['source']==s for r in rows) for s in SOURCES}) for d,n in DOMAIN_NAMES.items()],
        audio_check=dict(Counter(r['audio_check'] for r in rows)),
        origin_bases={o:dict(Counter(r['text_basis'] for r in rows if r['decision_origin']==o)) for o in ORIGINS},
        empty_candidates=dict(reference_empty=sum(not r['reference'] for r in rows),hypothesis_empty=sum(not r['hypothesis'] for r in rows)),
        single_syllable=dict(total=len(ordinary),single_reading=len(single),features=[dict(label=l,
            count=sum(l in r['pronunciation']['single_syllable_features'] for r in ordinary),
            single_reading_count=sum(l in r['pronunciation']['single_syllable_features'] for r in single)) for l in feature_labels]))


def flatten(r):
    q=r['pronunciation'];lex=r['lexical_evidence'];fields={k:r[k] for k in (
        'case_key','source','page_index','candidate_id','reference','hypothesis','prediction','text_direction','q0_direction',
        'decision_origin','text_delta','q0_delta','text_basis','audio_check','text_reason','text_evidence','context_domains',
        'context_views','result_page','selected_for_this_analysis','exclusion_reason')}
    fields.update(r['semantic_attributes'])
    fields.update({k:q[k] for k in ('default_reading_relation','conservative_reading_relation','has_context_reading_alternatives','single_syllable_features')})
    for side in ('reference','hypothesis'):
        fields[side+'_pinyin']=q[side+'_reading']['pinyin'];fields[side+'_syllables']=q[side+'_reading']['syllables']
    fields['local_character_counts']=lex['local_character_counts']
    for common in ('reference','hypothesis'):
        for variant in ('basic','normalized'):
            for metric in ('cer','wer'):
                fields[f'{common}_context_{variant}_{metric}']=lex['controlled_pairs'][common+'_context']['scores'][variant][metric]
    return fields


def render(rows,m):
    lines=['# 276处：方法一预测正确、字面CER/WER仍计错','',
           '固定方法一(1, 0.03)，排除冲突/双无方向/缺失；并剔除标准评分已等价的cpu／C P U。',
           '所有“正确”都是规则预测。拼音是候选词典读音，保留多音字；不是实际听音或人工认证。',
           '[报告](report.md) · [CSV](selected_cases.csv) · [完整JSON](selected_cases.json)','']
    for s in SOURCES:
        lines += ['## '+SOURCE_NAMES[s],'',table(
            ['原序号','R / H','偏H来源','文本差/R−H','q0差/H−R','内容属性','R拼音 / H拼音','读音限制'],
            [[f'[{r["page_index"]}]({r["result_page"]})' if r['result_page'] else r['page_index'],
              (r['reference'] or '∅')+' / '+(r['hypothesis'] or '∅'),ORIGIN_NAMES[r['decision_origin']],r['text_delta'],f'{r["q0_delta"]:+.6f}',
              '; '.join([r['semantic_attributes']['entity_type'],r['semantic_attributes']['quantitative_type'],
                         ','.join(r['semantic_attributes']['linguistic_functions']),','.join(r['semantic_attributes']['format_type'])]),
              ' '.join(r['pronunciation']['reference_reading']['pinyin'])+' / '+' '.join(r['pronunciation']['hypothesis_reading']['pinyin']),
              RELATION_NAMES[r['pronunciation']['conservative_reading_relation']]] for r in rows if r['source']==s]),'']
    (OUT/'cases.md').write_text('\n'.join(lines))
    lines=['# 内容与读音属性对照','',
           '“接受组”是276处明确预测正确但basic CER/WER计错的差异；“报错组”是此前236处ERROR。多标签可重叠。','']
    for dim,name in DIM_NAMES.items():
        lines += ['## '+name,'',table(['标签','原120/26','AISHELL/91','AliMeeting/159','接受组/276','占比','报错组/236','占比','背景/1248'],
            [[d['label_cn']+' ('+d['label']+')',*[d[s] for s in SOURCES],d['accepted_lexical_error_count'],pct(d['accepted_lexical_error_count'],276),
              d['rule_error_count'],pct(d['rule_error_count'],236),d['background_count']] for d in m['content_distribution'] if d['dimension']==dim]),'']
    for field,title in [('conservative_reading_relation','读音：多读音单列'),('default_reading_relation','读音：默认首选试算，含不确定读法')]:
        lines += ['## '+title,'',table(['标签','原120/26','AISHELL/91','AliMeeting/159','接受组/276','占比','报错组/236','占比','背景/1248'],
            [[d['label_cn'],*[d[s] for s in SOURCES],d['accepted_count'],pct(d['accepted_count'],276),d['rule_error_count'],pct(d['rule_error_count'],236),d['background_count']]
             for d in m['pronunciation_distribution'] if d['representation']==field]),'']
    lines += ['## 语境领域（沿用粗主题）','',table(['主题','接受组计数','原120','AISHELL','AliMeeting'],
             [[d['name'],d['count'],*[d[s] for s in SOURCES]] for d in m['domains']]),'']
    (OUT/'attribute_tables.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
