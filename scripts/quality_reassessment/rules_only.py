"""Offline AISHELL-1 rule-scoring audit. No semantic/ASR/network imports or calls."""
from collections import Counter
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/aishell1_reassessment/rules'
SOURCE = ROOT / 'evidence/capacity/processing/results.jsonl'
sys.path.insert(0, '/data/lsr/local_services')
from runtime_env import environment
os.environ.update(environment())
sys.path.insert(0, str(ROOT / 'DataFlow'))
from dataflow.utils.speech.error_rates import (
    normalize_text, character_tokens, edit_distance, error_rate, scoring_normalization_protocol,
)
from dataflow.utils.speech.glyphs import glyph_normalization_protocol
import jieba

TOKENIZER = jieba.Tokenizer()
TOKENIZER.tmp_dir = '/data/lsr/.cache'
TOKENIZER.cache_file = 'jieba_aishell1.cache'
STAGES = dict(baseline=(False,False), numbers=(True,False), glyphs=(False,True), rules=(True,True))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, obj):
    tmp=path.with_name('.'+path.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)


def pairs(reference, prediction):
    results = {}
    for stage, (numbers,glyphs) in STAGES.items():
        options=dict(language='zh',normalize_numbers=numbers,normalize_glyphs=glyphs)
        ref=normalize_text(reference,**options)
        hyp=normalize_text(prediction,**options)
        chars=(character_tokens(ref),character_tokens(hyp))
        words=(list(TOKENIZER.cut(''.join(ref.split()),HMM=False)),
               list(TOKENIZER.cut(''.join(hyp.split()),HMM=False)))
        metrics={}
        for name,(a,b) in [('cer',chars),('wer_jieba',words)]:
            errors=edit_distance(a,b)
            metrics[name]=dict(errors=errors,reference_units=len(a),rate=errors/len(a) if a else None)
        # Every row agrees with the public CER function; no bespoke exemption.
        assert metrics['cer']['rate']==error_rate(reference,prediction,'character',**options)
        results[stage]=dict(comparison_reference=ref,comparison_prediction=hyp,**metrics)
    return results


def totals():
    return {stage:{metric:Counter() for metric in ['cer','wer_jieba']} for stage in STAGES}


def accumulate(total, scores):
    for stage,data in scores.items():
        for name in ['cer','wer_jieba']:
            value=data[name]
            total[stage][name].update(errors=value['errors'],reference_units=value['reference_units'],
                                      nonzero_rows=int(value['errors']>0),rows=1)


def finalized(total):
    return {stage:{name:dict(c,micro_rate=c['errors']/c['reference_units'] if c['reference_units'] else None)
                   for name,c in metrics.items()} for stage,metrics in total.items()}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    code=[Path(__file__),ROOT/'DataFlow/dataflow/utils/speech/error_rates.py',
          ROOT/'DataFlow/dataflow/utils/speech/glyphs.py']
    protocol=dict(dataset='aishell1',scope='saved development rows only; rules only',
        source_file=str(SOURCE),source_sha256=sha(SOURCE),
        code_sha256={str(p):sha(p) for p in code},
        scoring=scoring_normalization_protocol(),glyphs=glyph_normalization_protocol('zh'),
        tokenizer=dict(package='jieba',version=importlib.metadata.version('jieba'),HMM=False,
            dictionary_sha256=sha(Path(jieba.__file__).parent/'dict.txt'),
            spacing='remove annotation whitespace on BOTH Chinese sides before fixed tokenization',
            status='diagnostic word WER; historical Chinese primary metric remains CER'),
        excluded_steps=['expression rewriting','semantic attribution','reference selection','ASR','alignment'],
        original_reference_and_asr='preserved; comparison strings stored separately',
        denominator_note='Each metric divides total edit distance by actual normalized-reference units; real canonical spelling can change the denominator, but no artificial marker characters count.')
    protocol_file=OUT/'protocol.json'
    if protocol_file.exists() and json.loads(protocol_file.read_text())!=protocol:
        raise RuntimeError('Existing rule-scoring protocol differs; preserve it before changing code or inputs')
    save(protocol_file,protocol)
    source_totals, reviewed_totals = totals(), totals()
    count=0;reviewed=0;excluded=Counter();seen=set();regressions=[];resolved=[];invalid=[]
    result_tmp=OUT/'.results.jsonl.tmp'
    with SOURCE.open() as f,result_tmp.open('w') as target:
        for line_no,line in enumerate(f,1):
            try:
                row=json.loads(line)
            except ValueError:
                save(OUT/'parse_error.json',dict(path=str(SOURCE),physical_line=line_no))
                raise ValueError(f'Invalid JSON at physical line {line_no}; original retained') from None
            if row.get('dataset')!='aishell1':
                continue
            role=str(row.get('collection_role',''))
            if 'holdout' in role or 'sealed' in role:
                excluded[role]+=1;continue
            sid=row['sample_id']
            if sid in seen:
                raise ValueError('Duplicate AISHELL id')
            seen.add(sid)
            reference,prediction=row.get('reference_original'),row.get('transcript')
            if not isinstance(reference,str) or not reference.strip() or not isinstance(prediction,str) or row.get('asr_status')!='success':
                invalid.append(dict(sample_id=sid,source_line=line_no));continue
            score=pairs(reference,prediction);accumulate(source_totals,score)
            human=row.get('reviewed_text')
            human_score=pairs(human,prediction) if isinstance(human,str) and human.strip() else None
            if human_score is not None:
                accumulate(reviewed_totals,human_score);reviewed+=1
            old_zero=score['baseline']['cer']['errors']==0
            new_zero=score['rules']['cer']['errors']==0
            if old_zero and not new_zero:
                regressions.append(dict(sample_id=sid,source_line=line_no,
                    reference=reference,prediction=prediction,
                    comparison_reference=score['rules']['comparison_reference'],
                    comparison_prediction=score['rules']['comparison_prediction']))
            if not old_zero and new_zero:
                resolved.append(sid)
            result=dict(dataset='aishell1',sample_id=sid,source_line=line_no,source_reference=reference,
                transcript=prediction,human_reference=human,source_metrics=score,reviewed_metrics=human_score,
                stored_source_scores=row.get('source_scores'),stored_reviewed_scores=row.get('reviewed_scores'),
                attribution_status='not_run',reference_replaced=False)
            target.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');count+=1
    assert sha(SOURCE)==protocol['source_sha256'],'Source changed during audit'
    result_tmp.replace(OUT/'results.jsonl')
    summary=dict(updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        status='complete',dataset='aishell1',rows=count,human_reference_rows=reviewed,
        excluded_holdout=dict(excluded),invalid_rows=invalid,
        source_metrics=finalized(source_totals),reviewed_metrics=finalized(reviewed_totals),
        normalized_equal_new=len(resolved),resolved_sample_ids=resolved,
        baseline_equal_but_rules_different=regressions,
        model_calls=0,attribution_run=False,source_sha256_unchanged=True,
        rules=protocol['scoring']['rule_version'],results_sha256=sha(OUT/'results.jsonl'))
    save(OUT/'summary.json',summary)
    print(json.dumps({k:summary[k] for k in ['status','rows','human_reference_rows','source_metrics','normalized_equal_new','baseline_equal_but_rules_different','model_calls']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
