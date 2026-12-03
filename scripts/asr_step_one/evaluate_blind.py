"""Evaluate independent blind labels against frozen predictions, without inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path('/data/lsr/dataflow/evidence/capacity/asr_step_one')
CHOICES = ('audio_A','audio_B','context_A','context_B','final_A','final_B','asr_visible','second_review')


def read(path):
    return json.loads(Path(path).read_text())


def validate_labels(data, manifest, private):
    if data.get('schema_version') != 'step-one-blind-v1' or data.get('dataset_id') != private['dataset_id']:
        raise ValueError('wrong blind dataset/schema')
    if not isinstance(data.get('annotator'), str) or not data['annotator'].strip():
        raise ValueError('annotator identity required for independent review')
    records = {c['candidate_id']:c for c in manifest if c['cohort']=='VALIDATION_PENDING_BLIND_GOLD'}
    if not isinstance(data.get('annotations'), dict) or set(data['annotations'])-set(records):
        raise ValueError('unknown annotation IDs')
    result = {}
    for key, row in data['annotations'].items():
        if row.get('status') not in ('draft','confirmed'):
            raise ValueError('invalid annotation status')
        if row['status']=='draft':
            continue
        if row.get('heard') is not True or row.get('audibility') not in ('CLEAR','PARTIAL','UNINTELLIGIBLE'):
            raise ValueError('confirmed row must include listening confirmation')
        if any(row.get(k) not in ('YES','NO','UNCERTAIN') for k in CHOICES):
            raise ValueError('confirmed row missing independent choices')
        if any(not isinstance(row.get(k),str) for k in ('heard_text','quote','evidence_source','reason')):
            raise ValueError('invalid text fields')
        case = records[key]; mapping = private['mapping'][key]
        quote = row['quote']; citation = None
        if quote.strip():
            if row['evidence_source'] not in mapping:
                raise ValueError('citation source required')
            side = mapping[row['evidence_source']]; text = case[side]
            start = text.find(quote); end = start+len(quote)
            if start < 0 or text.find(quote,start+1)>=0:
                raise ValueError('quote not uniquely locatable')
            a,b = case['span'][side+'_char_range']
            if (start < b and end > a) or (a==b and start<a<end):
                raise ValueError('target self-citation rejected')
            citation = dict(source=side,quote=quote,range=[start,end])
        inv = {v:k for k,v in mapping.items()}
        h = inv['hypothesis']; r = inv['reference']
        audio_h, final_h = row['audio_'+h], row['final_'+h]
        status, reason = 'UNCERTAIN', 'HUMAN_UNCERTAIN'
        if row['second_review']!='NO':
            reason = 'SECOND_REVIEW_PENDING'
        elif final_h=='NO' and audio_h=='NO':
            status, reason = 'ERROR', 'AUDIO_EXCLUDES_HYPOTHESIS'
        elif final_h=='NO' and audio_h=='YES' and row['context_'+h]=='NO':
            if citation and row['asr_visible']=='YES' and row['reason'].strip():
                status, reason = 'ERROR', 'CONTEXT_EXCLUDES_HYPOTHESIS'
            else:
                reason = 'CONTEXT_WARRANT_OR_ASR_VISIBILITY_MISSING'
        elif final_h=='YES' and audio_h=='YES' and row['context_'+h]!='NO':
            status, reason = 'NOT_ERROR', 'HUMAN_ACCEPTS_HYPOTHESIS'
        elif final_h=='YES' and audio_h=='YES' and row['context_'+h]=='NO' and row['asr_visible']=='NO' and citation:
            status, reason = 'NOT_ERROR', 'POSTHOC_CUE_NOT_AVAILABLE_TO_ASR'
        else:
            reason = 'INSUFFICIENT_OR_CONFLICTING_HUMAN_EVIDENCE'
        result[key] = dict(status=status, reason=reason, citation=citation,
            reference_audio=row['audio_'+r],hypothesis_audio=audio_h,
            reference_final=row['final_'+r],hypothesis_final=final_h,
            second_review=row['second_review'], asr_visible=row['asr_visible'])
    return result


def evaluate(predictions, gold):
    rows = [r for r in predictions if r['cohort']=='VALIDATION_PENDING_BLIND_GOLD']
    ids = {r['candidate_id'] for r in rows}
    if set(gold)-ids:
        raise ValueError('gold/prediction IDs disagree')
    result = {'total':len(rows),'human_confirmed_rows':len(gold),
              'human_status_counts':dict(Counter(g['status'] for g in gold.values())),
              'evaluation_complete':len(gold)==len(rows), 'rules':{}}
    for rule in ('decision_baseline','decision_with_q0'):
        selected = {r['candidate_id'] for r in rows if r[rule]['count_as_asr_content_error'] is True}
        counts = Counter(gold.get(i,{}).get('status','NOT_REVIEWED') for i in selected)
        errors = {i for i,g in gold.items() if g['status']=='ERROR'}
        resolved_selected = counts['ERROR']+counts['NOT_ERROR']
        result['rules'][rule] = dict(screened=len(selected),
            screened_confirmed_error=counts['ERROR'], screened_explicitly_denied=counts['NOT_ERROR'],
            screened_uncertain=counts['UNCERTAIN'], screened_not_reviewed=counts['NOT_REVIEWED'],
            precision_on_resolved=counts['ERROR']/resolved_selected if resolved_selected else None,
            precision_lower_bound=counts['ERROR']/len(selected) if selected else None,
            human_confirmed_errors=len(errors),found_errors=len(errors&selected),
            recall=len(errors&selected)/len(errors) if errors else None,
            missed_errors=[dict(candidate_id=i,reason=gold[i]['reason']) for i in sorted(errors-selected)],
            unresolved=sum(r[rule]['decision']=='UNRESOLVED' for r in rows),
            unresolved_rate=sum(r[rule]['decision']=='UNRESOLVED' for r in rows)/len(rows) if rows else None,
            reviewed_screened=len(selected&set(gold)), reviewed_not_screened=len((ids-selected)&set(gold)),
            reviewed_unresolved=sum(r['candidate_id'] in gold and r[rule]['decision']=='UNRESOLVED' for r in rows))
    result['decision_changes']=[dict(candidate_id=r['candidate_id'],before=r['decision_baseline'],after=r['decision_with_q0'])
                               for r in rows if r['decision_baseline']['decision']!=r['decision_with_q0']['decision']]
    result['review_priority_changes']=[r['candidate_id'] for r in rows if r['decision_baseline']['review_priority']!=r['decision_with_q0']['review_priority']]
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('annotations',type=Path)
    parser.add_argument('--run',type=Path);args=parser.parse_args()
    out=args.run or Path(read(ROOT/'latest.json')['path'])
    data=read(args.annotations)
    gold=validate_labels(data,read(out/'manifest.json'),read(out/'blind_mapping.private.json'))
    result=evaluate(read(out/'differences.pretty.json'),gold)
    result.update(annotator=data['annotator'],dataset_id=data['dataset_id'],
                  annotation_sha256=hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
                  prediction_sha256=hashlib.sha256((out/'differences.pretty.json').read_bytes()).hexdigest())
    dest=out/'blind_evaluations'/result['annotation_sha256'][:20];dest.mkdir(parents=True,exist_ok=True)
    (dest/'annotations.input.json').write_bytes(args.annotations.read_bytes())
    (dest/'gold.validated.json').write_text(json.dumps(gold,ensure_ascii=False,indent=2)+'\n')
    (dest/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(dest)


if __name__=='__main__':
    main()
