"""Import independent blind reviews after frozen prediction; no model calls."""
import argparse
from collections import Counter
import math
from pathlib import Path
import sys
from run import read,save,sha,identity,current,SOURCE,HERE,METHODS,ALARM,UNKNOWN,ratio,now

def agreement_metrics(data,manifest):
    if data.get('schema_version')!='agreement-blind-v1' or data.get('dataset_id')!=manifest['dataset_id']:raise ValueError('wrong dataset/version')
    if not isinstance(data.get('annotator'),str) or not data['annotator'].strip():raise ValueError('reviewer required')
    source={r['id']:r for r in manifest['records']};annotations=data.get('records')
    if not isinstance(annotations,dict) or set(annotations)-set(source):raise ValueError('unknown recording IDs')
    checked=[];segment_rows=[]
    for rid,a in annotations.items():
        if a.get('status') not in ('draft','confirmed'):raise ValueError('invalid status')
        if a['status']=='draft':continue
        r=source[rid]
        if a.get('listened') is not True or a.get('full_heard') is not True:raise ValueError('full listening required')
        if a.get('omission') not in ('YES','NO','UNCERTAIN'):raise ValueError('omission verdict required')
        segments=a.get('segments',{})
        if set(segments)!={s['id'] for s in r['segments']}:raise ValueError('fragment IDs/coverage disagree')
        for s in r['segments']:
            z=segments[s['id']];j=z.get('judgment')
            if j not in ('MATCH','COMMON_ERROR','UNCERTAIN'):raise ValueError('invalid fragment verdict')
            location=None
            if j=='COMMON_ERROR':
                if any(not isinstance(z.get(k),str) or not z[k].strip() for k in ('error_quote','heard','reason')):raise ValueError('common error requires position, heard text and reason')
                q=z['error_quote'];text=s['A']
                if z.get('error_start','')!='' and z.get('error_end','')!='':
                    try:lo,hi=int(z['error_start']),int(z['error_end'])
                    except (ValueError,TypeError):raise ValueError('integer offsets required')
                else:
                    lo=text.find(q);hi=lo+len(q)
                    if lo<0 or text.find(q,lo+1)>=0:raise ValueError('quote ambiguous')
                if not 0<=lo<hi<=len(text) or text[lo:hi]!=q:raise ValueError('quote/range mismatch')
                location={'within_segment':[lo,hi],'full_sentence_A':[s['A_range'][0]+lo,s['A_range'][0]+hi],'quote':q}
            segment_rows.append({'recording_id':rid,'segment_id':s['id'],'kind':s['kind'],'judgment':j,'error_location':location,'heard':z.get('heard'),'reason':z.get('reason')})
        if a['omission']=='YES':
            try:lo,hi=float(a['omission_start']),float(a['omission_end'])
            except (KeyError,ValueError,TypeError):raise ValueError('omission audio range required')
            if not math.isfinite(lo+hi) or not 0<=lo<hi<=r['duration'] or any(not isinstance(a.get(k),str) or not a[k].strip() for k in ('omission_heard','omission_reason')):raise ValueError('omission requires valid time and listening basis')
        checked.append({'recording_id':rid,'omission':a['omission'],'audio_range':[a.get('omission_start'),a.get('omission_end')],'heard':a.get('omission_heard'),'reason':a.get('omission_reason')})
    def counts(items,key,labels):
        c=Counter(i[key] for i in items)
        return {k:c[k] if items else None for k in labels}
    result={'recordings_total':len(source),'recordings_reviewed':len(checked),'segments_reviewed':len(segment_rows),'complete':len(checked)==len(source),
        'fragments':{k:{'reviewed':len(g:= [s for s in segment_rows if s['kind']==k]),'counts':counts(g,'judgment',('MATCH','COMMON_ERROR','UNCERTAIN'))} for k in ('RAW_EXACT','NORMALIZED_ONLY')},
        'shared_omissions':counts(checked,'omission',('YES','NO','UNCERTAIN')),
        'recordings_with_common_fragment_error':len({s['recording_id'] for s in segment_rows if s['judgment']=='COMMON_ERROR'}) if checked else None,
        'scope':'selected regions in 56 preselected recordings; normalized/raw may overlap; do not add to experiment A',
        'reviewed_segments':segment_rows,'reviewed_recordings':checked}
    return result

def independent_targets(a,h):
    ah,ch=a['audio_'+h],a['context_'+h];pending=a['second_review']!='NO'
    audio='UNCERTAIN' if pending else {'YES':'NOT_ERROR','NO':'ERROR','UNCERTAIN':'UNCERTAIN'}[ah]
    ctx='UNCERTAIN'
    if not pending:
        if ch=='YES':ctx='NOT_ERROR'
        elif ch=='NO' and ah=='YES' and a['quote'].strip() and a['reason'].strip() and a['asr_visible']=='YES':ctx='ERROR'
        elif ch=='NO' and ah=='YES' and a['quote'].strip() and a['asr_visible']=='NO':ctx='NOT_ERROR'
    return {'audio':audio,'context':ctx,'raw_review':a}

def difference_metrics(data,out):
    # Reuse strict quote, source, independent A/B and dataset validation.
    sys.path.insert(0,str(HERE.parent/'asr_step_one'))
    from evaluate_blind import validate_labels
    private=read(SOURCE/'blind_mapping.private.json');manifest=read(SOURCE/'manifest.json')
    validate_labels(data,manifest,private)
    gold={}
    for cid,a in data['annotations'].items():
        if a['status']!='confirmed':continue
        mapping=private['mapping'][cid];h=next(k for k,v in mapping.items() if v=='hypothesis')
        gold[cid]=independent_targets(a,h)
    predictions=read(out/'predictions.frozen.json');ids=set(private['mapping']);pred=[r for r in predictions if r['candidate_id'] in ids]
    result={'total':len(pred),'reviewed':len(gold),'complete':len(gold)==len(pred),'methods':{},'gold':gold}
    for method in METHODS:
        result['methods'][method]={}
        for target in ('audio','context'):
            alarms={r['candidate_id'] for r in pred if r['methods'][method][target]['status']==ALARM}
            errors={cid for cid,g in gold.items() if g[target]=='ERROR'}
            c=Counter(gold.get(cid,{}).get(target,'NOT_REVIEWED') for cid in alarms)
            result['methods'][method][target]={'alarms':len(alarms),'human_supports_alarm':c['ERROR'],'human_denies_alarm':c['NOT_ERROR'],'human_uncertain':c['UNCERTAIN'],'not_reviewed':c['NOT_REVIEWED'],
                'precision':ratio(c['ERROR'],c['ERROR']+c['NOT_ERROR']),'recall':ratio(len(alarms&errors),len(errors)),
                'missed_error_ids':sorted(errors-alarms),'rule_insufficient':sum(r['methods'][method][target]['status']==UNKNOWN for r in pred)}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['agreement','differences']);p.add_argument('annotations',type=Path)
    p.add_argument('--exposure',choices=['blinded','exposed','unknown'],default='unknown');a=p.parse_args();out=current()
    assert sha(out/'predictions.frozen.json')==read(out/'prediction_freeze.json')['sha256']
    data=read(a.annotations)
    result=agreement_metrics(data,read(out/'agreement_blind_manifest.json')) if a.kind=='agreement' else difference_metrics(data,out)
    result.update(imported_at=now(),annotator=data['annotator'],reviewer_prediction_exposure=a.exposure,
        independent_blind_validation_eligible=a.exposure=='blinded',annotation_sha256=sha(a.annotations),prediction_sha256=sha(out/'predictions.frozen.json'))
    dest=out/'human_reviews'/a.kind/result['annotation_sha256'][:20];dest.mkdir(parents=True,exist_ok=True)
    (dest/'annotations.input.json').write_bytes(a.annotations.read_bytes());save(dest/'metrics.json',result)
    print(dest)

if __name__=='__main__':main()
