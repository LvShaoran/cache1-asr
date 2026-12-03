"""Offline supplemental screening: freeze -> predict -> evaluate."""
import argparse
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import hashlib
import json
from pathlib import Path
from rules import VERSION,MARGIN,METHODS,RULE_TABLE,SAMPLING,predict,ALARM,QUIET,UNKNOWN
BASE=Path('/data/lsr/dataflow')
SOURCE=BASE/'evidence/capacity/asr_step_one/runs/59188bbf3f08ec5c130b'
Q0=BASE/'evidence/capacity/asr_audio_evidence_feasibility/q0_annotation_pilot/runs/38f2197be41b3186ba02'
ROOT=BASE/'evidence/capacity/asr_screening_supplement'
HERE=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def identity(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def csv_write(p,rows):
    if not rows:Path(p).write_text('');return
    with Path(p).open('w',newline='') as f:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def current():return Path(read(ROOT/'latest.json')['path'])

def freeze():
    # Projection extracts evidence only. Separate prediction process reads only
    # features.gold_free.json, not source labels, replay, notes, or page IDs.
    source=read(SOURCE/'differences.pretty.json');features=[]
    for r in source:
        e=r['evidence'];t=e['text_context']
        features.append(dict(candidate_id=r['candidate_id'],raw_reference=r['span']['reference_span'],
            raw_hypothesis=r['span']['hypothesis_span'],form=e['text_form'],q0=e['audio']['q0'],
            context=t['result']['context_support'],mapping=t['mapping'],text_status=t['status']))
    blind_files=[str(p) for p in (SOURCE/'blind_evaluations').rglob('*.json')]
    protocol={'version':VERSION,'created_at':now(),'q0_margin':MARGIN,'rule_table':RULE_TABLE,'sampling':SAMPLING,
        'source_step_one':str(SOURCE),'source_q0':str(Q0),'source_hashes':{str(p):sha(p) for p in [SOURCE/'differences.pretty.json',SOURCE/'manifest.json',SOURCE/'metrics.json',Q0/'manifest.json',Q0/'scores.jsonl']},
        'feature_sha256':identity(features),'rules_sha256':sha(HERE/'rules.py'),
        'blind_state':{'imported_label_files':blind_files,'state':'NO_IMPORTED_HUMAN_GOLD_FOUND' if not blind_files else 'LABEL_FILES_EXIST_NOT_READ',
            'browser_local_labels':'UNKNOWN_NOT_INSPECTABLE','prior_model_outputs':'144 predictions previously generated and accessible; aggregate outputs and development examples inspected',
            'rule_design_exposure':'development labels/results known; no new-24 individual human gold used; not a fully unseen model-output test',
            'policy':'freeze rules and predictions before any new label import; reviewer exposure must be declared'},
        'evaluation':'114 confirmed five-way labels; 41 UNCERTAIN separate; 6 drafts excluded; case92 include and defer both reported',
        'target_caveat':'existing labels judged after whole audio and may include semantics; development proxy for audio predictions, not context-error gold',
        'normalization':'reuse cached deterministic relation; reading policy UNSPECIFIED, no new numeric equivalence',
        'context_visibility':'only explicitly ASR-visible cues may trigger context error; unknown/posthoc cues insufficient',
        'final_verdict':'preserve decision_baseline and decision_with_q0 verbatim; add predictions only',
        'new_model_calls':0,'threshold_tuning':False}
    key=identity({k:v for k,v in protocol.items() if k!='created_at'})[:20];out=ROOT/'runs'/key
    if out.exists():raise ValueError('existing freeze; use predict/evaluate')
    out.mkdir(parents=True);save(out/'protocol.json',protocol);save(out/'features.gold_free.json',features)
    (out/'rules_snapshot.py').write_bytes((HERE/'rules.py').read_bytes())
    doc=['# 筛错预测规则 '+VERSION,'',f'冻结时间：{protocol["created_at"]}。预测不是final_verdict；未报警不等于正确。','',
         '| 规则 | 方法 | 条件 | 音频预测 | 上下文预测 |','|---|---|---|---|---|']
    for x in RULE_TABLE:doc.append('| '+' | '.join(str(x.get(k,'')) for k in ('id','method','condition','audio','context'))+' |')
    doc+=['','完整规则按F0→F1→F2/F3/F4/F5顺序。关闭NLL时保留F0/F1与上下文分支，其余音频分支改为F6。',
          'NLL增益：非格式等价、非确定同音且delta>0.03时，由F6待定变为F3疑似音频错误；若文本支持hypothesis且有可定位区分证据，则F2暂缓。delta<-0.03由待定变为未报警，仍可能双方都错。',
          '同音关系来自既有单一规范读音，不读取人工同音标签；多音/近音/未知不能据此宽免。audio_support始终NOT_ESTABLISHED。',
          '上下文方向是预测；引文定位不等于语义通过。语义属性不参与报警条件。',
          '覆盖率分音频分支与合并状态：(报警+未报警)/全部差异；人审可裁决率另列。',
          '一致区抽样：'+json.dumps(SAMPLING,ensure_ascii=False)]
    (out/'rules.md').write_text('\n'.join(doc)+'\n');save(ROOT/'latest.json',{'run_id':key,'path':str(out)})
    print(json.dumps({'frozen':str(out),'features':len(features),'blind_state':protocol['blind_state']['state']},ensure_ascii=False))

def generate(out):
    protocol=read(out/'protocol.json');features=read(out/'features.gold_free.json')
    assert sha(HERE/'rules.py')==protocol['rules_sha256'] and identity(features)==protocol['feature_sha256']
    predictions=[{'candidate_id':f['candidate_id'],'methods':{m:predict(f,m) for m in METHODS}} for f in features]
    dest=out/'predictions.frozen.json'
    if dest.exists():assert read(dest)==predictions
    else:save(dest,predictions)
    if not (out/'prediction_freeze.json').exists():save(out/'prediction_freeze.json',{'frozen_at':now(),'sha256':sha(dest),'count':len(predictions),'gold_read_by_predictor':False,'rules_sha256':protocol['rules_sha256']})
    print('predictions frozen',len(predictions),sha(dest))

def ratio(n,d):return {'n':n,'d':d,'rate':n/d if d else None}
def tally(rows,method,target='audio'):
    if target=='context' and all(r['screening_predictions'][method]['context']['rule_ids']==['NOT_ASSESSED'] for r in rows):
        return {'n':len(rows),'alarm':0,'no_alarm':0,'insufficient':0,'not_assessed':len(rows),'coverage':ratio(0,len(rows))}
    c=Counter(r['screening_predictions'][method][target]['status'] if target!='overall' else r['screening_predictions'][method]['status'] for r in rows)
    return {'n':len(rows),'alarm':c[ALARM],'no_alarm':c[QUIET],'insufficient':c[UNKNOWN],'coverage':ratio(c[ALARM]+c[QUIET],len(rows))}

def evaluate(out):
    frozen=read(out/'prediction_freeze.json');assert sha(out/'predictions.frozen.json')==frozen['sha256']
    predictions={r['candidate_id']:r['methods'] for r in read(out/'predictions.frozen.json')}
    source=read(SOURCE/'differences.pretty.json')
    rows=[{**r,'final_verdict':{'baseline':r['decision_baseline'],'with_q0':r['decision_with_q0']},'screening_predictions':predictions[r['candidate_id']]} for r in source]
    confirmed=[r for r in rows if r['cohort']=='DEVELOPMENT' and r['gold_for_evaluation_only']['status']=='confirmed']
    def label(r):return r['gold_for_evaluation_only']['audio_support']
    counts=Counter(label(r) for r in confirmed)
    assert counts=={'REFERENCE_ONLY':16,'HYPOTHESIS_ONLY':21,'BOTH_COMPATIBLE':35,'UNCERTAIN':41,'NEITHER_COMPATIBLE':1}
    def alarm(r,m):return r['screening_predictions'][m]['audio']['status']==ALARM
    results={'gold_counts':dict(counts),'confirmed':114,'draft':6,'methods':{}}
    for m in METHODS:
        selected=[r for r in confirmed if alarm(r,m)]
        tp=sum(label(r) in ('REFERENCE_ONLY','NEITHER_COMPATIBLE') for r in selected)
        fp=sum(label(r) in ('HYPOTHESIS_ONLY','BOTH_COMPATIBLE') for r in selected)
        uncertain=sum(label(r)=='UNCERTAIN' for r in selected)
        r92=next(r for r in confirmed if r['page_index']==92);a92=int(alarm(r92,m));tp16=tp-a92
        stats={'confirmed_audio':tally(confirmed,m),'confirmed_overall':tally(confirmed,m,'overall'),'confirmed_context':tally(confirmed,m,'context'),
            'all120_audio':tally([r for r in rows if r['cohort']=='DEVELOPMENT'],m),
            'new24_audio':tally([r for r in rows if r['cohort']!='DEVELOPMENT'],m),'new24_context':tally([r for r in rows if r['cohort']!='DEVELOPMENT'],m,'context'),
            'by_gold_label':{l:tally([r for r in confirmed if label(r)==l],m) for l in counts},
            'false_positive_hypothesis_only':ratio(sum(alarm(r,m) for r in confirmed if label(r)=='HYPOTHESIS_ONLY'),21),
            'false_positive_both':ratio(sum(alarm(r,m) for r in confirmed if label(r)=='BOTH_COMPATIBLE'),35),
            'false_positive_all_supported':ratio(fp,56),'recall_reference_only':ratio(tp16,16),
            'case92':{'alarm':bool(a92),'prediction':r92['screening_predictions'][m],'human_status':'NEITHER_PENDING_SECOND_REVIEW'},
            'recall_including92':ratio(tp,17),'recall_deferring92':ratio(tp16,16),
            'screened_precision_including92':{'human_supports_alarm':tp,'human_denies_alarm':fp,'human_uncertain':uncertain,'unverified_alarm':uncertain,'decidable_precision':ratio(tp,tp+fp)},
            'screened_precision_deferring92':{'human_supports_alarm':tp16,'human_denies_alarm':fp,'human_uncertain':uncertain,'second_review_pending':a92,'unverified_alarm':uncertain+a92,'decidable_precision':ratio(tp16,tp16+fp)},
            'false_positive_indices':[r['page_index'] for r in selected if label(r) in ('HYPOTHESIS_ONLY','BOTH_COMPATIBLE')],
            'missed_reference_indices':[r['page_index'] for r in confirmed if label(r)=='REFERENCE_ONLY' and not alarm(r,m)],
            'context_precision':None,'context_precision_reason':'independent context entailment/visibility gold absent; acoustic YES is not context-negative gold'}
        results['methods'][m]=stats
    changes=[]
    for r in rows:
        a,b=[r['screening_predictions'][m] for m in ('full_no_nll','full_with_nll')]
        if any(a[k]['status']!=b[k]['status'] for k in ('audio','context')):
            changes.append({'candidate_id':r['candidate_id'],'cohort':r['cohort'],'page_index':r['page_index'],
                'reference_target':r['span']['reference_span'],'hypothesis_target':r['span']['hypothesis_span'],
                'audio_before':a['audio']['status'],'audio_after':b['audio']['status'],'context_before':a['context']['status'],'context_after':b['context']['status'],
                'overall_before':a['status'],'overall_after':b['status'],'delta':b['delta'],'trigger':b['audio']['rule_ids'],'gold_evaluation_only':r['gold_for_evaluation_only']})
    results['prediction_changes']={'total':len(changes),'development':sum(c['cohort']=='DEVELOPMENT' for c in changes),'new24':sum(c['cohort']!='DEVELOPMENT' for c in changes)}
    results['comparison_policy']='fixed margin only; no ROC fitting or matching thresholds from gold'
    results['equal_recall_comparisons']=[]
    for a,b in [('nll','full_with_nll'),('literal','full_with_nll')]:
        x,y=[results['methods'][m] for m in (a,b)]
        results['equal_recall_comparisons'].append({'methods':[a,b],'equal_reference_recall':x['recall_reference_only']['n']==y['recall_reference_only']['n'],
            'reference_recall_n':[x['recall_reference_only']['n'],y['recall_reference_only']['n']],'supported_false_positive_n':[x['false_positive_all_supported']['n'],y['false_positive_all_supported']['n']]})
    save(out/'differences.pretty.json',rows);save(out/'metrics.json',results);save(out/'prediction_changes.json',changes)
    flat=[]
    for r in rows:
        g=r['gold_for_evaluation_only'];line={'candidate_id':r['candidate_id'],'cohort':r['cohort'],'page_index':r['page_index'],
            'reference':r['raw_candidates']['reference'],'hypothesis':r['raw_candidates']['hypothesis'],'reference_target':r['span']['reference_span'],'hypothesis_target':r['span']['hypothesis_span'],
            'delta':r['evidence']['audio']['q0']['score_difference'],'pronunciation_relation':r['evidence']['text_form']['pronunciation_relation'],
            'context':r['evidence']['text_context']['result']['context_support']['usable_judgment'],
            'gold_status_evaluation_only':g['status'] if g else None,'gold_audio_evaluation_only':g['audio_support'] if g else None,
            'final_verdict_preserved':json.dumps(r['final_verdict'],ensure_ascii=False)}
        for m in METHODS:
            x=r['screening_predictions'][m];line.update({m+'_audio':x['audio']['status'],m+'_context':x['context']['status'],m+'_overall':x['status'],m+'_rules':';'.join(x['audio']['rule_ids']+x['context']['rule_ids'])})
        flat.append(line)
    csv_write(out/'differences.csv',flat)
    csv_write(out/'prediction_changes.csv',[{**c,'trigger':';'.join(c['trigger']),'gold_evaluation_only':json.dumps(c['gold_evaluation_only'],ensure_ascii=False)} for c in changes])
    save(out/'experiment_A_manifest.json',[{'candidate_id':r['candidate_id'],'page_index':r['page_index'],'gold_group':label(r)} for r in confirmed if label(r) in ('HYPOTHESIS_ONLY','BOTH_COMPATIBLE')])
    print(json.dumps({m:{k:results['methods'][m][k] for k in ('false_positive_all_supported','recall_reference_only','confirmed_audio')} for m in METHODS},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','predict','evaluate']);a=p.parse_args()
    if a.action=='freeze':freeze()
    elif a.action=='predict':generate(current())
    else:evaluate(current())
