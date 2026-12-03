"""Read-only replay of frozen screening-v1 against v2 annotations; no inference."""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import importlib.util
import json
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path('/data/lsr/dataflow')
V2 = BASE/'evidence/capacity/asr_audio_evidence_feasibility/reannotation_v2'
FROZEN = BASE/'evidence/capacity/asr_screening_supplement/runs/d8efeb6c5fb45f761367'
STEP = BASE/'evidence/capacity/asr_step_one/runs/59188bbf3f08ec5c130b'
Q0 = BASE/'evidence/capacity/asr_audio_evidence_feasibility/q0_annotation_pilot/runs/38f2197be41b3186ba02'
OUT = V2/'evaluation'
CODE = BASE/'scripts/asr_attribution_annotation/v2'
METHODS = ('literal','nll','full_no_nll','full_with_nll')
NAMES = {'literal':'字面差异','nll':'NLL基线','full_no_nll':'完整规则：关闭NLL','full_with_nll':'完整规则：启用NLL'}
ALARM='SUSPECTED_ERROR'; QUIET='NO_ALARM'; UNKNOWN='INSUFFICIENT_EVIDENCE'
LABELS=('REFERENCE_ONLY','HYPOTHESIS_ONLY','BOTH_COMPATIBLE','NEITHER_COMPATIBLE','UNCERTAIN')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def ratio(n,d):return {'n':n,'d':d,'rate':n/d if d else None}
def label(c,a):
    r,h=(a['A'],a['B']) if c['a_side']=='reference' else (a['B'],a['A'])
    if r not in ('YES','NO') or h not in ('YES','NO'):return 'UNCERTAIN'
    return {('YES','YES'):'BOTH_COMPATIBLE',('NO','NO'):'NEITHER_COMPATIBLE',('YES','NO'):'REFERENCE_ONLY',('NO','YES'):'HYPOTHESIS_ONLY'}[(r,h)]
def context_label(c,a):
    j=a['judgment']
    return ('REFERENCE_ONLY' if c['a_side']=='reference' else 'HYPOTHESIS_ONLY') if j=='SUPPORT_A' else ('HYPOTHESIS_ONLY' if c['a_side']=='reference' else 'REFERENCE_ONLY') if j=='SUPPORT_B' else j

def tally(rows,m,target='audio'):
    if target=='context' and m in ('literal','nll'):return {'n':len(rows),'alarm':0,'quiet':0,'pending':0,'not_assessed':len(rows),'coverage':ratio(0,len(rows))}
    co=Counter(r['predictions'][m]['status'] if target=='overall' else r['predictions'][m][target]['status'] for r in rows)
    return {'n':len(rows),'alarm':co[ALARM],'quiet':co[QUIET],'pending':co[UNKNOWN],'not_assessed':0,'coverage':ratio(co[ALARM]+co[QUIET],len(rows)),'pending_rate':ratio(co[UNKNOWN],len(rows))}

def evaluate(rows,key,hold=False):
    labs={r['candidate_id']:('UNCERTAIN' if hold and r['clarification'] else r[key]) for r in rows}
    def lab(r):return labs[r['candidate_id']]
    ans={'n':len(rows),'label_counts':dict(Counter(labs.values())),'hold_pages':[r['page'] for r in rows if hold and r['clarification']],'methods':{}}
    for m in METHODS:
        alarm=lambda r:r['predictions'][m]['audio']['status']==ALARM
        chosen=[r for r in rows if alarm(r)]
        supports=[r for r in rows if lab(r) in ('HYPOTHESIS_ONLY','BOTH_COMPATIBLE')]
        positives=[r for r in rows if lab(r) in ('REFERENCE_ONLY','NEITHER_COMPATIBLE')]
        tp=[r['page'] for r in chosen if lab(r) in ('REFERENCE_ONLY','NEITHER_COMPATIBLE')]
        fp=[r['page'] for r in chosen if lab(r) in ('HYPOTHESIS_ONLY','BOTH_COMPATIBLE')]
        uncertain=[r['page'] for r in chosen if lab(r)=='UNCERTAIN']
        ms={'audio':tally(rows,m),'overall':tally(rows,m,'overall'),'context':tally(rows,m,'context'),
            'false_positive_supported':ratio(len(fp),len(supports)),
            'false_positive_hypothesis_only':ratio(sum(alarm(r) for r in rows if lab(r)=='HYPOTHESIS_ONLY'),sum(lab(r)=='HYPOTHESIS_ONLY' for r in rows)),
            'false_positive_both':ratio(sum(alarm(r) for r in rows if lab(r)=='BOTH_COMPATIBLE'),sum(lab(r)=='BOTH_COMPATIBLE' for r in rows)),
            'recall_reference_only':ratio(sum(alarm(r) for r in rows if lab(r)=='REFERENCE_ONLY'),sum(lab(r)=='REFERENCE_ONLY' for r in rows)),
            'recall_all_audio_errors':ratio(len(tp),len(positives)),
            'precision_decidable':ratio(len(tp),len(tp)+len(fp)),
            'precision_all_alarm_bounds':{'lower':ratio(len(tp),len(chosen)),'upper':ratio(len(tp)+len(uncertain),len(chosen))},
            'alarm_audit':{'supported':len(tp),'denied':len(fp),'unverified':len(uncertain),'supported_pages':tp,'denied_pages':fp,'unverified_pages':uncertain},
            'missed_reference_pages':[r['page'] for r in rows if lab(r)=='REFERENCE_ONLY' and not alarm(r)],
            'missed_error_states':dict(Counter(r['predictions'][m]['audio']['status'] for r in positives if not alarm(r))),
            'by_label':{l:tally([r for r in rows if lab(r)==l],m) for l in LABELS}}
        assert len(chosen)==len(tp)+len(fp)+len(uncertain)
        ans['methods'][m]=ms
    return ans

def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})

def main():
    OUT.mkdir(exist_ok=True)
    protected=[V2/'idea1_reannotation_v2_1-120.json',V2/'clarifications.json',V2/'dataset.metadata.json']
    protected += [p for directory in (FROZEN,STEP,Q0) for p in directory.rglob('*') if p.is_file()]
    before={str(p):sha(p) for p in protected}
    checked=subprocess.run(['node','-e',"const fs=require('fs'),C=require(process.argv[1]);const d=JSON.parse(fs.readFileSync(process.argv[2])),x=JSON.parse(fs.readFileSync(process.argv[3]));process.stdout.write(JSON.stringify(C.exportState(C.validate(x,d),d)));",str(CODE/'core.js'),str(V2/'dataset.metadata.json'),str(V2/'idea1_reannotation_v2_1-120.json')],capture_output=True,text=True,check=True)
    x=json.loads(checked.stdout);data=read(V2/'dataset.metadata.json');clar=read(V2/'clarifications.json')
    assert x['progress']=={'stage1':120,'stage2':120,'complete':120,'total':120}
    assert clar['source_sha256']==sha(V2/'idea1_reannotation_v2_1-120.json')
    cm={r['candidate_id']:r for r in clar['items']};assert len(cm)==12
    pred=read(FROZEN/'predictions.frozen.json');pf=read(FROZEN/'prediction_freeze.json');features=read(FROZEN/'features.gold_free.json')
    frozen_protocol=read(FROZEN/'protocol.json')
    assert hashlib.sha256(json.dumps(features,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()==frozen_protocol['feature_sha256']
    assert all(sha(path)==h for path,h in frozen_protocol['source_hashes'].items())
    assert sha(FROZEN/'predictions.frozen.json')==pf['sha256']
    assert sha(FROZEN/'rules_snapshot.py')==pf['rules_sha256']
    spec=importlib.util.spec_from_file_location('frozen_screening_rules',FROZEN/'rules_snapshot.py');rules=importlib.util.module_from_spec(spec);spec.loader.exec_module(rules)
    replay=[{'candidate_id':f['candidate_id'],'methods':{m:rules.predict(f,m) for m in METHODS}} for f in features]
    assert replay==pred # Predictor sees only frozen features, never v2 annotations.
    pm={r['candidate_id']:r['methods'] for r in pred};fm={r['candidate_id']:r for r in features}
    source=read(FROZEN/'differences.pretty.json');sm={r['candidate_id']:r for r in source};md={c['candidate_id']:c for c in data['cases']}
    assert len(pm)==144 and len(md)==120
    rows=[]
    for i,c in enumerate(x['cases'],1):
        cid=c['candidate_id'];s=sm[cid];a=x['reannotations'][cid];f=fm[cid];original=md[cid]
        assert s['cohort']=='DEVELOPMENT' and s['page_index']==i
        for k in ('candidate_id','audio_sha256','a_side','reference','hypothesis','span'):assert c[k]==original[k]
        assert c['reference']==s['raw_candidates']['reference'] and c['hypothesis']==s['raw_candidates']['hypothesis'] and c['span']==s['span']
        assert f['raw_reference']==c['span']['reference_span'] and f['raw_hypothesis']==c['span']['hypothesis_span']
        q=f['q0'];assert abs((q['hypothesis_score']-q['reference_score'])-pm[cid]['nll']['delta'])<1e-12
        r={'candidate_id':cid,'page':i,'recording_id':c['recording_id'],'audio_sha256':c['audio_sha256'],'a_side':c['a_side'],
           'reference':c['reference'],'hypothesis':c['hypothesis'],'span':c['span'],'local_audio':original['local_audio'],
           'history':x['history']['annotations'][cid], 'old_frozen_gold':s['gold_for_evaluation_only'],
           'old_audio':s['gold_for_evaluation_only']['audio_support'],'old_status':s['gold_for_evaluation_only']['status'],
           'audio_first':label(c,a['stage1']['first']['answer']),'audio_current':label(c,a['stage1']['draft']),
           'integrated_first':label(c,a['stage2']['first']['answer']['integrated']),'integrated_current':label(c,a['stage2']['draft']['integrated']),
           'human_context_first':context_label(c,a['stage2']['first']['answer']),'human_context_current':context_label(c,a['stage2']['draft']),
           'human_context_source':a['stage2']['draft']['evidence_source'],
           'context_metadata':original['context_metadata'],'local_only_first':x['analysis'][cid]['local_only'],
           'analysis_first':x['analysis'][cid],'reannotation':a,'clarification':cm.get(cid),
           'evidence':s['evidence'],'q0':q,'form':f['form'],'llm_context':f['context'],
           'predictions':pm[cid],'original_final_verdict':s['final_verdict']}
        rows.append(r)
    assert len(rows)==120
    old=[r for r in rows if r['old_status']=='confirmed'];local=[r for r in rows if r['local_only_first']]
    scopes={'current120':evaluate(rows,'audio_current'),'first120':evaluate(rows,'audio_first'),
            'current120_hold12':evaluate(rows,'audio_current',True),
            'local_first99':evaluate(local,'audio_first'),'local_first99_hold':evaluate(local,'audio_first',True),
            'original114_old':evaluate(old,'old_audio'),'original114_current':evaluate(old,'audio_current'),
            'original6_draft_current':evaluate([r for r in rows if r['old_status']!='confirmed'],'audio_current')}
    old_metrics=read(FROZEN/'metrics.json')
    for m in METHODS:
        z=scopes['original114_old']['methods'][m];prior=old_metrics['methods'][m]
        assert z['false_positive_supported']==prior['false_positive_all_supported']
        assert z['recall_reference_only']==prior['recall_reference_only']
    changes=[]
    for r in rows:
        a,b=[r['predictions'][m] for m in ('full_no_nll','full_with_nll')]
        if a!=b and any(a[k]['status']!=b[k]['status'] for k in ('audio','context')):
            changes.append({'page':r['page'],'candidate_id':r['candidate_id'],'reference_target':r['span']['reference_span'],'hypothesis_target':r['span']['hypothesis_span'],
                'delta':r['q0']['score_difference'],'before_audio':a['audio']['status'],'after_audio':b['audio']['status'],'before_context':a['context']['status'],'after_context':b['context']['status'],
                'before_overall':a['status'],'after_overall':b['status'],'trigger':b['audio']['rule_ids'],'audio_first':r['audio_first'],'audio_current':r['audio_current'],'clarification_hold':bool(r['clarification'])})
    def transition(key1,key2):return dict(Counter(r[key1]+' -> '+r[key2] for r in rows))
    context_rows=[r for r in rows if r['audio_current']=='BOTH_COMPATIBLE']
    context_summary={'asr_visibility':dict(Counter(r['context_metadata']['asr_visibility'] for r in rows)),
       'human_context_counts':dict(Counter(r['human_context_current'] for r in rows)),
       'human_context_source_counts':dict(Counter(r['human_context_source'] for r in rows)),
       'both_audio_n':len(context_rows),'both_audio_human_context':dict(Counter(r['human_context_current'] for r in context_rows)),
       'both_audio_integrated':dict(Counter(r['integrated_current'] for r in context_rows)),
       'candidate_disambiguation_current_pages':[r['page'] for r in context_rows if r['integrated_current'] in ('REFERENCE_ONLY','HYPOTHESIS_ONLY')],
       'candidate_disambiguation_first_pages':[r['page'] for r in rows if r['analysis_first'].get('candidate_disambiguated_after_context')],
       'llm_vs_human_descriptive_cross_counts':dict(Counter(r['llm_context']['usable_judgment']+' -> '+r['human_context_current'] for r in rows)),
       'human_text_only_n':sum(r['human_context_source']=='TEXT' for r in rows),
       'verified_asr_visible_context_gold_n':0,'context_precision':None,'context_recall':None,
       'limitations':'Human context judgments are new evidence, not absent; source transcription reliability, entailment and ASR visibility are not independently certified. ASR visibility UNKNOWN for all. Do not treat acoustic support as context-negative gold.'}
    ranking={}
    for name,subset,key,hold in [('current120',rows,'audio_current',False),('first120',rows,'audio_first',False),('current120_hold12',rows,'audio_current',True),('local_first99_hold',local,'audio_first',True)]:
        single=[r for r in subset if r[key] in ('REFERENCE_ONLY','HYPOTHESIS_ONLY') and not (hold and r['clarification'])]
        correct=[r for r in single if (r['q0']['score_difference']>0)==(r[key]=='REFERENCE_ONLY') and r['q0']['score_difference']!=0]
        ranking[name]={'single':len(single),'argmin_correct':ratio(len(correct),len(single)),
          'errors':[r['page'] for r in single if r not in correct],
          'margin_selected':sum(abs(r['q0']['score_difference'])>.03 for r in single),
          'margin_selected_correct':sum(abs(r['q0']['score_difference'])>.03 for r in correct)}
    metrics={'scopes':scopes,'transitions':{'first_to_current_audio':transition('audio_first','audio_current'),'current_audio_to_integrated':transition('audio_current','integrated_current'),
               'original114_to_current':dict(Counter(r['old_audio']+' -> '+r['audio_current'] for r in old))},
             'context':context_summary,'q0_ranking_diagnostic':ranking,
             'changes':{'n':len(changes),'to_audio_alarm':[r['page'] for r in changes if r['after_audio']==ALARM],'to_audio_quiet':[r['page'] for r in changes if r['after_audio']==QUIET]},
             'first_analysis_classifications':dict(Counter(r['analysis_first']['classification'] for r in rows)),
             'revisions':{'stage1':[r['page'] for r in rows if len(r['reannotation']['stage1']['revisions'])>1],'stage2':[r['page'] for r in rows if len(r['reannotation']['stage2']['revisions'])>1]},
             'new24':{'n':24,'imported_human_gold_found':False,'metrics':None,'browser_or_other_locations_not_inspected':True},
             'experiment_B':{'historical_recordings':56,'raw_segments':56,'normalized_only_segments':14,'new_annotations_found':False,'common_errors':None}}
    blind_paths=list((STEP/'blind_evaluations').rglob('*.json'))+list((FROZEN/'agreement_evaluations').rglob('*.json'))
    assert not blind_paths, 'New blind data found: handle explicitly before reporting pending'
    protocol={'evaluated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'type':'DEVELOPMENT_REEVALUATION_NOT_INDEPENDENT_TEST',
      'prediction_run':str(FROZEN),'source_annotation':str(V2/'idea1_reannotation_v2_1-120.json'),'annotation_export_time':read(V2/'idea1_reannotation_v2_1-120.json')['exported_at'],
      'rule_version':rules.VERSION,'q0_margin':rules.MARGIN,'prediction_sha256':pf['sha256'],'rules_sha256':pf['rules_sha256'],
      'frozen_predictions_replayed_all144':True,'predictions_changed':False,'new_model_calls':0,'threshold_tuning':False,
      'primary':'Current saved stage1 answers, all120; descriptive development comparison, not newly certified clean gold.',
      'sensitivity':'All12 clarification cases remain in n=120 and prediction counts but treated as unavailable truth. Uniform conservative sensitivity, not 12 confirmed wrong annotations; preserves originals and does not selectively remove false positives.',
      'local_subset':'First submission local_only as defined by UI; not proof of semantic blindness or unfamiliarity with old audio. Current revisions never masquerade as first local answers.',
      'context':'Human stage2 retained separately; integrated judgment never used as audio gold; ASR visible cues not certified.',
      'source_hashes':before,'pending_blind_search_paths':[str(STEP/'blind_evaluations'),str(FROZEN/'agreement_evaluations')]}
    flat=[]
    for r in rows:
        line={k:r[k] for k in ('page','candidate_id','a_side','reference','hypothesis','old_status','old_audio','audio_first','audio_current','integrated_first','integrated_current','human_context_current','human_context_source','local_only_first')}
        line.update(reference_target=r['span']['reference_span'],hypothesis_target=r['span']['hypothesis_span'],delta=r['q0']['score_difference'],q0_preference=r['q0']['preference'],q0_abstained=r['q0']['abstained'],reference_nll=r['q0']['reference_score'],hypothesis_nll=r['q0']['hypothesis_score'],clarification_hold=bool(r['clarification']),clarification=r['clarification']['user_clarification_verbatim'] if r['clarification'] else '',context_reason=r['reannotation']['stage2']['draft']['reason'],context_citations=r['reannotation']['stage2']['draft']['text_evidence'],llm_context=r['llm_context']['usable_judgment'])
        for m in METHODS:
            line.update({m+'_audio':r['predictions'][m]['audio']['status'],m+'_context':r['predictions'][m]['context']['status'],m+'_overall':r['predictions'][m]['status'],m+'_rules':r['predictions'][m]['audio']['rule_ids']+r['predictions'][m]['context']['rule_ids']})
        flat.append(line)
    save(OUT/'protocol.json',protocol);save(OUT/'metrics.json',metrics);save(OUT/'per_difference.json',rows);save(OUT/'prediction_changes.json',changes)
    write_csv(OUT/'per_difference.csv',flat);write_csv(OUT/'prediction_changes.csv',changes)
    assert all(sha(p)==h for p,h in before.items())
    verification={'checked_at':protocol['evaluated_at'],'valid_120_completed':True,'mapping_span_audio_source_checks':True,'clarifications_bound_to_source_hash':True,'frozen_prediction_sha_verified':True,'all144_replay_exact':True,'old114_metrics_reproduced':True,'original_files_unchanged':True,'protected_files_n':len(before),'new_model_calls':0,'blind_import_files_found':blind_paths,'generated_hashes':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ('verification.json','report.md')}}
    save(OUT/'verification.json',verification)
    print(json.dumps({k:{m:{f:scopes[k]['methods'][m][f] for f in ('false_positive_supported','recall_reference_only','precision_decidable','audio','alarm_audit')} for m in METHODS} for k in ('current120','current120_hold12','local_first99_hold')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
