"""Bounded development evidence export + speaker-isolated blind validation queue."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(TMPDIR='/data/lsr/tmp', XDG_CACHE_HOME='/data/lsr/.cache', PYTHONDONTWRITEBYTECODE='1')
BASE = Path('/data/lsr/dataflow')
sys.path.insert(0,str(BASE/'DataFlow'))
from dataflow.asr_attribution.step_one import StepOneConfig, identity, masked_case, PROMPT, text_form, q0_preference, validate_context, decide
from dataflow.asr_attribution import AttributionConfig
from dataflow.asr_attribution.normalization import normalize
from dataflow.asr_attribution.differences import extract

OLD = BASE/'evidence/capacity/asr_audio_evidence_feasibility/q0_annotation_pilot/runs/38f2197be41b3186ba02'
OUT = BASE/'evidence/capacity/asr_step_one'
CONFIG = StepOneConfig()


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def prepare():
    dev = read(OLD/'manifest.json')
    old_scores = {x['candidate_id']:x for x in map(json.loads,(OLD/'scores.jsonl').read_text().splitlines())}
    speakers={x['speaker_id'] for x in dev}
    cases=[]
    for c in dev:
        case={k:c[k] for k in ('candidate_id','speaker_id','reference','hypothesis','span','audio_path','audio_sha256','source_record_path','source_record_sha256','duration_sec')}
        p=old_scores[c['candidate_id']]['contexts']['reference_context']
        case.update(cohort='DEVELOPMENT',page_index=c['page_index'],
            q0_input={'reference':p['reference']['q0_nll_mean'],'hypothesis':p['hypothesis']['q0_nll_mean']},
            q0_provenance={'source_run':str(OLD),'scores_sha256':sha(OLD/'scores.jsonl'),'scope':'full_sentence_reference_common_context'},
            gold_for_evaluation_only=c['gold'])
        cases.append(case)
    # Choose by stable record hash, never by q0, LLM score, or human labels.
    files=sorted((BASE/'evidence/capacity/kespeech_mirror_test/evaluation/batches').glob('*/recordings/*.json'),key=lambda p:hashlib.sha256(p.name.encode()).hexdigest())
    selected=set();conf=AttributionConfig(merge_gap_chars=0)
    inspected=0
    for path in files:
        obj=read(path);inspected+=1
        speaker=obj.get('source_record',{}).get('speaker_id')
        if not speaker or speaker in speakers or speaker in selected:continue
        if len(obj.get('segments',[]))!=1 or len(obj.get('references',[]))!=1 or obj.get('skipped_intervals'):continue
        seg,ref=obj['segments'][0],obj['references'][0]
        if obj['annotations']['sed']['status']!='valid' or seg['start_sample']!=0 or ref['start_sample']!=0 or seg['end_sample']!=ref['end_sample']:continue
        r,h=ref['text'],seg['transcript']
        if not r or not h or max(len(r),len(h))>120 or any(ch in r+h for ch in ('<','>','[',']')):continue
        spans=extract(r,h,normalize(r,conf),normalize(h,conf),conf)
        if not spans:continue
        # All independent differences within each selected recording are retained.
        if len(spans)>3:continue
        if len(cases)-120+len(spans)>24:continue
        selected.add(speaker)
        for i,span in enumerate(spans):
            cases.append(dict(candidate_id='validation_'+obj['recording_id']+'_'+str(i),speaker_id=speaker,
                reference=r,hypothesis=h,span=span,audio_path=seg['audio_path'],audio_sha256=sha(seg['audio_path']),
                source_record_path=str(path),source_record_sha256=sha(path),duration_sec=seg['duration_seconds'],
                cohort='VALIDATION_PENDING_BLIND_GOLD',page_index=len(cases)-119,q0_input=None,q0_provenance=None,
                gold_for_evaluation_only=None))
        if len(cases)>=144:break
    protocol={'version':'step-one-pilot-v1','config':CONFIG.to_dict(),'model':'gpt-5.6-sol',
        'transport_sha256':sha(Path(__file__).with_name('metered_context.py')),
        'model_settings':{'temperature':0,'max_completion_tokens':2048,'reasoning_effort':'low'},
        'max_requests':160,'budget_cny':20,'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),
        'core_sha256':sha(BASE/'DataFlow/dataflow/asr_attribution/step_one.py'),
        'runner_sha256':sha(__file__), 'input_run':str(OLD),'input_manifest_sha256':sha(OLD/'manifest.json'),
        'old_scores_sha256':sha(OLD/'scores.jsonl'),'development_count':120,'development_gold_confirmed':114,
        'validation_count':len(cases)-120,'validation_speakers':sorted(selected),'development_speakers':sorted(speakers),
        'speaker_disjoint':not bool(speakers&selected),'selection':'stable record-name sha256 order, unseen speakers, valid cached SED, one full segment, <=3 differences; all selected-recording differences retained',
        'records_inspected':inspected,'validation_gold':'NOT_COLLECTED',
        'validation_role':'prospective blind validation; no threshold tuning from predictions',
        'audio_support_backend':'NONE; q0 preference only, human gold evaluation-only',
        'context_source':'provided transcripts; ASR visibility unknown, no external turns invented',
        'text_scope':'full original sentence with target offsets and markers; no target self-citation; complete expression visible',
        'llm_inputs_exclude':['audio','paths','q0 scores','gold','reference/hypothesis source mapping'],
        'metrics_policy':'confirmed acoustic labels are proxy gold for acoustic errors only; context/final correctness requires independent blind labels',
        'normalization_form_policy':CONFIG.normalization,'q0_normalization':'reuse frozen q0 punctuation/whitespace policy; never silently recompute',
        'final_rule':CONFIG.final_rule,'human_feedback':'case33 disfluency ambiguity and case116 reaffirmation recorded for review; frozen gold unchanged per current instruction'}
    run_id=identity(protocol)[:20];out=OUT/'runs'/run_id
    out.mkdir(parents=True,exist_ok=True)
    for name,value in [('protocol.json',protocol),('manifest.json',cases)]:
        if (out/name).exists():assert read(out/name)==value
        else:save(out/name,value)
    for name,path in [('core_snapshot.py',BASE/'DataFlow/dataflow/asr_attribution/step_one.py'),('runner_snapshot.py',Path(__file__))]:
        if not (out/name).exists():(out/name).write_bytes(path.read_bytes())
    save(OUT/'latest.json',{'run_id':run_id,'path':str(out)})
    return out


def payload_for(c):
    payload,mapping,views=masked_case(c)
    if sum(len(v['text']) for v in payload['context_views'])>CONFIG.max_context_chars:
        raise ValueError('full sentence exceeds frozen budget')
    return payload,mapping,views


def run_text(out,limit=None):
    sys.path.insert(0,str(BASE/'scripts/asr_attribution_pilot'))
    from run_pilot import config
    from metered_context import MeteredContext, BudgetStop
    endpoint,key=config()
    service=MeteredContext(endpoint,key,out/'billing')
    cases=read(out/'manifest.json')
    assert sha(BASE/'DataFlow/dataflow/asr_attribution/step_one.py')==read(out/'protocol.json')['core_sha256']
    done=0
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            service.reconcile()
            for c in cases:
                dest=out/'text'/f"{c['candidate_id']}.json"
                if dest.exists():continue
                payload,mapping,views=payload_for(c)
                start=time.monotonic()
                raw=service.generate_from_input([json.dumps(payload,ensure_ascii=False)],PROMPT)[0]
                try:
                    result=validate_context(raw,payload,mapping)
                    status='SUCCESS'
                except ValueError as e:
                    result={'semantic_attributes':None,'context_support':{'usable_judgment':'INSUFFICIENT','accepted_for_decision':False},'error':str(e)}
                    status='INVALID_RESPONSE'
                save(dest,{'candidate_id':c['candidate_id'],'status':status,'payload':payload,'mapping':mapping,
                           'source_views':views,'raw_response':raw,'result':result,'elapsed_seconds':time.monotonic()-start,
                           'window_trace':[{'level':0,'scope':'FULL_SINGLE_SENTENCE','expansion':'NO_ADDITIONAL_CONTEXT_AVAILABLE'}],
                           'model_identity':service.cache_identity})
                done+=1
                save(out/'status.json',{'stage':'text_running','text_completed':len(list((out/'text').glob('*.json'))),'total':len(cases),'last_id':c['candidate_id']})
                print(c['candidate_id'],status,flush=True)
                if done % 5 == 0:
                    service.reconcile()
                if status!='SUCCESS':
                    print('Response schema failed; stopping for inspection, no paid retry',flush=True);break
                if limit and done>=limit:break
            service.reconcile()
        except BudgetStop as e:
            save(out/'stop.json',{'error':str(e),'no_paid_retry':True})
            raise
        finally:service.cleanup()


def export(out):
    import csv
    cases=read(out/'manifest.json');rows=[];flat=[]
    new_q0=read(out/'validation_q0.json') if (out/'validation_q0.json').exists() else {}
    for c in cases:
        assert sha(c['audio_path'])==c['audio_sha256'] and sha(c['source_record_path'])==c['source_record_sha256']
        payload,mapping,views=payload_for(c)
        path=out/'text'/f"{c['candidate_id']}.json"
        text=read(path) if path.exists() else {'status':'NOT_EVALUATED','result':{'semantic_attributes':None,'context_support':{'usable_judgment':'NOT_EVALUATED','accepted_for_decision':False}}}
        form=text_form(c['span']['reference_span'],c['span']['hypothesis_span'],CONFIG)
        scores=c['q0_input'] or new_q0.get(c['candidate_id'],{}).get('scores')
        pref=q0_preference(scores,CONFIG)
        baseline=decide(form,context=text['result']['context_support'])
        with_q0=decide(form,context=text['result']['context_support'],preference=pref)
        # Descriptive replay of existing human evidence is separate from the
        # blinded automatic comparison. It must NEVER enter model metrics.
        gold=c['gold_for_evaluation_only']
        replay=None
        if gold and gold['status']=='confirmed':
            review_pending=(gold['second_review_required']!='NO' or
                            c['page_index']==33 or gold['audibility']=='UNINTELLIGIBLE')
            observation=dict(accepted=not review_pending,backend_type='HUMAN_ANNOTATOR',
                status='ANALYZED',evidence_ids=[str(OLD/'manifest.json')+'#'+c['candidate_id']],
                reference_supported=gold['reference_supported'],hypothesis_supported=gold['hypothesis_supported'])
            replay={'purpose':'DESCRIPTIVE_REPLAY_NOT_AUTOMATIC_EVALUATION',
                    'original_audio_support':gold['audio_support'],'review_pending':review_pending,
                    'decision':decide(form,audio=observation,context=text['result']['context_support']),
                    'reason':'review flagged, user questioned disfluency, or unintelligible audio' if review_pending else 'existing confirmed human audio evidence only'}
        row={'candidate_id':c['candidate_id'],'cohort':c['cohort'],'page_index':c['page_index'],
             'raw_candidates':{'reference':c['reference'],'hypothesis':c['hypothesis']},'span':c['span'],
             'verification_object':{'scope':'FULL_SENTENCE_WITH_HIGHLIGHT','reason':'preserve complete expression even if character span splits name/number','independent_difference_id':c['candidate_id']},
             'evidence':{'text_form':form,'audio':{'status':'NOT_EVALUATED','independent_reference_support':None,'independent_hypothesis_support':None,
               'reason':'No calibrated independent audio-support backend; q0 is preference only','q0':pref,'source':c['q0_provenance'] or new_q0.get(c['candidate_id'],{}).get('provenance')},
               'text_context':text},'semantic_attributes':text['result']['semantic_attributes'],
             'decision_baseline':baseline,'decision_with_q0':with_q0,'gold_for_evaluation_only':c['gold_for_evaluation_only'],
             'human_audio_replay':replay,
             'review_notes':['USER_REPORTS_DISFLUENCY_AMBIGUITY_GOLD_REVIEW_PENDING'] if c['cohort']=='DEVELOPMENT' and c['page_index']==33 else ['USER_REAFFIRMED_REFERENCE_BY_LISTENING_AND_CONTEXT'] if c['cohort']=='DEVELOPMENT' and c['page_index']==116 else []}
        rows.append(row)
        flat.append({'candidate_id':c['candidate_id'],'cohort':c['cohort'],'page_index':c['page_index'],
            'reference':c['reference'],'hypothesis':c['hypothesis'],'reference_target':c['span']['reference_span'],'hypothesis_target':c['span']['hypothesis_span'],
            'format_relation':form['format_relation'],'numeric_relation':form['numeric_relation'],'pronunciation_relation':form['pronunciation_relation'],
            'text_status':text['status'],'context_judgment':text['result']['context_support'].get('usable_judgment'),
            'context_reason':text['result']['context_support'].get('reason'),
            'context_citations':json.dumps(text['result']['context_support'].get('citations',[]),ensure_ascii=False),
            'context_validation_errors':json.dumps(text['result']['context_support'].get('validation_errors',[]),ensure_ascii=False),
            'candidate_A_source':mapping['A'],'candidate_B_source':mapping['B'],
            'reference_char_range':json.dumps(c['span']['reference_char_range']),
            'hypothesis_char_range':json.dumps(c['span']['hypothesis_char_range']),
            'semantic_attributes':json.dumps(row['semantic_attributes'],ensure_ascii=False),
            'reference_q0':pref.get('reference_score'),'hypothesis_q0':pref.get('hypothesis_score'),'q0_delta':pref.get('score_difference'),
            'q0_abstained':pref.get('abstained'),'q0_preference':pref.get('preference'),
            'audio_support':with_q0['audio_support'],'baseline_decision':baseline['decision'],'with_q0_decision':with_q0['decision'],
            'human_audio_support':gold['audio_support'] if gold and gold['status']=='confirmed' else None,
            'human_replay_decision':replay['decision']['decision'] if replay else None,
            'human_replay_review_pending':replay['review_pending'] if replay else None,
            'count_as_asr_content_error':with_q0['count_as_asr_content_error'],'reason_codes':';'.join(with_q0['reason_codes']),
            'review_priority_baseline':baseline['review_priority'],'review_priority_with_q0':with_q0['review_priority']})
    save(out/'differences.pretty.json',rows)
    (out/'differences.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    with (out/'differences.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    metrics={}
    for cohort in ('DEVELOPMENT','VALIDATION_PENDING_BLIND_GOLD'):
        group=[r for r in rows if r['cohort']==cohort];metrics[cohort]={}
        for rule in ('decision_baseline','decision_with_q0'):
            chosen=[r for r in group if r[rule]['count_as_asr_content_error'] is True]
            confirmed=[r for r in group if r['gold_for_evaluation_only'] and r['gold_for_evaluation_only']['status']=='confirmed']
            acoustic_errors=[r for r in confirmed if r['gold_for_evaluation_only']['hypothesis_supported']=='NO']
            metrics[cohort][rule]={'total':len(group),'screened_as_confirmed_error':len(chosen),
                'screened_human_confirmed_acoustic_error':sum(r in acoustic_errors for r in chosen),
                'screened_human_explicitly_denies_acoustic_error':sum(r in confirmed and r['gold_for_evaluation_only']['hypothesis_supported']=='YES' for r in chosen),
                'screened_human_uncertain':sum(r in confirmed and r['gold_for_evaluation_only']['hypothesis_supported']=='UNCERTAIN' for r in chosen),
                'screened_without_confirmed_gold':sum(r not in confirmed for r in chosen),
                'precision_final_content_error':None,'precision_reason':'independent final/context gold pending; no selections if strict rule lacks support',
                'human_confirmed_acoustic_error_count':len(acoustic_errors) if confirmed else None,
                'found_acoustic_errors':sum(r in chosen for r in acoustic_errors) if confirmed else None,
                'acoustic_error_recall':sum(r in chosen for r in acoustic_errors)/len(acoustic_errors) if acoustic_errors else None,
                'unresolved':sum(r[rule]['decision']=='UNRESOLVED' for r in group),
                'unresolved_rate':sum(r[rule]['decision']=='UNRESOLVED' for r in group)/len(group) if group else None,
                'missed_acoustic_error_ids':[r['candidate_id'] for r in acoustic_errors if r not in chosen]}
    metrics['decision_changed_ids']=[r['candidate_id'] for r in rows if r['decision_baseline']['decision']!=r['decision_with_q0']['decision']]
    metrics['review_priority_changed_ids']=[r['candidate_id'] for r in rows if r['decision_baseline']['review_priority']!=r['decision_with_q0']['review_priority']]
    metrics['text_status_counts']=dict(Counter(r['evidence']['text_context']['status'] for r in rows))
    metrics['context_judgments']=dict(Counter(r['evidence']['text_context']['result']['context_support'].get('usable_judgment') for r in rows))
    metrics['semantic_attributes_aggregated']=False
    save(out/'metrics.json',metrics)
    save(out/'status.json',{'stage':'exported' if metrics['text_status_counts'].get('SUCCESS')==len(rows) else 'exported_partial','rows':len(rows),'text_status_counts':metrics['text_status_counts'],
                           'validation_acceptance':'PENDING_INDEPENDENT_BLIND_GOLD'})
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','text','export']);p.add_argument('--limit',type=int);a=p.parse_args()
    out=prepare() if a.action=='prepare' else Path(read(OUT/'latest.json')['path'])
    print(out,flush=True)
    if a.action=='text':run_text(out,a.limit)
    if a.action=='export':export(out)
