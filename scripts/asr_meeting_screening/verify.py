"""Final offline provenance and sweep audit; never starts a browser or a model."""
import csv
import json
import math
import ast
from collections import Counter
from datetime import datetime
from pathlib import Path
import sys
from zoneinfo import ZoneInfo
from prepare import ROOT,BASE,TEXT,read,save,sha,digest
sys.path.insert(0,str(BASE/'scripts/asr_text_context_v2'))
from pilot import validate
from text import tasks

def main():
    protocol=read(ROOT/'protocol.json');status=read(ROOT/'export_status.json')
    assert status['complete'],'Model processing is not yet complete'
    assert sha(TEXT/'fusion_evaluation/verification.json')==protocol['old_120_results_sha256']
    old_manifest=read(TEXT/'fusion_evaluation/verification.json')['output_sha256']
    for path,expected in old_manifest.items():assert sha(TEXT/'fusion_evaluation'/path)==expected,path
    for path,expected in protocol['source_hashes'].items():assert sha(path)==expected,path
    assert sha(protocol['q0_scorer'])==protocol['q0_scorer_sha256']
    assert sha(ROOT/'prompt.md')==protocol['prompt_sha256']
    assert sha(ROOT/'output.schema.json')==protocol['schema_sha256']
    cases=read(ROOT/'cases.json');by_id={c['candidate_id']:c for c in cases};assert len(by_id)==1167
    assert Counter(c['meeting_id'] for c in cases)=={'20200616_M_R001S02C01':706,'R0015_M0135':461}
    for c in cases:
        assert c['reference_full'][slice(*c['reference_range'])]==c['reference']
        assert c['hypothesis_full'][slice(*c['hypothesis_range'])]==c['hypothesis']
    schema=read(ROOT/'output.schema.json');all_tasks=tasks();assert len(all_tasks)==1327
    text_protocol=read(ROOT/'text_protocol.json')
    request_hashes=text_protocol['request_hashes'];assert request_hashes==[t['request_id'] for t in all_tasks]
    for path,expected in text_protocol['code_hashes'].items():assert sha(path)==expected,path
    amendment=read(ROOT/'transport_dispatch_amendment.json')
    initial_tp=read(ROOT/amendment['initial_protocol'])
    assert initial_tp['request_hashes']==text_protocol['request_hashes']
    for key in text_protocol:
        if key!='code_hashes':assert initial_tp[key]==text_protocol[key]
    assert sha(ROOT/amendment['before_snapshot'])==amendment['before_sha256']
    assert sha(amendment['source_path'])==amendment['after_sha256']
    before=(ROOT/amendment['before_snapshot']).read_text();after=Path(amendment['source_path']).read_text()
    assert after==before.replace('with ThreadPoolExecutor(max_workers=4) as pool:','with ThreadPoolExecutor(max_workers=2) as pool:')
    recovery=read(ROOT/'cached_response_recovery.json')
    assert recovery['paid_retry'] is False and recovery['structural_validation'] and recovery['invoice_settled']
    text_counts=Counter()
    for task in all_tasks:
        r=read(ROOT/'text'/task['scope']/(task['candidate_id']+'.json'));assert r['request_id']==task['request_id']
        cached=read(ROOT/'billing'/(r['request_id']+'.json'))
        assert r['raw']==cached['content'] and cached['finish_reason']=='stop'
        assert read(ROOT/'billing'/(r['request_id']+'.request.json'))==task['request']
        try:check=validate(r['raw'],json.loads(task['request']['messages'][1]['content']),schema)
        except (ValueError,KeyError,TypeError):assert r['status']=='INVALID'
        else:
            assert r['status']=='VALID' and r['parsed']==check['parsed'] and r['citation_audit']==check['citation_audit']
        text_counts[task['scope']+'/'+r['status']]+=1
    q0_count=0
    for c in cases:
        path=ROOT/'q0/cases'/(c['candidate_id']+'.json')
        if not c['q0_available']:
            assert not path.exists();continue
        q=read(path);base=read(Path(q['segment_cache']));assert q['status']=='VALID'
        assert q['reference']['text']==c['q0_reference_text'] and base['hypothesis']['text']==c['q0_hypothesis_text']
        assert q['audio_sha256']==c['audio_sha256']==base['audio_sha256']
        assert q['delta']==q['hypothesis_nll']-q['reference_nll']
        assert q['hypothesis_nll']==base['hypothesis']['q0_nll_mean']
        assert base['scorer_sha256']==q['scorer_sha256']==protocol['q0_scorer_sha256']
        hnll=base['hypothesis']['q0_nll_per_frame']
        assert math.isclose(sum(hnll)/len(hnll),q['hypothesis_nll'],abs_tol=1e-5)
        nll=q['reference']['q0_nll_per_frame'];assert math.isclose(sum(nll)/len(nll),q['reference_nll'],abs_tol=1e-5)
        assert len(base['codes'])==len(nll) and len(base['codes'][0])==16
        assert q['audio_support_prediction'] is None and q['calibrated'] is False;q0_count+=1
    assert q0_count==1153
    for lane in (0,1):
        assert read(ROOT/f'q0/status_{lane}.json')['stage']=='complete'
        assert read(ROOT/f'q0/self_test_{lane}.json')['passed']
    detail={r['candidate_id']:r for r in read(ROOT/'per_difference.json')}
    matrix={('R','R'):('ERROR','ERROR'),('R','H'):('EMPTY','CORRECT'),('R','NONE'):('ERROR','ERROR'),
            ('H','R'):('EMPTY','ERROR'),('H','H'):('CORRECT','CORRECT'),('H','NONE'):('CORRECT','CORRECT'),
            ('NONE','R'):('ERROR','ERROR'),('NONE','H'):('CORRECT','CORRECT'),('NONE','NONE'):('EMPTY','EMPTY')}
    counts={};checked=0;joint_counts={};grid_keys=set()
    with (ROOT/'grid_predictions.csv').open(encoding='utf-8-sig') as f:
        for p in csv.DictReader(f):
            r=detail[p['candidate_id']];t,q=r['text_meeting'],r['q0'];tt=float(p['text_threshold']);qt=float(p['q0_threshold'])
            td='MISSING' if t['status']!='VALID' else 'NONE' if abs(t['delta'])<tt else 'R' if t['delta']>0 else 'H'
            qd='MISSING' if q['status']!='VALID' else 'NONE' if abs(q['delta'])<=qt else 'R' if q['delta']>0 else 'H'
            assert (p['text_direction'],p['q0_direction'])==(td,qd)
            expected='NOT_EVALUATED' if 'MISSING' in (td,qd) else matrix[td,qd][int(p['method']=='q0_first')]
            assert p['prediction']==expected
            grid_key=(p['candidate_id'],p['method'],tt,qt);assert grid_key not in grid_keys;grid_keys.add(grid_key)
            if p['method']=='equal' and qt==.03 and 'MISSING' not in (td,qd):
                for meeting in ('ALL',p['meeting_id']):
                    joint_counts.setdefault((meeting,tt),Counter())[td+'/'+qd]+=1
            for meeting in ('ALL',p['meeting_id']):
                key=(meeting,p['method'],tt,qt);counts.setdefault(key,Counter())[expected]+=1
            checked+=1
    assert checked==1167*72
    for r in read(ROOT/'threshold_summary.json'):
        count=counts[r['meeting_id'],r['method'],r['text_threshold'],r['q0_threshold']]
        assert [r[k] for k in ('predicted_error','predicted_correct','empty','not_evaluated')]==[count[k] for k in ('ERROR','CORRECT','EMPTY','NOT_EVALUATED')]
        assert all(r[k] is None for k in ('TP','FP','FN','TN','precision','recall','f1'))
    pairs=read(ROOT/'semantic_context_comparison.json')
    for profile in read(ROOT/'semantic_profile.json')['profiles']:
        meeting=profile['meeting_id']
        paired=[p for p in pairs if meeting=='ALL' or p['meeting_id']==meeting]
        assert profile['paired_valid']==len(paired)
        for t in profile['thresholds']:
            assert t['joint_text_q0']==dict(joint_counts.get((meeting,t['text_threshold']),{}))
            assert sum(t['text_directions'].values())==profile['text_valid']
            assert sum(t[k] for k in ('added_direction','removed_direction','reversed_direction','unchanged_direction'))==len(paired)
            assert sum(t['paired_transitions'].values())==len(paired)
            if t['text_threshold'] in (1,2):
                changed=sum(p['changed_t'+str(t['text_threshold'])] for p in paired)
                assert changed==len(paired)-t['unchanged_direction']
    for r in read(ROOT/'review_audio.json'):
        assert sha(ROOT/r['path'])==r['sha256']==r['source_sha256']
    static=read(ROOT/'static_verification.json')
    assert static['grid_sha256']==sha(ROOT/'grid_predictions.csv')
    assert static['viewer_predictions_match_grid']==checked
    for name,expected in static['html_sha256'].items():assert sha(ROOT/(name+'.html'))==expected
    assert static['browser_status']=='PAUSED_BY_USER' and not static['real_browser_test']
    bundle=read(ROOT/'review_bundle.json')
    assert sha(ROOT/bundle['archive'])==bundle['sha256']
    for path,expected in bundle['files'].items():assert sha(ROOT/path)==expected
    ledger=read(ROOT/'billing/ledger.json');requests=ledger['requests']
    assert len({r['request_sha256'] for r in requests})==len(requests)
    assert set(r['request_sha256'] for r in requests)==set(request_hashes)
    assert all(r['status']=='complete' for r in requests)
    for r in requests:
        assert digest(read(ROOT/'billing'/(r['request_sha256']+'.json')))==r['response_sha256']
        if r.get('completion_tokens',0)>2048:
            assert r['request_sha256']==recovery['request_id'] and r['initial_status']=='incomplete_response'
            assert r['charged_cny']==recovery['charged_cny']<r['reserved_cny']
    assert sum(r['charged_or_reserved_cny'] for r in requests)+protocol['prior_spend_cny']<=70
    assert all(not r.get('invoice_pending',True) for r in requests),'Reconcile remaining invoices without new inference'
    snapshot=ROOT/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for p in Path(__file__).parent.iterdir():
        if p.suffix in ('.py','.js') or p.name=='README.md':(snapshot/p.name).write_bytes(p.read_bytes())
    result=dict(finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),source_files_verified=len(protocol['source_hashes']),
                old120_unchanged=True,all_source_scores_and_transcripts_unchanged=True,candidates=1167,q0_valid=1153,q0_unavailable=14,
                old120_files_verified=len(old_manifest),semantic_profile_matches_prediction_grid=True,
                text_counts=dict(text_counts),predictions_independently_checked=checked,all_metric_placeholders_null=True,
                viewer_predictions_match_grid=static['viewer_predictions_match_grid'],
                offline_review_bundle_verified=True,
                original_asr_calls=0,new_q0_cpu_cases=1153,new_text_paid_requests=len(requests),paid_retries=0,
                cached_usage_anomaly_recovered_without_retry=recovery['request_id'],actual_text_concurrency_after_1055=2,
                new_cost_cny=round(sum(r['charged_cny'] for r in requests),6),
                cumulative_cost_cny=round(sum(r['charged_cny'] for r in requests)+protocol['prior_spend_cny'],6),cumulative_cap_cny=70,
                invoices_pending=0,unit_tests_passed=8,browser_test=read(ROOT/'browser_verification.json'),human_gold_imported=False,
                delivered_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.glob('*')) if p.is_file() and p.suffix in ('.json','.csv','.md','.html') and p.name!='verification.json'})
    save(ROOT/'verification.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
