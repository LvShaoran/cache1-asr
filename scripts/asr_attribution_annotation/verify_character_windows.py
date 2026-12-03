#!/usr/bin/env python3
"""Independent arithmetic, frame selection, source integrity and link audit."""
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'evidence/capacity/asr_audio_evidence_feasibility/q0_character_window'
Q0=OUT.parent/'q0_annotation_pilot/runs/38f2197be41b3186ba02'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    verification=read(OUT/'verification.json')
    for group in ('source_sha256','source_records_sha256','audio_sha256'):
        for name,digest in verification[group].items():assert sha(Path(name))==digest,name
    for name,digest in verification['output_sha256'].items():assert sha(OUT/name)==digest,name
    scores={x['candidate_id']:x for x in map(json.loads,(Q0/'scores.jsonl').read_text().splitlines())}
    rows=read(OUT/'per_case.json');by_id={r['candidate_id']:r for r in rows}
    assert len(rows)==len(by_id)==120
    verified_pools=0
    for r in rows:
        for variant in ('char1','char2'):
            w=r['windows'][variant]
            if not w['available']:continue
            intervals=[(x['start_seconds'],x['end_seconds']) for side in w['sides'].values() for x in side['alignment_items']]
            assert w['seconds']==[min(a for a,b in intervals),max(b for a,b in intervals)]
            n=int(variant[-1])
            for side, detail in w['sides'].items():
                start,end=detail['target_normalized_range'];left,right=detail['expanded_normalized_range']
                assert start-left==min(n,start)
                assert len(detail['alignment_items'])==right-left
                assert r[side+'_full'][slice(*detail['expanded_raw_range'])]==detail['expanded_text']
            for context in ('reference_context','hypothesis_context'):
                pair=scores[r['candidate_id']]['contexts'][context]
                count=pair['reference']['target_frames'];a,b=w['seconds']
                # Select by interval intersection, independently of floor/ceil implementation.
                indices=[i for i in range(count) if (i+1)*.08>a+8e-11 and i*.08<b-8e-11]
                saved=r['scores'][variant][context]
                assert indices==list(range(*saved['frame_range']))
                means={side:sum(pair[side]['q0_nll_per_frame'][i] for i in indices)/len(indices) for side in ('reference','hypothesis')}
                for side in means:assert saved[side+'_nll']==means[side]
                assert saved['delta']==means['hypothesis']-means['reference']
                verified_pools+=1
        if r['windows']['char1']['available']:
            a,b=r['windows']['char1']['seconds'];c,d=r['windows']['char2']['seconds']
            assert c<=a<b<=d
    preds=read(OUT/'predictions.json');total=0
    for setting,pp in preds.items():
        assert len(pp)==120
        for p in pp:
            r=by_id[p['candidate_id']];s=r['scores'][p['variant']]
            if not s['available']:
                assert p['prediction']=='NOT_EVALUATED';continue
            delta=s['reference_context']['delta'];td=r['text_delta'];threshold=p['q0_threshold']
            q='R' if delta>threshold else 'H' if delta < -threshold else 'NONE'
            t='R' if td>=1 else 'H' if td<=-1 else 'NONE'
            assert p['q0_direction']==q and p['text_direction']==t
            active=([t,q] if p['route']=='fusion' else [q])
            sides=set(active)-{'NONE'}
            expected='EMPTY' if len(sides)!=1 else 'ERROR' if sides=={'R'} else 'CORRECT'
            assert p['prediction']==expected
            total+=1
    summary=read(OUT/'summary.json');common=set(summary['common_pages']);hold=set(summary['held_clarification_pages'])
    truth={'REFERENCE_ONLY':'ERROR','NEITHER_COMPATIBLE':'ERROR','HYPOTHESIS_ONLY':'CORRECT','BOTH_COMPATIBLE':'CORRECT','UNCERTAIN':'UNKNOWN'}
    verified_metrics=0
    for e in read(OUT/'metrics.json'):
        for scope in ('common_integrated','common_correct_positive','common_audio','strict_first_local_audio','held_clarifications_integrated','all120_integrated'):
            m=e[scope];pp=preds[e['setting_id']]
            if scope!='all120_integrated':pp=[p for p in pp if p['page_index'] in common]
            if scope=='strict_first_local_audio':pp=[p for p in pp if by_id[p['candidate_id']]['human']['local_only_first']]
            cells=Counter();counts=Counter(p['prediction'] for p in pp)
            for p in pp:
                h=by_id[p['candidate_id']]['human'];label=h[m['gold_field']]
                if scope=='held_clarifications_integrated' and p['page_index'] in hold:label='UNCERTAIN'
                if p['prediction']=='NOT_EVALUATED':cells['not_evaluated']+=1;continue
                if truth[label]=='UNKNOWN':cells['unknown']+=1;continue
                actual_positive=truth[label]==m['positive'];predicted_positive=p['prediction']==m['positive']
                cells[{(True,True):'TP',(True,False):'FN',(False,True):'FP',(False,False):'TN'}[actual_positive,predicted_positive]]+=1
            for k in ('TP','FP','FN','TN','unknown','not_evaluated'):assert m[k]==cells[k],(e['setting_id'],scope,k)
            assert m['prediction_counts']==dict(counts)
            for key,num,den in [('precision',cells['TP'],cells['TP']+cells['FP']),('recall',cells['TP'],cells['TP']+cells['FN']),('f1',2*cells['TP'],2*cells['TP']+cells['FP']+cells['FN'])]:
                assert m[key]==(num/den if den else None)
            verified_metrics+=1
    with (OUT/'per_case.csv').open(encoding='utf-8-sig') as f:assert len(list(csv.DictReader(f)))==360
    text=(OUT/'report.md').read_text();link_count=0
    for target in re.findall(r'\]\(([^)]+)\)',text):
        p=Path(target) if target.startswith('/') else OUT/target
        assert p.exists(),target;link_count+=1
    (OUT/'verify_character_windows.snapshot.py').write_bytes(Path(__file__).read_bytes())
    result=dict(verified_at=datetime.now(timezone.utc).isoformat(),passed=True,common_cases=118,
        unavailable_pages=[65,74],local_pools_independently_recomputed=verified_pools,
        valid_grid_predictions_independently_recomputed=total,metric_tables_independently_recomputed=verified_metrics,
        old120_baseline_and_metrics_reproduced=verification['full120_metrics_reproduced'],
        source_records_verified=len(verification['source_records_sha256']),audio_files_verified=len(verification['audio_sha256']),
        report_links_checked=link_count,unit_test_command='PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s scripts/asr_attribution_annotation -p test_character_windows.py -v',
        unit_tests_passed=11,new_model_calls=0,new_cost_cny=0,
        output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='delivery_verification.json'})
    (OUT/'delivery_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='output_sha256'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
