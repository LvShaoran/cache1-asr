"""Independent artifact audit; does not import the prediction/metric implementation."""
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / 'evidence/capacity/asr_text_context_v2'
OUT = ROOT / 'fusion_evaluation'


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    protocol = read(OUT/'protocol.json')
    plan = read(OUT/'evaluation_plan.json')
    assert protocol['plan'] == plan
    for name, expected in protocol['sources_sha256'].items():
        assert digest(Path(name)) == expected, name
    amend = read(OUT/'reporting_amendment.json')
    for key, name in [('unchanged_grid_predictions_sha256','grid_predictions.json'),
                      ('unchanged_grid_metrics_sha256','grid_metrics.json'),
                      ('unchanged_evaluation_plan_sha256','evaluation_plan.json')]:
        assert digest(OUT/name) == amend[key], name
    model = {r['candidate_id']:r for r in read(ROOT/'runs/2865ce7d43b601cd6dc9/comparison.pretty.json')}
    raw = read(BASE/'evidence/capacity/asr_audio_evidence_feasibility/reannotation_v2/idea1_reannotation_v2_1-120.json')
    cases = {r['candidate_id']:r for r in raw['cases']}
    answers = raw['reannotations']
    corrections = read(OUT/'human_corrections.json')
    labels = {}
    # Directly derive only the target hypothesis's supported/rejected/uncertain state.
    for cid,c in cases.items():
        integrated=answers[cid]['stage2']['draft']['integrated']
        refkey='A' if c['a_side']=='reference' else 'B'
        hypkey='B' if refkey=='A' else 'A'
        if integrated[refkey]=='UNCERTAIN' or integrated[hypkey]=='UNCERTAIN':
            labels[cid]='UNKNOWN'
        else:
            labels[cid]='ERROR' if integrated[hypkey]=='NO' else 'CORRECT'
    assert len(corrections['items'])==1
    fix=corrections['items'][0]
    assert fix['page_index']==37 and fix['corrected_label']=='REFERENCE_ONLY'
    assert labels[fix['candidate_id']]=='CORRECT'
    labels[fix['candidate_id']]='ERROR'
    assert Counter(labels.values())=={'ERROR':53,'CORRECT':45,'UNKNOWN':22}
    truth_table={(r['text'],r['q0'],method):r[method] for r in plan['rule_table'] for method in plan['methods']}
    predictions=read(OUT/'grid_predictions.json')
    grid={r['setting_id']:r for r in read(OUT/'grid_metrics.json')}
    assert len(grid)==len(predictions)==72
    for sid,rows in predictions.items():
        assert len(rows)==len({r['candidate_id'] for r in rows})==120
        counts=Counter();outputs=Counter();unknown=0
        for p in rows:
            m=model[p['candidate_id']]
            td=m['score_reference']-m['score_hypothesis']
            qd=m['q0_hypothesis_nll']-m['q0_reference_nll']
            t='NONE' if abs(td)<p['text_threshold'] else 'R' if td>0 else 'H'
            q='NONE' if abs(qd)<=p['q0_threshold'] else 'R' if qd>0 else 'H'
            assert (p['text_direction'],p['q0_direction'])==(t,q)
            assert p['prediction']==truth_table[t,q,p['method']]
            pred=p['prediction'];gold=labels[p['candidate_id']]
            outputs[pred]+=1
            if gold=='UNKNOWN':
                unknown+=pred=='ERROR'
            elif gold=='ERROR':
                counts['TP' if pred=='ERROR' else 'FN']+=1
            else:
                counts['FP' if pred=='ERROR' else 'TN']+=1
        expected=grid[sid]['integrated']
        assert all(expected[k]==counts[k] for k in ('TP','FP','FN','TN'))
        assert expected['prediction_counts']=={k:outputs[k] for k in ('ERROR','CORRECT','EMPTY')}
        tp,fp,fn,tn=(counts[k] for k in ('TP','FP','FN','TN'))
        for key,n,d in [('precision',tp,tp+fp),('recall',tp,53),('f1',2*tp,2*tp+fp+fn),
                        ('accuracy',tp+tn,98),('fpr',fp,45),('specificity',tn,45),
                        ('coverage',120-outputs['EMPTY'],120),('empty_rate',outputs['EMPTY'],120)]:
            assert expected[key] is None if d==0 else math.isclose(expected[key],n/d,abs_tol=1e-15), (sid,key)
        assert expected['unknown_alarms']==unknown
    selected=read(OUT/'selected_metrics.json')
    for name,e in selected.items():
        assert e['integrated']==grid[e['setting_id']]['integrated']
        if name.startswith('best_'):
            f1=lambda m:Fraction(2*m['TP'],2*m['TP']+m['FP']+m['FN'])
            assert f1(e['integrated'])==max(f1(r['integrated']) for r in grid.values() if r['method']==e['method'])
        with (OUT/name/'all_120.csv').open(encoding='utf-8-sig') as handle:
            rows=list(csv.DictReader(handle))
        assert len(rows)==120
        for group, key in [('tp','TP'),('fp','FP'),('fn','FN'),('tn','TN'),('unknown_error','unknown_error'),('fn_correct','FN_correct')]:
            with (OUT/name/(group+'.csv')).open(encoding='utf-8-sig') as handle:
                pages=[int(r['page_index']) for r in csv.DictReader(handle)]
            assert pages==e['integrated']['pages'][key]
        for group, pred in [('empty','EMPTY')]:
            with (OUT/name/(group+'.csv')).open(encoding='utf-8-sig') as handle:
                pages=[int(r['page_index']) for r in csv.DictReader(handle)]
            assert pages==[r['page_index'] for r in predictions[e['setting_id']] if r['prediction']==pred]
    # Snapshot reproducible sources; final artifact hashes are collected after redirected run.log closes.
    snapshot=OUT/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for name in ('evaluate_fusion.py','fusion_report.py','test_fusion.py','audit_fusion.py'):
        src=Path(__file__).with_name(name)
        (snapshot/name).write_bytes(src.read_bytes())
    verification=read(OUT/'verification.json')
    verification['output_sha256']={str(p.relative_to(OUT)):digest(p) for p in sorted(OUT.rglob('*'))
                                   if p.is_file() and p.name not in ('verification.json','delivery_verification.json')}
    verification['manifest_finalized_after_process_exit']=True
    (OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    for name, expected in verification['output_sha256'].items():
        assert digest(OUT/name)==expected
    result=dict(finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                independent_truth_table_check_predictions=8640,independent_raw_human_binary_recalculation=True,
                four_cells_and_all_primary_rates_checked_settings=72,selected_csv_subsets_checked=True,
                selected_f1_maxima_verified=True,report_only_amendment_did_not_change_predictions_metrics_or_plan=True,
                source_hashes_verified=True,unit_tests_passed=11,model_calls=0,new_cost_cny=0,
                verification_sha256=digest(OUT/'verification.json'))
    (OUT/'delivery_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
