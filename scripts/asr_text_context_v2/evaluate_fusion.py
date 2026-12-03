"""Offline development comparison. No inference/serving dependencies or network access."""
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from fractions import Fraction
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / 'evidence/capacity/asr_text_context_v2'
OUT = ROOT / 'fusion_evaluation'
RUN = ROOT / 'runs/2865ce7d43b601cd6dc9'
V2 = BASE / 'evidence/capacity/asr_audio_evidence_feasibility/reannotation_v2'
Q0 = V2.parent / 'q0_annotation_pilot/runs/38f2197be41b3186ba02'
METHODS = {'equal': '方法一：两路平等', 'q0_first': '方法二：q0优先'}
PRED = {'ERROR': '预测错误', 'CORRECT': '预测正确', 'EMPTY': '空'}
LABELS = {'REFERENCE_ONLY': 'R', 'HYPOTHESIS_ONLY': 'H',
          'BOTH_COMPATIBLE': '双方相容', 'NEITHER_COMPATIBLE': '双方不符',
          'UNCERTAIN': '不确定'}
METRIC_NAMES = ('precision', 'recall', 'f1', 'accuracy', 'fpr', 'specificity')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv_out(path, rows, fields=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items() if k in fields})


def unique(rows, key='candidate_id'):
    result = {row[key]: row for row in rows}
    assert len(result) == len(rows), f'duplicate {key}'
    return result


def directions(text_delta, q0_delta, text_threshold, q0_threshold):
    if not (text_threshold > 0 and q0_threshold >= 0):
        raise ValueError('invalid thresholds')
    if not all(math.isfinite(x) for x in (text_delta, q0_delta, text_threshold, q0_threshold)):
        raise ValueError('nonfinite score/threshold; invalid is not abstention')
    t = 'R' if text_delta >= text_threshold else 'H' if text_delta <= -text_threshold else 'NONE'
    q = 'R' if q0_delta > q0_threshold else 'H' if q0_delta < -q0_threshold else 'NONE'
    return t, q


def fuse(text, q0, method):
    if text not in ('R', 'H', 'NONE') or q0 not in ('R', 'H', 'NONE') or method not in METHODS:
        raise ValueError('invalid direction or method')
    if text == q0 == 'NONE':
        return 'EMPTY', 'BOTH_ABSTAIN'
    conflict = text != 'NONE' and q0 != 'NONE' and text != q0
    if conflict and method == 'equal':
        return 'EMPTY', 'CONFLICT_ABSTAIN'
    side = q0 if method == 'q0_first' and q0 != 'NONE' else text if text != 'NONE' else q0
    origin = ('CONFLICT_FOLLOW_Q0' if conflict else 'BOTH_AGREE' if text == q0
              else 'Q0_ONLY' if text == 'NONE' else 'TEXT_ONLY')
    return ('ERROR' if side == 'R' else 'CORRECT'), origin


def predict(model, method, text_threshold, q0_threshold):
    if model['status'] != 'VALID':
        raise ValueError('invalid model output; do not silently label NONE')
    td = model['score_reference'] - model['score_hypothesis']
    qd = model['q0_hypothesis_nll'] - model['q0_reference_nll']
    t, q = directions(td, qd, text_threshold, q0_threshold)
    pred, origin = fuse(t, q, method)
    return dict(page_index=model['page_index'], candidate_id=model['candidate_id'], method=method,
                text_threshold=text_threshold, q0_threshold=q0_threshold,
                text_delta=td, q0_delta=qd, text_direction=t, q0_direction=q,
                prediction=pred, prediction_cn=PRED[pred], decision_origin=origin,
                conflict=t != 'NONE' and q != 'NONE' and t != q,
                alarm=pred == 'ERROR')


def binary_truth(label):
    if label in ('REFERENCE_ONLY', 'NEITHER_COMPATIBLE'):
        return 'ERROR'
    if label in ('HYPOTHESIS_ONLY', 'BOTH_COMPATIBLE'):
        return 'CORRECT'
    if label != 'UNCERTAIN':
        raise ValueError(f'unknown human label {label}')
    return 'UNKNOWN'


def support(case, answer):
    a, b = answer['A'], answer['B']
    if a not in ('YES', 'NO', 'UNCERTAIN') or b not in ('YES', 'NO', 'UNCERTAIN'):
        raise ValueError('invalid human support')
    r, h = (a, b) if case['a_side'] == 'reference' else (b, a)
    if 'UNCERTAIN' in (r, h):
        return 'UNCERTAIN'
    return {('YES', 'NO'): 'REFERENCE_ONLY', ('NO', 'YES'): 'HYPOTHESIS_ONLY',
            ('YES', 'YES'): 'BOTH_COMPATIBLE', ('NO', 'NO'): 'NEITHER_COMPATIBLE'}[(r, h)]


def metric(predictions, humans, field='human_integrated', hold_pages=()):
    pages = {k: [] for k in ('TP', 'FP', 'FN', 'TN', 'FN_correct', 'FN_empty',
                             'TN_correct', 'TN_empty', 'unknown_error', 'unknown_correct', 'unknown_empty')}
    labels, counts = Counter(), Counter()
    for pred in predictions:
        human = humans[pred['candidate_id']]
        label = 'UNCERTAIN' if pred['page_index'] in hold_pages else human[field]
        truth = binary_truth(label)
        output = pred['prediction']
        counts[output] += 1
        labels[label] += 1
        if truth == 'UNKNOWN':
            pages['unknown_' + output.lower()].append(pred['page_index'])
            continue
        cell = ('TP' if truth == 'ERROR' else 'FP') if output == 'ERROR' else ('FN' if truth == 'ERROR' else 'TN')
        pages[cell].append(pred['page_index'])
        if output != 'ERROR':
            pages[cell + '_' + output.lower()].append(pred['page_index'])
    tp, fp, fn, tn = (len(pages[k]) for k in ('TP', 'FP', 'FN', 'TN'))
    ratio = lambda n, d: n / d if d else None
    n = len(predictions)
    result = dict(n=n, labeled=tp+fp+fn+tn, unknown=n-tp-fp-fn-tn,
                  positives=tp+fn, negatives=fp+tn, TP=tp, FP=fp, FN=fn, TN=tn,
                  precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                  f1=ratio(2*tp, 2*tp+fp+fn), accuracy=ratio(tp+tn, tp+fp+fn+tn),
                  fpr=ratio(fp, fp+tn), specificity=ratio(tn, fp+tn),
                  prediction_counts={k: counts[k] for k in PRED},
                  coverage=ratio(counts['ERROR']+counts['CORRECT'], n),
                  empty_rate=ratio(counts['EMPTY'], n),
                  unknown_alarms=len(pages['unknown_error']),
                  conflict_count=sum(p['conflict'] for p in predictions),
                  human_label_counts=dict(labels), held_pages=sorted(hold_pages), pages=pages)
    assert tp + fp + fn + tn == result['labeled']
    assert tp + fp + result['unknown_alarms'] == counts['ERROR']
    assert fn == len(pages['FN_correct']) + len(pages['FN_empty'])
    assert tn == len(pages['TN_correct']) + len(pages['TN_empty'])
    return result


def exact_f1(m):
    den = 2*m['TP'] + m['FP'] + m['FN']
    return Fraction(2*m['TP'], den) if den else Fraction(-1)


def selection_key(entry):
    m = entry['integrated']
    return (-exact_f1(m), m['FP'], abs(entry['text_threshold']-2),
            abs(entry['q0_threshold']-.03), entry['text_threshold'], entry['q0_threshold'])


def apply_corrections(humans, corrections):
    seen = set()
    for correction in corrections['items']:
        cid = correction['candidate_id']
        assert (cid, correction['field']) not in seen
        seen.add((cid, correction['field']))
        h = humans[cid]
        assert correction['field'] == 'human_integrated'
        assert h['page_index'] == correction['page_index']
        assert h['human_integrated'] == correction['original_label']
        binary_truth(correction['corrected_label'])
        h['human_integrated'] = correction['corrected_label']
        h['explicit_correction'] = correction


def load_models():
    model = read(RUN / 'comparison.pretty.json')
    result = unique(read(RUN / 'results.json'))
    q0 = unique(read(Q0 / 'per_case.pretty.json'))
    unique(model)
    assert len(model) == len(result) == len(q0) == 120
    assert sorted(x['page_index'] for x in model) == list(range(1, 121))
    for row in model:
        r, q = result[row['candidate_id']], q0[row['candidate_id']]
        assert row['status'] == r['status'] == 'VALID'
        assert row['mapping'] == r['mapping']
        assert set(row['mapping'].values()) == {'reference', 'hypothesis'}
        raw = json.loads(r['raw'])['context_support']
        for side in ('A', 'B'):
            score = raw['score_' + side]
            assert type(score) is int and 0 <= score <= 4
            assert row['score_' + row['mapping'][side]] == row['score_' + side] == score
            assert row[side] == row[row['mapping'][side]]
        assert row['page_index'] == r['page_index'] == q['index']
        for side in ('reference', 'hypothesis'):
            assert row[side] == q[side + '_span']
            assert row['q0_' + side + '_nll'] == q['full_' + side + '_nll']
        assert row['q0_delta'] == q['full_delta'] == row['q0_hypothesis_nll']-row['q0_reference_nll']
        t, a = directions(row['score_reference']-row['score_hypothesis'], row['q0_delta'], 2, .03)
        mapping = {'R': 'reference', 'H': 'hypothesis', 'NONE': 'NONE'}
        assert mapping[t] == row['mapped_text_preference'] and mapping[a] == row['q0_preference']
    return sorted(model, key=lambda x: x['page_index'])


def load_humans(model):
    raw = read(V2 / 'idea1_reannotation_v2_1-120.json')
    cases = unique(raw['cases'])
    audit = unique(read(V2 / 'evaluation/per_difference.json'))
    clar = read(V2 / 'clarifications.json')
    corrections = read(OUT / 'human_corrections.json')
    assert clar['source_sha256'] == corrections['source_sha256'] == sha(V2 / 'idea1_reannotation_v2_1-120.json')
    cs = unique(clar['items'])
    humans = {}
    for m in model:
        cid = m['candidate_id']
        c, old, ann = cases[cid], audit[cid], raw['reannotations'][cid]
        assert c['page_index'] == m['page_index'] == old['page']
        assert c['difference_id'] == cid
        assert c['a_side'] == old['a_side'] and c['audio_sha256'] == old['audio_sha256']
        assert ann['status'] == 'COMPLETE' and ann['stage1']['submitted'] and ann['stage2']['submitted']
        for side in ('reference', 'hypothesis'):
            assert m[side] == c['span'][side + '_span'] == old['span'][side + '_span']
        s1, s2 = ann['stage1']['draft'], ann['stage2']['draft']
        a, i = support(c, s1), support(c, s2['integrated'])
        assert a == old['audio_current'] and i == old['integrated_current']
        h = dict(page_index=c['page_index'], candidate_id=cid, recording_id=c['recording_id'],
                 audio_sha256=c['audio_sha256'], audio_path=c['audio_path'],
                 reference_full=c['reference'], hypothesis_full=c['hypothesis'],
                 span=c['span'], human_mapping={'A': c['a_side'], 'B': 'hypothesis' if c['a_side']=='reference' else 'reference'},
                 human_integrated_original=i, human_integrated=i, human_audio=a,
                 human_context=old['human_context_current'], human_context_source=s2['evidence_source'],
                 human_context_reason=s2['reason'], human_integrated_note=s2['integrated']['notes'],
                 human_stage1_raw=s1, human_stage2_raw=s2, context_metadata=c['context_metadata'],
                 local_only_first=old['local_only_first'],
                 clarification=cs.get(cid, {}).get('user_clarification_verbatim', ''),
                 clarification_category=cs.get(cid, {}).get('interpretation_category', ''),
                 explicit_correction=None)
        humans[cid] = h
    apply_corrections(humans, corrections)
    assert len(humans) == 120
    return humans


def setting_id(method, t, q):
    return f'{method}_t{t}_q{q:g}'


def flat_grid(entry):
    row = {k: entry[k] for k in ('setting_id', 'method', 'text_threshold', 'q0_threshold')}
    for key in ('integrated', 'audio'):
        m = entry[key]
        for name in ('labeled', 'positives', 'negatives', 'unknown', 'TP', 'FP', 'FN', 'TN', *METRIC_NAMES,
                     'coverage', 'empty_rate', 'unknown_alarms', 'conflict_count'):
            row[key + '_' + name] = m[name]
        row.update({key + '_predicted_' + k.lower(): v for k, v in m['prediction_counts'].items()})
    return row


def evaluate():
    plan_path = OUT / 'evaluation_plan.json'
    plan = read(plan_path)
    files = [plan_path, OUT / 'human_corrections.json', RUN / 'comparison.pretty.json', RUN / 'results.json',
             RUN / 'protocol.json', Q0 / 'per_case.pretty.json', V2 / 'idea1_reannotation_v2_1-120.json',
             V2 / 'clarifications.json', V2 / 'evaluation/per_difference.json',
             ROOT / 'single_direction_evaluation/protocol.json', ROOT / 'single_direction_evaluation/per_difference.json',
             Path(__file__), Path(__file__).with_name('fusion_report.py')]
    hashes = {str(p): sha(p) for p in files}
    old = read(ROOT / 'single_direction_evaluation/protocol.json')
    for p in (RUN / 'comparison.pretty.json', V2 / 'idea1_reannotation_v2_1-120.json', V2 / 'clarifications.json'):
        assert hashes[str(p)] == old['source_hashes'][str(p)]
    protocol = dict(version=plan['schema_version'], started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                    plan=plan, sources_sha256=hashes, new_model_calls=0, new_cost_cny=0,
                    independent_validation=False, original_final_verdict_unchanged=True)
    # Freeze before generating grid outputs or joining annotation answers.
    protocol_path = OUT / 'protocol.json'
    if protocol_path.exists():
        existing = read(protocol_path)
        assert existing['plan'] == plan and existing['sources_sha256'] == hashes, 'frozen inputs changed; use a versioned output'
        protocol = existing
    else:
        save(protocol_path, protocol)
    model = load_models()
    predictions = {}
    for method, t, q in product(plan['methods'], plan['text_thresholds'], plan['q0_thresholds']):
        sid = setting_id(method, t, q)
        predictions[sid] = [predict(m, method, t, q) for m in model]
    save(OUT / 'grid_predictions.json', predictions)
    # All model predictions exist before loading human labels; tuning below uses development labels explicitly.
    humans = load_humans(model)
    hold = sorted(h['page_index'] for h in humans.values() if h['clarification'] and not h['explicit_correction'])
    entries = []
    for sid, preds in predictions.items():
        p = preds[0]
        entries.append(dict(setting_id=sid, method=p['method'], text_threshold=p['text_threshold'], q0_threshold=p['q0_threshold'],
                            integrated=metric(preds, humans), audio=metric(preds, humans, 'human_audio')))
    by_id = {e['setting_id']: e for e in entries}
    selected = {}
    ties = {}
    for method in METHODS:
        ranked = sorted((e for e in entries if e['method'] == method), key=selection_key)
        best = ranked[0]
        selected['baseline_' + method] = by_id[setting_id(method, 2, .03)]
        selected['best_' + method] = best
        ties[method] = [e['setting_id'] for e in ranked if exact_f1(e['integrated']) == exact_f1(best['integrated'])]
    detailed = []
    for m in model:
        cid = m['candidate_id']
        r = dict(humans[cid])
        r.update(reference=m['reference'], hypothesis=m['hypothesis'], text_mapping=m['mapping'],
                 score_reference=m['score_reference'], score_hypothesis=m['score_hypothesis'],
                 text_delta=m['score_reference']-m['score_hypothesis'], q0_reference_nll=m['q0_reference_nll'],
                 q0_hypothesis_nll=m['q0_hypothesis_nll'], q0_delta=m['q0_delta'],
                 text_reason=m['reason'], text_basis=m['basis'], audio_check=m['audio_check'],
                 text_evidence=m['evidence'], model_context_views=m['context_views'],
                 predictions={name: predictions[e['setting_id']][m['page_index']-1] for name, e in selected.items()})
        detailed.append(r)
    for name, entry in selected.items():
        entry = dict(entry)
        preds = predictions[entry['setting_id']]
        entry['integrated_hold11'] = metric(preds, humans, hold_pages=hold)
        entry['audio_hold11'] = metric(preds, humans, 'human_audio', hold)
        selected[name] = entry
        rows = []
        for r in detailed:
            p = r['predictions'][name]
            row = dict(page_index=r['page_index'], reference=r['reference'], hypothesis=r['hypothesis'],
                       prediction_cn=p['prediction_cn'], text_direction=p['text_direction'], q0_direction=p['q0_direction'],
                       human_integrated=LABELS[r['human_integrated']], human_audio=LABELS[r['human_audio']],
                       human_integrated_original=LABELS[r['human_integrated_original']],
                       integrated_evaluation=next((cell for cell in ('TP', 'FP', 'FN', 'TN') if r['page_index'] in entry['integrated']['pages'][cell]), 'UNKNOWN'),
                       score_reference=r['score_reference'], score_hypothesis=r['score_hypothesis'], text_delta=r['text_delta'],
                       q0_reference_nll=r['q0_reference_nll'], q0_hypothesis_nll=r['q0_hypothesis_nll'], q0_delta=r['q0_delta'],
                       decision_origin=p['decision_origin'], text_threshold=p['text_threshold'], q0_threshold=p['q0_threshold'],
                       text_reason=r['text_reason'], audio_check=r['audio_check'], human_context=r['human_context'],
                       human_context_reason=r['human_context_reason'], human_integrated_note=r['human_integrated_note'],
                       clarification=r['clarification'], explicit_correction=r['explicit_correction'],
                       reference_full=r['reference_full'], hypothesis_full=r['hypothesis_full'], candidate_id=r['candidate_id'])
            rows.append(row)
        csv_out(OUT / name / 'all_120.csv', rows)
        groups = {key.lower(): entry['integrated']['pages'][key] for key in ('TP', 'FP', 'FN', 'TN', 'unknown_error', 'FN_correct')}
        groups.update(empty=[p['page_index'] for p in preds if p['prediction']=='EMPTY'],
                      conflicts=[p['page_index'] for p in preds if p['conflict']])
        for group, pages in groups.items():
            csv_out(OUT / name / (group+'.csv'), [r for r in rows if r['page_index'] in pages], list(rows[0]))
    paired = []
    for r in detailed:
        for comparison, left, right in [('baseline_methods', 'baseline_equal', 'baseline_q0_first'),
                                         ('best_methods', 'best_equal', 'best_q0_first'),
                                         ('equal_threshold_change', 'baseline_equal', 'best_equal'),
                                         ('q0_first_threshold_change', 'baseline_q0_first', 'best_q0_first')]:
            a, b = r['predictions'][left], r['predictions'][right]
            if a['prediction'] != b['prediction']:
                paired.append(dict(comparison=comparison, page_index=r['page_index'], reference=r['reference'], hypothesis=r['hypothesis'],
                                   before=a, after=b, human_integrated=LABELS[r['human_integrated']], human_audio=LABELS[r['human_audio']],
                                   clarification=r['clarification'], candidate_id=r['candidate_id']))
    save(OUT / 'per_difference.json', detailed)
    save(OUT / 'grid_metrics.json', entries)
    csv_out(OUT / 'threshold_grid.csv', [flat_grid(e) for e in entries])
    save(OUT / 'selected_metrics.json', selected)
    save(OUT / 'prediction_changes.json', paired)
    csv_out(OUT / 'prediction_changes.csv', paired)
    sensitivity = {name: {key: e[key] for key in ('integrated_hold11', 'audio_hold11')} for name,e in selected.items()}
    save(OUT / 'clarification_sensitivity.json', sensitivity)
    summary = dict(selected_settings={name: e['setting_id'] for name,e in selected.items()},
                   all_f1_ties=ties, grid_settings=len(entries), predictions=len(entries)*120,
                   scope='120 development cases; thresholds selected on corrected integrated labels',
                   unresolved_clarification_pages=hold, correction_pages=[37],
                   original_integrated_counts=dict(Counter(h['human_integrated_original'] for h in humans.values())),
                   effective_integrated_counts=dict(Counter(h['human_integrated'] for h in humans.values())),
                   stage1_counts=dict(Counter(h['human_audio'] for h in humans.values())),
                   local_only_first_count=sum(h['local_only_first'] for h in humans.values()),
                   fixed_threshold_conflict_pages=[p['page_index'] for p in predictions[setting_id('equal',2,.03)] if p['conflict']],
                   model_calls=0, new_cost_cny=0, code_restored=False)
    save(OUT / 'summary.json', summary)
    from fusion_report import write_report
    write_report(OUT, protocol, summary, selected, entries, detailed, paired)
    # Reconstruct baseline from prior outputs to catch regressions independently of new metrics.
    old_rows = read(ROOT / 'single_direction_evaluation/per_difference.json')
    prior = {'PREDICTED_ERROR':'ERROR', 'PREDICTED_CORRECT':'CORRECT', 'CONFLICT':'EMPTY', 'BOTH_ABSTAIN':'EMPTY'}
    assert all(prior[r['consensus_prediction']] == detailed[r['page_index']-1]['predictions']['baseline_equal']['prediction'] for r in old_rows)
    assert all(sha(Path(p)) == h for p,h in hashes.items())
    verification = dict(finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), rows=120,
                        grid_settings=len(entries), all_predictions_before_human_join=True,
                        tuning_uses_development_labels=True, baseline_predictions_match_previous=True,
                        scores_match_raw_model_mapping_and_original_q0=True, raw_annotations_match_audit=True,
                        explicit_corrections=[37], original_inputs_unchanged=True, original_final_verdict_unchanged=True,
                        new_model_calls=0, new_cost_cny=0, independent24_used=False, agreement_B_used=False,
                        output_sha256={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='verification.json'})
    save(OUT / 'verification.json', verification)
    print(json.dumps({name: {'thresholds': [e['text_threshold'], e['q0_threshold']],
                            **{k:e['integrated'][k] for k in ('TP','FP','FN','TN','precision','recall','f1','unknown_alarms','prediction_counts')}}
                      for name,e in selected.items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    evaluate()
