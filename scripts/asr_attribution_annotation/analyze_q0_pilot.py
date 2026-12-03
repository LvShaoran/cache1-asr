"""Descriptive confirmed-gold analysis for a bounded q0 experiment, never a calibrator."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path('/data/lsr/dataflow/evidence/capacity/asr_audio_evidence_feasibility')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def stats(values):
    a = np.asarray(values, dtype=float)
    if len(a) == 0:
        return {'n': 0}
    return dict(n=len(a), mean=float(a.mean()), min=float(a.min()), p25=float(np.quantile(a, .25)),
                median=float(np.median(a)), p75=float(np.quantile(a, .75)), p95=float(np.quantile(a, .95)), max=float(a.max()))


def cluster_ci(rows, field):
    if not rows:
        return None
    groups = {}
    for r in rows:
        groups.setdefault(r['speaker_id'], []).append(r[field])
    arrays = list(groups.values())
    rng = np.random.default_rng(20261116)
    samples = []
    for _ in range(5000):
        draw = rng.integers(0, len(arrays), size=len(arrays))
        values = [v for i in draw for v in arrays[i]]
        samples.append(np.mean(values))
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def wilson(k, n):
    if not n:
        return None
    z = 1.95996398454
    p = k / n
    mid = (p + z*z/(2*n)) / (1+z*z/n)
    half = z * ((p*(1-p)/n+z*z/(4*n*n))**.5) / (1+z*z/n)
    return [mid-half, mid+half]


def summarize(rows, prefix, margins):
    rows = [r for r in rows if r.get(prefix + '_delta') is not None]
    single = [r for r in rows if r['gold'] in ('REFERENCE_ONLY', 'HYPOTHESIS_ONLY')]
    homo = [r for r in rows if r['human_homophone_tag']]
    for r in rows:
        r[prefix + '_correct_preference'] = int(r[prefix + '_signed_correct_margin'] > 0) if r in single else None
    out = {'single_side_count': len(single),
           'correct_lower_count': sum(r[prefix + '_correct_preference'] for r in single),
           'signed_correct_margin': stats([r[prefix + '_signed_correct_margin'] for r in single]),
           'correct_preference_cluster_ci95': cluster_ci(single, prefix + '_correct_preference'),
           'mean_signed_margin_cluster_ci95': cluster_ci(single, prefix + '_signed_correct_margin'),
           'homophone_abs_delta': stats([abs(r[prefix + '_delta']) for r in homo]),
           'homophone_gold_counts': dict(Counter(r['gold'] for r in homo)),
           'margin_sweep_exploratory_not_calibrated': []}
    out['correct_preference_wilson_ci95'] = wilson(out['correct_lower_count'], len(single))
    for margin in margins:
        chosen = [r for r in single if abs(r[prefix + '_delta']) > margin]
        good = sum(r[prefix + '_signed_correct_margin'] > margin for r in chosen)
        forced = sum(abs(r[prefix + '_delta']) > margin for r in homo)
        out['margin_sweep_exploratory_not_calibrated'].append({
            'margin': margin, 'single_chosen': len(chosen), 'single_correct_chosen': good,
            'single_wrong_chosen': len(chosen)-good,
            'single_coverage': len(chosen)/len(single) if single else None,
            'single_accuracy_on_all_gold_single': good/len(single) if single else None,
            'single_conditional_accuracy': good/len(chosen) if chosen else None,
            'homophone_forced_choice': forced, 'homophone_total': len(homo),
            'homophone_forced_choice_rate': forced/len(homo) if homo else None})
    for field, value in [('audibility', 'CLEAR'), ('confidence', 'HIGH'), ('second_review', 'NO')]:
        sub = [r for r in single if r[field] == value]
        out[field + '_' + value] = {'n': len(sub), 'correct_lower': sum(r[prefix + '_correct_preference'] for r in sub)}
    out['gold_side_breakdown'] = {g: {'n': len(sub := [r for r in single if r['gold'] == g]),
        'correct_lower': sum(r[prefix + '_correct_preference'] for r in sub)} for g in ('REFERENCE_ONLY', 'HYPOTHESIS_ONLY')}
    return out


def main(out=None):
    out = out or Path(read(ROOT / 'q0_annotation_pilot/latest.json')['path'])
    manifest = read(out / 'manifest.json')
    scores = [json.loads(l) for l in (out / 'scores.jsonl').read_text().splitlines()]
    assert len(scores) == len(manifest) == len({s['candidate_id'] for s in scores})
    by_id = {s['candidate_id']: s for s in scores}
    protocol = read(out / 'protocol.json')
    assert len(scores) == protocol['count']
    assert hashlib.sha256((out / 'annotations.input.json').read_bytes()).hexdigest() == protocol['annotation_sha256']
    reuse_ids = set(read(out / 'reuse.json')['candidate_ids']) if (out / 'reuse.json').exists() else set()
    gold_by_id = {c['candidate_id']: c['gold'] for c in manifest}
    rows = []
    durations = []
    for i, c in enumerate(manifest):
        s = by_id[c['candidate_id']]
        assert c['audio_sha256'] == s['audio_sha256']
        g = c['gold']
        r = {'index': c.get('page_index', i+1), 'candidate_id': c['candidate_id'], 'speaker_id': c['speaker_id'],
             'annotation_status': g['status'], 'included_in_gold_metrics': g['status']=='confirmed',
             'score_reused': c['candidate_id'] in reuse_ids,
             'reference_span': c['span']['reference_span'], 'hypothesis_span': c['span']['hypothesis_span'],
             'gold': g['audio_support'], 'audibility': g['audibility'], 'accent': g['accent_present'],
             'confidence': g['annotator_confidence'], 'second_review': g['second_review_required'],
             'human_homophone_tag': '完全同音异形' in g['tags'], 'number_of_differences': c['number_of_differences_in_recording'],
             'context_differs': c['controlled_pairs']['reference_context'] != c['controlled_pairs']['hypothesis_context'],
             'duration_sec': c['duration_sec'], 'notes': g['notes'], 'heard_pronunciation': g['heard_pronunciation']}
        for ctx, prefix in [('reference_context', 'full'), ('hypothesis_context', 'alt')]:
            pair = s['contexts'][ctx]
            for side in ('reference', 'hypothesis'):
                r[prefix+'_'+side+'_nll'] = pair[side]['q0_nll_mean']
                assert len(pair[side]['q0_nll_per_frame']) == pair[side]['target_frames']
                assert abs(np.mean(pair[side]['q0_nll_per_frame'])-pair[side]['q0_nll_mean']) < 2e-6
                assert abs(np.sum(pair[side]['q0_nll_per_frame'])-pair[side]['q0_nll_sum']) < 1e-3
            r[prefix+'_delta'] = r[prefix+'_hypothesis_nll'] - r[prefix+'_reference_nll']
        pair = s['contexts']['reference_context']
        r['window_reference_nll'] = pair['reference']['window_mean_nll']
        r['window_hypothesis_nll'] = pair['hypothesis']['window_mean_nll']
        r['window_delta'] = (r['window_hypothesis_nll'] - r['window_reference_nll']) if all(r['window_'+side+'_nll'] is not None for side in ('reference','hypothesis')) else None
        for prefix in ('full', 'alt', 'window'):
            r[prefix+'_signed_correct_margin'] = r[prefix+'_delta'] * (1 if r['gold'] == 'REFERENCE_ONLY' else -1) if r['gold'] in ('REFERENCE_ONLY', 'HYPOTHESIS_ONLY') and r[prefix+'_delta'] is not None else None
        durations.append(sum(v['seconds'] for v in pair.values()))
        rows.append(r)
    all_rows = rows
    rows = [r for r in all_rows if r['included_in_gold_metrics']]
    metrics = {'count': len(rows), 'scored_count': len(all_rows), 'speakers': len({r['speaker_id'] for r in rows}),
        'draft_indices_excluded': [r['index'] for r in all_rows if not r['included_in_gold_metrics']],
        'unavailable_diagnostic_window_indices': [r['index'] for r in all_rows if r['window_delta'] is None],
        'gold_counts': dict(Counter(r['gold'] for r in rows)), 'audibility_counts': dict(Counter(r['audibility'] for r in rows)),
        'human_homophone_count': sum(r['human_homophone_tag'] for r in rows),
        'reference_context': summarize(rows, 'full', protocol['predeclared_margin_grid']),
        'hypothesis_context': summarize(rows, 'alt', protocol['predeclared_margin_grid']),
        'alignment_window_diagnostic': summarize(rows, 'window', protocol['predeclared_margin_grid']),
        'full_score_on_window_available_cases': summarize([r for r in rows if r['window_delta'] is not None], 'full', protocol['predeclared_margin_grid']),
        'confirmed_both_homophones': summarize([r for r in rows if r['human_homophone_tag'] and r['gold']=='BOTH_COMPATIBLE'], 'full', protocol['predeclared_margin_grid']),
        'context_sensitivity': {'changed_context_count': sum(r['context_differs'] for r in rows),
            'preference_sign_flips': [r['index'] for r in rows if r['context_differs'] and r['full_delta']*r['alt_delta'] < 0],
            'signed_correct_to_wrong_or_reverse': [r['index'] for r in rows if r['context_differs'] and r['gold'] in ('REFERENCE_ONLY','HYPOTHESIS_ONLY') and r['full_delta']*r['alt_delta'] < 0]},
        'primary_pair_forward_seconds_including_cached_timings': stats(durations),
        'new_primary_pair_forward_seconds': stats([d for r,d in zip(all_rows,durations) if not r['score_reused']]),
        'third_question': {'gold_neither_count': sum(r['gold']=='NEITHER_COMPATIBLE' for r in rows),
            'neither_recall': None, 'neither_vs_low_quality_auc': None,
            'reason': 'No calibrated absolute threshold or independent OOD/noise gold; available NEITHER cases are descriptive only. Audibility/accent are not interchangeable with OOD/noise.',
            'absolute_min_pair_nll_by_audibility': {},
            'absolute_supported_candidate_nll': stats([r['full_'+side+'_nll'] for r in rows for side in ('reference','hypothesis') if gold_by_id[r['candidate_id']][side+'_supported']=='YES']),
            'absolute_unsupported_candidate_nll': stats([r['full_'+side+'_nll'] for r in rows for side in ('reference','hypothesis') if gold_by_id[r['candidate_id']][side+'_supported']=='NO']),
            'neither_cases': [r for r in rows if r['gold']=='NEITHER_COMPATIBLE'],
            'absolute_min_pair_nll_by_gold': {g: stats([min(r['full_reference_nll'],r['full_hypothesis_nll']) for r in rows if r['gold']==g]) for g in ('REFERENCE_ONLY','HYPOTHESIS_ONLY','BOTH_COMPATIBLE','NEITHER_COMPATIBLE','UNCERTAIN')}}}
    metrics['cohorts'] = {name: {'count': len(sub := [r for r in rows if r['score_reused']==reused]),
        'gold_counts': dict(Counter(r['gold'] for r in sub)),
        'reference_context': summarize(sub, 'full', protocol['predeclared_margin_grid']),
        'hypothesis_context': summarize(sub, 'alt', protocol['predeclared_margin_grid']),
        'confirmed_both_homophones': summarize([r for r in sub if r['human_homophone_tag'] and r['gold']=='BOTH_COMPATIBLE'], 'full', protocol['predeclared_margin_grid'])}
        for name,reused in [('previously_scored',True),('newly_scored',False)]}
    metrics['cohort_speaker_overlap'] = sorted({r['speaker_id'] for r in rows if r['score_reused']} & {r['speaker_id'] for r in rows if not r['score_reused']})
    metrics['preference_only_at_frozen_margin_003'] = {g: {
        'count': len(sub := [r for r in rows if r['gold']==g]),
        'one_side_preference_count': sum(abs(r['full_delta']) > .03 for r in sub),
        'not_calibrated_audio_support': True}
        for g in ('BOTH_COMPATIBLE','UNCERTAIN','NEITHER_COMPATIBLE')}
    metrics['third_question']['neither_overlap_with_at_least_one_supported'] = [{
        'index': n['index'], 'min_pair_nll': min(n['full_reference_nll'],n['full_hypothesis_nll']),
        'at_least_one_supported_pairs_with_equal_or_higher_min_nll': sum(
            r['gold'] in ('REFERENCE_ONLY','HYPOTHESIS_ONLY','BOTH_COMPATIBLE') and
            min(r['full_reference_nll'],r['full_hypothesis_nll']) >= min(n['full_reference_nll'],n['full_hypothesis_nll'])
            for r in rows)} for n in rows if n['gold']=='NEITHER_COMPATIBLE']
    for quality in ('CLEAR','PARTIAL','UNINTELLIGIBLE'):
        metrics['third_question']['absolute_min_pair_nll_by_audibility'][quality] = stats([min(r['full_reference_nll'],r['full_hypothesis_nll']) for r in rows if r['audibility']==quality])
    metrics['third_question']['absolute_min_pair_nll_by_accent'] = {accent: stats([min(r['full_reference_nll'],r['full_hypothesis_nll']) for r in rows if r['accent']==accent]) for accent in ('YES','NO','UNCERTAIN')}
    metrics['annotation_review_flags_not_auto_corrections'] = [{'index': r['index'], 'candidate_id': r['candidate_id'],
        'reason': 'UNINTELLIGIBLE yet decisive support; clarify whole-audio vs target audibility', 'notes': r['notes']}
        for r in rows if r['audibility']=='UNINTELLIGIBLE' and r['gold'] in ('REFERENCE_ONLY','HYPOTHESIS_ONLY','BOTH_COMPATIBLE')]
    write(out / 'metrics.json', metrics)
    # Keep identical CSV columns for draft records that were excluded above.
    for r in all_rows:
        for prefix in ('full','alt','window'):
            r.setdefault(prefix+'_correct_preference', None)
    write(out / 'per_case.pretty.json', all_rows)
    with (out / 'per_case.csv').open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader(); w.writerows(all_rows)
    print(json.dumps(metrics,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    main(args.run)
