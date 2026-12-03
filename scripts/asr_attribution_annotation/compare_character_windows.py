#!/usr/bin/env python3
"""Offline character-window pooling of frozen q0 scores. No model/network calls."""
import csv
import hashlib
import json
import math
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / 'scripts/asr_text_context_v2'))
import evaluate_fusion as fusion

OUT = BASE / 'evidence/capacity/asr_audio_evidence_feasibility/q0_character_window'
VARIANTS = ('full', 'char1', 'char2')
NAMES = {'full': '整句', 'char1': '差异＋前后各1字', 'char2': '差异＋前后各2字'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv_out(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                        for k, v in r.items()})


def norm(text):
    return ''.join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith('P'))


def character_window(case, record, neighbors):
    """Select using text and cached alignment only, without reading any gold fields."""
    if neighbors not in (1, 2):
        raise ValueError('neighbors must be 1 or 2')
    duration = case['duration_sec']
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('invalid audio duration')
    alignments = {'reference': record['references'][0]['reference_alignment'],
                  'hypothesis': record['segments'][0]['asr_alignment']}
    details, intervals, notes = {}, [], []
    for side, alignment in alignments.items():
        def invalid(reason):
            return dict(available=False, reason=reason, invalid_side=side, neighbors=neighbors)
        if alignment.get('status') != 'valid':
            return invalid('invalid_alignment')
        items = alignment.get('items')
        if not items or any(len(norm(i['text'])) != 1 for i in items):
            return invalid('alignment_not_one_character_per_item')
        text = case[side]
        if ''.join(norm(i['text']) for i in items) != norm(text):
            return invalid('alignment_text_coverage_mismatch')
        previous_start, previous_end = -1.0, -1.0
        for item in items:
            a, b = item.get('start_seconds'), item.get('end_seconds')
            if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (a, b)):
                return invalid('nonfinite_timestamp')
            if a < 0 or b < a or b > duration + 1e-6:
                return invalid('invalid_timestamp_bounds')
            if a < previous_start - 1e-6 or b < previous_end - 1e-6:
                return invalid('nonmonotonic_timestamp')
            previous_start, previous_end = a, b
        raw_start, raw_end = case['span'][side + '_char_range']
        assert 0 <= raw_start <= raw_end <= len(text)
        assert text[raw_start:raw_end] == case['span'][side + '_span']
        start, end = len(norm(text[:raw_start])), len(norm(text[:raw_end]))
        left, right = max(0, start-neighbors), min(len(items), end+neighbors)
        chosen = items[left:right]
        if not chosen:
            return invalid('no_adjacent_characters')
        times = [(i['start_seconds'], i['end_seconds']) for i in chosen]
        intervals.extend(times)
        retained = [i for i, char in enumerate(text) if norm(char)]
        raw_range = [retained[left], retained[right-1]+1]
        details[side] = dict(target_raw_range=[raw_start, raw_end], target_normalized_range=[start, end],
            expanded_normalized_range=[left, right], expanded_raw_range=raw_range,
            expanded_text=text[slice(*raw_range)], target_text=text[raw_start:raw_end],
            preceding_char_count=start-left, following_char_count=right-end,
            alignment_items=chosen, seconds=[min(a for a, b in times), max(b for a, b in times)])
        if start == end:
            notes.append(side + ':empty_target_uses_adjacent_characters')
        if any(a == b for a, b in times):
            notes.append(side + ':contains_zero_duration_aligned_character')
        if start-left < neighbors or right-end < neighbors:
            notes.append(side + ':sentence_boundary_limits_neighbors')
    start = max(0.0, min(a for a, b in intervals))
    end = min(duration, max(b for a, b in intervals))
    if end <= start:
        return dict(available=False, reason='nonpositive_window', neighbors=neighbors)
    return dict(available=True, neighbors=neighbors, seconds=[start, end], duration_sec=end-start,
                time_padding_sec=0, source='dual_cached_character_alignment_union', sides=details, notes=notes)


def frame_bounds(window, count):
    start, end = window
    first = max(0, math.floor(start/.08 + 1e-9))
    last = min(count, math.ceil(end/.08 - 1e-9))
    if not (0 <= first < last <= count):
        raise ValueError('window contains no cached frames')
    return first, last


def pool(pair, window=None):
    r, h = (pair[side] for side in ('reference', 'hypothesis'))
    n = len(r['q0_nll_per_frame'])
    assert n == len(h['q0_nll_per_frame']) == r['target_frames'] == h['target_frames']
    first, last = frame_bounds(window['seconds'], n) if window else (0, n)
    means = {}
    for side, score in pair.items():
        vals = score['q0_nll_per_frame'][first:last]
        assert vals and all(math.isfinite(v) and v >= 0 for v in vals)
        # Preserve the original float32 full mean exactly for the baseline.
        means[side] = sum(vals)/len(vals) if window else score['q0_nll_mean']
    return dict(reference_nll=means['reference'], hypothesis_nll=means['hypothesis'],
                delta=means['hypothesis']-means['reference'], frame_range=[first, last], frame_count=last-first)


def prediction(row, variant, threshold, route, context='reference_context'):
    score = row['scores'][variant]
    base = dict(page_index=row['page_index'], candidate_id=row['candidate_id'], variant=variant,
                route=route, q0_threshold=threshold, text_threshold=1, context=context)
    if not score['available']:
        return dict(base, prediction='NOT_EVALUATED', decision_origin=score['reason'],
                    text_direction=None, q0_direction=None, conflict=False)
    qdelta = score[context]['delta']
    t, q = fusion.directions(row['text_delta'], qdelta, 1, threshold)
    pred, origin = fusion.fuse(t if route == 'fusion' else 'NONE', q, 'equal')
    return dict(base, prediction=pred, decision_origin=origin, text_direction=t,
                q0_direction=q, text_delta=row['text_delta'], q0_delta=qdelta,
                conflict=route == 'fusion' and t != 'NONE' and q != 'NONE' and t != q)


def metric(preds, humans, field, positive='ERROR', hold_pages=()):
    counts, gold_counts = Counter(), Counter()
    pages = {k: [] for k in ('TP', 'FP', 'FN', 'TN', 'unknown', 'not_evaluated')}
    unknown_outputs = Counter()
    for p in preds:
        label = 'UNCERTAIN' if p['page_index'] in hold_pages else humans[p['candidate_id']][field]
        truth = fusion.binary_truth(label)
        counts[p['prediction']] += 1
        gold_counts[label] += 1
        if p['prediction'] == 'NOT_EVALUATED':
            pages['not_evaluated'].append(p['page_index'])
            continue
        if truth == 'UNKNOWN':
            pages['unknown'].append(p['page_index'])
            unknown_outputs[p['prediction']] += 1
            continue
        cell = ('TP' if truth == positive else 'FP') if p['prediction'] == positive else ('FN' if truth == positive else 'TN')
        pages[cell].append(p['page_index'])
    tp, fp, fn, tn = (len(pages[k]) for k in ('TP', 'FP', 'FN', 'TN'))
    ratio = lambda a, b: a/b if b else None
    n = len(preds)
    result = dict(n=n, gold_field=field, positive=positive, TP=tp, FP=fp, FN=fn, TN=tn,
        labeled=tp+fp+fn+tn, positives=tp+fn, negatives=fp+tn, unknown=len(pages['unknown']),
        not_evaluated=len(pages['not_evaluated']), prediction_counts=dict(counts), human_label_counts=dict(gold_counts),
        precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn),
        fpr=ratio(fp, fp+tn), accuracy=ratio(tp+tn, tp+fp+fn+tn),
        coverage=ratio(counts['ERROR']+counts['CORRECT'], n), empty_rate=ratio(counts['EMPTY'], n),
        conflict_count=sum(p['conflict'] for p in preds), unknown_predictions=dict(unknown_outputs), pages=pages)
    assert result['labeled'] + result['unknown'] + result['not_evaluated'] == n
    return result


def setting(variant, threshold, route):
    return f'{route}_{variant}_q{threshold:g}'


def main():
    plan = read(OUT / 'evaluation_plan.json')
    assert plan['variants'] == list(VARIANTS) and plan['text_threshold'] == 1
    files = [OUT/'evaluation_plan.json', Path(__file__), Path(__file__).with_name('test_character_windows.py'),
        Path(fusion.__file__), fusion.Q0/'manifest.json', fusion.Q0/'scores.jsonl',
        fusion.Q0/'per_case.pretty.json', fusion.Q0/'protocol.json', fusion.Q0/'verification.json',
        fusion.RUN/'comparison.pretty.json', fusion.RUN/'results.json', fusion.RUN/'protocol.json',
        fusion.V2/'idea1_reannotation_v2_1-120.json', fusion.V2/'evaluation/per_difference.json',
        fusion.V2/'clarifications.json', fusion.OUT/'human_corrections.json', fusion.OUT/'grid_predictions.json',
        fusion.OUT/'selected_metrics.json', fusion.OUT/'report.md']
    source_hashes = {str(p): sha(p) for p in files}
    protocol_path = OUT/'protocol.json'
    protocol = dict(schema_version=plan['schema_version'], started_at=datetime.now(timezone.utc).isoformat(),
                    plan=plan, source_sha256=source_hashes, new_model_calls=0, new_cost_cny=0)
    if protocol_path.exists():
        old = read(protocol_path)
        assert old['plan'] == plan and old['source_sha256'] == source_hashes, 'frozen inputs changed'
        protocol = old
    else:
        save(protocol_path, protocol)

    models = fusion.load_models()
    manifest = fusion.unique(read(fusion.Q0/'manifest.json'))
    cached = fusion.unique([json.loads(line) for line in (fusion.Q0/'scores.jsonl').read_text().splitlines()])
    assert set(manifest) == set(cached) == {m['candidate_id'] for m in models}
    rows, record_hashes, audio_hashes, nll_errors, old_window_checks = [], {}, {}, [], 0
    for model in models:
        cid = model['candidate_id']
        case, score = manifest[cid], cached[cid]
        source, audio = Path(case['source_record_path']), Path(case['audio_path'])
        record_hashes[str(source)] = sha(source)
        audio_hashes[str(audio)] = sha(audio)
        assert record_hashes[str(source)] == case['source_record_sha256']
        assert audio_hashes[str(audio)] == case['audio_sha256'] == score['audio_sha256']
        record = read(source)
        assert case['sed_status'] == record['annotations']['sed']['status'] == 'valid'
        assert case['page_index'] == model['page_index']
        for context, pair in score['contexts'].items():
            for side, x in pair.items():
                assert x['text'] == case['controlled_pairs'][context][side]
                assert x['target_frames'] == len(x['q0_nll_per_frame']) == len(score['codes'])
                err = abs(sum(x['q0_nll_per_frame'])/x['target_frames']-x['q0_nll_mean'])
                nll_errors.append(err)
                assert err < 1e-6
                if case['diagnostic_window']['available']:
                    a, b = x['window_frame_indices']
                    assert sum(x['q0_nll_per_frame'][a:b])/(b-a) == x['window_mean_nll']
                    old_window_checks += 1
        windows = {f'char{k}': character_window(case, record, k) for k in (1, 2)}
        scores = {'full': dict(available=True, **{c: pool(pair) for c, pair in score['contexts'].items()})}
        for variant, window in windows.items():
            scores[variant] = (dict(available=True, **{c: pool(pair, window) for c, pair in score['contexts'].items()})
                               if window['available'] else dict(available=False, reason=window['reason']))
        for side in ('reference', 'hypothesis'):
            assert scores['full']['reference_context'][side+'_nll'] == model['q0_'+side+'_nll']
        rows.append(dict(candidate_id=cid, page_index=case['page_index'], recording_id=case['recording_id'],
            speaker_id=case['speaker_id'], audio_sha256=case['audio_sha256'], audio_path=str(audio), duration_sec=case['duration_sec'],
            reference=case['span']['reference_span'], hypothesis=case['span']['hypothesis_span'],
            reference_full=case['reference'], hypothesis_full=case['hypothesis'], span=case['span'],
            text_delta=model['score_reference']-model['score_hypothesis'], text_scores={s: model['score_'+s] for s in ('reference','hypothesis')},
            text_basis=model['basis'], text_audio_check=model['audio_check'], windows=windows, scores=scores))
    save(OUT/'pooled_scores.json', rows)
    predictions = {setting(v, q, route): [prediction(r, v, q, route) for r in rows]
                   for route in ('fusion', 'q0_only') for v in VARIANTS for q in plan['q0_thresholds']}
    save(OUT/'predictions.json', predictions)
    prediction_hash = sha(OUT/'predictions.json')
    # Only now join annotations. Scores, windows, directions and rule predictions are already persisted.
    humans = fusion.load_humans(models)
    common = {r['candidate_id'] for r in rows if all(r['scores'][v]['available'] for v in VARIANTS)}
    strict = {cid for cid in common if humans[cid]['local_only_first']}
    hold = sorted(h['page_index'] for h in humans.values() if h['clarification'] and not h['explicit_correction'])
    entries = []
    for sid, preds in predictions.items():
        p = preds[0]
        matched = [p for p in preds if p['candidate_id'] in common]
        entries.append(dict(setting_id=sid, variant=p['variant'], route=p['route'], q0_threshold=p['q0_threshold'],
            common_integrated=metric(matched, humans, 'human_integrated'),
            common_correct_positive=metric(matched, humans, 'human_integrated', 'CORRECT'),
            common_audio=metric(matched, humans, 'human_audio'),
            strict_first_local_audio=metric([p for p in matched if p['candidate_id'] in strict], humans, 'human_audio'),
            held_clarifications_integrated=metric(matched, humans, 'human_integrated', hold_pages=hold),
            all120_integrated=metric(preds, humans, 'human_integrated')))
    by_setting = {e['setting_id']: e for e in entries}
    old_predictions = read(fusion.OUT/'grid_predictions.json')['equal_t1_q0.03']
    baseline = predictions[setting('full', .03, 'fusion')]
    for old, new in zip(old_predictions, baseline):
        for k in ('candidate_id', 'prediction', 'q0_delta', 'text_delta', 'decision_origin'):
            assert old[k] == new[k], (k, old, new)
    old_metric = read(fusion.OUT/'selected_metrics.json')['best_equal']['integrated']
    for k in ('TP', 'FP', 'FN', 'TN', 'precision', 'recall', 'f1'):
        assert old_metric[k] == by_setting[setting('full', .03, 'fusion')]['all120_integrated'][k]
    flat = []
    for e in entries:
        f = {k: e[k] for k in ('setting_id','variant','route','q0_threshold')}
        for scope in ('common_integrated', 'common_correct_positive', 'common_audio', 'strict_first_local_audio', 'held_clarifications_integrated', 'all120_integrated'):
            m = e[scope]
            for k in ('n','labeled','positives','negatives','unknown','not_evaluated','TP','FP','FN','TN','precision','recall','f1','fpr','coverage','empty_rate','conflict_count'):
                f[scope+'_'+k] = m[k]
            for label in ('ERROR','CORRECT','EMPTY','NOT_EVALUATED'):
                f[scope+'_'+label] = m['prediction_counts'].get(label,0)
        flat.append(f)
    save(OUT/'metrics.json', entries)
    csv_out(OUT/'threshold_grid.csv', flat)
    joined, per_variant, changes = [], [], []
    for i, row in enumerate(rows):
        h = humans[row['candidate_id']]
        joined.append(dict(row, human=h))
        for variant in VARIANTS:
            s = row['scores'][variant]
            p = predictions[setting(variant,.03,'fusion')][i]
            per_variant.append(dict(page_index=row['page_index'], candidate_id=row['candidate_id'],
                reference=row['reference'], hypothesis=row['hypothesis'], variant=variant, available=s['available'],
                reason=s.get('reason'), window_seconds=row['windows'].get(variant,{}).get('seconds'),
                reference_nll=s.get('reference_context',{}).get('reference_nll'), hypothesis_nll=s.get('reference_context',{}).get('hypothesis_nll'),
                q0_delta=p.get('q0_delta'), q0_direction=p['q0_direction'], text_delta=row['text_delta'],
                text_direction=p['text_direction'], prediction=p['prediction'], decision_origin=p['decision_origin'],
                human_audio=h['human_audio'], human_integrated=h['human_integrated'], local_only_first=h['local_only_first']))
            b = baseline[i]
            if variant != 'full' and (p['prediction'] != b['prediction'] or p['q0_direction'] != b['q0_direction']):
                truth = fusion.binary_truth(h['human_integrated'])
                changes.append(dict(per_variant[-1], old_q0_delta=b['q0_delta'], old_q0_direction=b['q0_direction'],
                    old_prediction=b['prediction'], human_binary=truth, clarification=h['clarification'],
                    newly_directed=b['prediction']=='EMPTY' and p['prediction'] in ('ERROR','CORRECT'),
                    new_direction_matches_human=None if truth=='UNKNOWN' or p['prediction'] not in ('ERROR','CORRECT') else truth==p['prediction']))
    save(OUT/'per_case.json', joined)
    csv_out(OUT/'per_case.csv', per_variant)
    save(OUT/'changes_at_003.json', changes)
    csv_out(OUT/'changes_at_003.csv', changes)
    # Primary fixed-threshold comparison first; best threshold is development-only.
    best = {}
    for variant in VARIANTS:
        options = [e for e in entries if e['route']=='fusion' and e['variant']==variant]
        best[variant] = min(options, key=lambda e: (-e['common_integrated']['f1'], e['common_integrated']['FP'], abs(e['q0_threshold']-.03), e['q0_threshold']))
    sensitivity, ranking, transition = {}, {}, {}
    for variant in VARIANTS:
        matched = [r for r in rows if r['candidate_id'] in common]
        singles = [r for r in matched if humans[r['candidate_id']]['human_audio'] in ('REFERENCE_ONLY','HYPOTHESIS_ONLY')]
        good = [r['page_index'] for r in singles if (r['scores'][variant]['reference_context']['delta'] > 0 and humans[r['candidate_id']]['human_audio']=='REFERENCE_ONLY')
                or (r['scores'][variant]['reference_context']['delta'] < 0 and humans[r['candidate_id']]['human_audio']=='HYPOTHESIS_ONLY')]
        ranking[variant] = dict(single_sided_n=len(singles), correct=len(good), accuracy=len(good)/len(singles), correct_pages=good)
        alt = [prediction(r,variant,.03,'fusion','hypothesis_context') for r in matched]
        pri = [prediction(r,variant,.03,'fusion') for r in matched]
        sensitivity[variant] = dict(changed_prediction_pages=[p['page_index'] for p,a in zip(pri,alt) if p['prediction']!=a['prediction']],
            changed_q0_direction_pages=[p['page_index'] for p,a in zip(pri,alt) if p['q0_direction']!=a['q0_direction']],
            integrated=metric(alt,humans,'human_integrated'))
        c = [x for x in changes if x['variant']==variant and x['newly_directed']]
        transition[variant] = dict(newly_directed=len(c), matches=sum(x['new_direction_matches_human'] is True for x in c),
            contradicts=sum(x['new_direction_matches_human'] is False for x in c), unknown=sum(x['new_direction_matches_human'] is None for x in c),
            pages=[x['page_index'] for x in c], transition_counts=dict(Counter(x['old_prediction']+' -> '+x['prediction'] for x in changes if x['variant']==variant and x['old_prediction']!=x['prediction'])))
    summary = dict(common_n=len(common), common_pages=[r['page_index'] for r in rows if r['candidate_id'] in common],
        unavailable=[dict(page_index=r['page_index'], candidate_id=r['candidate_id'], reasons={v:r['scores'][v].get('reason') for v in ('char1','char2')}) for r in rows if r['candidate_id'] not in common],
        strict_first_local_n=len(strict), held_clarification_pages=hold,
        fixed_003={v:by_setting[setting(v,.03,'fusion')] for v in VARIANTS},
        q0_only_003={v:by_setting[setting(v,.03,'q0_only')] for v in VARIANTS},
        best_development=best, audio_single_sided_ranking=ranking,
        alternate_common_context=sensitivity, transitions=transition)
    save(OUT/'summary.json', summary)
    for p, digest in {**source_hashes, **record_hashes, **audio_hashes}.items():
        assert sha(p) == digest, 'source changed: '+p
    assert sha(OUT/'predictions.json') == prediction_hash
    for path in (Path(__file__), Path(__file__).with_name('test_character_windows.py'), Path(fusion.__file__)):
        (OUT/(path.stem+'.snapshot.py')).write_bytes(path.read_bytes())
    save(OUT/'verification.json', dict(source_sha256=source_hashes, source_records_sha256=record_hashes,
        audio_sha256=audio_hashes, all_source_files_unchanged=True, full120_predictions_reproduced=True,
        full120_metrics_reproduced=True, predictions_saved_before_human_join=True,
        predictions_sha256=prediction_hash, common_n=len(common), cached_old_window_means_reproduced=old_window_checks,
        max_full_mean_float32_roundoff=max(nll_errors), new_model_calls=0, new_cost_cny=0,
        output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ('verification.json','report.md','delivery_verification.json')}))
    print(json.dumps({k:summary[k] for k in ('common_n','unavailable','audio_single_sided_ranking','transitions')},ensure_ascii=False,indent=2))
    for v in VARIANTS:
        m=summary['fixed_003'][v]['common_integrated']
        print(v,{k:m[k] for k in ('TP','FP','FN','TN','precision','recall','f1','prediction_counts','coverage')})


if __name__ == '__main__':
    main()
