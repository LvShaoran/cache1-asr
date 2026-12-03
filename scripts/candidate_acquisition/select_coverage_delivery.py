"""Reproducible 1017h coverage-first proposal and complete micro-count reports.

Offline only. Source references and existing inference outputs stay unchanged.
"""
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow')
BASE = ROOT/'evidence/capacity/production_1000h'
OUT = BASE/'composition/coverage_delivery'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT/'DataFlow'))
from dataflow.utils.speech.benchmark import score_pair
from dataflow.utils.speech.error_rates import scoring_normalization_protocol


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024**2), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def load_rows():
    with (BASE/'composition/quality_units.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        r['seconds'] = float(r['seconds'])
        for key in ['cer_errors', 'cer_units', 'wer_errors', 'wer_units']:
            r[key] = int(r[key])
    return rows


rows = load_rows()
source = ROOT/'data_registry/globe/processing_20261029/results.jsonl'
policy = dict(
    version='coverage-delivery-proposal-v2-no-invalid-seniortalk', status='reviewable_candidate_not_human_accepted',
    target_hours=1017, seed='coverage-delivery-v2-no-invalid-seniortalk',
    keep_all_sources=['ChildMandarin', 'KeSpeech', 'SeniorTalk', 'AISHELL-4',
                      'AliMeeting', 'MagicData-RAMC', 'LibriSpeech', 'GLOBE', 'AMI', 'ICSI'],
    targets=dict(zh_dialogue_hours=125, emilia_fills_total_hours=1017),
    eligibility=dict(emilia_normalized_cer_max=.05, duplexconv_normalized_cer_max=.20),
    selection='Hash order within strata; Emilia proportional by source shard, DuplexConv proportional by Edu/none_Edu eligible hours; stop after full last unit reaches each quota',
    protected_coverage='Keep all valid existing child/dialect/senior source units; exclude six SeniorTalk timing-invalid recordings from delivery',
    metric_policy='Sum errors/sum reference units. Full source reference including SED-skipped reference; original ASR outputs. GLOBE rescored offline with current English rules. No semantic exemptions.',
    overall_wer='Mixed Chinese jieba and English whitespace units; descriptive only, not a language-independent leaderboard measure',
    no_benchmark_claim=True, exclusions=['AISHELL-1', 'WenetSpeech', 'existing benchmark/holdout/test exclusions inherited from current pool'],
    input_sha256={str(BASE/'composition/quality_units.csv'): sha(BASE/'composition/quality_units.csv'),
                  str(BASE/'current_pool.json'): sha(BASE/'current_pool.json'),
                  str(source): sha(source), str(Path(__file__).resolve()): sha(__file__)})
policy_path = OUT/'policy.json'
if policy_path.exists():
    assert json.loads(policy_path.read_text()) == policy, 'Existing frozen proposal differs'
else:
    save(policy_path, policy)

# Match the GLOBE scoring normalization to the rest of the current report,
# while retaining both old and new counts for independent inspection.
globe = {}
with source.open() as stream, (OUT/'globe_rescored.jsonl').open('w') as output:
    for line in stream:
        r = json.loads(line)
        scores = score_pair(r['reference'], r['transcript'], 'en', None)
        globe[r['sample_id']] = scores['normalized']
        output.write(json.dumps(dict(id=r['sample_id'], old=dict(
            cer_errors=r['character_errors'], cer_units=r['reference_characters'],
            wer_errors=r['word_errors'], wer_units=r['reference_words']),
            current=scores), ensure_ascii=False)+'\n')
assert len(globe) == 5237
for r in rows:
    if r['dataset'] == 'GLOBE':
        for unit in ['cer', 'wer']:
            r[unit+'_errors'] = globe[r['id']][unit]['errors']
            r[unit+'_units'] = globe[r['id']][unit]['reference_units']
        r['note'] = 'historical_no_sed_rescored_current_rules'

def order(r):
    return hashlib.sha256((policy['seed']+'/'+r['dataset']+'/'+r['id']).encode()).hexdigest()


def proportional_select(candidates, target_seconds, stratum):
    groups = defaultdict(list)
    for r in candidates:
        groups[stratum(r)].append(r)
    available = sum(r['seconds'] for r in candidates)
    assert available >= target_seconds > 0
    chosen, allocations = [], {}
    for name, group in sorted(groups.items()):
        target = target_seconds*sum(r['seconds'] for r in group)/available
        accumulated = 0
        for r in sorted(group, key=order):
            chosen.append(r)
            accumulated += r['seconds']
            if accumulated >= target:
                break
        assert accumulated >= target
        allocations[name] = dict(target_seconds=target, selected_seconds=accumulated,
                                 units=sum(1 for r in chosen if stratum(r) == name))
    return chosen, allocations


selected = [dict(r, selection_reason='preserve_coverage') for r in rows
            if r['dataset'] in policy['keep_all_sources']
            and r['note'] != 'invalid_reference_timing']
dialogue_before = sum(r['seconds'] for r in selected if r['scene'] == 'dialogue')
duplex_candidates = [r for r in rows if r['dataset'] == 'DuplexConv'
                     and r['cer_units'] > 0 and r['cer_errors']/r['cer_units'] <= .20]
duplex, duplex_allocations = proportional_select(
    duplex_candidates, 125*3600-dialogue_before, lambda r: r['id'].split('--')[0])
selected += [dict(r, selection_reason='cer_le_20_hash_by_domain') for r in duplex]
emilia_candidates = [r for r in rows if r['dataset'] == 'Emilia'
                     and r['cer_units'] > 0 and r['cer_errors']/r['cer_units'] <= .05]
emilia, emilia_allocations = proportional_select(
    emilia_candidates, 1017*3600-sum(r['seconds'] for r in selected),
    lambda r: r['id'].split('_')[1])
selected += [dict(r, selection_reason='cer_le_5_hash_by_shard') for r in emilia]
selected.sort(key=lambda r: (r['dataset'], r['id']))
assert len({(r['dataset'], r['id']) for r in selected}) == len(selected)
total_hours = sum(r['seconds'] for r in selected)/3600
assert 1017 <= total_hours < 1018, total_hours
for ds in policy['keep_all_sources']:
    assert {r['id'] for r in selected if r['dataset'] == ds} == {
        r['id'] for r in rows if r['dataset'] == ds and r['note'] != 'invalid_reference_timing'}


def aggregate(records):
    records = list(records)
    hours = sum(r['seconds'] for r in records)/3600
    result = dict(units=len(records), hours=hours)
    for u in ['cer', 'wer']:
        errors = sum(r[u+'_errors'] for r in records)
        units = sum(r[u+'_units'] for r in records)
        result[u] = dict(errors=errors, reference_units=units,
                         rate=errors/units if units else None)
    return result


def grouped(key):
    names = sorted({key(r) for r in selected})
    return {name: aggregate(r for r in selected if key(r) == name) for name in names}


metrics = dict(
    computed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
    status='frozen_candidate_metrics_not_final_human_acceptance',
    all=aggregate(selected), by_language=grouped(lambda r: r['language']),
    by_dataset=grouped(lambda r: r['dataset']),
    by_scene=grouped(lambda r: r['language']+'_'+r['scene']),
    annotation_timing_review_required=aggregate(r for r in selected if r['note']=='invalid_reference_timing'),
    excluding_timing_invalid=aggregate(r for r in selected if r['note']!='invalid_reference_timing'),
    by_language_excluding_timing_invalid={lang: aggregate(r for r in selected if r['language']==lang
        and r['note']!='invalid_reference_timing') for lang in ['zh', 'en']},
    full_pool_before_selection=aggregate(rows),
    full_pool_before_selection_by_language={lang: aggregate(r for r in rows if r['language']==lang)
                                           for lang in ['zh', 'en']},
    allocations=dict(duplexconv=duplex_allocations, emilia=emilia_allocations),
    policy_sha256=sha(policy_path),
    notes=['Rates reflect agreement with source references, including machine references.',
           'Selection uses observed CER on Emilia/DuplexConv. Do not claim unbiased model evaluation.',
           'Dataset scene/language labels are source-level; DuplexConv includes mixed or unknown utterance language.',
           'No new ASR/SED inference; Emilia and GLOBE retain historical no-SED status.',
           'Six SeniorTalk recordings retained for coverage have invalid source times: raw-audio/source-order diagnostic only, pending timed-label review.',
           'Meeting hours count unique session timeline, while metrics aggregate its selected headset references.',
           'No automatic human acceptance, redistribution permission or public upload implied.'])
with (OUT/'selected_units.csv').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
    writer.writeheader()
    writer.writerows(selected)
with (OUT/'selected_units.jsonl').open('w') as stream:
    for r in selected:
        stream.write(json.dumps(r, ensure_ascii=False)+'\n')
metrics['selected_units_sha256'] = sha(OUT/'selected_units.csv')
save(OUT/'metrics.json', metrics)

def formatted(a):
    return f"{a['wer']['rate']:.2%} / {a['cer']['rate']:.2%}"


with (OUT/'dataset_metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['数据集名称', '时长（小时）', 'WER / CER'])
    for name, a in metrics['by_dataset'].items():
        writer.writerow([name, f"{a['hours']:.6f}", formatted(a)])
with (OUT/'all_metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['scope', 'units', 'hours', 'cer_errors', 'cer_reference_units',
                     'CER', 'wer_errors', 'wer_reference_units', 'WER'])
    entries = [('all', metrics['all']), ('excluding_timing_invalid', metrics['excluding_timing_invalid'])]
    for group in ['by_language', 'by_dataset', 'by_scene', 'by_language_excluding_timing_invalid']:
        entries += [(group+'/'+name, m) for name, m in metrics[group].items()]
    for name, a in entries:
        writer.writerow([name, a['units'], a['hours'], a['cer']['errors'],
                         a['cer']['reference_units'], a['cer']['rate'],
                         a['wer']['errors'], a['wer']['reference_units'], a['wer']['rate']])
save(OUT/'verification.json', dict(status='passed', unique_units=len(selected),
    total_hours=total_hours, preserved_coverage_sources=policy['keep_all_sources'],
    duplicate_dataset_unit_ids=0, source_pool_sha256=sha(BASE/'composition/quality_units.csv'),
    selected_units_sha256=sha(OUT/'selected_units.csv'), metrics_sha256=sha(OUT/'metrics.json'),
    final_human_acceptance=False, hf_uploaded=False,
    checks=['All protected source units retained', 'No threshold exceptions in selected Emilia/DuplexConv',
            'Whole-unit quota rounding below one hour', 'GLOBE 5237 existing transcripts rescored with current English rules']))
print(json.dumps({k: metrics[k] for k in ['all','by_language','by_scene','by_dataset',
    'annotation_timing_review_required','excluding_timing_invalid']}, ensure_ascii=False, indent=2))
