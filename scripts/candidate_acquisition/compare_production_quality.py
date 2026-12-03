"""Offline threshold feasibility, keeping whole recordings and whole meetings."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow')
CAP = ROOT/'evidence/capacity'
BASE = CAP/'production_1000h'
OUT = BASE/'composition'
OUT.mkdir(exist_ok=True)


def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    with Path(p).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def counts(metrics):
    return [metrics['selected/normalized/'+u][k]
            for u in ['cer', 'wer'] for k in ['errors', 'reference_units']]


def full_counts(p):
    d = read(p)
    groups = [g for k, g in d['full_scope_diagnostic_groups'].items()
              if not k.startswith('ALL/') and len(k.split('/')) == 4]
    assert len(groups) == 1, p
    return counts(groups[0]['metrics'])


def plus(a, b):
    return [x+y for x, y in zip(a, b)]


rows = []
seen = set()


def add(ds, sid, seconds, score, lang='zh', scene='single', note=''):
    assert (ds, sid) not in seen, (ds, sid)
    seen.add((ds, sid))
    assert seconds > 0 and all(math.isfinite(x) and x >= 0 for x in score)
    rows.append(dict(dataset=ds, id=sid, seconds=seconds, language=lang,
                     scene=scene, cer_errors=score[0], cer_units=score[1],
                     wer_errors=score[2], wer_units=score[3], note=note))


emilia_paths = sorted((CAP/'emilia_b00001_processing/batches').glob('*/transcripts.jsonl'))
emilia_paths += sorted((CAP/'emilia_remaining_processing/groups').glob('*/transcripts.jsonl'))
for path in emilia_paths:
    for row in lines(path):
        m = row['scores']['normalized']
        add('Emilia', row['recording_id'], row['source_duration_seconds'],
            [m[u][k] for u in ['cer', 'wer'] for k in ['errors', 'reference_units']],
            note='historical_no_sed_machine_reference')
print('Emilia indexed', len(rows), flush=True)

for ds, folder, sub, lang in [
    ('ChildMandarin', 'childmandarin_processing', 'jobs', 'zh'),
    ('KeSpeech', 'kespeech_processing', 'jobs', 'zh'),
    ('LibriSpeech', 'librispeech_processing', 'batches', 'en'),
]:
    before = len(rows)
    for path in sorted((BASE/folder/sub).glob('*/recordings/*.json')):
        d = read(path)
        score = [0, 0, 0, 0]
        for block in d['blocks']:
            m = block['scores']['normalized']
            score = plus(score, [m[u][k] for u in ['cer', 'wer'] for k in ['errors', 'reference_units']])
        src = d['source_record']
        seconds = src.get('duration_seconds', src.get('source_duration_seconds', src.get('frames', 0)/16000))
        add(ds, d['recording_id'], seconds, score, lang,
            note=src.get('dialect', ''))
    print(ds, len(rows)-before, flush=True)

for r in lines(ROOT/'data_registry/globe/processing_20261029/results.jsonl'):
    add('GLOBE', r['sample_id'], r['duration_seconds'],
        [r['character_errors'], r['reference_characters'], r['word_errors'], r['reference_words']],
        'en', note='historical_no_sed_basic_scoring')

for path in sorted((CAP/'duplexconv_bulk_sed_recovery/samples').glob('*/summary.json')):
    d = read(path)
    add('DuplexConv', d['sample_id'], d['timeline_seconds'], full_counts(path),
        scene='dialogue', note='machine_reference_mixed_language')

plan = read(BASE/'seniortalk_processing/plan.json')
for job in plan['jobs']:
    verification = read(BASE/'seniortalk_processing/tracks'/job['id']/'verification.json')
    add('SeniorTalk', job['id'], job['seconds'],
        counts(verification['full_metrics'] if job['reference_timing_valid'] else verification['untimed_metrics']),
        scene='dialogue', note='' if job['reference_timing_valid'] else 'invalid_reference_timing')

for folder, lang in [('zh_meeting_processing', 'zh'), ('ami_processing', 'en')]:
    plan = read(BASE/folder/'plan.json')
    blocked = set()
    if lang == 'en':
        blocked = {r['track'].split('.')[0] for r in read(BASE/folder/'summary.json')['source_blocked_tracks']}
    for sid, meeting in plan['meetings'].items():
        if sid in blocked:
            continue
        ds = {'aishell4': 'AISHELL-4', 'alimeeting': 'AliMeeting'}.get(meeting.get('dataset'), 'AMI')
        score = [0, 0, 0, 0]
        for track in meeting['tracks']:
            score = plus(score, full_counts(BASE/folder/'jobs'/track/'summary.json'))
        add(ds, sid, meeting['seconds'], score, lang, 'meeting')

inventory = read(BASE/'inventory.json')['sources']
with (BASE/'exclusions.csv').open(encoding='utf-8-sig') as stream:
    excluded = {(r['dataset'], r['id']) for r in csv.DictReader(stream)}
plan = read(CAP/'five_benchmarks_sed/plan.json')
for ds, label, lang, scene in [('ami', 'AMI', 'en', 'meeting'),
                               ('icsi', 'ICSI', 'en', 'meeting'),
                               ('magicdata_ramc', 'MagicData-RAMC', 'zh', 'dialogue')]:
    eligible = {}
    for r in lines(inventory[ds+'/local_train_candidates']['source_manifests'][0]):
        sid = r.get('session_id', r.get('meeting_id'))
        if (ds, sid) not in excluded:
            eligible[sid] = r['duration_seconds']
    for sid, seconds in eligible.items():
        score = [0, 0, 0, 0]
        n = 0
        for job in plan['jobs']:
            if job['dataset'] != ds:
                continue
            jsid = job['id'].split('__')[1]
            if ds != 'magicdata_ramc':
                jsid = jsid.split('_')[0]
            if jsid == sid:
                score = plus(score, full_counts(CAP/'five_benchmarks_sed/tracks'/job['id']/'summary.json'))
                n += 1
        assert n > 0
        add(label, sid, seconds, score, lang, scene)

# Reconcile every input source against the separately assembled current pool.
pool = read(BASE/'current_pool.json')
aliases = {'Emilia（中文）': 'Emilia', 'KeSpeech（train方言）': 'KeSpeech',
           'AliMeeting（近场）': 'AliMeeting', 'LibriSpeech（train）': 'LibriSpeech',
           'AMI（完整会议）': 'AMI'}
for expected in pool['rows']:
    ds = aliases.get(expected['dataset'], expected['dataset'])
    subset = [r for r in rows if r['dataset'] == ds]
    assert abs(sum(r['seconds'] for r in subset)/3600 - expected['hours']) < 1e-5, ds
    for u in ['cer', 'wer']:
        for k in ['errors', 'reference_units']:
            field = u+'_units' if k == 'reference_units' else u+'_errors'
            assert sum(r[field] for r in subset) == expected['metrics'][u][k], (ds, field)

with (OUT/'quality_units.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

grid = []
for threshold in [.03, .05, .10, .15, .20]:
    grouped = defaultdict(lambda: dict(hours=0., units=0, cer_errors=0, cer_units=0, wer_errors=0, wer_units=0))
    retained = []
    for r in rows:
        u = 'cer' if r['language'] == 'zh' else 'wer'
        if r['note'] == 'invalid_reference_timing' or not r[u+'_units']:
            continue
        if r[u+'_errors']/r[u+'_units'] > threshold:
            continue
        retained.append(r)
        g = grouped[r['dataset']]
        g['hours'] += r['seconds']/3600
        g['units'] += 1
        for key in ['cer_errors', 'cer_units', 'wer_errors', 'wer_units']:
            g[key] += r[key]
    capacity = defaultdict(float)
    for r in retained:
        capacity[r['language']+'_'+r['scene']] += r['seconds']/3600
    # Preserve old scene targets where feasible, fill the remaining quota with zh single.
    proposal = dict(en_single=min(180., capacity['en_single']),
                    en_meeting=min(58.0742150173611, capacity['en_meeting']),
                    zh_dialogue=min(125., capacity['zh_dialogue']),
                    zh_meeting=min(125., capacity['zh_meeting']))
    proposal['zh_single'] = 1000-sum(proposal.values())
    grid.append(dict(threshold=threshold, total_retained_hours=sum(capacity.values()),
        capacity=dict(capacity), by_dataset=dict(grouped), suggested_1000h_mix=proposal,
        total_capacity_feasible=proposal['zh_single'] <= capacity['zh_single'],
        note='Capacity-level proposal only; exact whole-unit selection and speaker/dialect balance not frozen'))

result = dict(updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
    method='Whole original short recording / complete dialogue or meeting; zh CER and en WER thresholds; full source reference counts; no reference rewriting; exclude SeniorTalk invalid timing.',
    limitations=['Agreement with source text is not human audio correctness.',
                 'Emilia/GLOBE historical no-SED scoring; GLOBE uses historical basic normalization.',
                 'Multitrack meeting metrics sum references but duration counts timeline once.',
                 'This is exploratory selection for training, not independent benchmark performance.',
                 'No speaker balance, near-duplicate audit, licensing clearance or final audio packaging implied.'],
    total_units=len(rows), thresholds=grid)
(OUT/'quality_comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
print(json.dumps([dict(threshold=g['threshold'], hours=g['total_retained_hours'],
                       capacity=g['capacity'], proposal=g['suggested_1000h_mix'],
                       feasible=g['total_capacity_feasible']) for g in grid], ensure_ascii=False), flush=True)
