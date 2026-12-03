"""Independently recount exported members, preserve baseline and verify pool joins."""
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path('/data/lsr/dataflow')
BASE = ROOT/'evidence/capacity/production_1000h/composition'
OUT = BASE/'coverage_delivery'
OLD = OUT/'versions/coverage_v2_1017'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def load(p):
    with p.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['seconds'] = float(r['seconds'])
        for k in ['cer_errors', 'cer_units', 'wer_errors', 'wer_units']:
            r[k] = int(r[k])
    return rows


def main():
    before = {(r['dataset'], r['id']): r for r in load(OLD/'selected_units.csv')}
    original_baseline_count = len(before)
    excluded = set()
    policy = read(OUT/'policy.json')
    core_only = policy.get('delivery_scope') == 'core_only'
    if policy.get('exclusion_manifest'):
        exclusion_path = Path(policy['exclusion_manifest'])
        assert sha(exclusion_path) == policy['exclusion_manifest_sha256']
        excluded = {(r['dataset'], r['id']) for r in load(exclusion_path)}
        assert len(excluded) == 55 and excluded <= before.keys()
        source = Path(policy['exclusion_source'])
        assert sha(source) == policy['exclusion_source_sha256']
        with source.open() as f:
            missing = {('GLOBE', r['sample_id']) for r in map(json.loads, f)
                       if not r.get('asr_alignment') or not r.get('reference_alignment')}
        assert missing == excluded
        previous = OUT/'versions/coverage_v3_before_globe_exclusion'
        for name, expected in read(previous/'archive_hashes.json').items():
            assert sha(previous/name) == expected
        before = {k:r for k,r in before.items() if k not in excluded}
    current = load(OUT/'selected_units.csv')
    now = {(r['dataset'], r['id']): r for r in current}
    assert len(now) == len(current) and before.keys() <= now.keys()
    assert not (excluded & now.keys())
    if excluded:
        previous_rows = {(r['dataset'],r['id']):r for r in load(previous/'selected_units.csv')}
        if core_only:
            assert now == before
            deferred=load(Path(policy['deferred_extension_manifest']))
            assert len(deferred)==71505 and all(r['dataset']=='Emilia' for r in deferred)
            assert not ({(r['dataset'],r['id']) for r in deferred} & now.keys())
            combined=load(Path(policy['previous_combined_archive'])/'selected_units.csv')
            assert {(r['dataset'],r['id']) for r in combined} == now.keys() | {(r['dataset'],r['id']) for r in deferred}
        else:
            assert now == {k:r for k,r in previous_rows.items() if k not in excluded}
        assert load(OUT/'core_selected_units.csv') == [r for r in current if (r['dataset'],r['id']) in before]
        with (OUT/'core_selected_units.jsonl').open() as f:
            assert list(map(json.loads,f)) == load(OUT/'core_selected_units.csv')
        with (OUT/'delivery_partition.csv').open(encoding='utf-8-sig') as f:
            partition = list(csv.DictReader(f))
        assert len(partition) == len(current)
        assert {(r['dataset'],r['source_unit_id_local_only']) for r in partition} == now.keys()
        assert {(r['dataset'],r['source_unit_id_local_only']) for r in partition if r['package']=='core'} == before.keys()
    assert all(r == now[k] for k, r in before.items())
    pool_path = BASE/'quality_units.csv'
    pool = {(r['dataset'], r['id']): r for r in load(pool_path)}
    extra = now.keys()-before.keys()
    for k in extra:
        r = now[k]
        assert r['dataset'] == 'Emilia' and 100*r['cer_errors'] <= 5*r['cer_units']
        assert all(r[f] == v for f, v in pool[k].items())
    assert all(pool[k]['note'] != 'invalid_reference_timing' for k in now)
    with (OUT/'selected_units.jsonl').open() as f:
        for csv_row, line in itertools.zip_longest(current, f):
            assert csv_row is not None and line is not None
            assert csv_row == json.loads(line)
    metrics = read(OUT/'metrics.json')
    groups = defaultdict(list)
    for r in current:
        for scope in ['all', 'by_dataset/'+r['dataset'], 'by_language/'+r['language'],
                      'by_scene/'+r['language']+'_'+r['scene']]:
            groups[scope].append(r)
        if excluded:
            groups['by_package/'+('core' if (r['dataset'],r['id']) in before else 'extension')].append(r)
    for scope, rs in groups.items():
        m = metrics['all'] if scope == 'all' else metrics[scope.split('/')[0]][scope.split('/')[1]]
        assert len(rs) == m['units']
        assert abs(math.fsum(r['seconds'] for r in rs)/3600-m['hours']) < 1e-8
        for u in ['cer','wer']:
            e = sum(r[u+'_errors'] for r in rs)
            n = sum(r[u+'_units'] for r in rs)
            assert e == m[u]['errors'] and n == m[u]['reference_units']
            assert e/n == m[u]['rate']
    if not core_only:
        assert 100*metrics['all']['cer']['errors'] < 4*metrics['all']['cer']['reference_units']
    assert sha(OUT/'selected_units.csv') == metrics['selected_units_sha256']
    assert sha(OUT/'policy.json') == metrics['policy_sha256']
    for name, expected in read(OLD/'archive_hashes.json').items():
        assert sha(OLD/name) == expected
    with (OUT/'processing_status.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            m = metrics['by_dataset'][r['dataset']]
            assert int(r['units']) == m['units'] and abs(float(r['hours'])-m['hours']) < 1e-6
    plan = read(BASE/'upload_plan.json')
    assert plan['target_unique_audio_hours'] == metrics['all']['hours']
    assert not plan['user_decisions']['export_diarization']
    assert not plan['user_decisions']['export_official_speaker_information']
    verification = dict(status='passed', unique_units=len(now), baseline_units_preserved=len(before),
        original_baseline_units=original_baseline_count, excluded_globe_units=len(excluded),
        added_units=len(extra), total_hours=metrics['all']['hours'], duplicate_dataset_unit_ids=0,
        source_pool_sha256=sha(pool_path), selected_units_sha256=sha(OUT/'selected_units.csv'),
        selected_jsonl_sha256=sha(OUT/'selected_units.jsonl'), metrics_sha256=sha(OUT/'metrics.json'),
        verifier_sha256=sha(Path(__file__)), final_human_acceptance=False, hf_uploaded=False,
        checks=['Baseline rows preserved except explicitly audited GLOBE exclusions', 'Additions match existing pool rows exactly',
                'Only CER<=5% Emilia added; no invalid SeniorTalk', 'CSV and JSONL exact row equivalence',
                'Independent per-source/language/scene and global count recomputation',
                'Core-only metrics independently recounted; no CER<4% claim' if core_only else 'Overall CER<4% verified with integer counts', 'Archived baseline hashes unchanged',
                'Processing status and upload plan match active candidate'],
        limitations=['ID deduplication only; no new acoustic near-duplicate or human review',
                     'Metrics are filtered source-reference agreement, not independent model evaluation'])
    if excluded:
        verification['checks'] += ['Exclusion exactly matches source missing-alignment union and is disjoint from active members',
            'Active selection equals baseline core minus 55 exclusions; 71505 extension rows deferred' if core_only else 'Active selection equals previous selection minus exactly 55 exclusions; retained rows unchanged',
            'Core manifest, package partition and per-package metric recount agree',
            'Pre-exclusion archive and source results hashes unchanged']
    (OUT/'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
