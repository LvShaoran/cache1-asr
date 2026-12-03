"""Expand the frozen 1017h candidate using existing eligible Emilia records only.

Offline: preserve the baseline, references, scoring and existing source coverage.
No inference, audio copying or upload. Run from any working directory.
"""
import bisect
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow')
BASE = ROOT/'evidence/capacity/production_1000h/composition'
OUT = BASE/'coverage_delivery'
OLD = OUT/'versions/coverage_v2_1017'
TARGET = 1200


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2)+'\n')


def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        result = list(csv.DictReader(f))
    for r in result:
        r['seconds'] = float(r['seconds'])
        for k in ['cer_errors', 'cer_units', 'wer_errors', 'wer_units']:
            r[k] = int(r[k])
    return result


def aggregate(rs):
    rs = list(rs)
    a = dict(units=len(rs), hours=math.fsum(r['seconds'] for r in rs)/3600)
    for u in ['cer', 'wer']:
        e, n = (sum(r[u+'_'+k] for r in rs) for k in ['errors', 'units'])
        a[u] = dict(errors=e, reference_units=n, rate=e/n if n else None)
    return a


def grouped(rs, key):
    groups = collections.defaultdict(list)
    for r in rs:
        groups[key(r)].append(r)
    return {k: aggregate(v) for k, v in sorted(groups.items())}


def main():
    # Archive all existing top-level artifacts before changing the active candidate.
    if not OLD.exists():
        assert read(OUT/'policy.json')['version'] == 'coverage-delivery-proposal-v2-no-invalid-seniortalk'
        OLD.mkdir(parents=True)
        for p in OUT.iterdir():
            if p.is_file():
                shutil.copy2(p, OLD/p.name)
        shutil.copy2(BASE/'upload_plan.json', OLD/'upload_plan.json')
        save(OLD/'archive_hashes.json', {p.name: sha(p) for p in OLD.iterdir() if p.is_file()})
    for name, expected in read(OLD/'archive_hashes.json').items():
        assert sha(OLD/name) == expected, name
    policy = read(OLD/'policy.json')
    pool_path = BASE/'quality_units.csv'
    assert sha(pool_path) == policy['input_sha256'][str(pool_path)]
    original = rows(OLD/'selected_units.csv')
    old_metrics = read(OLD/'metrics.json')
    assert sha(OLD/'selected_units.csv') == old_metrics['selected_units_sha256']
    pool = rows(pool_path)
    eligible = [r for r in pool if r['dataset'] == 'Emilia' and r['cer_units'] > 0
                and r['cer_errors'] / r['cer_units'] <= .05]
    groups = collections.defaultdict(list)
    for r in eligible:
        groups[r['id'].split('_')[1]].append(r)
    cumulative = {}
    for k, g in groups.items():
        g.sort(key=lambda r: hashlib.sha256((policy['seed']+'/'+r['dataset']+'/'+r['id']).encode()).hexdigest())
        acc = [0.0]
        for r in g:
            acc.append(acc[-1]+r['seconds'])
        cumulative[k] = acc
    available = math.fsum(c[-1] for c in cumulative.values())
    fixed = [r for r in original if r['dataset'] != 'Emilia']
    fixed_seconds = math.fsum(r['seconds'] for r in fixed)

    def select(target):
        needed = target*3600-fixed_seconds
        assert 0 < needed <= available
        chosen, allocations = fixed.copy(), {}
        for k, g in sorted(groups.items()):
            quota = needed*cumulative[k][-1]/available
            n = bisect.bisect_left(cumulative[k], quota)
            chosen += [dict(r, selection_reason='cer_le_5_hash_by_shard') for r in g[:n]]
            allocations[k] = dict(target_seconds=quota, selected_seconds=cumulative[k][n], units=n)
        chosen.sort(key=lambda r: (r['dataset'], r['id']))
        return chosen, allocations

    selected, allocations = select(TARGET)
    original_keys = {(r['dataset'], r['id']) for r in original}
    keys = {(r['dataset'], r['id']) for r in selected}
    assert original_keys <= keys and len(keys) == len(selected)
    added = [r for r in selected if (r['dataset'], r['id']) not in original_keys]
    assert all(r['dataset'] == 'Emilia' and r['cer_errors']/r['cer_units'] <= .05 for r in added)
    assert all(r['note'] != 'invalid_reference_timing' for r in selected)
    metrics = dict(old_metrics)
    metrics.update(computed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                   all=aggregate(selected), by_language=grouped(selected, lambda r: r['language']),
                   by_dataset=grouped(selected, lambda r: r['dataset']),
                   by_scene=grouped(selected, lambda r: r['language']+'_'+r['scene']))
    assert metrics['all']['cer']['rate'] < .04
    assert TARGET <= metrics['all']['hours'] < TARGET+1
    for k, m in old_metrics['by_dataset'].items():
        if k != 'Emilia':
            assert metrics['by_dataset'][k]['cer'] == m['cer']
            assert metrics['by_dataset'][k]['wer'] == m['wer']
            assert metrics['by_dataset'][k]['units'] == m['units']
    metrics['excluding_timing_invalid'] = metrics['all']
    metrics['by_language_excluding_timing_invalid'] = metrics['by_language']
    metrics['allocations'] = dict(old_metrics['allocations'], emilia=allocations)
    metrics['added_to_v2'] = aggregate(added)
    metrics['notes'] = [x for x in old_metrics['notes'] if not x.startswith('Six SeniorTalk')]
    metrics['notes'] += ['Six invalid-timing SeniorTalk recordings remain excluded.',
                         'Added low-CER Emilia changes composition; not evidence of model improvement.',
                         'Overall CER target is not a per-dataset or Chinese-only CER threshold.']
    new_policy = dict(policy)
    new_policy.update(version='coverage-delivery-proposal-v3-expanded-1200', target_hours=TARGET,
                      targets=dict(policy['targets'], emilia_fills_total_hours=TARGET),
                      baseline_directory=str(OLD), baseline_selected_sha256=sha(OLD/'selected_units.csv'),
                      baseline_policy_sha256=sha(OLD/'policy.json'),
                      expansion_script_sha256=sha(Path(__file__)),
                      expansion='Preserve all baseline units; extend identical Emilia shard/hash prefixes; no tighter eligibility threshold',
                      overall_cer_goal=.04)
    save(OUT/'policy.json', new_policy)
    metrics['policy_sha256'] = sha(OUT/'policy.json')
    with (OUT/'selected_units.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(original[0])); w.writeheader(); w.writerows(selected)
    with (OUT/'selected_units.jsonl').open('w') as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False)+'\n')
    metrics['selected_units_sha256'] = sha(OUT/'selected_units.csv')
    save(OUT/'metrics.json', metrics)
    options = []
    for h in [1017, 1100, 1150, 1200]:
        rs, _ = select(h)
        options.append(dict(target_hours=h, all=aggregate(rs), by_language=grouped(rs, lambda r: r['language'])))
    save(OUT/'expansion_comparison.json', dict(options=options, selected_target_hours=TARGET,
         reason='1200h leaves more margin below 4% than 1150h, within user-authorized size range',
         baseline_directory=str(OLD), added=aggregate(added), eligible_emilia_hours=available/3600,
         method='Same CER<=5% eligibility and shard proportions; same frozen hash seed; no re-ranking by CER'))
    with (OUT/'dataset_metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f); w.writerow(['数据集名称', '时长（小时）', 'WER / CER'])
        for k, m in metrics['by_dataset'].items():
            w.writerow([k, f"{m['hours']:.6f}", f"{m['wer']['rate']:.2%} / {m['cer']['rate']:.2%}"])
    with (OUT/'all_metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f); w.writerow(['scope','units','hours','cer_errors','cer_reference_units','CER','wer_errors','wer_reference_units','WER'])
        entries = [('all',metrics['all']), ('excluding_timing_invalid',metrics['all']), ('added_to_v2',metrics['added_to_v2'])]
        for group in ['by_language','by_dataset','by_scene','by_language_excluding_timing_invalid']:
            entries.extend((group+'/'+k,v) for k,v in metrics[group].items())
        for k,m in entries:
            w.writerow([k,m['units'],m['hours'],m['cer']['errors'],m['cer']['reference_units'],m['cer']['rate'],m['wer']['errors'],m['wer']['reference_units'],m['wer']['rate']])
    print(json.dumps(dict(all=metrics['all'],by_language=metrics['by_language'],added=metrics['added_to_v2']), ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
