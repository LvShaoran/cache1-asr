#!/usr/bin/env python3
"""Independently audit the benchmark schema migration against frozen records."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from itertools import zip_longest
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow/evidence/capacity/hf_delivery')
OLD = ROOT / 'packages/benchmark'
NEW = ROOT / 'benchmark_unified'


def rows(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def verify():
    prototype = next(rows(ROOT / 'packages/private/asr.jsonl'))
    unit_prototype = next(rows(ROOT / 'packages/private/units.jsonl'))
    old_units = {u['id']: u for u in rows(OLD / 'units.jsonl')}
    new_units = {u['unit_id']: u for u in rows(NEW / 'units.jsonl')}
    assert set(old_units) == set(new_units) and len(new_units) == 1495
    audio = {a['audio_id']: a for a in rows(NEW / 'audio_manifest.jsonl')}
    index = {a['audio_id']: a for a in rows(NEW / 'audio_archive_index.jsonl')}
    assert len(audio) == len(index) == 19590
    archives = {a['archive']: a for a in rows(NEW / 'archive_manifest.jsonl')}
    record_ids, audio_ids = set(), set()
    unit_recordings = defaultdict(set)
    unit_counts = defaultdict(Counter)
    language_counts = defaultdict(Counter)
    dataset_counts = defaultdict(Counter)
    stats = Counter()
    records = {}
    for old, new, detail in zip_longest(rows(OLD / 'asr.jsonl'), rows(NEW / 'asr.jsonl'),
                                       rows(NEW / 'benchmark_details.jsonl')):
        assert old is not None and new is not None and detail is not None
        assert set(new) == set(prototype)
        assert new['schema_version'] == prototype['schema_version']
        for key in ['record_id', 'unit_id', 'dataset', 'language', 'audio', 'config_id']:
            assert new[key] == old[key]
        rid = new['record_id']
        assert rid == detail['record_id'] and rid not in record_ids
        record_ids.add(rid)
        a, p = new['audio'], new['preprocessing']
        aid = a['audio_id']
        audio_ids.add(aid)
        assert a == audio[aid] and set(a) == set(prototype['audio'])
        assert a['path'] == index[aid]['member_path']
        assert index[aid]['archive'] in archives
        assert set(p) == set(prototype['preprocessing'])
        assert p['source_start_sample'] == 0 and p['source_end_sample'] == a['frames']
        assert p['normalized_frames'] == a['frames']
        assert p['source_sample_rate'] == p['normalized_sample_rate'] == a['sample_rate'] == 16000
        assert p['channel_index'] is None
        assert p['operation_order'] == prototype['preprocessing']['operation_order']
        assert p['normalized_wav_sha256'] == old['preprocessing']['normalized_wav_sha256']
        assert p['channel_operation'] == ('mono' if a['channels'] == 1 else 'ffmpeg_downmix')
        if a['channels'] != 1:
            assert a['channels'] == 2 and new['dataset'] == 'seniortalk_test'
        assert new['time_base'] == prototype['time_base']
        assert new['reference_origin'] == 'upstream_reference'
        assert new['scene'] == new_units[new['unit_id']]['scene']
        for key in ['target_scopes_samples', 'asr_scopes_samples', 'skipped_intervals',
                    'counts', 'recording_id', 'session_id', 'official_split', 'strategy', 'source_result_sha256']:
            assert detail[key] == old[key]
        row_counts = Counter()
        ids = {}
        for group, id_field in [('segments', 'segment_id'), ('references', 'reference_id'),
                                ('scoring_blocks', 'block_id')]:
            assert len(new[group]) == len(old[group])
            ids[group] = {x[id_field] for x in new[group]}
            assert len(ids[group]) == len(new[group])
            for before, after in zip(old[group], new[group]):
                assert after[id_field] == before['id']
                assert after['start_sample'] == before['start_sample']
                assert after['end_sample'] == before['end_sample']
                assert 0 <= after['start_sample'] <= after['end_sample'] <= a['frames']
                for boundary in ['start', 'end']:
                    assert after[boundary + '_seconds'] == after[boundary + '_sample'] / 16000
                if group == 'segments':
                    assert set(after) == set(prototype[group][0])
                    assert after['transcript'] == before['transcript']
                    assert after['retry_triggered'] == before['retry_triggered']
                    expected_status = ('needs_review' if before.get('selected_flagged') else
                                       'empty_transcript' if not before['transcript'].strip()
                                       else 'not_human_verified')
                    assert after['text_status'] == expected_status
                elif group == 'references':
                    assert set(after) == set(prototype[group][0])
                    assert after['text'] == before['text']
                    for boundary in ['start', 'end']:
                        assert after['reference_input_' + boundary + '_seconds'] == before[boundary + '_seconds']
                else:
                    assert set(after) == set(prototype[group][0])
                    assert after['metric_scope'] == prototype[group][0]['metric_scope']
                    for field, target in [('segment_ids', 'segments'), ('reference_ids', 'references')]:
                        assert after[field] == before[field] and set(after[field]) <= ids[target]
                    assert set(after['counts']) == {'cer', 'wer'}
                    for metric, counts in after['counts'].items():
                        assert set(counts) == set(prototype[group][0]['counts'][metric])
                        assert all(type(v) is int and v >= 0 for v in counts.values())
                        assert all(v == before['scores']['normalized'][metric][k] for k, v in counts.items())
                        assert counts['errors'] == sum(counts[k] for k in ['substitutions', 'deletions', 'insertions'])
                        row_counts[metric + '_errors'] += counts['errors']
                        row_counts[metric + '_units'] += counts['reference_units']
        for metric in ['cer', 'wer']:
            assert row_counts[metric + '_errors'] == old['counts'][metric]['errors']
            assert row_counts[metric + '_units'] == old['counts'][metric]['reference_units']
        unit_counts[new['unit_id']].update(row_counts)
        language_counts[new['language']].update(row_counts)
        dataset_counts[new['dataset']].update(row_counts)
        unit_recordings[new['unit_id']].add(old['recording_id'])
        records[rid] = (aid, new['unit_id'])
        stats.update(records=1, segments=len(new['segments']), references=len(new['references']),
                     scoring_blocks=len(new['scoring_blocks']), skipped_intervals=len(detail['skipped_intervals']))
    assert audio_ids == set(audio) == set(index)
    assert set(unit_counts) == set(new_units)
    for uid, new in new_units.items():
        old = old_units[uid]
        assert set(new) == set(unit_prototype)
        assert new['dataset'] == old['dataset'] and new['language'] == old['language']
        expected_scene = ('single' if old['scene'] == 'single' else
                          'dialogue' if old['dataset'] in {'magicdata_ramc', 'seniortalk_test'}
                          else 'meeting')
        assert new['scene'] == expected_scene
        assert new['selected_seconds'] == old['hours'] * 3600
        assert new['counts'] == unit_counts[uid]
        assert set(old['recording_ids']) == unit_recordings[uid]
    assert math.isclose(sum(u['selected_seconds'] for u in new_units.values()) / 3600,
                        44.92236029513897, abs_tol=1e-10)
    assert (language_counts['zh']['cer_errors'], language_counts['zh']['cer_units']) == (15927, 419154)
    assert (language_counts['en']['wer_errors'], language_counts['en']['wer_units']) == (4186, 111499)
    totals = sum(language_counts.values(), Counter())
    assert totals == Counter(cer_errors=22997, cer_units=896950, wer_errors=20194, wer_units=372595)
    with (ROOT / 'benchmark_metadata/recordings.csv').open() as stream:
        csv_records = list(csv.DictReader(stream))
    assert len(csv_records) == len(records)
    for row in csv_records:
        assert records[row['record_id']] == (row['audio_id'], row['unit_id'])
    checks = json.loads((OLD / 'checksums.json').read_text())['files']
    for entry in checks:
        if entry['path'].startswith('audio_archives/'):
            arc = archives[entry['path']]
            assert arc['archive_sha256'] == entry['sha256'] and arc['archive_bytes'] == entry['bytes']
        else:
            assert sha(OLD / entry['path']) == entry['sha256']
    for name in ['audio_manifest.jsonl', 'audio_archive_index.jsonl', 'archive_manifest.jsonl']:
        assert sha(NEW / name) == sha(OLD / name)
    report_path = ROOT / 'benchmark_schema_migration.json'
    report = json.loads(report_path.read_text())
    report['independent_verification'] = dict(passed=True, stats=dict(stats), units=len(new_units),
        language_counts=dict(language_counts), dataset_counts=dict(dataset_counts), totals=dict(totals),
        selected_hours=sum(u['selected_seconds'] for u in new_units.values()) / 3600,
        existing_composition_csv_compatible=True, audio_indexes_unchanged=True,
        frozen_metadata_unchanged=True, audio_archives_rehashed=False)
    report['updated_at'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report['independent_verification'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    verify()
