#!/usr/bin/env python3
"""Convert frozen benchmark metadata to the dataset schema without inference.

The frozen package is never overwritten. Benchmark-only diagnostics are kept in
a record_id-linked sidecar; no network or audio conversion is performed.
"""
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow/evidence/capacity/hf_delivery')
SOURCE = ROOT / 'packages/benchmark'
OUTPUT = ROOT / 'benchmark_unified'
METRIC_FIELDS = ('substitutions', 'deletions', 'insertions', 'errors', 'reference_units')
CORE_FIELDS = {'schema_version', 'record_id', 'unit_id', 'dataset', 'language',
               'audio', 'config_id', 'preprocessing', 'time_base', 'segments',
               'references', 'scoring_blocks'}
DIALOGUE = {'magicdata_ramc', 'seniortalk_test'}
MEETING = {'aishell4', 'alimeeting_near', 'ami_official_test'}


def rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                            allow_nan=False) + '\n')


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n')


def scene(dataset):
    return 'dialogue' if dataset in DIALOGUE else 'meeting' if dataset in MEETING else 'single'


def interval(item):
    start, end = item['start_sample'], item['end_sample']
    return dict(start_sample=start, end_sample=end,
                start_seconds=start / 16000, end_seconds=end / 16000)


def convert(old):
    assert old['schema_version'] == 'benchmark-audio-text-v1'
    a = old['audio']
    assert a['sample_rate'] == old['preprocessing']['normalized_sample_rate'] == 16000
    # Frozen normalizer code uses FFmpeg -ac 1, not an arbitrary mean operation.
    operation = old['preprocessing']['channel_operation']
    assert operation in {'mono', 'mean_downmix'}
    if operation == 'mono':
        assert a['channels'] == 1
    else:
        assert old['dataset'] == 'seniortalk_test' and a['channels'] == 2
    prep = dict(channel_operation='ffmpeg_downmix' if operation == 'mean_downmix' else 'mono',
                channel_index=None, source_start_sample=0, source_end_sample=a['frames'],
                source_sample_rate=a['sample_rate'], normalized_sample_rate=16000,
                normalized_frames=a['frames'],
                normalized_wav_sha256=old['preprocessing']['normalized_wav_sha256'],
                operation_order=['select_channel_or_downmix', 'source_crop',
                                 'normalize_16k_pcm16', 'segment_crop'])
    new = dict(schema_version='source-asr-reference-v1', record_id=old['record_id'],
               unit_id=old['unit_id'], dataset=old['dataset'], language=old['language'],
               scene=scene(old['dataset']), audio=a, preprocessing=prep,
               time_base={'samples': 'normalized_input_16k', 'seconds': 'source_audio',
                          'interval': 'half_open'},
               config_id=old['config_id'], reference_origin='upstream_reference',
               segments=[], references=[], scoring_blocks=[])
    detail = dict(schema_version='benchmark-details-v1', record_id=old['record_id'],
                  original_schema_version=old['schema_version'],
                  original_preprocessing=old['preprocessing'], original_time_base=old['time_base'],
                  **{k: v for k, v in old.items() if k not in CORE_FIELDS},
                  segment_history=[], reference_metadata=[], block_diagnostics=[])
    for s in old['segments']:
        status = ('needs_review' if s.get('selected_flagged') else
                  'empty_transcript' if not s['transcript'].strip() else 'not_human_verified')
        new['segments'].append(dict(segment_id=s['id'], **interval(s),
                                    transcript=s['transcript'], retry_triggered=s['retry_triggered'],
                                    text_status=status))
        detail['segment_history'].append(dict(segment_id=s['id'], **{
            k: v for k, v in s.items()
            if k not in {'id', 'start_sample', 'end_sample', 'transcript', 'retry_triggered'}}))
    for r in old['references']:
        entry = dict(reference_id=r['id'], **interval(r), text=r['text'])
        if 'start_seconds' in r:
            entry.update(reference_input_start_seconds=r['start_seconds'],
                         reference_input_end_seconds=r['end_seconds'])
        new['references'].append(entry)
        detail['reference_metadata'].append(dict(reference_id=r['id'], **{
            k: v for k, v in r.items() if k not in {'id', 'start_sample', 'end_sample', 'text'}}))
    ss = {s['id']: s for s in old['segments']}
    rr = {r['id']: r for r in old['references']}
    for b in old['scoring_blocks']:
        assert b['transcript'] == ' '.join(ss[k]['transcript'] for k in b['segment_ids'])
        assert b['text'] == ' '.join(rr[k]['text'] for k in b['reference_ids'])
        counts = {m: {k: b['scores']['normalized'][m][k] for k in METRIC_FIELDS}
                  for m in ['cer', 'wer']}
        new['scoring_blocks'].append(dict(block_id=b['id'], **interval(b),
            segment_ids=b['segment_ids'], reference_ids=b['reference_ids'], counts=counts,
            metric_scope='full_reference_including_no_asr_blocks'))
        detail['block_diagnostics'].append(dict(block_id=b['id'],
            score_variants={k: v for k, v in b['scores'].items() if k != 'normalized'},
            normalized_score_metadata={m: {k: v for k, v in values.items() if k not in METRIC_FIELDS}
                                       for m, values in b['scores']['normalized'].items()},
            **{k: v for k, v in b.items() if k not in {
                'id', 'start_sample', 'end_sample', 'segment_ids', 'reference_ids',
                'text', 'transcript', 'scores'}}))
    return new, detail


def reconstruct(new, detail):
    """Recover the complete original record, including all removed diagnostics."""
    reserved = {'schema_version', 'record_id', 'original_schema_version', 'original_preprocessing',
                'original_time_base', 'segment_history', 'reference_metadata', 'block_diagnostics'}
    old = {k: v for k, v in detail.items() if k not in reserved}
    old.update({k: new[k] for k in ['record_id', 'dataset', 'unit_id', 'language', 'audio', 'config_id']})
    old.update(schema_version=detail['original_schema_version'],
               preprocessing=detail['original_preprocessing'], time_base=detail['original_time_base'],
               segments=[], references=[], scoring_blocks=[])
    histories = {s['segment_id']: s for s in detail['segment_history']}
    for s in new['segments']:
        old['segments'].append(dict(id=s['segment_id'], start_sample=s['start_sample'],
            end_sample=s['end_sample'], transcript=s['transcript'], retry_triggered=s['retry_triggered'],
            **{k: v for k, v in histories[s['segment_id']].items() if k != 'segment_id'}))
    metadata = {r['reference_id']: r for r in detail['reference_metadata']}
    for r in new['references']:
        old['references'].append(dict(id=r['reference_id'], start_sample=r['start_sample'],
            end_sample=r['end_sample'], text=r['text'],
            **{k: v for k, v in metadata[r['reference_id']].items() if k != 'reference_id'}))
    ss = {s['segment_id']: s for s in new['segments']}
    rr = {r['reference_id']: r for r in new['references']}
    diagnostics = {b['block_id']: b for b in detail['block_diagnostics']}
    for b in new['scoring_blocks']:
        d = diagnostics[b['block_id']]
        scores = dict(d['score_variants'], normalized={
            m: dict(c, **d['normalized_score_metadata'][m]) for m, c in b['counts'].items()})
        old['scoring_blocks'].append(dict(id=b['block_id'], start_sample=b['start_sample'],
            end_sample=b['end_sample'], segment_ids=b['segment_ids'], reference_ids=b['reference_ids'],
            text=' '.join(rr[k]['text'] for k in b['reference_ids']),
            transcript=' '.join(ss[k]['transcript'] for k in b['segment_ids']), scores=scores,
            **{k: v for k, v in d.items() if k not in {
                'block_id', 'score_variants', 'normalized_score_metadata'}}))
    return old


def build():
    assert not OUTPUT.exists(), 'Existing unified export must be inspected before replacement'
    expected = {x['path']: x for x in json.loads((SOURCE / 'checksums.json').read_text())['files']}
    source_hashes = {}
    for name in ['asr.jsonl', 'units.jsonl', 'audio_manifest.jsonl', 'audio_archive_index.jsonl',
                 'archive_manifest.jsonl', 'processing_configs.json']:
        source_hashes[name] = sha(SOURCE / name)
        assert source_hashes[name] == expected[name]['sha256'], name
    # The metadata migration corrects an old label to the actual frozen FFmpeg implementation.
    norm = Path('/data/lsr/dataflow/DataFlow/dataflow/operators/core_speech/generate/audio_format_normalizer.py')
    norm_sha = sha(norm)
    assert norm_sha == 'c01d437cd461922475164ecd468a94254aaa23431bc27e2152de28e856bdd5a6'
    cfg = json.loads((SOURCE / 'processing_configs.json').read_text())
    for c in cfg.values():
        frozen = [v for k, v in c['code_sha256'].items() if k.endswith('audio_format_normalizer.py')]
        assert frozen == [norm_sha]
    OUTPUT.mkdir()
    (OUTPUT / 'asr.jsonl.partial').touch()
    units = {u['id']: u for u in rows(SOURCE / 'units.jsonl')}
    totals = defaultdict(Counter)
    stats = Counter()
    with (OUTPUT / 'asr.jsonl.partial').open('w') as main, \
         (OUTPUT / 'benchmark_details.jsonl.partial').open('w') as side:
        for original in rows(SOURCE / 'asr.jsonl'):
            new, detail = convert(original)
            assert reconstruct(new, detail) == original, original['record_id']
            assert units[new['unit_id']]['dataset'] == new['dataset']
            assert units[new['unit_id']]['language'] == new['language']
            for block in new['scoring_blocks']:
                for metric, c in block['counts'].items():
                    assert c['errors'] == sum(c[k] for k in ['substitutions', 'deletions', 'insertions'])
                    totals[new['unit_id']][metric + '_errors'] += c['errors']
                    totals[new['unit_id']][metric + '_units'] += c['reference_units']
            write(main, new)
            write(side, detail)
            stats.update(records=1, segments=len(new['segments']), references=len(new['references']),
                         blocks=len(new['scoring_blocks']), skipped_intervals=len(detail['skipped_intervals']))
            if stats['records'] % 5000 == 0:
                print(f"Converted {stats['records']} records", flush=True)
    with (OUTPUT / 'units.jsonl').open('w') as out:
        for uid, old in units.items():
            counts = {m + suffix: old['counts'][m][field] for m in ['cer', 'wer']
                      for suffix, field in [('_errors', 'errors'), ('_units', 'reference_units')]}
            assert dict(totals[uid]) == counts
            write(out, dict(unit_id=uid, dataset=old['dataset'], language=old['language'],
                            scene=scene(old['dataset']), selected_seconds=old['hours'] * 3600, counts=counts))
    for name in ['asr.jsonl', 'benchmark_details.jsonl']:
        (OUTPUT / (name + '.partial')).replace(OUTPUT / name)
    for name in ['audio_manifest.jsonl', 'audio_archive_index.jsonl', 'archive_manifest.jsonl']:
        shutil.copy2(SOURCE / name, OUTPUT / name)
    assert all(sha(SOURCE / name) == digest for name, digest in source_hashes.items())
    assert stats == Counter(records=19590, segments=27484, references=36628,
                            blocks=26775, skipped_intervals=14), stats
    report = dict(schema='benchmark-schema-migration-v1', status='converted_pending_independent_verification',
        updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), source=str(SOURCE), output=str(OUTPUT),
        source_hashes=source_hashes, stats=dict(stats), units=len(units),
        original_record_roundtrip_exact=True, frozen_inputs_unchanged=True,
        audio_rewritten=False, inference_run=False, remote_modified=False,
        normalization_note='Legacy mean_downmix label maps to frozen FFmpeg -ac 1 implementation.',
        diagnostic_note='Benchmark-only fields moved to benchmark_details.jsonl, keyed by record_id.')
    save(ROOT / 'benchmark_schema_migration.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    build()
