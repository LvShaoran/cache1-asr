"""Derive auditable development inputs without rewriting acquisition evidence.

Updated 2026-11-01. Run only through launch_remaining.py.
"""
import collections
import hashlib
import json
from pathlib import Path
import re

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/remaining_processing'
SOURCES = ('magicdata_ramc', 'childmandarin', 'aishell4', 'japanese_duplex', 'zeroth', 'mls_french')
NAMES = dict(zip(SOURCES, ('MagicData-RAMC', 'ChildMandarin', 'AISHELL-4',
                         'MagicData Japanese Duplex', 'Zeroth-Korean', 'MLS French')))
IDS = dict(zip(SOURCES, ('zh04', 'zh05', 'zh07', 'ja02', 'ko01', 'fr01')))
LANGUAGES = dict(zip(SOURCES, ('zh', 'zh', 'zh', 'ja', 'ko', 'fr')))
LONG = {'magicdata_ramc', 'aishell4', 'japanese_duplex'}
MARKERS = re.compile(r'\[[^\]]*\]|<[^>]*>')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{path}:{number}: {exc}') from exc
                yield number, row


def mapped(path):
    value = str(path)
    if value.startswith('/data/user/lsr/'):
        value = str(ROOT / value[len('/data/user/lsr/'):])
    result = Path(value).resolve()
    if not result.is_relative_to(ROOT):
        raise ValueError(f'Project input outside project root: {result}')
    if not result.is_file():
        raise FileNotFoundError(result)
    return result


def freeze_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    freeze_text(path, text)


def freeze_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f'Frozen derived input differs: {path}; inspect before running')
    else:
        with path.open('x') as stream:
            stream.write(text)


def lexical(text):
    return re.sub(r'\s+', ' ', MARKERS.sub(' ', text)).strip()


def textgrid(path):
    """Long Praat TextGrid, including doubled quotes and multiline strings."""
    text = path.read_text(encoding='utf-8-sig')
    tiers = list(re.finditer(r'^\s*item \[(\d+)\]:', text, re.M))
    if not tiers:
        raise ValueError(f'{path}: unsupported TextGrid; original left intact')
    for i, tier in enumerate(tiers):
        body = text[tier.end():tiers[i + 1].start() if i + 1 < len(tiers) else len(text)]
        name = re.search(r'\bname\s*=\s*"((?:[^"]|"")*)"', body)
        if not name or 'IntervalTier' not in body:
            raise ValueError(f'{path}: tier {tier[1]} unsupported')
        pattern = (r'intervals \[(\d+)\]:\s*xmin\s*=\s*([\d.]+)\s*'
                   r'xmax\s*=\s*([\d.]+)\s*text\s*=\s*"((?:[^"]|"")*)"')
        found = list(re.finditer(pattern, body, re.S))
        declared = re.search(r'intervals:\s*size\s*=\s*(\d+)', body)
        if not declared or len(found) != int(declared[1]):
            raise ValueError(f'{path}: tier {tier[1]} interval count mismatch')
        for match in found:
            offset = tier.end() + match.start()
            yield dict(annotation_line=text.count('\n', 0, offset) + 1,
                       annotation_index=int(match[1]), speaker_id=name[1].replace('""', '"'),
                       start_seconds=float(match[2]), end_seconds=float(match[3]),
                       reference_original=match[4].replace('""', '"'))


def prepare():
    recordings, segments, input_files = [], [], set()
    partitions, source_info = {}, {}
    review_index = {}
    # The AISHELL-4 reviewed export is a clip-level record and intentionally
    # has no source offsets.  Keep it in the baseline, but do not invent a
    # TextGrid mapping.  Japanese rows retain source filename and line.
    for ds, pilot in [('aishell4', 'pilot_20261030'), ('japanese_duplex', 'pilot_20261029')]:
        reg = ROOT / 'data_registry' / ds / pilot
        manifest = reg / ('reviewed_manifest.jsonl' if ds == 'aishell4' else 'manifest.jsonl')
        input_files.add(manifest)
        if ds == 'japanese_duplex':
            for _, row in read_rows(manifest):
                key = (row['source_wav'], row['line'])
                review_index[(ds, key)] = dict(evidence_path=str(manifest), source_record=row)

    def recording(ds, row, path, line, rid, sid, digest):
        audio = mapped(row['audio_path'])
        rec = dict(dataset=ds, recording_id=rid, session_id=sid, audio_path=str(audio),
                   audio_sha256=digest, frames=row['frames'], sample_rate=row['sample_rate'],
                   channels=row['channels'], duration_seconds=row['duration_seconds'],
                   collection_role='development', official_split=row.get('source_split', row.get('split', row.get('official_split', 'unknown'))),
                   source_manifest_path=str(path), source_manifest_line=line, source_record=row)
        assert rec['sample_rate'] == 16000 and rec['frames'] > 0
        recordings.append(rec)
        return rec

    def segment(rec, data):
        row = dict(data, dataset=rec['dataset'], recording_id=rec['recording_id'],
                   session_id=rec['session_id'], collection_role='development',
                   language=LANGUAGES[rec['dataset']], official_split=rec['official_split'])
        a, b = row['start_seconds'], row['end_seconds']
        if not 0 <= a < b <= rec['duration_seconds'] + 1 / 16000:
            raise ValueError(f'Invalid annotation bounds: {row["sample_id"]}: {a}, {b}')
        row['start_sample'] = round(a * 16000)
        row['end_sample'] = min(round(b * 16000), rec['frames'])
        assert row['end_sample'] > row['start_sample']
        row['duration_seconds'] = (row['end_sample'] - row['start_sample']) / 16000
        row['markers'] = MARKERS.findall(row['reference_original'])
        row['reference_lexical'] = lexical(row['reference_original'])
        row['reference_applicability'] = 'lexical' if row['reference_lexical'] else 'event_only'
        row['redacted'] = '[PII]' in row['markers']
        row['other_speaker_overlap_seconds'] = 0.0
        segments.append(row)

    for ds in SOURCES:
        reg = ROOT / 'data_registry' / ds
        if ds == 'childmandarin':
            reg /= 'candidates_20261029'
            path = reg / 'candidate_manifest.jsonl'
            input_files.add(path)
            all_rows = list(read_rows(path))
            assert {r['pool'] for _, r in all_rows} <= {'development_candidate', 'audit_holdout_candidate'}
            dev = [(n, r) for n, r in all_rows if r['pool'] == 'development_candidate']
            held = [r for _, r in all_rows if r['pool'] == 'audit_holdout_candidate']
            assert not {r['speaker_id'] for _, r in dev} & {r['speaker_id'] for r in held}
            partitions[ds] = dict(development=len(dev), sealed=len(held), isolation='speaker',
                                  sealed_hours=sum(r['duration_seconds'] for r in held) / 3600)
        elif ds == 'japanese_duplex':
            reg /= 'candidates_20261029'
            session_path, path = reg / 'session_manifest.jsonl', reg / 'track_manifest.jsonl'
            ann_path = reg / 'annotation_manifest.jsonl'
            input_files.update([session_path, path, ann_path])
            sessions = [r for _, r in read_rows(session_path)]
            tracks = list(read_rows(path))
            # The already exposed pilot session is never made into a new holdout.
            pilot_sessions = {'A0141_S0002_0'}
            eligible = [s for s in sessions if s['session_id'] not in pilot_sessions]
            hold = min(eligible, key=lambda s: hashlib.sha256(
                ('remaining-candidates-v1:ja-session:' + s['session_id']).encode()).hexdigest())
            hold_id = hold['session_id']
            held_speakers = set(hold['speaker_ids'])
            dev_sessions = [s for s in sessions if s['session_id'] != hold_id]
            assert not held_speakers & {p for s in dev_sessions for p in s['speaker_ids']}
            dev = [(n, r) for n, r in tracks if r['session_id'] != hold_id]
            partitions[ds] = dict(development_sessions=[s['session_id'] for s in dev_sessions],
                                  sealed_sessions=[hold_id], isolation='session_and_speaker',
                                  rule='SHA256 fixed seed on session ID before new inference; prior pilot pinned to development',
                                  official_split='unknown', sealed_hours=hold['duration_seconds'] / 3600,
                                  note='One complete session minimum; 20% of only five sessions, not a 5% exact cut')
            annotations = collections.defaultdict(list)
            for number, r in read_rows(ann_path):
                annotations[Path(r['source_wav']).stem].append((number, r))
        else:
            reg /= 'candidates'
            path, hold_path = reg / 'manifest.development.jsonl', reg / 'manifest.sealed_holdout.jsonl'
            input_files.update([path, hold_path])
            dev = list(read_rows(path))
            held = [r for _, r in read_rows(hold_path)]
            assert all(r['collection_role'] == 'development' for _, r in dev)
            fields = ['group_id'] if ds == 'aishell4' else ['speaker_id']
            if ds == 'mls_french':
                fields += ['group_id', 'book_id']
            if ds == 'magicdata_ramc':
                assert not {s for _, r in dev for s in r['speaker_ids']} & {s for r in held for s in r['speaker_ids']}
                fields = ['session_id', 'group_id']
            for field in fields:
                assert not {r[field] for _, r in dev} & {r[field] for r in held}
            partitions[ds] = dict(development=len(dev), sealed=len(held), isolation=fields,
                                  sealed_hours=sum(r['duration_seconds'] for r in held) / 3600)
        for n, raw in dev:
            r = dict(raw)
            rid = (r['session_id'] if ds == 'magicdata_ramc' else r['meeting_id'] if ds == 'aishell4'
                   else Path(r['audio_path']).stem if ds == 'japanese_duplex' else r.get('sample_id', r.get('id')))
            session = r.get('session_id', r.get('meeting_id'))
            if ds == 'japanese_duplex':
                r['audio_sha256'] = r['sha256']
            rec = recording(ds, r, path, n, rid, session, r['audio_sha256'])
            if ds in ('magicdata_ramc', 'aishell4', 'japanese_duplex'):
                annot = mapped(r.get('transcript_path', r.get('textgrid_path', r.get('annotation_path'))))
                input_files.add(annot)
                expected = r.get('transcript_sha256', r.get('txt_sha256', r.get('sha256')))
                assert sha(annot) == expected, f'Annotation hash changed: {annot}'
                rec.update(annotation_path=str(annot), annotation_sha256=expected)
                if ds == 'magicdata_ramc':
                    count = 0
                    for line, value in enumerate(annot.read_text(encoding='utf-8-sig').splitlines(), 1):
                        m = re.fullmatch(r'\[([\d.]+),\s*([\d.]+)\]\t([^\t]+)\t([^\t]+)\t(.*)', value)
                        if not m:
                            raise ValueError(f'{annot}:{line}: unparsed annotation; original preserved')
                        a, b, sp, gender, text = m.groups()
                        segment(rec, dict(sample_id=f'{rid}_line{line:05d}', speaker_id=sp,
                                          gender=gender, start_seconds=float(a), end_seconds=float(b),
                                          reference_original=text, annotation_line=line))
                        count += 1
                    assert count == r['annotation_segments']
                elif ds == 'aishell4':
                    count, blank = 0, 0
                    for v in textgrid(annot):
                        count += 1
                        if not v['reference_original'].strip():
                            blank += 1
                            continue
                        v['sample_id'] = f'{rid}_{v["speaker_id"]}_{v["annotation_index"]:05d}'
                        key = (rid, v['speaker_id'], round(v['start_seconds'] * 16000), round(v['end_seconds'] * 16000))
                        if (ds, key) in review_index:
                            v['prior_pilot_evidence'] = review_index[(ds, key)]
                        segment(rec, v)
                    assert count == r['annotation_intervals']
                    rec.update(empty_annotation_intervals=blank, original_channels_preserved=8, processing_channel=0)
                else:
                    for line, v in annotations[rid]:
                        item = dict(v, sample_id=f'{rid}_line{v["line"]:05d}',
                                    reference_original=v['reference'], speaker_id=v['annotation_speaker_id'],
                                    annotation_manifest_path=str(ann_path), annotation_manifest_line=line)
                        key = (Path(v['source_wav']).name, v['line'])
                        if (ds, key) in review_index:
                            item['prior_pilot_evidence'] = review_index[(ds, key)]
                        segment(rec, item)
            else:
                segment(rec, dict(sample_id=rid, speaker_id=r['speaker_id'], start_seconds=0.0,
                                  end_seconds=rec['duration_seconds'], reference_original=r['reference_original'],
                                  reviewed_text=r.get('reference_reviewed', r.get('reviewed_text')),
                                  metadata_conflicts=r.get('metadata_conflicts', [])))
        for extra in reg.glob('*.json*'):
            # Hash frozen acquisition/partition inputs, not mutable download status.
            if 'frozen' in extra.name or extra.name in ('protocol.json', 'selection.jsonl'):
                input_files.add(extra)
        pilot_dirs = list((ROOT / 'data_registry' / ds).glob('pilot_*'))
        for pilot in pilot_dirs:
            for p in pilot.glob('*review*.json*'):
                input_files.add(p)
        dsrecs = [r for r in recordings if r['dataset'] == ds]
        dssegs = [r for r in segments if r['dataset'] == ds]
        # Multi-track recording durations are not independently credited.
        hours = sum(r['duration_seconds'] for r in dsrecs) / 3600
        if ds == 'japanese_duplex':
            hours = sum(s['duration_seconds'] for s in dev_sessions) / 3600
        source_info[ds] = dict(recordings=len(dsrecs), segments=len(dssegs), development_session_hours=hours,
                               inference_segment_hours=sum(r['duration_seconds'] for r in dssegs) / 3600,
                               event_only_segments=sum(r['reference_applicability'] == 'event_only' for r in dssegs),
                               sealed_hours=partitions[ds]['sealed_hours'])

    # Use source intervals to retain cross-speaker overlap, not diarization guesses.
    groups = collections.defaultdict(list)
    for r in segments:
        if r['dataset'] in LONG:
            groups[(r['dataset'], r['session_id'])].append(r)
    for group in groups.values():
        active = []
        for r in sorted(group, key=lambda x: (x['start_seconds'], x['sample_id'])):
            active = [p for p in active if p['end_seconds'] > r['start_seconds']]
            for p in active:
                if p['speaker_id'] != r['speaker_id'] and p['reference_lexical'] and r['reference_lexical']:
                    overlap = max(0, min(p['end_seconds'], r['end_seconds']) - max(p['start_seconds'], r['start_seconds']))
                    # Pairwise sum can exceed a clip with >2 speakers; flags only, never hours.
                    p['other_speaker_overlap_seconds'] += overlap
                    r['other_speaker_overlap_seconds'] += overlap
            active.append(r)
    for ds in SOURCES:
        ids = [r['sample_id'] for r in segments if r['dataset'] == ds]
        assert len(ids) == len(set(ids)), ds
    OUT.mkdir(parents=True, exist_ok=True)
    freeze_json(OUT / 'partition.json', partitions)
    for name, values in [('recordings.jsonl', recordings), ('segments.jsonl', segments)]:
        freeze_text(OUT / name, ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in values))
    baseline = {str(p): sha(p) for p in sorted(input_files)}
    freeze_json(OUT / 'input_baseline.json', baseline)
    freeze_json(OUT / 'inventory.json', source_info)
    return recordings, segments, source_info
