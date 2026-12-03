"""Adapt the published benchmark to/from SpeechBenchmarkPipeline JSONL.

No model calls. Input uses references, never historical predictions. Output is a
comparison artifact: record_id is the historical join key, not a new release ID.
See README.md beside this file for commands and scope limitations.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path


SCHEMA = 'source-asr-reference-v1'
# These are benchmark task policies, not ASR/SED model configuration.
POLICIES = {
    **{name: ('full_audio', 'preserve') for name in (
        'aishell1', 'childmandarin_test', 'kespeech_mandarin', 'kespeech_dialect',
        'librispeech_test-clean', 'librispeech_test-other')},
    **{name: ('full_audio', 'pauses') for name in (
        'aishell4', 'magicdata_ramc', 'seniortalk_test')},
    **{name: ('target', 'pauses') for name in ('alimeeting_near', 'ami_official_test')},
}
COUNT_KEYS = ('substitutions', 'deletions', 'insertions', 'errors', 'reference_units')


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f'{path}:{number}: expected an object')
                yield row


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path, rows):
    # Validate/serialize before creating anything; refuse to replace prior input/results.
    content = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(content)


def indexed(rows, key):
    result = {}
    for row in rows:
        value = row[key]
        if value in result:
            raise ValueError(f'Duplicate {key}: {value}')
        result[value] = row
    return result


def validate_release(record):
    if record.get('schema_version') != SCHEMA:
        raise ValueError(f'Expected {SCHEMA}')
    a, p = record['audio'], record['preprocessing']
    if p['source_start_sample'] != 0 or p['source_end_sample'] != a['frames']:
        raise ValueError('This benchmark adapter requires full source files; cropped dataset deliveries need a crop adapter')
    if p['normalized_sample_rate'] != 16000 or p['source_sample_rate'] != a['sample_rate']:
        raise ValueError('Unsupported sample-rate metadata')
    relative = Path(a['path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('audio.path must stay within the extracted audio root')


def input_record(record, audio_path, split='test', detail=None):
    validate_release(record)
    dataset = record['dataset']
    if dataset not in POLICIES:
        raise ValueError(f'No benchmark policy for {dataset}; do not guess a dataset policy')
    scope, segmentation = POLICIES[dataset]
    audio, prep = record['audio'], record['preprocessing']
    operation, channel = prep['channel_operation'], prep.get('channel_index')
    if operation == 'mono' and audio['channels'] == 1:
        policy = dict(mode='select', indices=[0])
    elif operation == 'select_channel' and type(channel) is int and 0 <= channel < audio['channels']:
        policy = dict(mode='select', indices=[channel])
    elif operation == 'ffmpeg_downmix':
        policy = dict(mode='mix', indices=None)
    else:
        raise ValueError(f'Invalid channel metadata: {operation}/{channel}')
    refs = []
    for ref in record['references']:
        a, b = ref['start_sample'], ref['end_sample']
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= prep['normalized_frames']:
            raise ValueError('Invalid normalized reference boundaries')
        if not isinstance(ref['text'], str):
            raise ValueError('Reference text must be a string; empty text is allowed')
        refs.append(dict(reference_id=ref['reference_id'], start_seconds=a / 16000,
                         end_seconds=b / 16000, text=ref['text']))
    indexed(refs, 'reference_id')
    row = dict(dataset=dataset, recording_id=record['record_id'],
        delivery_record_id=record['record_id'], delivery_config_id=record['config_id'],
        unit_id=record['unit_id'], language=record['language'], split=split,
        audio_path=str(Path(audio_path).resolve()), channel_config=policy,
        recognition_scope=dict(mode=scope), segmentation=segmentation,
        evaluation='reference', references=refs, scene=record.get('scene'),
        reference_origin=record.get('reference_origin'))
    if detail:
        row.update(session_id=detail.get('session_id'), official_split=detail.get('official_split'))
    return dict(source_record=row)


def build_input(args):
    root = args.audio_root.resolve()
    details = indexed(read_jsonl(args.details), 'record_id') if args.details else {}
    records = indexed((r for r in read_jsonl(args.asr) if r['dataset'] == args.dataset), 'record_id')
    requested = set(args.record_id or [])
    if requested - records.keys():
        raise ValueError('Requested record_id not found in the selected dataset')
    rows, missing, verified = [], 0, {}
    for rid, record in records.items():
        if requested and rid not in requested:
            continue
        validate_release(record)
        path = (root / record['audio']['path']).resolve()
        if root not in path.parents:
            raise ValueError('Audio path resolves outside the extraction root')
        if not path.is_file():
            if requested or not args.available_only:
                raise FileNotFoundError(path)
            missing += 1
            continue
        if path not in verified:
            verified[path] = sha256(path)
        if verified[path] != record['audio']['sha256']:
            raise ValueError(f'Audio SHA256 mismatch: {path}')
        rows.append(input_record(record, path, args.split, details.get(rid)))
        if args.limit and len(rows) == args.limit:
            break
    if not rows or args.limit and len(rows) < args.limit:
        raise ValueError(f'Only {len(rows)} matching local records found')
    write_jsonl(args.output, rows)
    print(f'Wrote {len(rows)} input records to {args.output}; missing local audio skipped: {missing}')


def match_record(result, by_id, by_audio):
    source = result['source_record']
    rid = source.get('delivery_record_id', result['recording_id'])
    if rid in by_id:
        return by_id[rid]
    # Older Child tests used filename IDs. Match content and channel-normalized hash.
    key = (result['dataset'], result['source_sha256'], result['normalized_audio']['sha256'])
    candidates = by_audio.get(key, [])
    if len(candidates) != 1:
        raise ValueError(f'Cannot uniquely match {rid}: {len(candidates)} audio matches')
    return candidates[0]


def output_record(result, template, run_label, step_sha):
    validate_release(template)
    prep, audio = template['preprocessing'], template['audio']
    if result['dataset'] != template['dataset'] or result['language'] != template['language']:
        raise ValueError('Dataset/language differs from matched release record')
    if result['source_sha256'] != audio['sha256'] or result['normalized_audio']['sha256'] != prep['normalized_wav_sha256']:
        raise ValueError('Source or normalized audio differs; cannot reuse historical identity')
    frames = prep['normalized_frames']

    def interval(item):
        a, b = item['start_sample'], item['end_sample']
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= frames:
            raise ValueError('Export interval outside normalized audio')
        return dict(start_sample=a, end_sample=b, start_seconds=a / 16000, end_seconds=b / 16000)

    segments = []
    for s in result['segments']:
        if not isinstance(s.get('transcript'), str):
            raise ValueError('Cannot export unfinished ASR segments')
        segments.append(dict(segment_id=s['id'], **interval(s), transcript=s['transcript'],
            retry_triggered=s['retry_triggered'], text_status='needs_review' if s.get('selected_flagged')
            else 'empty_transcript' if not s['transcript'].strip() else 'not_human_verified'))
    refs = [dict(reference_id=r['id'], **interval(r), text=r['text']) for r in result['references']]
    ref_signature = lambda rows: sorted((r['reference_id'], r['start_sample'], r['end_sample'], r['text']) for r in rows)
    if ref_signature(refs) != ref_signature(template['references']):
        raise ValueError('References differ from the historical comparison set')
    sm, rm = indexed(segments, 'segment_id'), indexed(refs, 'reference_id')
    blocks, seen_s, seen_r, versions = [], [], [], set()
    for b in result['blocks']:
        if b['transcript'] != ' '.join(sm[i]['transcript'] for i in b['segment_ids']):
            raise ValueError('Block transcript disagrees with ASR segments')
        if b['text'] != ' '.join(rm[i]['text'] for i in b['reference_ids']):
            raise ValueError('Block text disagrees with references')
        scores = b['scores']
        counts = None
        if scores is not None:
            versions.add(scores.get('rule_version', 'unversioned_stored_scores'))
            counts = {m: {k: scores['normalized'][m][k] for k in COUNT_KEYS} for m in ('cer', 'wer')}
            for c in counts.values():
                if any(type(v) is not int or v < 0 for v in c.values()) or c['errors'] != c['substitutions'] + c['deletions'] + c['insertions']:
                    raise ValueError('Invalid scoring counts')
        if (scores is not None) != (result['input_protocol']['evaluation'] == 'reference'):
            raise ValueError('Evaluation setting and scores disagree')
        blocks.append(dict(block_id=b['block_id'], **interval(b),
            reference_ids=b['reference_ids'], segment_ids=b['segment_ids'], counts=counts,
            metric_scope='full_reference_including_no_asr_blocks' if scores is not None else 'not_evaluated'))
        seen_s.extend(b['segment_ids']); seen_r.extend(b['reference_ids'])
    indexed(blocks, 'block_id')
    if sorted(seen_s) != sorted(sm) or sorted(seen_r) != sorted(rm):
        raise ValueError('Each reference and segment must belong to exactly one block')
    config = dict(run_label=run_label, input_protocol=result['input_protocol'],
                  sed_status=result.get('annotations', {}).get('sed', {}).get('status', 'unknown'))
    config_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return dict(schema_version=SCHEMA, record_id=template['record_id'],
        unit_id=template['unit_id'], dataset=result['dataset'], language=result['language'],
        scene=template.get('scene'), audio=deepcopy(audio), preprocessing=deepcopy(prep),
        time_base=deepcopy(template['time_base']), config_id=config_id,
        reference_origin=template.get('reference_origin'), segments=segments, references=refs,
        scoring_blocks=blocks, comparison_metadata=dict(
            artifact='benchmark comparison, not a new published delivery',
            historical_config_id=template['config_id'], pipeline_step_sha256=step_sha,
            scoring_rule_versions=sorted(versions), score_view='normalized',
            config=config, config_identity='comparison label and task policy; not a complete model configuration'))


def build_output(args):
    by_id = indexed(read_jsonl(args.asr), 'record_id')
    by_audio = defaultdict(list)
    for r in by_id.values():
        by_audio[r['dataset'], r['audio']['sha256'], r['preprocessing']['normalized_wav_sha256']].append(r)
    step_sha = sha256(args.steps)
    output = []
    for row in read_jsonl(args.steps):
        if 'speech_result' not in row:
            raise ValueError('Expected speech_result; mapped-only source coordinates are not normalized input coordinates')
        result = row['speech_result']
        if 'blocks' not in result:
            raise ValueError('Select the final scored step, not the ASR-only step')
        output.append(output_record(result, match_record(result, by_id, by_audio), args.run_label, step_sha))
    if not output:
        raise ValueError('Empty pipeline result')
    indexed(output, 'record_id')
    write_jsonl(args.output, output)
    print(f'Wrote {len(output)} comparison records to {args.output}; stored normalized counts retained')


def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError('Must be positive')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    inp = commands.add_parser('input', help='Released references + local audio -> input.jsonl')
    inp.add_argument('--asr', type=Path, required=True)
    inp.add_argument('--audio-root', type=Path, required=True, help='Extraction root containing audio/<dataset>/...')
    inp.add_argument('--dataset', required=True, choices=sorted(POLICIES))
    inp.add_argument('--details', type=Path, help='Optional benchmark_details.jsonl for session/official split labels')
    inp.add_argument('--split', default='test', help='Pipeline label; does not select records or change references')
    inp.add_argument('--record-id', action='append')
    inp.add_argument('--limit', type=positive)
    inp.add_argument('--available-only', action='store_true', help='Explicitly skip records absent from a partial download')
    inp.add_argument('--output', type=Path, required=True)
    inp.set_defaults(function=build_input)
    out = commands.add_parser('output', help='Final pipeline step -> asr-shaped comparison output.jsonl')
    out.add_argument('--asr', type=Path, required=True)
    out.add_argument('--steps', type=Path, required=True)
    out.add_argument('--run-label', required=True, help='Describe current model/settings, e.g. gpt-4o-mini-transcribe-no-sed')
    out.add_argument('--output', type=Path, required=True)
    out.set_defaults(function=build_output)
    args = parser.parse_args()
    if getattr(args, 'record_id', None) and getattr(args, 'limit', None):
        parser.error('Use --record-id or --limit, not both')
    if args.output.exists():
        parser.error(f'Refusing to overwrite {args.output}')
    args.function(args)


if __name__ == '__main__':
    main()
