"""Independent real-artifact audit for AMI/ICSI processing, without model calls."""
import argparse
import collections
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import soundfile as sf

from english_meeting_inputs import ROOT, OUT, SOURCES, sha, read_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    protocol_hash = sha(OUT / 'protocol.json')
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert all(sha(OUT/name) == digest for name,digest in protocol['input_sha256'].items()), 'Frozen derived inputs changed'
    inventory = json.loads((OUT / 'inventory.json').read_text())
    partitions = json.loads((OUT / 'partition.json').read_text())
    state = json.loads((OUT / 'status.json').read_text())
    baseline = json.loads((OUT / 'input_baseline.json').read_text())
    baseline.update(protocol['extra_review_input_sha256'])
    assert all(sha(p) == value for p, value in baseline.items()), 'Raw annotation/review/frozen evidence changed'
    assert all(sha(p) == value for p, value in protocol['code_sha256'].items()), 'Frozen code changed'
    identities = {(r['dataset'], r['sample_id']): r for _, r in read_rows(OUT / 'segments.jsonl')}
    recordings = {(r['dataset'], r['recording_id']): r for _, r in read_rows(OUT / 'recordings.jsonl')}
    diagnostics = {}
    for ds in SOURCES:
        for path in (OUT / 'recordings' / ds).glob('*.json'):
            row = json.loads(path.read_text())
            key = (ds, row['recording_id'])
            assert key in recordings and row['protocol_sha256'] == protocol_hash
            src = recordings[key]
            # Hash original recordings once, not once for each source utterance.
            assert sha(src['audio_path']) == src['audio_sha256'] == row['audio_sha256']
            assert sha(row['normalized_audio_path']) == row['normalized_audio_sha256']
            info = sf.info(row['normalized_audio_path'])
            assert (info.samplerate, info.channels, info.subtype) == (16000, 1, 'PCM_16')
            assert abs(info.duration-src['duration_seconds']) <= 2/16000
            if 'windows' in row:
                end = 0
                for window in row['windows']:
                    assert window['start_sample'] == end
                    assert window['signal_evidence']['status'] != 'invalid'
                    end = window['end_sample']
                assert end == info.frames, key
                prev = 0
                for start, end in row['vad_intervals_seconds']:
                    assert 0 <= start < end <= info.duration and start >= prev
                    prev = end
            diagnostics[key] = row
    completed, source_stats = {}, {}
    for ds in SOURCES:
        stats = collections.Counter()
        exceptions = []
        for path in (OUT / 'rows' / ds).glob('*.json'):
            row = json.loads(path.read_text())
            key = (ds, row['sample_id'])
            assert key in identities and key not in completed
            original = identities[key]
            if ds == 'icsi':
                element = ET.fromstring(original['source_segment_xml'])
                def words(node):
                    if node.tag in {'VocalSound', 'NonVocalSound', 'Pause', 'Comment'}:
                        return []
                    result = [node.text or '']
                    for child in node:
                        result += words(child) + [child.tail or '']
                    return result
                expected_reference = re.sub(r'\s+', ' ', ' '.join(words(element))).strip()
            else:
                expected_reference = ' '.join((u['text'] or '').strip() for u in original['source_units'] if u['tag'] == 'w').strip()
            assert row['reference_lexical'] == expected_reference, (key, 'Source annotation metadata leaked into lexical reference')
            assert row['protocol_sha256'] == protocol_hash
            assert row['collection_role'] == 'development'
            for field in ['reference_original', 'reference_lexical', 'start_sample', 'end_sample', 'speaker_id', 'markers', 'view', 'source_segment_xml', 'source_annotation_issues', 'prior_pilot_evidence']:
                assert row[field] == original[field], (key, field)
            for field in ['source_units', 'source_word_hrefs', 'source_segment_id',
                          'source_attributes', 'parent_annotation_index', 'parent_start_seconds',
                          'parent_end_seconds', 'parent_reference_original', 'source_boundary_clipped_seconds']:
                if field in original:
                    assert row[field] == original[field], (key, field)
            assert (ds, row['recording_id']) in diagnostics
            assert sha(row['normalized_audio_path']) == row['normalized_audio_sha256']
            info = sf.info(row['normalized_audio_path'])
            assert info.frames == original['end_sample'] - original['start_sample']
            assert (info.samplerate, info.channels, info.subtype) == (16000, 1, 'PCM_16')
            full = diagnostics[(ds, row['recording_id'])]['normalized_audio_path']
            expected_pcm, _ = sf.read(full, start=original['start_sample'], stop=original['end_sample'], dtype='int16')
            actual_pcm, _ = sf.read(row['normalized_audio_path'], dtype='int16')
            assert expected_pcm.shape == actual_pcm.shape and expected_pcm.tobytes() == actual_pcm.tobytes(), (key, 'clip/source time offset mismatch')
            if original.get('reviewed_text') is not None:
                assert row['reviewed_text'] == original['reviewed_text'] and original['exact_prior_review_check']['pcm_equal']
            assert row['machine_processing_status'] == 'completed'
            assert row['new_qualified_hours_credited'] == 0
            assert row['signal_evidence']['status'] != 'invalid'
            assert 0 <= row['speech_ratio'] <= 1
            response_file = OUT / 'responses' / ds / (row['sample_id'] + '.json')
            if not row['redacted']:
                responses = json.loads(response_file.read_text())
                assert 200 <= responses['asr']['http_status'] < 300
                assert isinstance(row['transcript'], str)
                stats['asr_attempted'] += 1
            if row['reference_applicability'] in ('event_only', 'placeholder_only'):
                assert row['source_scores'] is None and row['reference_alignment'] is None
                stats['event_only'] += 1
            if row['redacted']:
                assert not row['transcript'] and row['reference_alignment'] is None
                stats['redacted_not_transcribed'] += 1
            for field in ['reference_alignment', 'asr_alignment', 'reviewed_alignment']:
                aligned = row.get(field)
                if aligned is None:
                    if field == 'reference_alignment' and row['reference_lexical'] and not row['redacted']:
                        exceptions.append(dict(sample_id=row['sample_id'], route=field))
                    if field == 'asr_alignment' and row['transcript']:
                        exceptions.append(dict(sample_id=row['sample_id'], route=field))
                    continue
                assert aligned
                prev = 0
                for span in aligned:
                    assert isinstance(span['text'], str) and span['text'].strip()
                    assert 0 <= span['start_seconds'] <= span['end_seconds'] <= info.duration
                    assert span['start_seconds'] >= prev
                    prev = span['end_seconds']
                stats[field + '_valid'] += 1
            stats['complete'] += 1
            stats['flagged'] += bool(row['review_reasons'])
            completed[key] = row
        source_stats[ds] = dict(stats, expected=inventory[ds]['segments'], alignment_exceptions=exceptions)
    assert len(completed) <= len(identities)
    all_done = len(completed) == len(identities)
    if args.final:
        assert state['status'] == 'completed_pending_targeted_review' and all_done
        assert len(diagnostics) == len(recordings)
        assert not list((OUT / 'checkpoints').rglob('*.json'))
        final = {(r['dataset'], r['sample_id']): r for _, r in read_rows(OUT / 'results.jsonl')}
        assert set(final) == set(completed)
        assert all(final[k] == v for k, v in completed.items())
    for ds in SOURCES:
        sealed = set(partitions[ds]['sealed_sessions'])
        assert not sealed & {r['session_id'] for r in recordings.values() if r['dataset'] == ds}
        assert not sealed & {r['session_id'] for r in completed.values() if r['dataset'] == ds}
    evidence = dict(status='complete' if args.final else 'partial',
                    rows_audited=len(completed), expected_rows=len(identities),
                    recordings_audited=len(diagnostics), expected_recordings=len(recordings),
                    raw_reviews_annotations_and_frozen_manifests_unchanged=True,
                    frozen_code_unchanged=True, sealed_processed=0, source_stats=source_stats)
    destination = OUT / ('completion_audit.json' if args.final else 'preflight_validation.json')
    destination.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in evidence.items() if k != 'source_stats'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
