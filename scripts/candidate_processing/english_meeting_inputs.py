"""Read-only AMI/ICSI development views. Updated 2026-11-02.

Resolve AMI NXT word references and original headset ownership. Keep ICSI MRT
events and mixed-track identity. Frozen acquisition and human evidence stays intact.
"""
import collections
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import soundfile as sf

from remaining_inputs import sha, read_rows, freeze_json, freeze_text, MARKERS, lexical, mapped

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/english_meeting_processing'
SOURCES = ('ami', 'icsi')
LONG = set(SOURCES)
NAMES = {'ami': 'AMI', 'icsi': 'ICSI'}
IDS = {'ami': 'en06', 'icsi': 'en07'}
LANGUAGES = {'ami': 'en', 'icsi': 'en'}
NS = '{http://nite.sourceforge.net/}'
HREF = re.compile(r'([^#]+)#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?')


def unit_text(unit):
    if unit.tag == 'w':
        text = ''.join(unit.itertext()).strip()
        return text + ''.join(f' [{key}]' for key in ('trunc', 'mispronounced') if unit.get(key))
    assert unit.tag in ('vocalsound', 'disfmarker', 'gap'), unit.tag
    return '[' + unit.tag + (':' + unit.get('type') if unit.get('type') else '') + ']'


def mrt_text(element):
    """Keep lexical child text; event descriptions and comments are markers."""
    if element.tag in ('VocalSound', 'NonVocalSound', 'Pause', 'Comment'):
        assert not list(element) and not (element.text or '').strip(), ET.tostring(element)
        description = element.get('Description')
        return '[' + element.tag + (':' + description if description else '') + ']'
    assert element.tag in ('Segment', 'Emphasis', 'Uncertain', 'Pronounce'), element.tag
    bits = [element.text or '']
    for child in element:
        bits.extend([mrt_text(child), child.tail or ''])
    value = ' '.join(bits)
    if element.tag != 'Segment':
        value = f'[{element.tag}] ' + value
    return re.sub(r'\s+', ' ', value).strip()


def mrt_lexical(element):
    """Read lexical XML nodes, never parse rendered event descriptions as speech.

    Source comments can contain nested [speaker] IDs; a flat marker regex is
    therefore unsuitable for constructing this reference.
    """
    if element.tag in ('VocalSound', 'NonVocalSound', 'Pause', 'Comment'):
        return ''
    assert element.tag in ('Segment', 'Emphasis', 'Uncertain', 'Pronounce'), element.tag
    bits = [element.text or '']
    for child in element:
        bits.extend([mrt_lexical(child), child.tail or ''])
    return re.sub(r'\s+', ' ', ' '.join(bits)).strip()


def source_markers(element):
    markers = []
    for child in element.iter():
        if child.tag in ('VocalSound', 'NonVocalSound', 'Pause', 'Comment'):
            markers.append(mrt_text(child))
        elif child.tag in ('Emphasis', 'Uncertain', 'Pronounce'):
            markers.append('['+child.tag+']')
    return markers


def ami_parts(units, start, end):
    """Bound long source segments at actual lexical word boundaries, no VAD cuts."""
    if end - start <= 30:
        return [(start, end, 0, len(units))]
    timed = [(i, float(u.get('starttime')), float(u.get('endtime')))
             for i, u in enumerate(units) if u.tag == 'w' and u.get('punc') != 'true'
             and u.get('starttime') is not None and u.get('endtime') is not None]
    assert timed, 'Long AMI segment without timed lexical words'
    candidates = []
    for previous, following in zip(timed, timed[1:]):
        if previous[2] <= following[1] + .001:
            cut = (previous[2] + following[1]) / 2
            if start < cut < end:
                candidates.append((cut, following[0]))
    parts, cursor, begin = [], start, 0
    while end - cursor > 30:
        choices = [(cut, index) for cut, index in candidates
                   if 0 < cut - cursor <= 25 and index > begin]
        if not choices:
            choices = [(cut, index) for cut, index in candidates
                       if 0 < cut - cursor <= 30 and index > begin]
        assert choices, ('No safe word boundary within 30s', cursor, end)
        cut, index = max(choices)
        parts.append((cursor, cut, begin, index))
        cursor, begin = cut, index
    parts.append((cursor, end, begin, len(units)))
    assert sum(j-i for _, _, i, j in parts) == len(units)
    return parts


def prepare():
    recordings, segments, baseline, partition, inventory = [], [], {}, {}, {}
    coverage = {}

    def remember(path, expected=None):
        path = mapped(path)
        digest = sha(path)
        assert not expected or expected == digest, f'Changed evidence: {path}'
        baseline[str(path)] = digest
        return path

    for ds in SOURCES:
        reg = ROOT / 'data_registry' / ds / 'candidates'
        dev_path, held_path = reg/'manifest.development.jsonl', reg/'manifest.sealed_holdout.jsonl'
        dev = [r for _, r in read_rows(remember(dev_path))]
        held = [r for _, r in read_rows(remember(held_path))]
        for name in ('manifest.jsonl', 'sampling_plan.frozen.json'):
            remember(reg/name)
        assert all(r['collection_role'] == 'development' for r in dev)
        assert all(r['collection_role'] == 'sealed_holdout' for r in held)
        assert not {r['meeting_id'] for r in dev} & {r['meeting_id'] for r in held}
        assert not {s for r in dev for s in r['speaker_ids']} & {s for r in held for s in r['speaker_ids']}
        partition[ds] = dict(development_sessions=[r['meeting_id'] for r in dev],
            sealed_sessions=[r['meeting_id'] for r in held], source_partition_preserved=True,
            speaker_overlap=0, sealed_hours=sum(r['duration_seconds'] for r in held)/3600)
        pilot = ROOT/'data_registry'/ds/'pilot_20261030'
        for file in pilot.iterdir():
            if file.is_file() and ('review' in file.name or file.name == 'manifest.jsonl'):
                remember(file)
        originals = {r['sample_id']: r for _, r in read_rows(pilot/'manifest.jsonl')}
        reviews = {r['sample_id']: r for _, r in read_rows(pilot/'reviewed_manifest.jsonl')}
        prior = dict(summary_path=str(pilot/'manual_review_summary.json'),
                     reviewed_manifest=str(pilot/'reviewed_manifest.jsonl'),
                     scope='Prior clip reviews retained; not acceptance of full source segment/meeting')
        counters = collections.Counter()
        notes = []

        def add(rec, original, start, end, sid, speaker, *, lexical_reference, markers, **extra):
            assert all(math.isfinite(v) for v in (start, end)) and 0 <= start < end
            original_end = end
            assert end <= rec['duration_seconds'] + .100001, (sid, end, rec['duration_seconds'])
            end = min(end, rec['duration_seconds'])
            a, b = round(start*16000), round(end*16000)
            assert 0 <= a < b <= rec['frames'] and (b-a)/16000 <= 30.0001, sid
            ref = lexical_reference
            row = dict(dataset=ds, recording_id=rec['recording_id'], session_id=rec['session_id'],
                sample_id=sid, speaker_id=speaker, view=rec['view'], collection_role='development',
                language='en', official_split=rec['official_split'], start_seconds=a/16000,
                end_seconds=b/16000, start_sample=a, end_sample=b,
                annotation_start_seconds_original=start, annotation_end_seconds_original=original_end,
                source_boundary_clipped_seconds=original_end-end, duration_seconds=(b-a)/16000,
                reference_original=original, reference_lexical=ref,
                reference_applicability='lexical' if ref else 'event_only', markers=markers,
                redacted='[PII]' in original, other_speaker_overlap_seconds=0.0,
                prior_pilot_evidence=prior, **extra)
            # Bind old human text only to the same time/speaker AND identical PCM.
            # Similar parent spans, or another microphone, never inherit acceptance.
            if ds == 'icsi':
                for pid, old in originals.items():
                    if (Path(old['source_audio']).stem.split('.')[0] == row['session_id']
                        and old.get('speaker_id') == speaker
                        and round(old['start_seconds']*16000) == a
                        and round(old['end_seconds']*16000) == b):
                        audio = remember(old['audio_path'], old.get('audio_sha256'))
                        pcm, sr = sf.read(audio, dtype='int16')
                        current, rate = sf.read(rec['audio_path'], start=a, stop=b, dtype='int16')
                        equal = sr == rate == 16000 and pcm.shape == current.shape and pcm.tobytes() == current.tobytes()
                        row['exact_prior_review_check'] = dict(sample_id=pid, pcm_equal=equal,
                            review_path=str(pilot/'reviewed_manifest.jsonl'), source_record=reviews[pid])
                        if equal and reviews[pid]['reviewed_text'] is not None:
                            row['reviewed_text'] = reviews[pid]['reviewed_text']
                        counters['prior_clip_pcm_checked'] += 1
                        counters['prior_clip_pcm_equal'] += equal
            segments.append(row)
            counters['derived_segments'] += 1

        for line, meeting in enumerate(dev, 1):
            anns = {Path(a['path']).name: a for a in meeting['annotations']}
            for a in meeting['annotations']:
                remember(a['path'], a['sha256'])
            rec_by_speaker = {}
            for track in meeting['audio_files']:
                audio = mapped(track['path'])
                assert audio.is_relative_to(ROOT/'datasets') and track['full_decode_passed']
                assert (track['sample_rate'], track['channels']) == (16000, 1)
                rid = f'{meeting["meeting_id"]}_{audio.stem}'
                rec = dict(dataset=ds, recording_id=rid, session_id=meeting['meeting_id'],
                    view='headset' if ds == 'ami' else 'mixed_interaction', collection_role='development',
                    official_split=meeting['source_split'], audio_path=str(audio),
                    audio_sha256=track['audio_sha256'], frames=track['frames'], sample_rate=track['sample_rate'],
                    channels=track['channels'], duration_seconds=track['duration_seconds'], source_record=track,
                    source_manifest_path=str(dev_path), source_manifest_line=line,
                    annotation_paths=[a['path'] for a in meeting['annotations']],
                    timeline_status='Source meeting offsets retained; no estimated synchronization correction')
                recordings.append(rec)
                rec_by_speaker[track.get('speaker_id')] = rec
            if ds == 'ami':
                metadata = {s['nxt_agent']: s for s in meeting['speaker_metadata']}
                for name, annotation in sorted(anns.items()):
                    if '.segments.xml' not in name:
                        continue
                    agent = name.split('.')[1]
                    tree = ET.parse(annotation['path']).getroot()
                    words_path = anns[f'{meeting["meeting_id"]}.{agent}.words.xml']['path']
                    units = list(ET.parse(words_path).getroot())
                    assert len({u.get(NS+'id') for u in units}) == len(units)
                    ids = {u.get(NS+'id'): i for i, u in enumerate(units)}
                    used = collections.Counter()
                    if agent not in metadata:
                        assert len(tree) == len(units) == 0, (name, 'No headset owner')
                        notes.append(dict(kind='empty_unassigned_agent', path=annotation['path'], agent=agent))
                        counters['empty_unassigned_agents'] += 1
                        continue
                    speaker = metadata[agent]['global_name']
                    rec = rec_by_speaker[speaker]
                    for index, source in enumerate(tree):
                        assert source.tag == 'segment'
                        assert source.get('channel') == metadata[agent]['channel']
                        start, end = float(source.get('transcriber_start')), float(source.get('transcriber_end'))
                        selected = []
                        hrefs = []
                        for child in source:
                            assert child.tag == NS+'child'
                            href = child.get('href'); match = HREF.fullmatch(href)
                            assert match and match[1] == Path(words_path).name, href
                            begin, finish = ids[match[2]], ids[match[3] or match[2]]
                            assert finish >= begin
                            for i in range(begin, finish+1):
                                used[i] += 1
                                selected.append(units[i])
                            hrefs.append(href)
                        assert selected
                        parent = ' '.join(unit_text(u) for u in selected)
                        parts = ami_parts(selected, start, end)
                        for part, (a, b, i, j) in enumerate(parts):
                            subset = selected[i:j]
                            conflicts = []
                            for u in subset:
                                if u.get('starttime') is None or u.get('endtime') is None:
                                    conflicts.append('source_unit_missing_time')
                                elif float(u.get('starttime')) < a-.001 or float(u.get('endtime')) > b+.001:
                                    conflicts.append('source_unit_time_outside_segment')
                            add(rec, ' '.join(unit_text(u) for u in subset), a, b,
                                f'{rec["recording_id"]}_{agent}_seg{index:05d}_part{part:03d}', speaker,
                                lexical_reference=' '.join(''.join(u.itertext()).strip() for u in subset if u.tag == 'w').strip(),
                                markers=[unit_text(u) for u in subset if u.tag != 'w'] +
                                    [f'[{key}]' for u in subset if u.tag == 'w' for key in ('trunc', 'mispronounced') if u.get(key)],
                                source_annotation_path=annotation['path'], source_word_path=words_path,
                                source_segment_id=source.get(NS+'id'), source_agent=agent,
                                parent_annotation_index=index, parent_start_seconds=start, parent_end_seconds=end,
                                parent_reference_original=parent, source_segment_xml=ET.tostring(source, encoding='unicode'),
                                source_word_hrefs=hrefs, source_word_index_start=i, source_word_index_stop=j,
                                source_units=[dict(tag=u.tag, attributes=dict(u.attrib), text=u.text) for u in subset],
                                source_annotation_issues=sorted(set(conflicts)),
                                segmentation_policy='source segment unchanged' if len(parts)==1 else 'source word boundaries <=30s')
                        counters['source_segments'] += 1
                    assert set(used) == set(range(len(units))) and all(v == 1 for v in used.values()), name
                    counters['source_units'] += len(units)
                    counters['source_units_referenced_once'] += len(used)
            else:
                annotation = meeting['annotations'][0]['path']
                tree = ET.parse(annotation).getroot()
                assert tree.get('Session') == meeting['meeting_id']
                rec = next(iter(rec_by_speaker.values()))
                for index, source in enumerate(tree.findall('./Transcript/Segment')):
                    start, end = float(source.get('StartTime')), float(source.get('EndTime'))
                    speaker = source.get('Participant')
                    assert speaker is None or speaker in meeting['speaker_ids']
                    original = mrt_text(source) or '[EmptySourceSegment]'
                    reference = mrt_lexical(source)
                    parts = [(start, end)]
                    if end-start > 30:
                        assert not reference, 'Long lexical ICSI segment needs true word boundaries'
                        parts = [(a, min(end, a+25)) for a in [start+25*i for i in range(math.ceil((end-start)/25))]]
                    for part, (a, b) in enumerate(parts):
                        add(rec, original, a, b, f'{rec["recording_id"]}_seg{index:05d}_part{part:03d}', speaker,
                            lexical_reference=reference, markers=source_markers(source) or (['[EmptySourceSegment]'] if not reference else []),
                            source_annotation_path=annotation, parent_annotation_index=index,
                            parent_start_seconds=start, parent_end_seconds=end, parent_reference_original=original,
                            source_segment_xml=ET.tostring(source, encoding='unicode'),
                            source_attributes=dict(source.attrib),
                            source_annotation_issues=['source_participant_unspecified'] if speaker is None else [],
                            segmentation_policy='source segment unchanged' if len(parts)==1 else 'bounded event-only source windows <=25s')
                    counters['source_segments'] += 1
        ownrecs = [r for r in recordings if r['dataset'] == ds]
        ownsegs = [r for r in segments if r['dataset'] == ds]
        inventory[ds] = dict(recordings=len(ownrecs), segments=len(ownsegs), development_meetings=len(dev),
            candidate_meetings=len(dev)+len(held), candidate_hours=sum(r['duration_seconds'] for r in dev+held)/3600,
            development_session_hours=sum(r['duration_seconds'] for r in dev)/3600,
            sealed_hours=partition[ds]['sealed_hours'], inference_segment_hours=sum(r['duration_seconds'] for r in ownsegs)/3600,
            event_only_segments=sum(r['reference_applicability']=='event_only' for r in ownsegs),
            views=dict(collections.Counter(r['view'] for r in ownsegs)),
            source_boundary_clipped_rows=sum(r['source_boundary_clipped_seconds']>0 for r in ownsegs),
            source_annotation_issue_rows=sum(bool(r['source_annotation_issues']) for r in ownsegs))
        coverage[ds] = dict(counters, notes=notes)

    groups = collections.defaultdict(list)
    for row in segments:
        groups[(row['dataset'], row['session_id'])].append(row)
    for group in groups.values():
        active = []
        for row in sorted(group, key=lambda r: (r['start_seconds'], r['sample_id'])):
            active = [p for p in active if p['end_seconds'] > row['start_seconds']]
            overlaps = []
            for other in active:
                if (row['speaker_id'] is not None and other['speaker_id'] is not None
                    and other['speaker_id'] != row['speaker_id'] and row['reference_lexical'] and other['reference_lexical']):
                    a, b = max(other['start_seconds'],row['start_seconds']), min(other['end_seconds'],row['end_seconds'])
                    overlaps.append((other,a,b))
            row.setdefault('_overlap_intervals', [])
            for other,a,b in overlaps:
                row['_overlap_intervals'].append((a,b))
                other.setdefault('_overlap_intervals', []).append((a,b))
            active.append(row)
    for row in segments:
        end, total = -1, 0
        for a,b in sorted(row.pop('_overlap_intervals', [])):
            total += max(0, b-max(a,end)); end=max(end,b)
        row['other_speaker_overlap_seconds'] = total
    assert len({(r['dataset'],r['recording_id']) for r in recordings}) == len(recordings)
    assert len({(r['dataset'],r['sample_id']) for r in segments}) == len(segments)
    for name, values in [('recordings.jsonl',recordings),('segments.jsonl',segments)]:
        freeze_text(OUT/name, ''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in values))
    for name,value in [('input_baseline.json',baseline),('partition.json',partition),('inventory.json',inventory),('annotation_coverage.json',coverage)]:
        freeze_json(OUT/name,value)
    return recordings, segments, inventory
