"""Frozen development views for AliMeeting and SUMM-RE. Updated 2026-11-01.

Raw multi-track recordings and annotations are read only. Near/far views are
independent diagnostics, never additional capacity or assumed synchronized.
"""
import collections
import json
import math
from pathlib import Path
import re

from remaining_inputs import sha, read_rows, freeze_json, freeze_text, textgrid, MARKERS, lexical

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/meeting_processing'
SOURCES = ('alimeeting', 'summ_re')
LONG = set(SOURCES)
NAMES = {'alimeeting': 'AliMeeting', 'summ_re': 'SUMM-RE'}
IDS = {'alimeeting': 'zh08', 'summ_re': 'fr02'}
LANGUAGES = {'alimeeting': 'zh', 'summ_re': 'fr'}
PLACEHOLDER = re.compile(r'^(?:sil|w_\d+)$', re.I)


def prepare():
    recordings, segments, baseline, partition, inventory = [], [], {}, {}, {}

    def remember(path, expected=None):
        p = Path(path).resolve()
        assert p.is_relative_to(ROOT) and p.is_file(), str(p)
        digest = sha(p)
        if expected:
            assert digest == expected, f'Annotation hash changed: {p}'
        baseline[str(p)] = digest
        return p

    def add(rec, original, a, b, sid, speaker, **extra):
        assert all(math.isfinite(v) for v in (a, b)) and 0 <= a < b
        raw_a, raw_b = a, b
        assert b <= rec['duration_seconds'] + .100001, f'Out of track bounds: {sid}'
        b = min(b, rec['duration_seconds'])
        start, end = round(a * 16000), round(b * 16000)
        assert end > start, sid
        placeholder = bool(original.split()) and all(PLACEHOLDER.fullmatch(t) for t in original.split())
        ref = '' if placeholder else lexical(original)
        segments.append(dict(dataset=rec['dataset'], recording_id=rec['recording_id'],
            session_id=rec['session_id'], sample_id=sid, speaker_id=speaker, view=rec['view'],
            collection_role='development', language=LANGUAGES[rec['dataset']], official_split=rec['official_split'],
            start_seconds=start/16000, end_seconds=end/16000, start_sample=start, end_sample=end,
            annotation_start_seconds_original=raw_a, annotation_end_seconds_original=raw_b,
            source_boundary_clipped_seconds=raw_b-b, duration_seconds=(end-start)/16000,
            reference_original=original, reference_lexical=ref,
            reference_applicability='placeholder_only' if placeholder else 'lexical' if ref else 'event_only',
            markers=MARKERS.findall(original), redacted='[PII]' in original,
            other_speaker_overlap_seconds=0.0, **extra))

    for ds in SOURCES:
        reg = ROOT / 'data_registry' / ds / 'candidates'
        dev_path, held_path = reg/'manifest.development.jsonl', reg/'manifest.sealed_holdout.jsonl'
        dev = [r for _, r in read_rows(remember(dev_path))]
        held = [r for _, r in read_rows(remember(held_path))]
        remember(reg/'manifest.jsonl')
        remember(reg/'sampling_plan.frozen.json')
        for name in ['protocol.json', 'acquisition_protocol.json']:
            if (reg/name).exists():remember(reg/name)
        assert all(r['collection_role']=='development' for r in dev)
        assert all(r['collection_role']=='sealed_holdout' for r in held)
        for field in ['meeting_id'] + (['experiment_id','group_id'] if ds=='summ_re' else []):
            assert not {r[field] for r in dev} & {r[field] for r in held}, (ds,field)
        assert not {s for r in dev for s in r['speaker_ids']} & {s for r in held for s in r['speaker_ids']}
        partition[ds] = dict(development_sessions=[r['meeting_id'] for r in dev],
            sealed_sessions=[r['meeting_id'] for r in held], source_partition_preserved=True,
            speaker_overlap=0, sealed_hours=sum(r['duration_seconds'] for r in held)/3600)
        for pilot in (ROOT/'data_registry'/ds).glob('pilot_*'):
            for p in pilot.glob('*review*.json*'):remember(p)
        if ds=='alimeeting':
            p=ROOT/'test_artifacts/core_speech_rag/benchmark_20261024/alimeeting/input.jsonl'
            if p.exists():remember(p)
        for meeting in dev:
            tracks = meeting['near']+meeting['far'] if ds=='alimeeting' else meeting['tracks']
            for track in tracks:
                view = track['field'] if ds=='alimeeting' else 'speaker_track'
                audio = Path(track['local_path'] if ds=='alimeeting' else track['audio_path']).resolve()
                assert audio.is_relative_to(ROOT/'datasets') and audio.is_file()
                rid = f'{meeting["meeting_id"]}_{view}_{audio.stem}'
                if ds=='alimeeting':
                    annotation = next(a for a in meeting['annotations'] if a['field']==view and
                        (view=='far' or Path(a['path']).stem==audio.stem))
                    ap=remember(annotation['local_path'],annotation['sha256'])
                    digest=track['sha256']
                else:
                    ap=remember(track['annotation_path'],track['annotation_sha256'])
                    digest=track['audio_sha256']
                rec=dict(dataset=ds,recording_id=rid,session_id=meeting['meeting_id'],view=view,
                    collection_role='development',official_split=meeting['source_split'],
                    audio_path=str(audio),audio_sha256=digest,frames=track['frames'],
                    sample_rate=track['sample_rate'],channels=track['channels'],
                    duration_seconds=track['duration_seconds'],source_record=track,
                    annotation_path=str(ap),annotation_sha256=baseline[str(ap)],
                    source_manifest_path=str(dev_path),source_manifest_line=dev.index(meeting)+1,
                    timeline_status='source track offsets retained; cross-track physical synchronization not verified')
                recordings.append(rec)
                if ds=='alimeeting':
                    for ann in textgrid(ap):
                        ref=ann['reference_original']
                        if not ref.strip():continue
                        match=re.search(r'SPK\d+',ann['speaker_id'])
                        speaker=match.group() if match else track.get('speaker_id')
                        assert speaker in meeting['speaker_ids'], (ap,ann['speaker_id'])
                        if view=='near':assert speaker==track['speaker_id']
                        add(rec,ref,ann['start_seconds'],ann['end_seconds'],
                            f'{rid}_{speaker}_{ann["annotation_index"]:05d}',speaker,
                            annotation_line=ann['annotation_line'],annotation_index=ann['annotation_index'],
                            source_tier=ann['speaker_id'])
                else:
                    annotation=json.loads(ap.read_text())
                    for i,ann in enumerate(annotation['segments']):
                        ref=ann['transcript']
                        assert isinstance(ref,str)
                        placeholder=bool(ref.split()) and all(PLACEHOLDER.fullmatch(t) for t in ref.split())
                        a,b=float(ann['start']),float(ann['end'])
                        base=f'{rid}_seg{i:05d}'
                        parts=[]
                        if b-a<=30:
                            parts=[(a,b,ref,None,None)]
                        elif placeholder:
                            # No lexical words exist for a faithful word-boundary
                            # cut. Use bounded diagnostic windows, retain parent.
                            cursor=a
                            while cursor<b:
                                finish=min(b,cursor+25)
                                parts.append((cursor,finish,ref,None,None));cursor=finish
                        else:
                            words=ann['words'];assert words, (ap,i)
                            group=[];group_start=a;word_begin=0
                            for j,w in enumerate(words):
                                if group and float(w['end'])-group_start>25:
                                    end=float(group[-1]['end'])
                                    parts.append((group_start,end,' '.join(x['word'] for x in group),word_begin,j))
                                    group=[];group_start=float(w['start']);word_begin=j
                                assert float(w['end'])-float(w['start'])<=30,(ap,i,j)
                                group.append(w)
                            if group:parts.append((group_start,b,' '.join(x['word'] for x in group),word_begin,len(words)))
                        for j,(a,b,refpart,word_a,word_b) in enumerate(parts):
                            add(rec,refpart,a,b,base+f'_part{j:03d}',track['speaker_id'],
                                parent_annotation_index=i,parent_reference_original=ref,
                                parent_start_seconds=float(ann['start']),parent_end_seconds=float(ann['end']),
                                source_word_index_start=word_a,source_word_index_stop=word_b,
                                segmentation_policy='source segment unchanged' if len(parts)==1 else
                                    'bounded windows over placeholder source' if placeholder else 'source word boundaries <=30s',
                                transcript_provenance=track['transcript_provenance'])
        ownrecs=[r for r in recordings if r['dataset']==ds]
        ownsegs=[r for r in segments if r['dataset']==ds]
        inventory[ds]=dict(recordings=len(ownrecs),segments=len(ownsegs),development_meetings=len(dev),
            candidate_meetings=len(dev)+len(held),candidate_hours=sum(r['duration_seconds'] for r in dev+held)/3600,
            development_session_hours=sum(r['duration_seconds'] for r in dev)/3600,
            sealed_hours=partition[ds]['sealed_hours'],
            inference_segment_hours=sum(r['duration_seconds'] for r in ownsegs)/3600,
            placeholder_segments=sum(r['reference_applicability']=='placeholder_only' for r in ownsegs),
            views=dict(collections.Counter(r['view'] for r in ownsegs)),
            source_boundary_clipped_rows=sum(r['source_boundary_clipped_seconds']>0 for r in ownsegs))
    groups=collections.defaultdict(list)
    for s in segments:groups[(s['dataset'],s['session_id'],s['view'])].append(s)
    for group in groups.values():
        active=[]
        for r in sorted(group,key=lambda r:(r['start_seconds'],r['sample_id'])):
            active=[p for p in active if p['end_seconds']>r['start_seconds']]
            for p in active:
                if p['speaker_id']!=r['speaker_id'] and p['reference_lexical'] and r['reference_lexical']:
                    seconds=max(0,min(p['end_seconds'],r['end_seconds'])-max(p['start_seconds'],r['start_seconds']))
                    p['other_speaker_overlap_seconds']+=seconds;r['other_speaker_overlap_seconds']+=seconds
            active.append(r)
    assert len({(r['dataset'],r['recording_id']) for r in recordings})==len(recordings)
    assert len({(r['dataset'],r['sample_id']) for r in segments})==len(segments)
    for name,values in [('recordings.jsonl',recordings),('segments.jsonl',segments)]:
        freeze_text(OUT/name,''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in values))
    freeze_json(OUT/'input_baseline.json',baseline)
    freeze_json(OUT/'partition.json',partition)
    freeze_json(OUT/'inventory.json',inventory)
    return recordings,segments,inventory
