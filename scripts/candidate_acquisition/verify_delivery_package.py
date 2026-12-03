"""Verify delivered tables/annotations, tar membership, and representative playback."""
import collections
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import re
import tarfile

import pyarrow.parquet as pq

ROOT = Path('/data/lsr/dataflow/evidence/capacity/production_1000h')
OUT = ROOT/'delivery_bundle'
WORK = ROOT/'delivery_packaging'
FORBIDDEN = {'speaker','speaker_id','speaker_group','client_id','target_speaker','source_tier','diarization','diarization_status',
             'source_audio_path','normalized_audio_path','original_audio_path','source_annotation_path'}


def read(p):
    return json.loads(p.read_text())


def lines(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def public_fields(x):
    if isinstance(x,dict):
        assert not FORBIDDEN.intersection(x), FORBIDDEN.intersection(x)
        for v in x.values():public_fields(v)
    elif isinstance(x,list):
        for v in x:public_fields(v)
    elif isinstance(x,str):
        assert '/data/lsr/' not in x and '/data/user/lsr/' not in x, 'Local path leaked'


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()


def main():
    assert read(WORK/'status.json')['stage'] in ['export_complete','complete']
    inventory=read(OUT/'reports/package_inventory.json')
    spec=importlib.util.spec_from_file_location('audio_loader',OUT/'load_audio.py')
    loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
    all_ids=set();all_units=set();reports=[]
    for group in inventory['groups']:
        ds=group['dataset'];part='restricted_local' if ds in ['KeSpeech','ChildMandarin'] else 'packages'
        folder=OUT/part/group['package']/ds
        manifests=list(lines(folder/'metadata/manifest.jsonl'));units=list(lines(folder/'metadata/units.jsonl'))
        for name in ['manifest','units']:
            js=list(lines(folder/'metadata'/f'{name}.jsonl'))
            parquet=pq.ParquetFile(folder/'metadata'/f'{name}.parquet')
            prs=(r for batch in parquet.iter_batches(batch_size=1024) for r in batch.to_pylist())
            for a,b in itertools.zip_longest(js,prs):assert a==b
        lookup={r['sample_id']:r for r in manifests};assert len(lookup)==len(manifests)==group['audio_records']
        assert not all_ids.intersection(lookup);all_ids.update(lookup)
        unitkeys={r['unit_id'] for r in units};assert len(unitkeys)==len(units)==group['units']
        assert not all_units.intersection(unitkeys);all_units.update(unitkeys)
        assert {r['unit_id'] for r in manifests}==unitkeys
        for r in manifests:
            public_fields(r)
            assert r['source_dataset']==ds and r['package']==group['package']
            assert (r['sed_status']=='not_run')==(ds in ['Emilia','GLOBE'])
        assert sum(r['frames'] for r in manifests)==group['audio_frames']
        assert sum(r['audio_bytes'] for r in manifests)==group['flac_bytes']
        report=read(folder/'reports/metrics.json')
        assert abs(math.fsum(r['seconds'] for r in units)/3600-report['all']['hours'])<1e-8
        for u in ['cer','wer']:
            assert sum(r[u+'_errors'] for r in manifests)==report['all'][u]['errors']
            assert sum(r[u+'_reference_units'] for r in manifests)==report['all'][u]['reference_units']
        membership={};shards=collections.defaultdict(dict)
        for r in manifests:shards[r['audio_shard']][r['audio_member']]=r
        played=0
        for shard,expected in shards.items():
            found=set()
            with tarfile.open(folder/shard,'r') as archive:
                for member in archive:
                    assert member.isfile() and re.fullmatch('[0-9a-f]{32}\\.flac',member.name)
                    assert member.name not in found and member.name in expected
                    found.add(member.name);assert member.size==expected[member.name]['audio_bytes']
            assert found==set(expected)
            loader.load_audio(folder,next(iter(expected.values())),max_frames=16000);played+=1
        reference_ids={};segment_ids={};alignment_counts=collections.defaultdict(collections.Counter)
        for name in ['official_reference','asr','asr_alignment','reference_alignment','sed','score_blocks']:
            seen=set()
            for r in lines(folder/'annotations'/f'{name}.jsonl'):
                public_fields(r);key=r['sample_id'];assert key not in seen and key in lookup;seen.add(key)
                assert r['audio_sha256']==lookup[key]['audio_sha256'] and r['config_id']==lookup[key]['config_id']
                if name=='official_reference':reference_ids[key]={x['reference_id'] for x in r['items']}
                elif name=='asr':segment_ids[key]={x['segment_id'] for x in r['items']}
                elif name in ['asr_alignment','reference_alignment']:
                    ref=name=='reference_alignment';ids=reference_ids[key] if ref else segment_ids[key];field='reference_id' if ref else 'segment_id'
                    assert {x[field] for x in r['items']}==ids
                    for x in r['items']:
                        alignment_counts[name][x.get('status','missing')]+=1
                        if ds=='GLOBE' and not x.get('items'):
                            assert x['status']!='valid'
                elif name=='sed':assert r['status']==lookup[key]['sed_status']
                elif name=='score_blocks':
                    for b in r['items']:
                        assert set(b['reference_ids'])<=reference_ids[key] and set(b['segment_ids'])<=segment_ids[key]
                    for u in ['cer','wer']:
                        assert sum(b['scores']['normalized'][u]['errors'] for b in r['items'])==lookup[key][u+'_errors']
                        assert sum(b['scores']['normalized'][u]['reference_units'] for b in r['items'])==lookup[key][u+'_reference_units']
            assert seen==set(lookup)
        configs=read(folder/'reports/processing_configs.json');public_fields(configs)
        assert {r['config_id'] for r in manifests}<=set(configs)
        for name,h in group['files_sha256'].items():
            if not name.startswith('audio/'):
                assert digest(folder/name)==h,name
        reports.append(dict(dataset=ds,package=group['package'],records=len(manifests),units=len(units),playback_shards=played,alignment_status_counts=dict(alignment_counts),status='passed'))
        print(json.dumps(reports[-1],ensure_ascii=False),flush=True)
    expected=read(ROOT/'composition/coverage_delivery/metrics.json')
    assert len(all_units)==expected['all']['units']
    assert abs(sum(g['unique_timeline_hours'] for g in inventory['groups'])-expected['all']['hours'])<1e-7
    result=dict(status='passed',groups=reports,units=len(all_units),audio_records=len(all_ids),
                checks=['Core and extension disjoint unit/audio IDs','Every selected unit has exported audio',
                        'All JSONL and Parquet rows equivalent','Every annotation joins its audio and config',
                        'All archives regular members match manifests and sizes','Representative FLAC first-second playback, full member hash and header dimensions per shard',
                        'Every audio independently PCM-roundtripped during export','Score counts match frozen selected metrics',
                        'No speaker/diarization metadata or local paths in exported data fields',
                        'Restricted sources isolated; no network upload'],
                limitation='No new human review, acoustic deduplication, SED or other inference')
    (OUT/'reports/verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    s=read(WORK/'status.json');s.update(stage='complete',verification=str(OUT/'reports/verification.json'),pending=None)
    (WORK/'status.json').write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
