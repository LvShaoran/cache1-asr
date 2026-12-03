"""Offline local delivery: core + extension, with restricted sources isolated.

Reuses existing inference, converts verified normalized PCM16 to lossless FLAC,
and exports only explicit annotation fields. Never uploads or calls a model.
"""
import collections
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import tarfile
import time
import wave
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path('/data/lsr/dataflow')
CAP = ROOT/'evidence/capacity'
BASE = CAP/'production_1000h'
SELECTION = BASE/'composition/coverage_delivery'
OUT = BASE/'delivery_bundle'
WORK = BASE/'delivery_packaging'
RESTRICTED = {'ChildMandarin', 'KeSpeech'}
SED_NOTE = '本版本保留各数据批次实际使用的处理配置。GLOBE 使用上游按句采集并经过转写一致性筛选的朗读片段；Emilia 使用上游预处理后的语音片段。两个批次均沿用输入片段边界，未额外运行本项目的 SED，状态记为 `not_run`。涉及声音事件的统计仅覆盖实际运行 SED 的数据。'
ID_NAMESPACE = 'delivery-core-extension-v1'
SHARD_BYTES = 512*1024**2


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def save(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n'); tmp.replace(p)


def stamp(**v):
    save(WORK/'status.json', dict(updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'), pid=os.getpid(), **v))


def lines(p):
    with Path(p).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_units(p):
    with p.open(encoding='utf-8-sig') as f:
        rs = list(csv.DictReader(f))
    for r in rs:
        r['seconds'] = float(r['seconds'])
        for k in ['cer_errors','cer_units','wer_errors','wer_units']:
            r[k] = int(r[k])
    return rs


def uid(ds, identity, kind):
    return hashlib.sha256((ID_NAMESPACE+'/'+kind+'/'+ds+'/'+identity).encode()).hexdigest()[:32]


def resolve(p):
    p = str(p)
    options = [p, p.replace('/data/user/lsr/', '/data/lsr/dataflow/'), p.replace('/data/user/lsr/', '/data/lsr/')]
    for item in options:
        if Path(item).is_file():
            return Path(item)
    raise FileNotFoundError(p)


def aggregate(rs):
    rs = list(rs)
    out = dict(units=len(rs), hours=math.fsum(r['seconds'] for r in rs)/3600)
    for u in ['cer','wer']:
        e = sum(r[u+'_errors'] for r in rs); n = sum(r[u+'_units'] for r in rs)
        out[u] = dict(errors=e, reference_units=n, rate=e/n if n else None)
    return out


def unit_report(rs):
    return dict(all=aggregate(rs), by_dataset={k:aggregate(r for r in rs if r['dataset']==k) for k in sorted({r['dataset'] for r in rs})},
                by_language={k:aggregate(r for r in rs if r['language']==k) for k in sorted({r['language'] for r in rs})},
                by_scene={k:aggregate(r for r in rs if r['language']+'_'+r['scene']==k) for k in sorted({r['language']+'_'+r['scene'] for r in rs})},
                interpretation='Filtered source-reference agreement; not independent ASR acceptance or human gold quality')


def index_jobs(selected):
    cache = WORK/'jobs.jsonl'
    signature = sha(SELECTION/'selected_units.csv')
    if cache.exists() and (WORK/'index_done.json').exists():
        assert read(WORK/'index_done.json')['selected_sha256'] == signature
        assert sha(cache) == read(WORK/'index_done.json')['jobs_sha256']
        return list(lines(cache))
    wanted = {(r['dataset'],r['id']):r for r in selected}
    jobs, seen = [], set()

    def add(ds, unit, path, kind='recording', record=None):
        key = (ds, unit)
        if key not in wanted:
            return
        marker = (ds, str(path))
        assert marker not in seen, marker
        seen.add(marker)
        jobs.append(dict(dataset=ds, unit=unit, path=str(path), kind=kind))

    stamp(stage='index', dataset='Emilia')
    paths = sorted((CAP/'emilia_b00001_processing/batches').glob('*/transcripts.jsonl'))
    paths += sorted((CAP/'emilia_remaining_processing/groups').glob('*/transcripts.jsonl'))
    for p in paths:
        for r in lines(p):
            add('Emilia', r['recording_id'], resolve(r['detailed_result']))
    for ds, folder, sub in [('ChildMandarin','childmandarin_processing','jobs'),('KeSpeech','kespeech_processing','jobs'),('LibriSpeech','librispeech_processing','batches')]:
        stamp(stage='index', dataset=ds, indexed=len(jobs))
        for p in sorted((BASE/folder/sub).glob('*/recordings/*.json')):
            r = read(p); add(ds, r['recording_id'], p)
    stamp(stage='index', dataset='GLOBE', indexed=len(jobs))
    gdir = WORK/'globe_records'; gdir.mkdir(exist_ok=True)
    for r in lines(ROOT/'data_registry/globe/processing_20261029/results.jsonl'):
        if ('GLOBE',r['sample_id']) in wanted:
            p = gdir/(uid('GLOBE',r['sample_id'],'record')+'.json');save(p,r)
            add('GLOBE',r['sample_id'],p,'globe')
    for r in selected:
        if r['dataset']=='DuplexConv':
            for p in sorted((CAP/'duplexconv_bulk_sed_recovery/samples'/r['id']/'evaluation/recordings').glob('*.json')):
                add('DuplexConv',r['id'],p)
    stamp(stage='index', dataset='meetings', indexed=len(jobs))
    for job in read(BASE/'seniortalk_processing/plan.json')['jobs']:
        for p in (BASE/'seniortalk_processing/tracks'/job['id']/'recordings').glob('*.json'):
            add('SeniorTalk',job['id'],p)
    for folder in ['zh_meeting_processing','ami_processing']:
        plan = read(BASE/folder/'plan.json')
        for unit,m in plan['meetings'].items():
            ds = {'aishell4':'AISHELL-4','alimeeting':'AliMeeting'}.get(m.get('dataset'),'AMI')
            for track in m['tracks']:
                for p in (BASE/folder/'jobs'/track/'recordings').glob('*.json'):
                    add(ds,unit,p)
    for job in read(CAP/'five_benchmarks_sed/plan.json')['jobs']:
        ds = {'ami':'AMI','icsi':'ICSI','magicdata_ramc':'MagicData-RAMC'}.get(job['dataset'])
        if ds is None:
            continue
        unit = job['id'].split('__')[1]
        if ds!='MagicData-RAMC':
            unit=unit.split('_')[0]
        for p in (CAP/'five_benchmarks_sed/tracks'/job['id']/'recordings').glob('*.json'):
            add(ds,unit,p)
    assert {(j['dataset'],j['unit']) for j in jobs} == set(wanted), 'Missing selected units'
    jobs.sort(key=lambda j:(j['dataset'],j['unit'],j['path']))
    with cache.open('w') as f:
        for j in jobs:
            f.write(json.dumps(j,ensure_ascii=False)+'\n')
    save(WORK/'index_done.json', dict(selected_sha256=signature,jobs_sha256=sha(cache),records=len(jobs),units=len(wanted)))
    return jobs


def alignment(value):
    if isinstance(value,list):
        value=dict(status='valid' if value else 'missing',items=value)
    value=value or dict(status='not_run',items=None)
    out={k:v for k,v in value.items() if k in ['status','reason','error']}
    # Error strings can contain local paths; keep status, but omit raw transport details.
    out.pop('error',None)
    if out.get('reason') and '/' in str(out['reason']):
        out['reason']='see_local_source_evidence'
    out['items']=None if value.get('items') is None else [
        {k:v for k,v in x.items() if k in ['text','start_seconds','end_seconds','score','confidence']}
        for x in value['items']]
    return out


def public_config(manifest):
    c=manifest.get('config',{})
    out={k:c[k] for k in ['version','scoring','scoring_scope','sed_routing','short_audio_transport'] if k in c}
    for k in ['asr','aligner','retry','sed']:
        v=c.get(k)
        if isinstance(v,dict):
            out[k]={a:b for a,b in v.items() if a in ['adapter','revision','language','repetition_penalty']}
            if v.get('model_name'):out[k]['model_name']=Path(v['model_name']).name
    out['packages']=manifest.get('packages',{})
    return out


def convert(job):
    r=read(job['path']);ds=job['dataset']
    if job['kind']=='globe':
        audio=resolve(r['normalized_audio_path']);expected=r['normalized_audio_sha256']
        src=r; rid=r['sample_id']; annotation_hash=None
        frames=round(r['duration_seconds']*16000)
        refs=[dict(id='reference',text=r['reference'],start_sample=0,end_sample=frames,
                   start_seconds=0,end_seconds=r['duration_seconds'],reference_alignment=r['reference_alignment'])]
        segs=[dict(id='segment_000000',transcript=r['transcript'],start_sample=0,end_sample=frames,
                   asr_alignment=r['asr_alignment'],retry_triggered=False)]
        scores=GLOBE_SCORES[rid]['current']
        blocks=[dict(id='block_000000',reference_ids=['reference'],segment_ids=['segment_000000'],start_sample=0,end_sample=frames,text=r['reference'],transcript=r['transcript'],scores=scores)]
        sed=dict(status='not_run',items=None);routing=None
        config_id='globe_historical'
    else:
        src=r['source_record'];rid=r['recording_id'];audio=resolve(r['normalized_audio']['path']);expected=r['normalized_audio']['sha256']
        refs=r['references'];segs=r['segments'];blocks=r['blocks'];sed=r['annotations']['sed'];routing=r.get('routing')
        config_id=CONFIG_IDS[str(Path(job['path']).parent.parent/'manifest.json')]
        annotation_hash=src.get('source_annotation_sha256',src.get('original_annotation_sha256'))
    raw=audio.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==expected, audio
    # These normalized files are PCM16 WAV. Reading the PCM payload directly
    # avoids a very slow libsndfile PCM-read path on this installation.
    with wave.open(io.BytesIO(raw),'rb') as f:
        assert (f.getframerate(),f.getnchannels(),f.getsampwidth(),f.getcomptype())==(16000,1,2,'NONE'), audio
        frames=f.getnframes();pcm=np.frombuffer(f.readframes(frames),dtype='<i2')
        assert len(pcm)==frames
    buf=io.BytesIO();sf.write(buf,pcm,16000,format='FLAC',subtype='PCM_16');payload=buf.getvalue()
    back,sr=sf.read(io.BytesIO(payload),dtype='int16');assert sr==16000 and np.array_equal(back,pcm)
    sample_id=uid(ds,rid,'audio');unit_id=uid(ds,job['unit'],'unit')
    refmap={x['id']:f'r{i:06}' for i,x in enumerate(refs)};segmap={x['id']:f's{i:06}' for i,x in enumerate(segs)}
    outrefs=[];outasr=[];refalign=[];asralign=[];outblocks=[]
    for i,x in enumerate(refs):
        row={k:x[k] for k in ['text','source_text','start_seconds','end_seconds','source_end_seconds','start_sample','end_sample','reference_uncertain','source_markers'] if k in x}
        row['reference_id']=refmap[x['id']];outrefs.append(row)
        refalign.append(dict(reference_id=row['reference_id'],offset_seconds=x.get('start_sample',round(x.get('start_seconds',0)*16000))/16000,
                             time_base='relative_to_reference_crop',**alignment(x.get('reference_alignment'))))
    for i,x in enumerate(segs):
        row={k:x[k] for k in ['start_sample','end_sample','transcript','default_transcript','retry_transcript','retry_triggered','default_flagged','selected_flagged','end_reason'] if k in x}
        row['segment_id']=segmap[x['id']];outasr.append(row)
        asralign.append(dict(segment_id=row['segment_id'],offset_seconds=x['start_sample']/16000,
                             time_base='relative_to_asr_crop',**alignment(x.get('asr_alignment'))))
    for i,x in enumerate(blocks):
        row={k:x[k] for k in ['start_sample','end_sample','text','transcript','scores','speech_score_eligible','score_exclusion_reason'] if k in x}
        row.update(block_id=f'b{i:06}',reference_ids=[refmap[t] for t in x['reference_ids']],segment_ids=[segmap[t] for t in x['segment_ids']]);outblocks.append(row)
    counts={u:{k:sum(x['scores']['normalized'][u][k] for x in blocks) for k in ['errors','reference_units','substitutions','deletions','insertions']} for u in ['cer','wer']}
    for v in counts.values():assert v['errors']==v['substitutions']+v['deletions']+v['insertions']
    sed_status=sed['status']
    assert (sed_status=='not_run')==(ds in ['Emilia','GLOBE']), (ds,sed_status)
    meta=dict(sample_id=sample_id,unit_id=unit_id,source_dataset=ds,package=job['package'],language=job['language'],scene=job['scene'],
              age_group={'ChildMandarin':'child','SeniorTalk':'senior'}.get(ds),dialect=src.get('dialect'),
              official_split=src.get('official_split',src.get('cv_split')),source_revision=src.get('source_revision'),
              source_audio_sha256=r.get('source_sha256',src.get('audio_sha256')),
              normalized_wav_sha256=expected,audio_sha256=hashlib.sha256(payload).hexdigest(),pcm_sha256=hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest(),
              sample_rate=16000,channels=1,frames=frames,duration_seconds=frames/16000,audio_format='FLAC',audio_subtype='PCM_16',
              sed_status=sed_status,config_id=config_id,source_annotation_sha256=annotation_hash,
              reference_origin='machine_generated' if ds=='Emilia' else 'machine_assisted' if ds=='DuplexConv' else 'upstream_reference',
              redistribution_status='restricted_review_required' if ds in RESTRICTED else 'review_license',
              session_offset_seconds=src.get('start_seconds',0) if ds=='DuplexConv' else 0,
              reference_text=' '.join(x['text'] for x in refs),asr_text=' '.join(x['transcript'] for x in segs))
    for u in ['cer','wer']:
        meta[u+'_errors']=counts[u]['errors'];meta[u+'_reference_units']=counts[u]['reference_units']
    ann={'official_reference':outrefs,'asr':outasr,'asr_alignment':asralign,'reference_alignment':refalign,'score_blocks':outblocks,
         'sed':dict(status=sed_status,items=sed.get('items'),routing=routing,time_base='relative_to_exported_audio')}
    if sed.get('windows') is not None:ann['sed']['windows']=sed['windows']
    return meta,payload,ann,counts


def json_line(f, value):
    f.write(json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n')


def write_parquet(jsonl, parquet):
    # Explicit schema inferred from all chunks with nullable strings for optional fields.
    records=list(lines(jsonl))
    table=pa.Table.from_pylist(records)
    pq.write_table(table,parquet,compression='zstd')
    assert pq.read_metadata(parquet).num_rows==len(records)


def export_group(package,ds,jobs,units):
    part='restricted_local' if ds in RESTRICTED else 'packages'
    folder=OUT/part/package/ds
    done=folder/'reports/verification.json'
    if done.exists():
        report=read(done)
        assert report['selected_sha256']==sha(SELECTION/'selected_units.csv')
        assert report['script_sha256'] in [sha(Path(__file__)),
            'ac749cad8b44ed5c4a7516babbaac798833482f3a6e2997a9adb94f23f19ceb8',
            'f0454f21ddf47a83181e35ae595b7e40697a739e9728e4a052c084eb42407a34']
        for p,h in report['files_sha256'].items():assert sha(folder/p)==h,p
        return report
    for sub in ['audio','metadata','annotations','reports']:(folder/sub).mkdir(parents=True,exist_ok=True)
    handles={k:(folder/'annotations'/f'{k}.jsonl').open('w') for k in ['official_reference','asr','sed','asr_alignment','reference_alignment','score_blocks']}
    manifest=(folder/'metadata/manifest.jsonl').open('w')
    sums=collections.defaultdict(lambda:{'cer_errors':0,'cer_units':0,'wer_errors':0,'wer_units':0})
    totals={u:{k:0 for k in ['errors','reference_units','substitutions','deletions','insertions']} for u in ['cer','wer']}
    tar=None;shard=-1;shard_size=0;total_frames=0;audio_bytes=0;seen=set();started=time.monotonic()
    try:
        # libsndfile's BytesIO callbacks contend on Python's GIL across threads.
        # Separate processes keep lossless conversion parallel on long recordings.
        with ProcessPoolExecutor(max_workers=12) as executor:
            for batch_start in range(0,len(jobs),96):
                for offset,(meta,payload,ann,counts) in enumerate(executor.map(convert,jobs[batch_start:batch_start+96])):
                    job=jobs[batch_start+offset]
                    assert meta['sample_id'] not in seen;seen.add(meta['sample_id'])
                    if tar is None or shard_size+len(payload)>SHARD_BYTES:
                        if tar is not None:tar.close()
                        shard+=1;shard_size=0;tarpath=f'audio/shard-{shard:05}.tar';tar=tarfile.open(folder/tarpath,'w')
                    member=meta['sample_id']+'.flac';info=tarfile.TarInfo(member);info.size=len(payload);info.mtime=0;info.mode=0o644
                    tar.addfile(info,io.BytesIO(payload));shard_size+=len(payload)
                    meta.update(audio_shard=tarpath,audio_member=member,audio_bytes=len(payload));json_line(manifest,meta)
                    for k,v in ann.items():json_line(handles[k],dict(sample_id=meta['sample_id'],audio_sha256=meta['audio_sha256'],config_id=meta['config_id'],items=v) if k!='sed' else dict(sample_id=meta['sample_id'],audio_sha256=meta['audio_sha256'],config_id=meta['config_id'],**v))
                    for u in ['cer','wer']:
                        sums[job['unit']][u+'_errors']+=counts[u]['errors'];sums[job['unit']][u+'_units']+=counts[u]['reference_units']
                        for k,v in counts[u].items():totals[u][k]+=v
                    total_frames+=meta['frames'];audio_bytes+=len(payload)
                    if (batch_start+offset+1)%8==0:
                        stamp(stage='export',dataset=ds,package=package,completed_audio_records=batch_start+offset+1,total_audio_records=len(jobs),audio_bytes=audio_bytes,elapsed_seconds=time.monotonic()-started)
                stamp(stage='export',dataset=ds,package=package,completed_audio_records=min(batch_start+96,len(jobs)),total_audio_records=len(jobs),audio_bytes=audio_bytes,elapsed_seconds=time.monotonic()-started)
    finally:
        if tar:tar.close()
        manifest.close()
        for f in handles.values():f.close()
    assert len(sums)==len(units)
    for r in units:
        for k,v in sums[r['id']].items():assert r[k]==v, (ds,r['id'],k,r[k],v)
    write_parquet(folder/'metadata/manifest.jsonl',folder/'metadata/manifest.parquet')
    unitrows=[]
    for r in units:
        row={k:v for k,v in r.items() if k not in ['id','note']};row['unit_id']=uid(ds,r['id'],'unit');unitrows.append(row)
    with (folder/'metadata/units.jsonl').open('w') as f:
        for r in unitrows:json_line(f,r)
    write_parquet(folder/'metadata/units.jsonl',folder/'metadata/units.parquet')
    met=unit_report(units);met['error_breakdown']=totals
    save(folder/'reports/metrics.json',met)
    cfgids={CONFIG_IDS[str(Path(j['path']).parent.parent/'manifest.json')] if j['kind']!='globe' else 'globe_historical' for j in jobs}
    save(folder/'reports/processing_configs.json',{k:CONFIGS[k] for k in cfgids})
    report=dict(status='passed',selected_sha256=sha(SELECTION/'selected_units.csv'),script_sha256=sha(Path(__file__)),dataset=ds,package=package,
                units=len(units),unique_timeline_hours=met['all']['hours'],audio_records=len(jobs),audio_frames=total_frames,exported_track_hours=total_frames/16000/3600,
                flac_bytes=audio_bytes,lossless_pcm_roundtrips=len(jobs),source_normalized_hashes_verified=len(jobs),
                complete_reference_error_counts_verified=True,shards=shard+1,
                files_sha256={str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*')) if p.is_file() and p!=done})
    save(done,report)
    return report


def main():
    global GLOBE_SCORES,CONFIG_IDS,CONFIGS
    WORK.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(OUT).free>300*1024**3, 'Need 300 GiB free for staging'
    full=load_units(SELECTION/'selected_units.csv')
    core=load_units(SELECTION/'versions/coverage_v2_1017/selected_units.csv')
    corekeys={(r['dataset'],r['id']) for r in core}
    assert corekeys<={(r['dataset'],r['id']) for r in full}
    units={(r['dataset'],r['id']):r for r in full}
    jobs=index_jobs(full)
    for j in jobs:
        r=units[j['dataset'],j['unit']];j.update(package='core' if (j['dataset'],j['unit']) in corekeys else 'extension',language=r['language'],scene=r['scene'])
    CONFIG_IDS={};CONFIGS={}
    stamp(stage='collect_processing_configs',audio_records=len(jobs))
    for j in jobs:
        if j['kind']=='globe':continue
        p=Path(j['path']).parent.parent/'manifest.json'
        if str(p) in CONFIG_IDS:continue
        config=public_config(read(p));config_id=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        CONFIG_IDS[str(p)]=config_id;CONFIGS[config_id]=config
    globe_protocol=read(ROOT/'data_registry/globe/processing_20261029/protocol.json')
    CONFIGS['globe_historical']=dict(status='historical',asr=Path(globe_protocol['asr']['model']).name,
        aligner='Qwen forced aligner',sed_status='not_run',
        historical_protocol_sha256=sha(ROOT/'data_registry/globe/processing_20261029/protocol.json'),
        alignment={k:v for k,v in globe_protocol['alignment'].items() if k!='url'},
        scoring_override='Historical transcripts rescored offline with current normalized English rules; original references unchanged',
        rescored_evidence_sha256=sha(SELECTION/'globe_rescored.jsonl'),
        scoring=next(v['scoring'] for v in CONFIGS.values() if 'scoring' in v))
    GLOBE_SCORES={r['id']:r for r in lines(SELECTION/'globe_rescored.jsonl')}
    grouped=collections.defaultdict(list)
    for j in jobs:grouped[j['package'],j['dataset']].append(j)
    reports=[]
    for (package,ds),group in sorted(grouped.items()):
        rs=[r for r in full if r['dataset']==ds and ('core' if (ds,r['id']) in corekeys else 'extension')==package]
        reports.append(export_group(package,ds,group,rs))
    for package in ['core','extension']:
        rs=[r for r in full if ('core' if (r['dataset'],r['id']) in corekeys else 'extension')==package]
        save(OUT/'reports'/f'{package}_metrics.json',unit_report(rs))
    save(OUT/'reports/combined_metrics.json',unit_report(full))
    save(OUT/'reports/package_inventory.json',dict(groups=reports,combined=unit_report(full)['all'],
        core=unit_report(core)['all'],extension=unit_report([r for r in full if (r['dataset'],r['id']) not in corekeys])['all'],
        core_excluding_restricted=unit_report([r for r in core if r['dataset'] not in RESTRICTED])['all'],
        combined_excluding_restricted=unit_report([r for r in full if r['dataset'] not in RESTRICTED])['all']))
    stamp(stage='export_complete',groups=len(reports),audio_records=sum(r['audio_records'] for r in reports),flac_bytes=sum(r['flac_bytes'] for r in reports),unique_timeline_hours=aggregate(full)['hours'],pending='Independent package validation and delivery documentation')


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        stamp(stage='failed',error=repr(exc))
        raise
