"""Bounded train-only ChildMandarin/SeniorTalk download and inventory, no inference."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import threading
import time
import traceback

ROOT=Path('/data/lsr/dataflow')
OUT=ROOT/'evidence/capacity/production_1000h/age_train_acquisition'
CACHE=Path('/data/lsr/.cache/dataflow_downloads/age_train')
LOCK=threading.Lock()
STATE={}
CONTEXT=threading.local()

def parse_senior_speakers(recording_id):
    # Keep the original recording ID/path intact; normalize only metadata IDs
    # before validation and, critically, before reserved-speaker exclusion.
    raw=[x.strip() for x in recording_id.split('-')[0].split('&')]
    if len(raw)<2 or not all(x.isascii() and x.isdigit() for x in raw):
        raise ValueError('Invalid SeniorTalk speaker identifiers')
    return [x.zfill(3) for x in raw]

def child_issue_reason(member_name,index,issues):
    sid=Path(member_name).stem
    if sid in index and member_name.endswith(('.json','.wav')):
        return None
    for issue in issues:
        if (issue.get('reason')=='missing_readable_pair' and
                issue.get('sample_id')==sid and member_name.endswith(('.json','.wav'))):
            return 'known_missing_readable_pair'
        if (issue.get('reason')=='unhandled_file_type' and issue.get('name')==member_name):
            return 'known_auxiliary_file'
    raise ValueError('Archive member absent from frozen index and known issue list')

def run_source(fn,plan):
    try:
        return fn(plan)
    except Exception as exc:
        # Capture positions and explicitly selected local context, never exception
        # strings/locals/request headers that could contain signed URLs or tokens.
        frames=[dict(file=f.filename,line=f.lineno,function=f.name)
                for f in traceback.extract_tb(exc.__traceback__)]
        name='childmandarin' if fn is child else 'seniortalk'
        detail=dict(error_type=type(exc).__name__,frames=frames,
                    context=getattr(CONTEXT,'value',{}))
        save(OUT/name/'failure.json',detail)
        state(name,stage='failed',**detail)
        raise

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)

def state(ds=None,**fields):
    with LOCK:
        timestamp=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
        if ds:STATE.setdefault('tasks',{}).setdefault(ds,{}).update(fields,updated_at=timestamp)
        else:STATE.update(fields)
        STATE.update(updated_at=timestamp,pid=os.getpid(),download_only=True,automatic_inference=False)
        save(OUT/'status.json',STATE)

def mapped(path):
    p=Path(path)
    if p.exists():return p
    if path.startswith('/data/user/lsr/'):
        p=Path(path.replace('/data/user/lsr/',str(ROOT)+'/',1))
        if p.exists():return p
    raise FileNotFoundError('Previously acquired audio unavailable')

def download(ds,cfg,item):
    import requests
    p=CACHE/ds/Path(item['path']).name;p.parent.mkdir(parents=True,exist_ok=True)
    part=p.with_suffix(p.suffix+'.part');size=item['size']
    receipt=OUT/ds/'archives'/(p.name+'.json')
    CONTEXT.value=dict(dataset=ds,stage='archive_verification',file=p.name)
    if p.exists():
        assert p.stat().st_size==size
        h=sha(p)
        if item['sha256']:assert h==item['sha256']
        if receipt.exists():assert h==json.loads(receipt.read_text())['local_sha256']
        state(ds,stage='archive_verified',file=p.name,received_bytes=size,file_bytes=size,
              archive_reused=True)
        return p
    url=f"https://hf-mirror.com/datasets/{cfg['repo']}/resolve/{cfg['revision']}/{item['path']}"
    with requests.Session() as session:
        if ds=='childmandarin':
            session.headers['Authorization']='Bearer '+Path('/data/lsr/.cache/huggingface/token').read_text().strip()
        failures=0
        while not part.exists() or part.stat().st_size<size:
            offset=part.stat().st_size if part.exists() else 0
            assert offset<size
            end=min(size-1,offset+16*1024*1024-1)
            state(ds,stage='downloading',file=p.name,received_bytes=offset,file_bytes=size)
            request_url=url if failures==0 else url+f'?download=true&offset={offset}&retry={failures}'
            try:
                with session.get(request_url,headers={'Range':f'bytes={offset}-{end}'},
                                 stream=True,timeout=(25,60)) as response:
                    response.raise_for_status()
                    if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {offset}-{end}/{size}':
                        raise requests.RequestException('Unexpected range response')
                    count=0;started=time.monotonic()
                    with part.open('ab') as f:
                        for chunk in response.iter_content(1024*1024):
                            assert count+len(chunk)<=end-offset+1
                            f.write(chunk);count+=len(chunk)
                            delay=count/(8*1024*1024)-(time.monotonic()-started)
                            if delay>0:time.sleep(delay)
                    if count!=end-offset+1:raise requests.RequestException('Incomplete range body')
                failures=0
            except requests.RequestException as e:
                failures+=1
                state(ds,stage='download_retry',file=p.name,error_type=type(e).__name__,
                      failures=failures,received_bytes=part.stat().st_size if part.exists() else 0)
                if failures>=12:raise RuntimeError(ds+' transfer failed repeatedly; partial retained') from None
                time.sleep(min(30,failures*3))
    assert part.stat().st_size==size
    h=sha(part)
    if item['sha256']:assert h==item['sha256'],'Upstream SHA256 mismatch; partial retained'
    part.replace(p)
    save(receipt,dict(path=str(p),bytes=size,local_sha256=h,upstream_sha256=item['sha256'],
                     upstream_hash_verified=bool(item['sha256']),source_path=item['path'],
                     revision=cfg['revision']))
    state(ds,stage='archive_verified',file=p.name,received_bytes=size,file_bytes=size,
          archive_reused=False)
    return p

def audio_info(payload):
    import soundfile as sf
    frames=0;pcm=hashlib.sha256()
    with sf.SoundFile(io.BytesIO(payload)) as f:
        sr=f.samplerate;channels=f.channels;expected=f.frames
        for b in f.blocks(blocksize=65536,dtype='int16',always_2d=True):
            frames+=len(b);pcm.update(b.astype('<i2',copy=False).tobytes())
    assert frames==expected and frames>0 and sr>0
    return dict(frames=frames,sample_rate=sr,channels=channels,duration_seconds=frames/sr,
                pcm_sha256=pcm.hexdigest(),audio_sha256=hashlib.sha256(payload).hexdigest(),
                full_decode_verified=True)

def export_audio(ds,rid,payload,previous):
    if rid in previous:
        old=previous[rid];path=mapped(old.get('audio_path',old.get('native_audio_path')))
        assert sha(path)==hashlib.sha256(payload).hexdigest()==old['audio_sha256']
        return path,True
    p=ROOT/'datasets'/ds/'production_train'/(rid+'.wav');p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert sha(p)==hashlib.sha256(payload).hexdigest()
    else:
        tmp=p.with_suffix('.wav.part');tmp.write_bytes(payload);tmp.replace(p)
    return p,False

def publish(ds,rows,excluded,extra=None):
    p=OUT/ds/'manifest.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.jsonl.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));tmp.replace(p)
    save(OUT/ds/'excluded.json',excluded)
    hours=sum(r['duration_seconds'] for r in rows)/3600
    v=dict(stage='complete',recordings=len(rows),available_hours=hours,
           reused_recordings=sum(r['reused_existing_audio'] for r in rows),
           reused_hours=sum(r['duration_seconds'] for r in rows if r['reused_existing_audio'])/3600,
           remaining_to_50_hours=max(0,50-hours),manifest_sha256=sha(p),
           original_split='train',excluded_recordings=len(excluded),full_decode_verified=True,
           benchmark_id_or_file_hash_overlap=0,reserved_speaker_overlap=0,
           pipeline_started=False,capacity_scope='Available source audio including reused members, counted once')
    if extra:v.update(extra)
    save(OUT/ds/'summary.json',v);state(ds,**v)

def child(plan):
    ds='childmandarin';cfg=plan[ds];ex=plan['exclusions'][ds]
    forbidden_ids=set(ex['ids']);forbidden_sp=set(ex['speakers']);forbidden_hashes=set(ex['audio_hashes'])
    path=download(ds,cfg,cfg['items'][0]);state(ds,stage='verifying_and_extracting')
    with gzip.open(cfg['index_path'],'rt') as f:index={r['sample_id']:r for r in map(json.loads,f)}
    issues_path=Path(cfg['index_path']).parent/'index_issues.json'
    issues=json.loads(issues_path.read_text())
    previous={r['sample_id']:r for r in map(json.loads,Path(cfg['prior_manifest']).open()) if r['pool']=='development_candidate'}
    rows=[];excluded=[];seen=set();seen_annotations=set();pcm_seen=set();source_issues=[]
    with tarfile.open(path,'r:') as tar:
        for m in tar:
            parts=Path(m.name).parts
            assert not Path(m.name).is_absolute() and '..' not in parts and (m.isfile() or m.isdir())
            if not m.isfile():continue
            assert parts[0]=='train' and m.size<64*1024*1024
            sid=Path(m.name).stem
            CONTEXT.value=dict(dataset=ds,stage='member_verification',member=m.name)
            reason=child_issue_reason(m.name,index,issues)
            if reason:
                with tar.extractfile(m) as f:blob=f.read()
                source_issues.append(dict(member=m.name,sample_id=sid,reason=reason,
                    bytes=m.size,sha256=hashlib.sha256(blob).hexdigest(),
                    included_in_production=False))
                continue
            if m.name.endswith('.json'):
                assert sid in index and sid not in seen_annotations;seen_annotations.add(sid)
                with tar.extractfile(m) as f:blob=f.read()
                assert hashlib.sha256(blob).hexdigest()==index[sid]['annotation_sha256']
            elif m.name.endswith('.wav'):
                assert sid in index and sid not in seen;seen.add(sid)
                r=index[sid];sp=str(r['speaker_id']).zfill(3)
                if sid in forbidden_ids or sp in forbidden_sp:
                    excluded.append(dict(id=sid,reason='reserved_id_or_speaker'));continue
                with tar.extractfile(m) as f:payload=f.read()
                v=audio_info(payload)
                assert v['frames']==r['frames'] and v['sample_rate']==r['sample_rate'] and v['channels']==1
                if v['audio_sha256'] in forbidden_hashes or v['pcm_sha256'] in pcm_seen:
                    excluded.append(dict(id=sid,reason='benchmark_hash_or_duplicate_pcm'));continue
                pcm_seen.add(v['pcm_sha256']);dest,reused=export_audio(ds,sid,payload,previous)
                ann=dest.with_suffix('.json')
                # Preserve source JSON independently from an existing pilot's annotations.
                ap=OUT/ds/'annotations'/(sid+'.json');save(ap,r['annotation'])
                rows.append(dict(dataset=ds,recording_id=sid,speaker_id=sp,language='zh',official_split='train',
                    scene='single',age_group='child',audio_path=str(dest),text=r['annotation']['text'],
                    annotation_path=str(ap),source_annotation_sha256=r['annotation_sha256'],
                    reused_existing_audio=reused,source_member=m.name,source_revision=cfg['revision'],**v))
                if len(rows)%500==0:state(ds,stage='verifying_and_extracting',verified_records=len(rows))
    assert seen==seen_annotations==set(index)
    assert {r['sample_id'] for r in source_issues if r['reason']=='known_missing_readable_pair'}=={
        r['sample_id'] for r in issues if r['reason']=='missing_readable_pair'}
    assert {r['member'] for r in source_issues if r['reason']=='known_auxiliary_file'}=={
        r['name'] for r in issues if r['reason']=='unhandled_file_type'}
    save(OUT/ds/'source_issues.json',dict(index_issues_path=str(issues_path),
        index_issues_sha256=sha(issues_path),members=source_issues))
    publish(ds,rows,excluded,dict(archive_rows=len(seen),upstream_archive_hash_available=False,
                                 known_source_issue_members=len(source_issues),
                                 archive_integrity='HTTP ranges, local SHA256, complete tar and pinned annotation/frame index checked'))

def senior(plan):
    import pyarrow.parquet as pq
    ds='seniortalk';cfg=plan[ds];ex=plan['exclusions'][ds]
    forbidden_ids=set(ex['ids']);forbidden_sp=set(ex['speakers']);forbidden_hashes=set(ex['audio_hashes'])
    previous={Path(r['filename']).stem:r for r in map(json.loads,Path(cfg['prior_manifest']).open()) if r['pool']=='development_candidate'}
    rows=[];excluded=[];seen=set();pcm_seen=set();raw_seconds=0.
    for number,item in enumerate(cfg['items']):
        path=download(ds,cfg,item)
        state(ds,stage='verifying_and_extracting',shards_done=number,total_shards=len(cfg['items']))
        pf=pq.ParquetFile(path);count=0
        for batch in pf.iter_batches(batch_size=1,columns=['path','text'],use_threads=False):
            r=batch.to_pylist()[0];name=Path(r['path']['path']).name;sid=Path(name).stem
            CONTEXT.value=dict(dataset=ds,stage='recording_verification',file=path.name,
                               recording_id=sid,source_shard_row=count)
            assert name.endswith('.wav') and sid not in seen;seen.add(sid);count+=1
            speakers=parse_senior_speakers(sid)
            payload=r['path']['bytes'];v=audio_info(payload);raw_seconds+=v['duration_seconds']
            if sid in forbidden_ids or set(speakers)&forbidden_sp:
                excluded.append(dict(id=sid,reason='reserved_session_or_speaker'));continue
            if v['audio_sha256'] in forbidden_hashes or v['pcm_sha256'] in pcm_seen:
                excluded.append(dict(id=sid,reason='benchmark_hash_or_duplicate_pcm'));continue
            pcm_seen.add(v['pcm_sha256'])
            dest,reused=export_audio(ds,sid,payload,previous)
            annotation=OUT/ds/'annotations'/(sid+'.txt');annotation.parent.mkdir(parents=True,exist_ok=True)
            assert isinstance(r['text'],str);annotation.write_text(r['text'])
            rows.append(dict(dataset=ds,recording_id=sid,speaker_ids=speakers,language='zh',official_split='train',
                scene='dialogue',age_group='senior',audio_path=str(dest),annotation_path=str(annotation),
                annotation_sha256=sha(annotation),source_shard=item['path'],source_shard_row=count-1,
                source_revision=cfg['revision'],reused_existing_audio=reused,**v))
            del payload,r,batch
        assert count==pf.metadata.num_rows
        state(ds,stage='shard_verified',shards_done=number+1,total_shards=len(cfg['items']),
              verified_recordings=len(rows),verified_available_hours=sum(r['duration_seconds'] for r in rows)/3600)
    publish(ds,rows,excluded,dict(source_recordings=len(seen),source_raw_hours=raw_seconds/3600,
                                 upstream_shard_sha256_verified=True,shards=len(cfg['items'])))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=json.loads((OUT/'plan.json').read_text())
        for p,h in plan['protected'].items():assert sha(p)==h,'Protected acquisition input changed'
        state(stage='running',target_hours_each=50,worker_sha256=sha(__file__))
        errors={}
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={pool.submit(run_source,fn,plan):name for name,fn in [('childmandarin',child),('seniortalk',senior)]}
            for future in as_completed(jobs):
                name=jobs[future]
                try:future.result()
                except Exception as e:
                    # No request bodies, tokens or signed URLs in shared status.
                    errors[name]=type(e).__name__
                    state(name,stage='failed',error_type=type(e).__name__)
        state(stage='failed' if errors else 'complete',errors=errors)
        if errors:raise SystemExit(1)

if __name__=='__main__':main()
