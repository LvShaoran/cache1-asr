"""Acquire selected complete AliMeeting Train meetings through remote ZIP ranges.

Updated 2026-11-01. Never downloads complete archives. Source credentials remain
in the restricted temporary discovery response, absent from logs/manifests.
"""
import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import struct
import time
import wave
import zlib

import requests
import soundfile as sf

ROOT=Path('/data/lsr/dataflow')
REG=ROOT/'data_registry/alimeeting/candidates'
DISC=Path('/data/lsr/tmp/alimeeting_acquisition/discovery')
CACHE=Path('/data/lsr/.cache/dataflow_downloads/alimeeting/selected_members')
DATA=ROOT/'datasets/alimeeting/candidates'
BLOCK=8*1024*1024

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');t.replace(path)
def rank(s):return hashlib.sha256(('alimeeting-candidates-v1:'+s).encode()).hexdigest()
def status(phase,**kw):
    save(REG/'status.json',dict(status=phase,updated_at=now(),target_hours=4.5,candidate_budget_hours=5.85,
         acquisition_method='Selected ZIP members via verified HTTP ranges; no whole archive download',
         prior_pilot_review_repeated=False,new_qualified_hours_credited=0,**kw))

class Source:
    def __init__(self,label):
        self.label=label
        self.index=json.loads((DISC/(label+'_zip_index.json')).read_text())
        entries=json.loads((DISC/'ms_original_oss.json').read_text())['Data']
        self.url=next(x['Url'] for x in entries if x['Key']==f'Train_Ali_{label}.zip')
    def get(self,start,size):
        assert 0<size<=BLOCK and start>=0 and start+size<=self.index['archive_bytes']
        expected=f'bytes {start}-{start+size-1}/{self.index["archive_bytes"]}'
        for attempt in range(4):
            try:
                with requests.get(self.url,headers={'Range':f'bytes={start}-{start+size-1}',
                         'If-Match':self.index['etag'],'Accept-Encoding':'identity'},stream=True,timeout=(15,90)) as r:
                    assert r.status_code==206, f'HTTP {r.status_code}'
                    assert r.headers.get('Content-Range')==expected,'Content-Range mismatch'
                    assert r.headers.get('ETag')==self.index['etag'],'ETag mismatch'
                    data=r.raw.read(size+1)
                    assert len(data)==size,'Range length mismatch'
                    return data
            except Exception:
                if attempt==3:raise RuntimeError(f'Range fetch failed: {self.label}, offset={start}, bytes={size}') from None
                time.sleep(1+attempt)
    def metadata(self,row):
        row=dict(row,field=self.label)
        cache=REG/'member_headers'/(rank(self.label+':'+row['path'])+'.json')
        if cache.exists():
            saved=json.loads(cache.read_text())
            assert saved['source_etag']==self.index['etag'] and saved['crc32']==row['crc32']
            return saved
        h=self.get(row['offset'],min(16384,row['compressed_bytes']+1024))
        assert h[:4]==b'PK\x03\x04','Bad local ZIP signature'
        flags,method=struct.unpack_from('<HH',h,6)
        assert not flags&1 and method==row['compression']==8
        n,e=struct.unpack_from('<HH',h,26);skip=30+n+e
        assert h[30:30+n].decode('utf-8')==row['path'],'ZIP member name mismatch'
        row['data_offset']=row['offset']+skip
        if row['path'].endswith('.wav'):
            decoded=zlib.decompressobj(-15).decompress(h[skip:],65536)
            assert decoded[:4]==b'RIFF' and decoded[8:12]==b'WAVE','Unsupported WAV container'
            at=12;fmt=None;audio_bytes=None
            while at+8<=len(decoded):
                tag=decoded[at:at+4];size=struct.unpack_from('<I',decoded,at+4)[0]
                if tag==b'fmt ':fmt=struct.unpack_from('<HHIIHH',decoded,at+8)
                if tag==b'data':audio_bytes=size;break
                at+=8+size+(size%2)
            assert fmt and audio_bytes is not None,'WAV header incomplete'
            encoding,channels,rate,byte_rate,block_align,bits=fmt
            assert encoding in (1,3,65534) and rate==16000 and bits in (16,24,32)
            assert channels==(8 if self.label=='far' else 1) and audio_bytes%block_align==0
            frames=audio_bytes//block_align
            row.update(frames=frames,sample_rate=rate,channels=channels,bits_per_sample=bits,
                       wav_encoding=encoding,duration_seconds=frames/rate)
        row['source_etag']=self.index['etag'];save(cache,row)
        return row

def make_plan(sources):
    dest=REG/'sampling_plan.frozen.json'
    if dest.exists():return json.loads(dest.read_text())
    groups={}
    for label,src in sources.items():
        for row in src.index['entries']:
            m=re.search(r'R\d+_M\d+',Path(row['path']).name)
            if not m:continue
            g=groups.setdefault(m.group(),dict(meeting_id=m.group(),room_id=m.group().split('_')[0],near=[],far=[],annotations=[]))
            row=dict(row,field=label)
            if row['path'].endswith('.wav'):
                row['speaker_id']=re.search(r'SPK\d+',row['path']).group() if label=='near' else None
                g[label].append(row)
            elif row['path'].endswith('.TextGrid'):g['annotations'].append(row)
    eligible=[]
    for g in groups.values():
        if len(g['far'])!=1 or len(g['near']) not in (2,3,4):continue
        g['speaker_ids']=sorted(x['speaker_id'] for x in g['near'])
        if len(set(g['speaker_ids']))!=len(g['near']):continue
        expected={(x['field'],Path(x['path']).stem) for x in g['near']}
        expected.add(('far',g['meeting_id']))
        actual={(x['field'],Path(x['path']).stem) for x in g['annotations']}
        if expected!=actual:continue
        g['estimated_seconds']=(g['far'][0]['bytes']-44)/256000
        eligible.append(g)
    ordered=sorted(eligible,key=lambda x:rank(x['meeting_id']))
    assert ordered
    hold=ordered[0];hsp=set(hold['speaker_ids'])
    pool=[g for g in ordered[1:] if not set(g['speaker_ids'])&hsp and g['room_id']!=hold['room_id']]
    selected=[hold];rooms={hold['room_id']}
    for count in (2,3,4):
        g=next((g for g in pool if len(g['speaker_ids'])==count and g['room_id'] not in rooms),None)
        if g:selected.append(g);rooms.add(g['room_id'])
    for distinct in (True,False):
        for g in pool:
            if sum(x['estimated_seconds'] for x in selected)>=5.85*3600+1:break
            if g in selected or (distinct and g['room_id'] in rooms):continue
            selected.append(g);rooms.add(g['room_id'])
    for g in selected:
        g['collection_role']='sealed_holdout' if g is hold else 'development'
        g['source_split']='Train'
        for key in ('near','far','annotations'):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                g[key]=list(pool.map(lambda x:sources[x['field']].metadata(x),g[key]))
            for x in g[key]:
                x['local_path']=str(DATA/g['collection_role']/g['meeting_id']/x['field']/Path(x['path']).name)
        durations=[x['duration_seconds'] for x in g['near']+g['far']]
        g['track_duration_spread_seconds']=max(durations)-min(durations)
        g['near_far_alignment_status']='Not measured; retain native tracks and flag duration differences for later pipeline checks'
        # Matching source IDs establish provenance, not verified temporal alignment.
        # Native tracks may contain different leading/trailing recording margins.
        assert max(durations)/min(durations)<1.1, f'Large track duration mismatch requires inspection: {g["meeting_id"]}'
        g['duration_seconds']=max(durations)
    hours=sum(x['duration_seconds'] for x in selected)/3600
    assert hours>=5.85
    compressed=sum(x['compressed_bytes'] for g in selected for x in g['near']+g['far']+g['annotations'])
    assert compressed<8*1024**3,'Selected transfer exceeds bounded scope'
    plan=dict(created_at=now(),source_split='Train',selected=selected,candidate_hours=hours,
        compressed_member_bytes=compressed,eligible_paired_meetings=len(eligible),
        selection='Fixed SHA256 meeting order; cover 2/3/4 speakers and spread rooms before model processing; whole native paired meetings.',
        holdout='One source speaker/room-disjoint meeting, never used for development tuning.',
        count_policy='Count maximum native track duration once per source meeting; never add near/far durations. Temporal alignment remains unverified.',
        sources={k:{f:v.index[f] for f in ('source_url','archive_bytes','etag')} for k,v in sources.items()},
        license='Follow official OpenSLR CC BY-SA 4.0; ModelScope card Apache claim conflicts, not adopted.')
    save(dest,plan)
    status('selection_frozen_ready_for_member_download',candidate_hours=0,planned_candidate_hours=hours,
           selected_meetings=len(selected),planned_compressed_bytes=compressed)
    print(json.dumps({k:plan[k] for k in ('candidate_hours','compressed_member_bytes','eligible_paired_meetings')},ensure_ascii=False),flush=True)
    return plan

def acquire(row,src):
    key=rank(row['field']+':'+row['path']);folder=CACHE/key;folder.mkdir(parents=True,exist_ok=True)
    p=Path(row['local_path']);receipt=REG/'member_verification'/(key+'.json')
    if p.exists():
        assert receipt.exists(),'Existing file without receipt preserved for inspection'
        old=json.loads(receipt.read_text());assert p.stat().st_size==row['bytes'] and sha(p)==old['sha256']
        return old
    # Each compressed member is cached independently and resumed by verified blocks.
    total=row['compressed_bytes'];chunks=[]
    for start in range(0,total,BLOCK):
        size=min(BLOCK,total-start);chunk=folder/f'{start:012d}.chunk';record=chunk.with_suffix('.json')
        if chunk.exists():
            r=json.loads(record.read_text());assert chunk.stat().st_size==size and sha(chunk)==r['sha256']
            assert r['etag']==src.index['etag'] and r['archive_offset']==row['data_offset']+start
        else:
            data=src.get(row['data_offset']+start,size)
            part=chunk.with_suffix('.part');part.write_bytes(data);part.replace(chunk)
            save(record,dict(sha256=hashlib.sha256(data).hexdigest(),etag=src.index['etag'],archive_offset=row['data_offset']+start,bytes=size))
        chunks.append(chunk)
    p.parent.mkdir(parents=True,exist_ok=True);part=p.with_suffix(p.suffix+'.part')
    crc=0;written=0;hasher=hashlib.sha256();decompress=zlib.decompressobj(-15)
    with part.open('wb') as output:
        for chunk in chunks:
            with chunk.open('rb') as f:
                for compressed in iter(lambda:f.read(1024*1024),b''):
                    data=decompress.decompress(compressed);written+=len(data)
                    assert written<=row['bytes'];crc=zlib.crc32(data,crc);hasher.update(data);output.write(data)
        tail=decompress.flush();written+=len(tail);crc=zlib.crc32(tail,crc);hasher.update(tail);output.write(tail)
    assert decompress.eof and not decompress.unused_data and written==row['bytes'] and crc==row['crc32'],'ZIP member integrity failure'
    result=dict(row,sha256=hasher.hexdigest(),zip_crc_verified=True,compressed_ranges_etag_verified=True)
    if row['path'].endswith('.wav'):
        frames=0;pcm=hashlib.sha256()
        with sf.SoundFile(part) as audio:
            assert audio.frames==row['frames'] and audio.channels==row['channels'] and audio.samplerate==16000
            for b in audio.blocks(blocksize=65536,dtype='int16',always_2d=True):
                frames+=len(b);pcm.update(b.astype('<i2').tobytes())
        assert frames==row['frames'];result.update(full_decode_passed=True,decoded_pcm16le_sha256=pcm.hexdigest())
    part.replace(p);save(receipt,result)
    return result

def download(plan,sources):
    rows=[x for g in plan['selected'] for x in g['near']+g['far']+g['annotations']]
    results={}
    status('downloading_selected_meeting_members',candidate_hours=0,selected_meetings=len(plan['selected']),total_members=len(rows))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(acquire,x,sources[x['field']]):x for x in rows}
        for job in concurrent.futures.as_completed(jobs):
            r=job.result();results[(r['field'],r['path'])]=r
            status('downloading_selected_meeting_members',candidate_hours=0,verified_members=len(results),total_members=len(rows),
                   planned_candidate_hours=plan['candidate_hours'])
            print(json.dumps(dict(verified_members=len(results),total=len(rows),file=Path(r['path']).name)),flush=True)
    manifests=[]
    boundary_overruns=[]
    for g in plan['selected']:
        g=dict(g)
        for key in ('near','far','annotations'):g[key]=[results[(r['field'],r['path'])] for r in g[key]]
        intervals=0
        for ann in g['annotations']:
            raw=Path(ann['local_path']).read_bytes()
            try:text=raw.decode('utf-8-sig')
            except UnicodeDecodeError:text=raw.decode('utf-16')
            pairs=re.findall(r'intervals\s*\[\d+\]:\s*xmin\s*=\s*([\d.]+)\s*xmax\s*=\s*([\d.]+)',text)
            assert pairs,'Unsupported TextGrid layout; inspect original'
            # Each TextGrid is checked against its corresponding native audio track.
            audio=g['far'][0] if ann['field']=='far' else next(x for x in g['near'] if Path(x['path']).stem==Path(ann['path']).stem)
            for a,b in pairs:
                over=max(0.0,float(b)-audio['duration_seconds'])
                if over>0: boundary_overruns.append(dict(meeting_id=g['meeting_id'],annotation=ann['path'],seconds=over))
                assert 0<=float(a)<=float(b)<=audio['duration_seconds']+.1,'Annotation outside matching audio beyond 100 ms source-boundary tolerance'
            intervals+=len(pairs)
        g.update(annotation_intervals=intervals,annotation_outside_audio_count=0,annotation_boundary_overruns=[x for x in boundary_overruns if x['meeting_id']==g['meeting_id']],asr_status='not_run',alignment_status='not_run',
                 quality_status='candidate_only_not_qualified',prior_pilot_review_repeated=False,new_qualified_hours_credited=0)
        manifests.append(g)
    dev={s for g in manifests if g['collection_role']=='development' for s in g['speaker_ids']}
    hold={s for g in manifests if g['collection_role']=='sealed_holdout' for s in g['speaker_ids']}
    assert not dev&hold
    for role in ('all','development','sealed_holdout'):
        out=REG/('manifest.jsonl' if role=='all' else f'manifest.{role}.jsonl')
        selected=manifests if role=='all' else [g for g in manifests if g['collection_role']==role]
        out.write_text(''.join(json.dumps(g,ensure_ascii=False)+'\n' for g in selected))
    summary=dict(status='candidate_acquired_integrity_verified',updated_at=now(),meetings=len(manifests),
        candidate_hours=sum(g['duration_seconds'] for g in manifests)/3600,speakers=len(dev|hold),
        near_files=sum(len(g['near']) for g in manifests),far_files=len(manifests),
        source_split='Train',target_hours=4.5,candidate_budget_hours=5.85,
        speaker_overlap_development_holdout=0,full_decode_passed=True,annotation_outside_audio_count=0,
        annotation_boundary_overrun_count=len(boundary_overruns),annotation_boundary_overrun_max_seconds=max((x['seconds'] for x in boundary_overruns),default=0),
        zip_member_crc_verified=True,all_compressed_ranges_etag_verified=True,
        full_archive_hash_verified=False,hash_scope='Selected native files SHA256; ZIP member CRC32; source ETag per range',
        compressed_member_bytes=plan['compressed_member_bytes'],whole_archive_downloaded=False,
        new_qualified_hours_credited=0,prior_pilot_review_repeated=False,counting=plan['count_policy'])
    save(REG/'summary.json',summary);save(REG/'status.json',summary);print(json.dumps(summary),flush=True)

def main():
    os.environ.update(TMPDIR='/data/lsr/tmp',XDG_CACHE_HOME='/data/lsr/.cache')
    parser=argparse.ArgumentParser();parser.add_argument('--download',action='store_true');args=parser.parse_args()
    REG.mkdir(parents=True,exist_ok=True)
    with (REG/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sources={x:Source(x) for x in ('near','far')}
        plan=make_plan(sources)
        if args.download:download(plan,sources)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        # Never print exception URLs or signed query parameters.
        status('stopped_on_member_download_or_validation_error',error_type=type(exc).__name__,
               error=str(exc) if isinstance(exc,(AssertionError,RuntimeError)) else 'Inspect local data; credential-bearing exceptions suppressed')
        raise SystemExit(1)
