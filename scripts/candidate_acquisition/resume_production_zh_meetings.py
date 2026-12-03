"""Whole-train-meeting acquisition, explicit benchmark/group isolation and disk guard."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import soundfile as sf
import requests
import acquire_alimeeting_members as ali

ROOT=Path('/data/lsr/dataflow');OUT=ROOT/'evidence/capacity/production_1000h/zh_meeting_acquisition'
DATA=ROOT/'datasets/zh_meetings/production_train';TMP=Path('/data/lsr/tmp/candidate_acquisition')
MIN_FREE=500*1024**3
read=lambda p:json.loads(Path(p).read_text())
rows=lambda p:[json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
sha=ali.sha;save=ali.save

def space(extra=0):
    free=shutil.disk_usage(ROOT).free
    if free<MIN_FREE+extra:raise RuntimeError('Free space guard: need 500 GiB reserve plus pending file')
    return free

def state(stage,**kw):
    save(OUT/'status.json',dict(stage=stage,updated_at=ali.now(),pid=os.getpid(),free_bytes=shutil.disk_usage(ROOT).free,minimum_free_bytes=MIN_FREE,**kw))

class Source(ali.Source):
    def __init__(self):
        self.label='near';self.index=read(ali.DISC/'near_zip_index.json')
        response=requests.get('https://modelscope.cn/api/v1/datasets/modelscope/AliMeeting/oss/tree/',
            params={'MaxLimit':1000,'Revision':'master','Recursive':'True','FilterDir':'False'},timeout=60)
        response.raise_for_status();data=response.json()['Data']
        self.url=next(r['Url'] for r in data if r['Key']=='Train_Ali_near.zip')
        # Fresh URL, frozen archive identity; never log ephemeral credentials.
        self.get(0,64)
    def get(self,start,size):
        space(size);return super().get(start,size)

def configure():
    ali.REG=OUT/'ali';ali.CACHE=Path('/data/lsr/.cache/dataflow_downloads/production_zh_meetings')
    ali.DATA=DATA/'alimeeting'

def prepare(src):
    if (OUT/'plan.json').exists():
        p=read(OUT/'plan.json')
        for f,h in p['protected'].items():assert sha(f)==h,f
        return p
    protected={};exclusions=[]
    def protect(p):protected[str(p)]=sha(p)
    benchmark=ROOT/'evidence/capacity/benchmark_composition/reproduction/recordings.jsonl';protect(benchmark)
    bench=rows(benchmark);bh={r['audio_sha256_recorded'] for r in bench if r.get('audio_sha256_recorded')}
    ahold=ROOT/'data_registry/aishell4/candidates/manifest.sealed_holdout.jsonl';protect(ahold)
    b4={r['session_id'] or r['recording_id'] for r in bench if r['composition_dataset']=='aishell4'}
    # Keep the original conservative recording-group convention, including broad S-date groups.
    forbidden_groups={r.split('S')[0] for r in b4}|{r['group_id'] for r in rows(ahold)}
    meta=ROOT/'data_registry/aishell4/candidates/metadata.jsonl';protect(meta)
    treepath=TMP/'aishell4_tree.json';protect(treepath);tree={r['path']:r for r in read(treepath) if r['type']=='file'}
    revision=read(TMP/'aishell4.source')['sha'];protect(TMP/'aishell4.source')
    existing={r['meeting_id']:r for r in rows(ROOT/'data_registry/aishell4/candidates/manifest.jsonl')}
    selected=[]
    for r in sorted(rows(meta),key=lambda x:x['meeting_id']):
        sid=r['meeting_id']
        if sid.split('S')[0] in forbidden_groups:
            exclusions.append(dict(dataset='aishell4',id=sid,reason='benchmark_or_sealed_recording_group'));continue
        member=next((k for k in tree if k.startswith(r['split']+'/') and k.endswith('/'+sid+'.flac')),None)
        assert member
        item=tree[member];assert item['lfs']['oid'] not in bh
        protect(r['textgrid_path']);assert sha(r['textgrid_path'])==r['sha256']
        p=existing[sid]['audio_path'] if sid in existing else str(DATA/'aishell4'/(sid+'.flac'))
        selected.append(dict(dataset='aishell4',meeting_id=sid,official_split=r['split'],duration_seconds=r['duration_seconds'],
            audio_path=p,source_member=member,source_revision=revision,bytes=item['size'],audio_sha256=item['lfs']['oid'],
            annotation_path=r['textgrid_path'],annotation_sha256=r['sha256'],reused=sid in existing))
    base_hours=sum(r['duration_seconds'] for r in selected)/3600
    b_ali={r['session_id'] for r in bench if r['composition_dataset'].startswith('alimeeting')}
    bsp={r['speaker_id'] for r in bench if r['composition_dataset'].startswith('alimeeting') and r.get('speaker_id')}
    held=ROOT/'data_registry/alimeeting/candidates/manifest.sealed_holdout.jsonl';protect(held);hold=rows(held)
    forbidden_rooms={r['room_id'] for r in hold};b_ali|={r['meeting_id'] for r in hold};bsp|={s for r in hold for s in r['speaker_ids']}
    old={r['meeting_id']:r for r in rows(ROOT/'data_registry/alimeeting/candidates/manifest.jsonl')}
    groups={}
    for r in src.index['entries']:
        m=re.search(r'R\d+_M\d+',r['path'])
        if not m:continue
        g=groups.setdefault(m[0],dict(dataset='alimeeting',meeting_id=m[0],room_id=m[0].split('_')[0],near=[],annotations=[],official_split='Train'))
        if r['path'].endswith('.wav'):
            g['near'].append(dict(r,speaker_id=re.search(r'SPK\d+',r['path'])[0]))
        elif r['path'].endswith('.TextGrid'):g['annotations'].append(r)
    total=base_hours;ali_selected=[]
    for g in sorted(groups.values(),key=lambda x:(x['meeting_id'] not in old,hashlib.sha256(('production-zh-v1:'+x['meeting_id']).encode()).hexdigest())):
        sid=g['meeting_id'];speakers={r['speaker_id'] for r in g['near']}
        if sid in b_ali or g['room_id'] in forbidden_rooms or speakers&bsp:
            exclusions.append(dict(dataset='alimeeting',id=sid,reason='benchmark_or_sealed_meeting_room_speaker'));continue
        assert len(g['near']) in [2,3,4] and {Path(x['path']).stem for x in g['near']}=={Path(x['path']).stem for x in g['annotations']}
        g['speaker_ids']=sorted(speakers);g['reused']=sid in old
        if sid in old:
            previous=old[sid];g['near']=previous['near'];g['annotations']=[a for a in previous['annotations'] if a['field']=='near']
        else:
            for key in ['near','annotations']:
                g[key]=[src.metadata(r) for r in g[key]]
                for r in g[key]:r['local_path']=str(DATA/'alimeeting'/sid/Path(r['path']).name)
        g['duration_seconds']=max(r['duration_seconds'] for r in g['near'])
        total+=g['duration_seconds']/3600;ali_selected.append(g)
        if total>=125:break
    assert total>=125,('Insufficient isolated meetings',total)
    transfer=sum(r['bytes'] for r in selected if not r['reused'])+sum(r['compressed_bytes'] for g in ali_selected if not g['reused'] for r in g['near']+g['annotations'])
    assert transfer<200*1024**3;space(transfer*3)
    protect(Path(__file__));protect(Path(ali.__file__));protect(ali.DISC/'near_zip_index.json')
    p=dict(version='production-zh-meeting-v1',created_at=ali.now(),target_hours=125,planned_hours=total,aishell4_hours=base_hours,
        alimeeting_hours=total-base_hours,aishell4=selected,alimeeting=ali_selected,protected=protected,
        estimated_new_transfer_bytes=transfer,excluded=exclusions,benchmark_hashes=sorted(bh),
        benchmark_aishell4_groups=sorted(forbidden_groups),benchmark_alimeeting_sessions=sorted(b_ali),reserved_alimeeting_speakers=sorted(bsp),
        source_coverage='Cached fixed-version AISHELL-4 train annotation inventory; AliMeeting official Train near',
        counting='One native meeting timeline; no multi-track duplicate hours',speaker_isolation_aishell4='Global identity unavailable; conservative recording groups excluded',
        inference=False,selection='Whole meetings, no score selection; reuse existing eligible recordings')
    save(OUT/'plan.json',p);return p

def get_aishell(r):
    p=Path(r['audio_path']);space(r['bytes']*2)
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True);part=p.with_suffix('.flac.part')
        url=f'https://hf-mirror.com/datasets/AISHELL/AISHELL-4/resolve/{r["source_revision"]}/{r["source_member"]}'
        for attempt in range(5):
            result=subprocess.run(['curl','-q','-fLsS','--retry','2','--connect-timeout','20','--max-time','900','--limit-rate','8M',
                '--max-filesize',str(r['bytes']),'-C','-','-o',str(part),url],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if result.returncode==0 and part.stat().st_size==r['bytes']:break
            space(r['bytes']);time.sleep(2)
        assert part.exists() and part.stat().st_size==r['bytes'] and sha(part)==r['audio_sha256'],'AISHELL transfer/hash failed'
        part.replace(p)
    assert p.stat().st_size==r['bytes'] and sha(p)==r['audio_sha256'] and sha(r['annotation_path'])==r['annotation_sha256']
    count=0
    with sf.SoundFile(p) as f:
        assert f.samplerate==16000 and f.channels==8
        for block in f.blocks(65536,dtype='int16'):count+=len(block)
        assert count==f.frames
    return dict(r,frames=count,sample_rate=16000,channels=8,full_decode_verified=True,
        annotation_duration_seconds=r['duration_seconds'],duration_seconds=count/16000,
        annotation_audio_duration_delta_seconds=r['duration_seconds']-count/16000,
        annotation_timing_review_required=abs(count/16000-r['duration_seconds'])>=.01)

def get_ali(g,src):
    result=dict(g)
    for key in ['near','annotations']:
        result[key]=[]
        for r in g[key]:
            space(r['bytes']*2)
            if g['reused']:
                assert sha(r['local_path'])==r['sha256'];v=r
            else:v=ali.acquire(r,src)
            result[key].append(v)
    for ann in result['annotations']:
        t=Path(ann['local_path']).read_bytes()
        try:text=t.decode('utf-8-sig')
        except UnicodeDecodeError:text=t.decode('utf-16')
        pairs=re.findall(r'intervals\s*\[\d+\]:\s*xmin\s*=\s*([\d.]+)\s*xmax\s*=\s*([\d.]+)',text);assert pairs
        audio=next(r for r in result['near'] if Path(r['path']).stem==Path(ann['path']).stem)
        assert all(0<=float(a)<=float(b)<=audio['duration_seconds']+.1 for a,b in pairs)
    return dict(result,full_decode_verified=True)

def run():
    configure();state('preparing');src=Source();plan=prepare(src)
    all_jobs=plan['aishell4']+plan['alimeeting'];done={};failures=[]
    save(OUT/'recovery_identity.json',dict(script=__file__,sha256=sha(__file__),original_plan_sha256=sha(OUT/'plan.json'),
        reason='Preserve source annotation/audio extent mismatch; count decoded audio duration; report task failures without stale status'))
    for r in all_jobs:
        p=OUT/'receipts'/(r['dataset']+'_'+r['meeting_id']+'.json')
        if p.exists():
            v=read(p);assert v['plan_sha256']==sha(OUT/'plan.json');done[r['meeting_id']]=v['record']
    def one(r):
        v=get_aishell(r) if r['dataset']=='aishell4' else get_ali(r,src)
        hashes=[v['audio_sha256']] if r['dataset']=='aishell4' else [x['sha256'] for x in v['near']]
        assert not set(hashes)&set(plan['benchmark_hashes'])
        save(OUT/'receipts'/(r['dataset']+'_'+r['meeting_id']+'.json'),dict(plan_sha256=sha(OUT/'plan.json'),record=v));return v
    def publish(stage):
        state(stage,completed_meetings=len(done),total_meetings=len(all_jobs),verified_hours=sum(r['duration_seconds'] for r in done.values())/3600,
            planned_hours=plan['planned_hours'],estimated_new_transfer_bytes=plan['estimated_new_transfer_bytes'],failed=failures)
        p=OUT/'manifest.jsonl.tmp';p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in sorted(done.values(),key=lambda x:x['meeting_id'])));p.replace(OUT/'manifest.jsonl')
    publish('downloading')
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(one,r):r for r in all_jobs if r['meeting_id'] not in done}
        for f in as_completed(futures):
            try:
                v=f.result();done[v['meeting_id']]=v
            except Exception as e:
                failures.append(dict(meeting_id=futures[f]['meeting_id'],error_type=type(e).__name__,error='Network request failed; URL omitted' if isinstance(e,requests.RequestException) else str(e)))
            publish('downloading')
    if failures:
        publish('complete_with_failures');return
    publish('complete');save(OUT/'verification.json',dict(stage='passed',meetings=len(done),planned_hours=plan['planned_hours'],plan_sha256=sha(OUT/'plan.json')))

def main():
    p=argparse.ArgumentParser();p.add_argument('--background',action='store_true');p.add_argument('--lock-fd',type=int);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    lock=os.fdopen(a.lock_fd,'a') if a.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if a.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.background:
            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
            with (OUT/'controller.log').open('a') as log:
                child=subprocess.Popen(['/data/lsr/envs/dataflow/bin/python','-B',__file__,'--lock-fd',str(lock.fileno())],env=env,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json',dict(pid=child.pid,started_at=ali.now()));print(child.pid);return
        try:run()
        except Exception as e:state('failed',error_type=type(e).__name__,error=str(e) if not isinstance(e,requests.RequestException) else 'Network request failed; URL omitted');raise

if __name__=='__main__':main()
