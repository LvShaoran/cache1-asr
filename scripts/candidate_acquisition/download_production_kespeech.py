"""Normal Baidu public-share download; resume and verify official contiguous volumes."""
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.parse import unquote
import requests

BASE=Path('/data/lsr');OUT=BASE/'dataflow/evidence/capacity/production_1000h/kespeech_acquisition'
PRIVATE=BASE/'tmp/kespeech_download';DATA=BASE/'.cache/dataflow_downloads/kespeech_official'
MIN_FREE=500*1024**3;RATE=8*1024**2
URL='https://pan.baidu.com/s/1VaHniaQDVht30TZg3RAwCA'
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2));t.replace(p)
def now():return datetime.now(timezone.utc).isoformat()
def state(stage,**kw):save(OUT/'status.json',dict(stage=stage,updated_at=now(),pid=os.getpid(),free_bytes=shutil.disk_usage(BASE).free,
    minimum_free_bytes=MIN_FREE,target_train_dialect_hours=50,download_only=True,**kw))
def space(extra=0):
    if shutil.disk_usage(BASE).free<MIN_FREE+extra:raise RuntimeError('Free space below 500 GiB reserve plus pending file')
def hashes(p):
    sha=hashlib.sha256();md5=hashlib.md5()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):sha.update(b);md5.update(b)
    return dict(sha256=sha.hexdigest(),md5=md5.hexdigest())
def session():
    s=requests.Session();s.headers.update({'User-Agent':'Mozilla/5.0','Referer':URL})
    for k,v in read(PRIVATE/'cookies.json').items():s.cookies.set(k,v,domain='.baidu.com')
    return s
def link(s,d,f):
    params={'shareid':d['shareid'],'uk':d['share_uk'],'fields':'sign,timestamp','channel':'chunlei','web':1,'clienttype':0}
    r=s.get('https://pan.baidu.com/share/tplconfig',params=params,timeout=30);r.raise_for_status();a=r.json()
    assert a.get('errno')==0,'tplconfig denied'
    params.update(sign=a['data']['sign'],timestamp=a['data']['timestamp'])
    body={'encrypt':0,'product':'share','uk':d['share_uk'],'primaryid':d['shareid'],'fid_list':json.dumps([f['fs_id']]),
          'extra':json.dumps({'sekey':unquote(read(PRIVATE/'cookies.json').get('BDCLND',''))})}
    r=s.post('https://pan.baidu.com/api/sharedownload',params=params,data=body,timeout=30);r.raise_for_status();a=r.json()
    assert a.get('errno')==0 and len(a['list'])==1,'sharedownload denied: '+str(a.get('errno'))
    return a['list'][0]['dlink']

def get(s,d,f,done):
    name=f['server_filename'];assert Path(name).name==name
    dest=DATA/name;receipt=OUT/'receipts'/(name+'.json')
    if dest.exists():
        assert receipt.exists() and dest.stat().st_size==f['size']
        r=read(receipt);assert hashes(dest)['sha256']==r['sha256'];return r
    part=dest.with_suffix(dest.suffix+'.part');size=f['size'];space(size)
    for attempt in range(6):
        offset=part.stat().st_size if part.exists() else 0
        if offset==size:break
        assert offset<size
        state('downloading',file=name,received_bytes=offset,file_bytes=size,completed_files=done,attempt=attempt+1)
        try:
            u=link(s,d,f)
            with s.get(u,headers={'Range':f'bytes={offset}-','Accept-Encoding':'identity'},stream=True,timeout=(20,90)) as r:
                r.raise_for_status()
                if r.status_code==206:
                    assert r.headers.get('Content-Range')==f'bytes {offset}-{size-1}/{size}','Range response differs'
                else:assert offset==0 and r.status_code==200,'Range resume unsupported'
                assert int(r.headers.get('Content-Length',size-offset))==size-offset,'Unexpected payload size'
                start=time.monotonic();received=0;last=start
                with part.open('ab') as stream:
                    for chunk in r.iter_content(1024**2):
                        space();assert offset+received+len(chunk)<=size
                        stream.write(chunk);received+=len(chunk)
                        delay=received/RATE-(time.monotonic()-start)
                        if delay>0:time.sleep(min(delay,.25))
                        if time.monotonic()-last>10:
                            state('downloading',file=name,received_bytes=offset+received,file_bytes=size,completed_files=done,attempt=attempt+1);last=time.monotonic()
            if part.stat().st_size==size:break
        except requests.RequestException:
            if attempt==5:raise RuntimeError('Download transport failed; signed URL omitted') from None
            time.sleep(3)
    assert part.stat().st_size==size,'Incomplete download'
    h=hashes(part)
    if f.get('md5'):assert h['md5']==f['md5'],'Share file MD5 mismatch'
    part.replace(dest);r=dict(f,path=str(dest),**h,verified_at=now());save(receipt,r);return r

def run():
    DATA.mkdir(parents=True,exist_ok=True);files=read(OUT/'file_list.json');assert len(files)==11
    total=sum(f['size'] for f in files);space(total)
    save(OUT/'plan.json',dict(target_hours=50,source=URL,archive_bytes=total,file_list_sha256=hashes(OUT/'file_list.json')['sha256'],
        counting='Archive acquisition is not production capacity. Select official train Phase1 Dialect after Tasks/Metadata check.',
        excluded='All dev/test/benchmark/reserved speakers',minimum_free_bytes=MIN_FREE,rate_limit_bytes_per_second=RATE))
    s=session();d=read(PRIVATE/'share_data.json');results=[]
    for f in sorted(files,key=lambda x:(x['size']>1024**2,x['server_filename'])):
        results.append(get(s,d,f,len(results)));save(OUT/'downloaded_files.json',results)
    # Preserve downloaded author checksum/readme for archive assembly, without shell execution.
    state('archives_downloaded_pending_train_selection',completed_files=len(results),downloaded_bytes=total,
        note='All share files verified; official Tasks/Metadata and 50h selection still required. No test audio credited.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--background',action='store_true');p.add_argument('--lock-fd',type=int);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    lock=os.fdopen(a.lock_fd,'a') if a.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if a.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.background:
            with (OUT/'controller.log').open('a') as log:
                c=subprocess.Popen(['/data/lsr/envs/dataflow/bin/python','-B',__file__,'--lock-fd',str(lock.fileno())],stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json',dict(pid=c.pid,started_at=now()));print(c.pid);return
        try:run()
        except Exception as e:state('failed',error=str(e));raise
if __name__=='__main__':main()
