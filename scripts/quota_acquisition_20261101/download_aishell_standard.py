"""Bounded standard-URL fallback. Global pacing avoids resolver request bursts."""
import concurrent.futures as cf
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from audio_utils import file_sha

REG=Path('/data/lsr/dataflow/data_registry/aishell1/candidates_20261101')
ROWS=[json.loads(l) for l in (REG/'selection.frozen.jsonl').read_text().splitlines()]
PLAN=json.loads((REG/'sampling_plan.frozen.json').read_text())
BASE='https://hf-mirror.com/datasets/'+PLAN['source_repo']+'/resolve/'+PLAN['revision']+'/'
lock=threading.Lock();next_start=0.;cooldown_until=0.

def pace():
    global next_start
    with lock:
        now=time.monotonic();start=max(now,next_start,cooldown_until);next_start=start+.125
    delay=start-time.monotonic()
    if delay>0:time.sleep(delay)

def get(r):
    global cooldown_until
    p=Path(r['audio_path']);part=Path(str(p)+'.part')
    if p.exists():
        assert file_sha(p)==r['source_audio_sha256'];return True
    assert not r['reused_pilot'],'Do not redownload existing pilot'
    if part.exists() and part.stat().st_size==r['source_bytes'] and file_sha(part)==r['source_audio_sha256']:
        part.replace(p);return True
    p.parent.mkdir(parents=True,exist_ok=True)
    pace()
    a=subprocess.run(['/usr/bin/curl','-q','-fLsS','--retry','3','--retry-max-time','120','--connect-timeout','15','--max-time','90','--max-filesize',str(r['source_bytes']),BASE+r['source_path']+'?download=true','-o',str(part),'-w','%{http_code}'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    if a.returncode==0 and part.exists() and part.stat().st_size==r['source_bytes'] and file_sha(part)==r['source_audio_sha256']:
        part.replace(p);return True
    if a.stdout.strip()=='429':
        with lock:cooldown_until=max(cooldown_until,time.monotonic()+60)
    print(json.dumps({'sample_id':r['sample_id'],'curl_exit':a.returncode,'http':a.stdout.strip(),'status':'retry_pending'}),flush=True)
    return False

def main():
    pending=ROWS
    for round_number in range(4):
        failed=[];completed=0
        with cf.ThreadPoolExecutor(max_workers=128) as pool:
            futures={pool.submit(get,r):r for r in pending}
            for f in cf.as_completed(futures):
                if not f.result():failed.append(futures[f])
                else:completed+=1
                if (completed+len(failed))%100==0:
                    status={'status':'paced_standard_acquisition','round':round_number,'completed_this_round':completed,'failed_this_round':len(failed),'round_total':len(pending),'new_qualified_hours_credited':0}
                    (REG/'acquisition_status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status),flush=True)
        if not failed:break
        pending=failed;time.sleep(30)
    else:raise RuntimeError('Some candidate transfers remain incomplete; partials preserved')
    print('All frozen candidate native files are present and match fixed source hashes.',flush=True)
    subprocess.run(['/usr/bin/python3','-B',str(Path(__file__).with_name('acquire_aishell.py'))],check=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        (REG/'acquisition_status.json').write_text(json.dumps({'status':'failed','error':str(e),'new_qualified_hours_credited':0},indent=2)+'\n');raise
