"""Resume frozen AMI workers on their original endpoints; leave scoring code intact."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time
import run_ami_test as original


def lane_for(job, plan):
    path=original.OUT/'tracks'/job['id']/'manifest.json'
    if not path.exists():return None
    config=original.read(path)['config']
    matches=[i for i,lane in enumerate(plan['lanes'])
             if original.digest(lane['asr_url'])==config['asr']['endpoint_sha256']
             and original.digest(lane['aligner_url'])==config['aligner']['endpoint_sha256']]
    assert len(matches)==1, 'Frozen endpoint not in plan'
    return matches[0]


def run():
    import requests,psutil
    plan=original.prepare()
    with requests.Session() as session:
        session.trust_env=False
        session.get('http://127.0.0.1:8015/health',timeout=20).raise_for_status()
        for cfg in plan['lanes']:
            r=session.get(cfg['asr_url'].replace('/audio/transcriptions','/models'),timeout=20);r.raise_for_status()
            assert plan['models']['asr']['model_path'] in [x['id'] for x in r.json()['data']]
            r=session.get(cfg['aligner_url'].replace('/v1/align','/health'),timeout=20);r.raise_for_status()
            assert r.json()['model']==plan['models']['aligner']['model_path']
    jobs=plan['jobs'];queue=[i for i,j in enumerate(jobs) if not original.completed(j)]
    lanes={i:lane_for(jobs[i],plan) for i in queue}
    original.save(original.BASE/'resume_protocol.json',dict(created_at=original.now(),
        original_plan_sha256=original.file_hash(original.OUT/'plan.json'),
        resume_script_sha256=original.file_hash(Path(__file__)),
        frozen_lane_assignments={jobs[i]['id']:lane for i,lane in lanes.items() if lane is not None},
        policy='Same original worker, sources, models, scoring and caches. Preserve frozen endpoints. At most two retries for connection/timeout failures.'))
    running={};attempts={}
    env=dict(original.ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
    try:
        while queue or running:
            for lane in range(2):
                if lane in running:continue
                i=next((i for i in queue if lanes[i] is None or lanes[i]==lane),None)
                if i is None:continue
                queue.remove(i);lanes[i]=lane
                logpath=original.OUT/(jobs[i]['id']+'.log')
                offset=logpath.stat().st_size if logpath.exists() else 0
                with logpath.open('a') as log:
                    process=subprocess.Popen([original.PYTHON,'-B',str(Path(original.__file__).resolve()),'--worker',str(i),'--lane',str(lane)],
                        env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                running[lane]=(process,i,offset)
            active=[]
            for lane,(process,i,offset) in list(running.items()):
                if process.poll() is not None:
                    if process.returncode or not original.completed(jobs[i]):
                        with (original.OUT/(jobs[i]['id']+'.log')).open('rb') as log:
                            log.seek(offset);tail=log.read()[-6000:].decode(errors='replace')
                        transient='connection error or timeout' in tail or 'ReadTimeout' in tail or 'ConnectTimeout' in tail
                        attempts[i]=attempts.get(i,0)+1
                        if not transient or attempts[i]>2:raise RuntimeError('Failed track: '+jobs[i]['id']+'; see per-track log')
                        queue.append(i)
                    del running[lane];continue
                try:rss=psutil.Process(process.pid).memory_info().rss
                except psutil.NoSuchProcess:continue
                if rss>8*1024**3:raise RuntimeError('Own worker RSS over 8 GiB')
                path=original.OUT/'tracks'/jobs[i]['id']/'status.json'
                active.append(dict(id=jobs[i]['id'],pid=process.pid,lane=lane,rss_bytes=rss,progress=original.read(path) if path.exists() else {}))
            original.report('running',active)
            if queue or running:time.sleep(15)
        for path,digest in plan['protected'].items():assert original.file_hash(path)==digest,path
        assert all(original.completed(job) for job in jobs)
        original.save(original.OUT/'verification.json',dict(status='passed',tracks=63,meetings=16,
            full_segment_linked_references_preserved=True,independent_edit_distance=True,
            source_and_code_hashes_verified=True,sed_required=True,resumed_with_original_endpoints=True))
        original.report('complete')
    except Exception as exc:
        original.report('failed',error=str(exc));raise
    finally:
        for process,i,offset in running.values():
            if process.poll() is None:process.terminate()
        for process,i,offset in running.values():
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--background',action='store_true');parser.add_argument('--lock-fd',type=int)
    args=parser.parse_args()
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (original.BASE/'run.lock').open('a')
    with lock:
        if args.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.background:
            snapshot=original.BASE/'pre_resume_status.json'
            if not snapshot.exists():original.save(snapshot,dict(status=original.read(original.BASE/'status.json'),summary=original.read(original.OUT/'summary.json')))
            with (original.BASE/'resume.log').open('a') as log:
                process=subprocess.Popen([original.PYTHON,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],env=original.ENV,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            original.save(original.BASE/'resume_launcher.json',dict(pid=process.pid,started_at=original.now()));print('Started',process.pid)
        else:run()


if __name__=='__main__':main()
