"""Recover the immutable meeting run using its original worker and endpoints."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import run_production_zh_meetings as original
import production_lane_recovery as scheduler

OUT = original.OUT
REC = OUT/'recovery'/'lane_pinned'
save, read = original.save, original.read
MAX_ATTEMPTS = 3


def kill_workers(running):
    for p, _, _ in running.values():
        if p.poll() is None:
            try: os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError: pass
    for p, _, _ in running.values():
        try: p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try: os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()


def run():
    import requests
    import psutil
    REC.mkdir(parents=True, exist_ok=True)
    # Original code/model/input identities are checked, not rewritten or bypassed.
    plan = original.prepare()
    plan_hash = original.file_hash(OUT/'plan.json')
    identity = dict(plan_sha256=plan_hash, original_worker=str(Path(original.__file__).resolve()),
                    recovery_code_sha256={str(p): original.file_hash(p) for p in
                        [Path(__file__).resolve(), Path(scheduler.__file__).resolve()]},
                    max_attempts_per_job=MAX_ATTEMPTS, backoff_seconds=[15, 30],
                    retry_scope='Fresh worker only on exact SED transport errors; preserve cache, config and SED',
                    failed_job_policy='Record nonretryable/exhausted errors and continue independent jobs')
    original.freeze(REC/'protocol.json', identity)
    prior = read(REC/'bindings.json') if (REC/'bindings.json').exists() else dict(plan_sha256=plan_hash, jobs={})
    assert prior['plan_sha256'] == plan_hash
    bindings = {}
    queue = []
    initial_done = []
    for i, job in enumerate(plan['jobs']):
        if original.completed(OUT, job):
            initial_done.append(job['id'])
            continue
        queue.append(i)
        manifest = OUT/'jobs'/job['id']/'manifest.json'
        lane = prior['jobs'].get(job['id'])
        if manifest.exists():
            frozen = read(manifest)
            assert frozen['input_sha256'] == original.file_hash(job['input'])
            detected = scheduler.manifest_lane(frozen, plan['lanes'])
            if lane is not None: assert lane == detected, job['id']
            lane = detected
        if lane is not None:
            assert isinstance(lane, int) and 0 <= lane < len(plan['lanes'])
            bindings[i] = lane
            prior['jobs'][job['id']] = lane
    save(REC/'bindings.json', prior)
    # Seed audit must survive another controller restart.
    if not (REC/'baseline.json').exists():
        save(REC/'baseline.json', dict(created_at=original.now(), plan_sha256=plan_hash,
                                      verified_job_ids=initial_done,
                                      pinned_partial_jobs={plan['jobs'][i]['id']: lane for i,lane in bindings.items()}))
    with requests.Session() as session:
        session.trust_env = False
        health = []
        for lane in plan['lanes']:
            for key in ['asr_url', 'aligner_url', 'sed_url']:
                r = session.get(lane[key].split('/v1/')[0]+'/health', timeout=15)
                r.raise_for_status()
                health.append(dict(lane=lane['lane_id'], service=key, status=r.status_code))
            r = session.get(lane['asr_url'].split('/v1/')[0]+'/v1/models', timeout=15)
            r.raise_for_status()
            assert plan['models']['asr']['model_path'] in [m['id'] for m in r.json()['data']]
        save(REC/'service_health.json', dict(checked_at=original.now(), endpoints=health))
    history = read(REC/'attempts.json') if (REC/'attempts.json').exists() else {}
    # Completed results take precedence; prior exhausted jobs stay explicitly failed.
    failed = []
    ready_at = {}
    running = {}
    for i in list(queue):
        rid = plan['jobs'][i]['id']
        attempts = history.get(rid, [])
        if attempts and (attempts[-1].get('terminal') or len(attempts) >= MAX_ATTEMPTS):
            failed.append(dict(job=rid, error='Previous attempt terminal or retry budget exhausted'))
            queue.remove(i)

    def publish(stage):
        active = [dict(lane=lane, pid=p.pid, job=plan['jobs'][i]['id'], attempt=n)
                  for lane,(p,i,n) in running.items()]
        state = original.report(plan, stage, active, failed)
        recovery = dict(updated_at=original.now(), stage=stage, pid=os.getpid(),
                        completed_jobs=state['completed_jobs'], active=active,
                        pending_jobs=len(queue), failed=failed,
                        transient_retries=sum(max(0,len(v)-1) for v in history.values()),
                        sed_required=True, frozen_plan_sha256=plan_hash)
        save(REC/'status.json', recovery)
        return state

    try:
        while queue or running:
            original.space()
            for lane in range(len(plan['lanes'])):
                if lane in running: continue
                i = scheduler.select_job(queue, lane, bindings, ready_at, time.monotonic())
                if i is None: continue
                job = plan['jobs'][i]
                manifest = OUT/'jobs'/job['id']/'manifest.json'
                if manifest.exists():
                    assert scheduler.manifest_lane(read(manifest),plan['lanes']) == lane
                bindings[i] = lane
                prior['jobs'][job['id']] = lane
                save(REC/'bindings.json', prior)  # Pin before process launch, even if it dies before manifest.
                attempts = history.setdefault(job['id'], [])
                number = len(attempts)+1
                assert number <= MAX_ATTEMPTS
                logpath = REC/'logs'/f'{job["id"]}.attempt{number}.log'
                logpath.parent.mkdir(parents=True, exist_ok=True)
                attempts.append(dict(number=number,lane=lane,started_at=original.now(),log=str(logpath)))
                save(REC/'attempts.json', history)
                with logpath.open('x') as log:
                    p = subprocess.Popen([original.PYTHON,'-B',str(Path(original.__file__).resolve()),
                                          '--worker',str(i),'--lane',str(lane)],env=original.ENV,
                                         stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                         start_new_session=True)
                queue.remove(i)
                running[lane] = (p,i,number)
            for lane,(p,i,number) in list(running.items()):
                job = plan['jobs'][i]
                if p.poll() is None:
                    try:
                        proc=psutil.Process(p.pid)
                        rss=sum(x.memory_info().rss for x in [proc]+proc.children(recursive=True))
                    except psutil.NoSuchProcess: continue
                    if rss > 8*1024**3:
                        raise RuntimeError('Worker process tree above 8 GiB RSS')
                    continue
                record=history[job['id']][-1]
                record.update(returncode=p.returncode,finished_at=original.now())
                verified=original.completed(OUT,job)
                if p.returncode == 0 and verified:
                    record['result']='verified'
                else:
                    with Path(record['log']).open('rb') as log:
                        log.seek(0,2);size=log.tell();log.seek(max(0,size-12000))
                        tail=log.read().decode('utf-8',errors='replace')
                    transient=scheduler.transient_failure(tail)
                    record.update(result='failed',transient=transient)
                    if transient and number < MAX_ATTEMPTS:
                        queue.append(i)
                        ready_at[i]=time.monotonic()+15*number
                        record['retry_scheduled']=True
                    else:
                        record['terminal']=True
                        failed.append(dict(job=job['id'],returncode=p.returncode,attempts=number,
                                           error='SED retry budget exhausted' if transient else 'Nonretryable worker failure',
                                           log=record['log']))
                save(REC/'attempts.json',history)
                del running[lane]
            publish('processing')
            if queue or running: time.sleep(5)
        for path,sha in plan['protected'].items():
            assert original.file_hash(path)==sha,path
        for path,sha in identity['recovery_code_sha256'].items():
            assert original.file_hash(path)==sha,path
        state=publish('complete_with_failures' if failed else 'complete')
        if not failed:
            assert state['completed_jobs']==len(plan['jobs'])
            save(OUT/'verification.json',dict(status='passed',jobs=len(plan['jobs']),
                 meetings=len(plan['meetings']),plan_sha256=plan_hash,recovery_protocol_sha256=original.file_hash(REC/'protocol.json')))
    except Exception as exc:
        failed.append(dict(error=str(exc)))
        kill_workers(running);running.clear()
        publish('failed')
        raise
    finally:
        kill_workers(running)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--background',action='store_true');parser.add_argument('--lock-fd',type=int)
    args=parser.parse_args()
    REC.mkdir(parents=True,exist_ok=True)
    original.ENV.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                        NUMEXPR_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
    os.environ.update(original.ENV)
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if args.lock_fd is None: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.background:
            for name in ['status.json','launcher.json']:
                src=OUT/name;dest=REC/('before_'+name)
                if src.exists() and not dest.exists(): dest.write_bytes(src.read_bytes())
            with (REC/'controller.log').open('a') as log:
                p=subprocess.Popen([original.PYTHON,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],
                                   env=original.ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                   start_new_session=True,pass_fds=(lock.fileno(),))
            launcher=dict(pid=p.pid,started_at=original.now(),entry=str(Path(__file__).resolve()))
            save(REC/'launcher.json',launcher);save(OUT/'launcher.json',launcher);print(p.pid);return
        try: run()
        except Exception as exc:
            save(REC/'controller_error.json',dict(at=original.now(),error_type=type(exc).__name__,error=str(exc)))
            raise


if __name__ == '__main__': main()
