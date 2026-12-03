"""Detach AliMeeting/SUMM-RE validation, queue and completion from SSH/IDE.

Updated 2026-11-01. No downloads or service restarts. Child stdin is /dev/null,
stdout/stderr are disk logs, and supervisor/worker have independent sessions.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path('/data/lsr/dataflow')
OUT=ROOT/'evidence/capacity/meeting_processing'
sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path,obj):
    obj=dict(obj,updated_at=now())
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--background',action='store_true')
    args=parser.parse_args()
    env=environment()
    env.update(PYTHONPATH=str(ROOT/'DataFlow'),PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='',DF_LOGGING_LEVEL='WARNING')
    env['PATH']='/data/lsr/envs/dataflow/bin:'+env.get('PATH','')
    python='/data/lsr/envs/dataflow/bin/python'
    OUT.mkdir(parents=True,exist_ok=True)
    if args.background:
        with (OUT/'supervisor.log').open('ab') as log:
            child=subprocess.Popen([python,'-B',str(Path(__file__).resolve())],
                cwd=ROOT/'DataFlow',env=env,stdin=subprocess.DEVNULL,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(supervisor_pid=child.pid,queue_status=str(OUT/'queue_status.json'),
                              status=str(OUT/'status.json'),log=str(OUT/'processing.log'))))
        return
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        base=dict(supervisor_pid=os.getpid(),supervisor_session=os.getsid(0),
                  independent_of_remote_terminal=True,started_at=now())

        def phase(status,**extra):
            save(OUT/'queue_status.json',dict(base,status=status,**extra))

        def worker(arguments,label):
            with (OUT/'processing.log').open('ab') as log:
                proc=subprocess.Popen([python,'-B',str(Path(__file__).with_name('run_meetings.py'))]+arguments,
                    cwd=ROOT/'DataFlow',env=env,stdin=subprocess.DEVNULL,stdout=log,
                    stderr=subprocess.STDOUT,start_new_session=True)
            phase(label,worker_pid=proc.pid,worker_session=os.getsid(proc.pid))
            while proc.poll() is None:
                phase(label,worker_pid=proc.pid,worker_session=proc.pid)
                time.sleep(10)
            if proc.returncode:
                phase('stopped_on_worker_error',worker_phase=label,returncode=proc.returncode)
                return False
            return True

        try:
            if not worker(['--limit-per-source','6'],'validating_six_per_source'):return
            if not worker(['--queue-only'],'publishing_queue'):return
            previous=ROOT/'evidence/capacity/remaining_processing/run.lock'
            previous.parent.mkdir(parents=True,exist_ok=True)
            with previous.open('a') as predecessor:
                while True:
                    try:
                        fcntl.flock(predecessor,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        fcntl.flock(predecessor,fcntl.LOCK_UN)
                        break
                    except BlockingIOError:
                        old=json.loads((previous.parent/'status.json').read_text())
                        phase('queued_after_remaining',predecessor_pid=old.get('pid'),
                              predecessor_completed=old.get('completed'),predecessor_total=old.get('total'))
                        state_path=OUT/'status.json'
                        state=json.loads(state_path.read_text())
                        state.update(status='queued_after_remaining',queue_supervisor_pid=os.getpid(),
                                     predecessor_pid=old.get('pid'))
                        save(state_path,state)
                        time.sleep(15)
            if not worker([],'full_processing'):return
            completion=json.loads((OUT/'completion_status.json').read_text())
            assert completion['status']=='completed_and_independently_audited'
            phase('completed_and_independently_audited',total=completion['total'])
        except BaseException as exc:
            phase('stopped_on_supervisor_error',error=f'{type(exc).__name__}: {exc}')
            raise


if __name__=='__main__':main()
