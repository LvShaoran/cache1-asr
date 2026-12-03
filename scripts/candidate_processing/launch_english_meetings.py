"""Detached AMI/ICSI preflight, full processing and audit. Updated 2026-11-02.

No downloads or service restarts. Sessions, stdin and logs do not depend on SSH.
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

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT/'evidence/capacity/english_meeting_processing'
sys.path.insert(0, '/data/lsr/local_services')
from runtime_env import environment


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(dict(value, updated_at=now()), ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--background', action='store_true')
    args = parser.parse_args()
    env = environment()
    env.update(PYTHONPATH=str(ROOT/'DataFlow'), PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='', DF_LOGGING_LEVEL='WARNING')
    env['PATH'] = '/data/lsr/envs/dataflow/bin:'+env.get('PATH','')
    python = '/data/lsr/envs/dataflow/bin/python'
    OUT.mkdir(parents=True, exist_ok=True)
    if args.background:
        with (OUT/'supervisor.log').open('ab') as log:
            proc = subprocess.Popen([python,'-B',str(Path(__file__).resolve())],
                cwd=ROOT/'DataFlow', env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps(dict(supervisor_pid=proc.pid, status=str(OUT/'queue_status.json'), log=str(OUT/'processing.log'))))
        return
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        base = dict(supervisor_pid=os.getpid(), supervisor_session=os.getsid(0),
                    independent_of_remote_terminal=True, started_at=now())

        def phase(status, **extra):
            save(OUT/'queue_status.json', dict(base, status=status, **extra))

        def worker(script, arguments, label):
            with (OUT/'processing.log').open('ab') as log:
                proc = subprocess.Popen([python,'-B',str(Path(__file__).with_name(script))]+arguments,
                    cwd=ROOT/'DataFlow', env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                phase(label, worker_pid=proc.pid, worker_session=proc.pid)
                result = proc.poll()
                if result is not None:
                    if result:
                        raise RuntimeError(f'{label} exited {result}; inspect processing.log, checkpoints retained')
                    return
                time.sleep(10)

        try:
            for batch in ('processing','remaining_processing','meeting_processing'):
                predecessor_path = ROOT/'evidence/capacity'/batch/'run.lock'
                if not predecessor_path.exists():
                    continue
                with predecessor_path.open('a') as predecessor:
                    while True:
                        try:
                            fcntl.flock(predecessor, fcntl.LOCK_EX|fcntl.LOCK_NB)
                            fcntl.flock(predecessor, fcntl.LOCK_UN)
                            break
                        except BlockingIOError:
                            phase('queued_after_previous_processing', predecessor=batch)
                            time.sleep(15)
            worker('run_english_meetings.py', ['--limit-per-source','6'], 'validating_six_per_source')
            worker('audit_english_meetings.py', [], 'independent_preflight_audit')
            preflight = json.loads((OUT/'preflight_validation.json').read_text())
            assert preflight['rows_audited'] >= 12
            worker('run_english_meetings.py', [], 'full_processing')
            completion = json.loads((OUT/'completion_status.json').read_text())
            assert completion['status'] == 'completed_and_independently_audited'
            phase('completed_and_independently_audited', total=completion['total'])
        except BaseException as exc:
            phase('stopped_on_supervisor_error', error=f'{type(exc).__name__}: {exc}')
            raise


if __name__ == '__main__':
    main()
