"""Detached half-hour upload watcher. Durable stages resume without a live chat."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import kespeech_auto_intake as intake

OUT = intake.OUT
PYTHON = '/data/lsr/envs/dataflow/bin/python'
RUNNER = intake.ROOT/'scripts/benchmark_evaluation/run_production_kespeech.py'
INTERVAL = 1800


def state(stage, **extra):
    value = dict(stage=stage, updated_at=intake.now(), pid=os.getpid(),
                 check_interval_seconds=INTERVAL, target_train_dialect_hours=50,
                 free_bytes=intake.shutil.disk_usage(intake.DATA).free, **extra)
    intake.save(OUT/'status.json', value)
    return value


def worker_command(step):
    if step == 'pipeline':
        return [PYTHON, '-B', str(RUNNER)]
    return [PYTHON, '-B', str(Path(__file__).resolve()), '--step', step]


def run_step(step, env, lock_fd):
    logpath = OUT/(step+'.log')
    with logpath.open('a') as log:
        p = subprocess.Popen(worker_command(step), env=env, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             pass_fds=(lock_fd,))
    intake.save(OUT/'active_step.json', dict(step=step, pid=p.pid, started_at=intake.now(), log=str(logpath)))
    try:
        while p.poll() is None:
            detail = {}
            if step == 'extract' and (OUT/'extraction_progress.json').exists():
                detail = intake.read(OUT/'extraction_progress.json')
            if step == 'pipeline' and (intake.BASE/'kespeech_processing/status.json').exists():
                detail = intake.read(intake.BASE/'kespeech_processing/status.json')
            state(step, child_pid=p.pid, detail=detail)
            time.sleep(10)
        if p.returncode:
            raise RuntimeError(f'{step} returned {p.returncode}; see {logpath}')
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        intake.save(OUT/'active_step.json', dict(step=step, pid=p.pid, returncode=p.returncode,
                                               finished_at=intake.now(), log=str(logpath)))


def loop(env, lock_fd):
    volumes = intake.expected_volumes()
    identity = {str(p): intake.sha(p) for p in [Path(__file__).resolve(), Path(intake.__file__).resolve(), RUNNER]}
    protocol = dict(version='kespeech-upload-watch-v3-eight-lanes', expected_volumes=volumes, code_sha256=identity,
        check_interval_seconds=INTERVAL, stable_observations_required=2,
        target_hours=50, minimum_free_bytes=intake.MIN_FREE,
        archive_integrity='Exact sizes; unchanged across two polls; gzip CRC to EOF; complete tar; all WAV decode; '
                          'original split MD5 checked if supplied, otherwise no upstream checksum claim',
        pipeline='Official ASR train Phase1 human Dialect; isolate dev/test/reserved speakers; 100 clips per job; '
                 'mandatory SED; first verified batch then all eight original meeting lanes; wait for meeting lock',
        retry='Watcher stays alive and rechecks waiting/errors every 30 minutes; known SED/ASR/alignment transport failures and job timeouts at most three attempts')
    # Preserve both previous protocols; the controller handoff freezes a new identity.
    protocol_path = OUT/'protocol.eight_lanes_v3.json'
    if protocol_path.exists() and intake.read(protocol_path) != protocol:
        raise ValueError('Watcher frozen protocol changed')
    intake.save(protocol_path, protocol)
    while True:
        try:
            for path, digest in identity.items():
                if intake.sha(path) != digest:
                    raise ValueError('Watcher code changed while running: '+path)
            intake.space()
            current = intake.snapshot(intake.DATA, volumes)
            observation_path = OUT/'upload_observation.json'
            previous = intake.read(observation_path) if observation_path.exists() else None
            timestamp = time.time()
            ready = intake.stable_upload(current, previous, timestamp, INTERVAL)
            if not previous or previous['volumes'] != current:
                intake.save(observation_path, dict(observed_at_epoch=timestamp, volumes=current))
            receipt_path = OUT/'extraction_receipt.json'
            if not ready and not receipt_path.exists():
                state('waiting_upload_stable' if all(r['ready'] for r in current) else 'waiting_upload',
                      volumes=current, next_check_epoch=timestamp+INTERVAL)
            else:
                if receipt_path.exists():
                    if intake.read(receipt_path)['volumes'] != current:
                        raise ValueError('Uploaded volumes changed after verified extraction')
                else:
                    run_step('extract', env, lock_fd)
                if not (OUT/'selection.json').exists():
                    run_step('prepare', env, lock_fd)
                meeting = intake.read(intake.BASE/'zh_meeting_processing/status.json')
                if meeting['stage'] not in {'complete', 'complete_with_failures', 'complete_with_source_issues'}:
                    state('waiting_meeting_pipeline', selection=intake.read(OUT/'selection.json'),
                          meeting_stage=meeting['stage'], meeting_completed_jobs=meeting['completed_jobs'],
                          meeting_total_jobs=meeting['total_jobs'], next_check_epoch=time.time()+INTERVAL)
                else:
                    run_step('pipeline', env, lock_fd)
                    result = intake.read(intake.BASE/'kespeech_processing/status.json')
                    if result['stage'] not in {'complete', 'complete_with_failures'}:
                        raise ValueError('Pipeline exited without a terminal receipt')
                    state(result['stage'], pipeline_status=str(intake.BASE/'kespeech_processing/status.json'),
                          completed_records=result['completed_records'], completed_hours=result['completed_input_hours'],
                          failed=result['failed'])
                    return
        except Exception as exc:
            state('waiting_retry', error=str(exc), next_check_epoch=time.time()+INTERVAL)
            print(intake.now(), repr(exc), flush=True)
        # Background cadence only; the interactive assistant never blocks here.
        time.sleep(INTERVAL)


def acquire_lock(lock, wait_for_worker=False):
    """A replacement controller can wait for an inherited worker lock safely."""
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if not wait_for_worker:
                raise
            active_path = OUT/'active_step.json'
            active = intake.read(active_path) if active_path.exists() else {}
            progress = OUT/'extraction_progress.json'
            extracting = active.get('step') == 'extract' and 'returncode' not in active
            state('extract' if extracting else 'waiting_previous_worker',
                  child_pid=active.get('pid'), waiting_for_worker_lock=True,
                  planned_pipeline_lanes=8,
                  detail=intake.read(progress) if extracting and progress.exists() else {})
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--lock-fd', type=int)
    parser.add_argument('--wait-for-worker', action='store_true',
                        help='Wait for a surviving worker after a deliberate controller handoff')
    parser.add_argument('--step', choices=['extract', 'prepare'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, '/data/lsr/local_services')
    from runtime_env import environment
    env = environment()
    env['PYTHONPATH'] = str(intake.ROOT/'DataFlow')
    env['PATH'] = '/data/lsr/envs/dataflow/bin:'+env['PATH']
    os.environ.update(env)
    if args.step == 'extract':
        intake.extract(progress=lambda **kw: intake.save(OUT/'extraction_progress.json',
                                                        dict(updated_at=intake.now(), **kw)))
        return
    if args.step == 'prepare':
        receipt = intake.extract()
        intake.prepare_manifest(receipt, mirror=intake.ROOT/'evidence/capacity/kespeech_mirror_test/manifest.jsonl',
                                exclusions=intake.BASE/'exclusions.csv')
        return
    if args.background and args.wait_for_worker:
        # Detach first: the existing extraction child retains the old lock until
        # it finishes. The replacement waits without killing or restarting it.
        with (OUT/'controller.log').open('a') as log:
            p = subprocess.Popen([PYTHON, '-B', str(Path(__file__).resolve()), '--wait-for-worker'],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        intake.save(OUT/'launcher.json', dict(pid=p.pid, started_at=intake.now(),
                    entry=str(Path(__file__).resolve()), waiting_for_worker=True))
        print(p.pid)
        return
    lock = os.fdopen(args.lock_fd, 'a') if args.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if args.lock_fd is None:
            acquire_lock(lock, args.wait_for_worker)
        if args.background:
            with (OUT/'controller.log').open('a') as log:
                p = subprocess.Popen([PYTHON, '-B', str(Path(__file__).resolve()), '--lock-fd', str(lock.fileno())],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(lock.fileno(),))
            intake.save(OUT/'launcher.json', dict(pid=p.pid, started_at=intake.now(), entry=str(Path(__file__).resolve())))
            print(p.pid)
            return
        loop(env, lock.fileno())


if __name__ == '__main__':
    main()
