"""Mandatory-SED KeSpeech train adapter; reuse existing production worker/verifier."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
import run_production_ami_child as base
import production_lane_recovery as scheduler

sys.path.insert(0, str(base.ROOT/'scripts/candidate_acquisition'))
import kespeech_auto_intake as intake

OUT = base.BASE/'kespeech_processing'
KIND = 'kespeech'
PYTHON = base.PYTHON
ENV = dict(base.ENV, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           NUMEXPR_NUM_THREADS='1', TMPDIR='/data/lsr/tmp')
read, save, sha = intake.read, intake.save, intake.sha


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    planpath = OUT/'plan.json'
    if planpath.exists():
        plan = read(planpath)
        for path, digest in plan['protected'].items():
            if sha(path) != digest:
                raise ValueError('Frozen KeSpeech production identity changed: '+path)
        return plan
    source = intake.OUT
    receipt = intake.extract()
    selection = intake.prepare_manifest(receipt, mirror=base.ROOT/'evidence/capacity/kespeech_mirror_test/manifest.jsonl',
                                         exclusions=base.BASE/'exclusions.csv')
    rows = base.lines(source/'manifest.jsonl')
    assert len(rows) == selection['recordings'] and all(r['official_split'] == 'train' for r in rows)
    old = read(base.BASE/'zh_meeting_processing/plan.json')
    protected = dict(selection['protected'])
    # Reuse exactly the installed services/model identities, not their old input files.
    for path, digest in old['protected'].items():
        if '/models/' in path or '/DataFlow/dataflow/' in path or '/local_services/' in path:
            assert sha(path) == digest, path
            protected[path] = digest
    for path in [Path(__file__), Path(base.__file__), Path(base.common.__file__), Path(scheduler.__file__),
                 Path(intake.__file__), source/'manifest.jsonl', source/'selection.json',
                 Path(__file__).with_name('run_official_aishell1.py')]:
        protected[str(path)] = sha(path)
    jobs = []
    for i, start in enumerate(range(0, len(rows), 100)):
        batch = rows[start:start+100]
        path = OUT/'inputs'/f'{i:04d}.jsonl'
        base.write_rows(path, batch)
        protected[str(path)] = sha(path)
        for row in batch:
            assert sha(row['audio_path']) == row['source_audio_sha256']
            protected[row['audio_path']] = row['source_audio_sha256']
        jobs.append(dict(id=f'{i:04d}', input=str(path), records=len(batch),
                         seconds=sum(r['duration_seconds'] for r in batch)))
    assert jobs
    plan = dict(version='kespeech-auto-production-v1', kind=KIND, created_at=intake.now(),
        jobs=jobs, lanes=old['lanes'], protected=protected, models=old['models'],
        asr_revision=old['asr_revision'], aligner_revision=old['aligner_revision'],
        sed_revision=old['sed_revision'], policy=old['policy'], sed_required=True,
        diarization=False, benchmark=False, automatic_quality_acceptance=False, meetings={},
        original_input_hours=selection['hours'], target_scope_hours=selection['hours'],
        minimum_free_bytes=intake.MIN_FREE, retry_limit=3, job_timeout_seconds=3600,
        selection=str(source/'selection.json'), source_manifest_sha256=sha(source/'manifest.jsonl'),
        scope='About 50h official train dialect; whole eligible speaker groups; independent of test; mandatory SED',
        service_policy='Wait for Chinese meetings and acquire their run lock before using all original lanes')
    base.freeze(planpath, plan)
    return plan


def publish(plan, stage, running, failed):
    active = [dict(lane=lane, pid=p.pid, job=plan['jobs'][i]['id'])
              for lane, (p, i, started) in running.items()]
    base.report(OUT, plan, stage, active, failed)
    state = read(OUT/'status.json')
    grouped = {}
    for job in plan['jobs']:
        if base.completed(OUT, job):
            for row in base.lines(job['input']):
                g = grouped.setdefault(row['dialect'], dict(records=0, hours=0.))
                g['records'] += 1
                g['hours'] += row['duration_seconds']/3600
    state['completed_by_dialect'] = grouped
    save(OUT/'status.json', state)
    return state


def services_ready(plan, timeout=60):
    import requests
    with requests.Session() as session:
        session.trust_env = False
        for lane in plan['lanes']:
            for key in ['asr_url', 'aligner_url', 'sed_url']:
                session.get(lane[key].split('/v1/')[0]+'/health', timeout=(10, timeout)).raise_for_status()
            r = session.get(lane['asr_url'].split('/v1/')[0]+'/v1/models', timeout=15)
            r.raise_for_status()
            assert plan['models']['asr']['model_path'] in [x['id'] for x in r.json()['data']]


def terminate(p):
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        except ProcessLookupError:
            p.wait()


@contextmanager
def meeting_idle():
    folder = base.BASE/'zh_meeting_processing'
    state = read(folder/'status.json')
    if state['stage'] not in {'complete', 'complete_with_failures', 'complete_with_source_issues'}:
        raise RuntimeError('Waiting for Chinese meeting pipeline to finish')
    with (folder/'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Waiting for Chinese meeting controller to release its lanes')
        yield


def process(plan):
    import psutil
    history_path = OUT/'attempts.json'
    history = read(history_path) if history_path.exists() else {}
    running = {}
    queue = []
    failed = []
    ready_at = {}
    for i, job in enumerate(plan['jobs']):
        if base.completed(OUT, job):
            continue
        attempts = history.get(job['id'], [])
        if attempts and (attempts[-1].get('terminal') or len(attempts) >= 3):
            failed.append(dict(job=job['id'], error='Nonretryable failure or three attempts exhausted',
                               log=attempts[-1]['log']))
        else:
            queue.append(i)
    services_ready(plan)
    try:
        while queue or running:
            intake.space()
            pilot_ok = any(base.completed(OUT, j) for j in plan['jobs'])
            for lane in range(len(plan['lanes']) if pilot_ok else 1):
                if lane in running:
                    continue
                # Lane is a pure function of frozen job index, including all restarts.
                i = next((x for x in queue if x % len(plan['lanes']) == lane and time.time() >= ready_at.get(x, 0)), None)
                if i is None:
                    continue
                job = plan['jobs'][i]
                folder = OUT/'jobs'/job['id']
                if (folder/'manifest.json').exists():
                    assert scheduler.manifest_lane(read(folder/'manifest.json'), plan['lanes']) == lane
                attempts = history.setdefault(job['id'], [])
                logpath = OUT/'logs'/f'{job["id"]}.attempt{len(attempts)+1}.log'
                logpath.parent.mkdir(parents=True, exist_ok=True)
                attempts.append(dict(lane=lane, started_at=intake.now(), log=str(logpath)))
                save(history_path, history)
                with logpath.open('x') as log:
                    p = subprocess.Popen([PYTHON, '-B', str(Path(__file__).resolve()), '--worker', str(i), '--lane', str(lane)],
                                         env=ENV, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                queue.remove(i)
                running[lane] = (p, i, time.monotonic())
            for lane, (p, i, started) in list(running.items()):
                job = plan['jobs'][i]
                attempt = history[job['id']][-1]
                if p.poll() is None:
                    try:
                        proc = psutil.Process(p.pid)
                        rss = sum(x.memory_info().rss for x in [proc]+proc.children(recursive=True))
                    except psutil.NoSuchProcess:
                        continue
                    if rss > 8*1024**3 or time.monotonic()-started > plan['job_timeout_seconds']:
                        attempt['watchdog'] = 'memory_limit' if rss > 8*1024**3 else 'timeout'
                        terminate(p)
                    else:
                        continue
                attempt.update(finished_at=intake.now(), returncode=p.returncode)
                if p.returncode == 0 and base.completed(OUT, job):
                    attempt['result'] = 'verified'
                else:
                    with Path(attempt['log']).open('rb') as log:
                        log.seek(0, 2)
                        log.seek(max(0, log.tell()-12000))
                        tail = log.read().decode(errors='replace')
                    transient = intake.retryable_transport(tail) or attempt.get('watchdog') == 'timeout'
                    attempt.update(result='failed', transient=transient)
                    if transient and len(history[job['id']]) < 3:
                        queue.append(i)
                        ready_at[i] = time.time()+30*len(history[job['id']])
                    else:
                        attempt['terminal'] = True
                        failed.append(dict(job=job['id'], log=attempt['log'], error='Worker failure'))
                save(history_path, history)
                del running[lane]
            # If the first lane's pilot cannot verify, do not deadlock other pinned jobs.
            if queue and not running and not any(base.completed(OUT, j) for j in plan['jobs']):
                if not any(i % len(plan['lanes']) == 0 for i in queue):
                    raise RuntimeError('No pilot verified; pipeline integration requires inspection')
            publish(plan, 'processing', running, failed)
            if queue or running:
                time.sleep(10)
        for path, digest in plan['protected'].items():
            assert sha(path) == digest, path
        state = publish(plan, 'complete_with_failures' if failed else 'complete', {}, failed)
        if not failed:
            save(OUT/'verification.json', dict(status='passed', jobs=len(plan['jobs']),
                records=state['completed_records'], hours=state['completed_input_hours'],
                plan_sha256=sha(OUT/'plan.json'), sed_required=True))
    finally:
        for p, _, _ in running.values():
            terminate(p)


def smoke():
    """One already downloaded test clip, isolated engineering check, never train capacity."""
    folder = intake.OUT/'pipeline_smoke'
    folder.mkdir(parents=True, exist_ok=True)
    source = base.ROOT/'evidence/capacity/kespeech_mirror_test/manifest.jsonl'
    with source.open() as f:
        sample = json.loads(next(f))
    old = read(base.BASE/'zh_meeting_processing/plan.json')
    row = dict(dataset=KIND, recording_id=sample['sample_id'], language='zh', split='development',
        official_split='unverified_mirror_test', collection_role='engineering_smoke_only',
        strategy='provided_segments', audio_path=sample['audio_path'], text=sample['reference_text'],
        source_audio_sha256=sample['audio_sha256'], speaker_id=sample['speaker_id'],
        dialect=sample['dialect'], duration_seconds=sample['duration_seconds'])
    path = folder/'input.jsonl'
    base.write_rows(path, [row])
    plan = dict(jobs=[dict(id='0000', input=str(path), records=1, seconds=sample['duration_seconds'])],
                lanes=old['lanes'][:1], models=old['models'], asr_revision=old['asr_revision'],
                aligner_revision=old['aligner_revision'], sed_revision=old['sed_revision'],
                benchmark=False, production_capacity_hours=0, purpose='One isolated transport/SED/ASR/alignment smoke')
    base.freeze(folder/'plan.json', plan)
    services_ready(plan, timeout=300)
    base.worker(KIND, folder, 0, 0)
    assert base.completed(folder, plan['jobs'][0])
    save(folder/'verification.json', dict(status='passed', source_id=sample['sample_id'],
         sed_required=True, production_capacity_hours=0, plan_sha256=sha(folder/'plan.json'),
         worker_verification_sha256=sha(folder/'jobs/0000/verification.json')))
    print('Live mandatory-SED production worker smoke passed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int)
    parser.add_argument('--lane', type=int)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.environ.update(ENV)
    if args.smoke:
        smoke()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        plan = read(OUT/'plan.json')
        assert args.lane == args.worker % len(plan['lanes'])
        base.worker(KIND, OUT, args.worker, args.lane)
        return
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = prepare()
        if args.prepare:
            return
        with meeting_idle():
            try:
                process(plan)
            except Exception as exc:
                publish(plan, 'waiting_retry', {}, [dict(error=str(exc))])
                raise


if __name__ == '__main__':
    main()
