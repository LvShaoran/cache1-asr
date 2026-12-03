"""Twelve-lane scheduler adopting live eight-lane workers without replaying them.

The original dataset plan and replica worker remain frozen. Configuration
records endpoint assignment explicitly; all new groups retain their endpoint.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import process_parallel as worker

ROOT,OUT,ENV=worker.ROOT,worker.OUT,worker.ENV
save,write,freeze,now,file_hash=worker.save,worker.write,worker.freeze,worker.now,worker.file_hash
SCALE=OUT/'parallel_twelve'
LANES=worker.LANES+[
    dict(id=i,asr_gpu=gpu,aligner_gpu=gpu,asr_url=f'http://127.0.0.1:{port}/v1/audio/transcriptions',aligner_url=f'http://127.0.0.1:{port+8}/v1/align')
    for i,gpu,port in [(4,2,8402),(5,6,8502),(6,4,8602),(7,1,8702),(8,0,8802),(9,3,8902),(10,5,9002),(11,5,9102)]]


def health():
    import requests
    with requests.Session() as s:
        s.trust_env=False
        for lane in LANES:
            r=s.get(lane['asr_url'].replace('/v1/audio/transcriptions','/v1/models'),timeout=15);r.raise_for_status()
            if '/data/lsr/models/Qwen3-ASR-1.7B' not in [m['id'] for m in r.json()['data']]:raise RuntimeError('Wrong ASR model')
            r=s.get(lane['aligner_url'].replace('/v1/align','/health'),timeout=15);r.raise_for_status()
            if r.json().get('model')!='/data/lsr/models/Qwen3-ForcedAligner-0.6B':raise RuntimeError('Wrong alignment model')
    save(SCALE/'health.json',dict(checked_at=now(),lanes=LANES,healthy=True))


def adoption():
    path=SCALE/'adoption.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if worker.alive(saved['scheduler']):
            os.kill(saved['scheduler']['pid'],signal.SIGTERM)
            try:os.kill(saved['scheduler']['pid'],signal.SIGCONT)
            except ProcessLookupError:pass
        return saved
    old=json.loads((OUT/'parallel_scaled/status.json').read_text())
    pid=old['pid'];identity=worker.identity(pid)
    if not identity or 'process_scaled.py --lock-fd' not in identity['command']:raise RuntimeError('Cannot identify live eight-lane scheduler')
    os.kill(pid,signal.SIGSTOP)
    try:
        current=json.loads((OUT/'parallel_scaled/status.json').read_text())
        if current['pid']!=pid or current['failures']:raise RuntimeError('Unexpected old scheduler state')
        active={}
        for group,item in current['active_groups'].items():
            ident=worker.identity(item['pid'])
            if not ident or '--group '+group not in ident['command']:raise RuntimeError('Worker changed during takeover')
            active[group]=dict(pid=item['pid'],lane=item['lane'],identity=ident,adopted=True)
        assignments=json.loads((OUT/'parallel_scaled/assignments.json').read_text())
        saved=dict(scheduler=identity,active=active,assignments=assignments,adopted_at=now())
        save(path,saved)
        os.kill(pid,signal.SIGTERM)
    finally:
        try:os.kill(pid,signal.SIGCONT)
        except ProcessLookupError:pass
    return saved


def report(plan,active,done,failures):
    worker.serial.publish(plan,'scaled_parallel_running',None,None)
    state=json.loads((OUT/'status.json').read_text())
    live={}
    for group,item in active.items():
        live[group]=dict(item)
        path=OUT/'groups'/group/'status.json'
        if path.exists():live[group]['progress']=json.loads(path.read_text())
    state.update(stage='complete' if len(done)==len(plan['groups']) else ('scaled_running_with_failed_lanes' if failures else 'scaled_parallel_running'),
                 parallel_lanes=len(LANES),active_groups=live,completed_groups=sorted(done),failures=failures,scheduler_script=str(Path(__file__).resolve()))
    save(SCALE/'status.json',state);save(OUT/'status.json',state)
    start='<!-- emilia-twelve-parallel -->';end='<!-- /emilia-twelve-parallel -->'
    table='\n'.join(f"| {l['id']} | {l['asr_gpu']} / {l['aligner_gpu']} | {l['asr_url'].split(':')[2].split('/')[0]} / {l['aligner_url'].split(':')[2].split('/')[0]} |" for l in LANES)
    body=f'''{start}
## Emilia 十二路并行（当前调度）

更新：{now()}。状态 `{state['stage']}`，调度PID `{os.getpid()}`。用户要求评估8路乃至12路，现已扩为12路独立服务、最多12个组同时处理。保留原八个处理子进程及其缓存，只接管原调度器；新增GPU0/3各增加一套，GPU5增加两套，利用最新释放的显存。其他人的GPU任务未停止。

| 路 | GPU ASR / Aligner | 端口 ASR / Aligner |
|---|---|---|
{table}

完成全流程 {state['processed_clips']:,}/470,376 条；完成组{len(done)}/19；活动组 {', '.join(active)}；失败路{len(failures)}。各组独立端口绑定/目录/锁，全部新输出保持原规则及独立计数核验。多GPU用于并行处理不同音频，不跨卡拆小模型。最终产物磁盘预算500GiB不变；服务RAM/显存随副本数增加；实际吞吐及剩余时间看实测，不保证线性加速。

当前入口：[十二路状态](../evidence/capacity/emilia_remaining_processing/parallel_twelve/status.json) · [全任务状态](../evidence/capacity/emilia_remaining_processing/status.json) · [复核入口](../evidence/capacity/emilia_remaining_processing/review.html)。parallel/及parallel_scaled/状态是历史快照，当前已被本调度接管。续跑改用 `/data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/emilia_acquisition/process_twelve.py --background`，不要重启之前的串行/四路/八路调度器。
{end}'''
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=ROOT/'data_registry/CAPACITY.md';text=path.read_text()
        if start in text:text=text[:text.index(start)]+body+text[text.index(end)+len(end):]
        else:
            i=text.index('\n')+1;text=text[:i]+'\n'+body+'\n'+text[i:]
        write(path,text)


def run(lock):
    health()
    plan=json.loads((OUT/'plan.json').read_text())
    freeze(SCALE/'protocol.json',dict(plan_sha256=file_hash(OUT/'plan.json'),scheduler_sha256=file_hash(__file__),worker_sha256=file_hash(worker.__file__),lanes=LANES))
    adopted=adoption()
    assign_path=SCALE/'assignments.json'
    assignments=json.loads(assign_path.read_text()) if assign_path.exists() else adopted['assignments']
    save(assign_path,assignments)
    done={g for g in plan['groups'] if worker.validate_done(g)}
    active={g:r for g,r in adopted['active'].items() if g not in done and worker.alive(r['identity'])}
    children={};handles={};failures={};disabled=set()
    # Acquire older scheduler locks when their inherited worker copies exit.
    # Our own lock is also inherited by every new worker.
    legacy_handles=[(OUT/'worker.lock').open('a+'),(OUT/'parallel/scheduler.lock').open('a+'),(OUT/'parallel_scaled/scheduler.lock').open('a+')]
    acquired=set()
    while len(done)<len(plan['groups']):
        for i,handle in enumerate(legacy_handles):
            if i in acquired:continue
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired.add(i)
            except BlockingIOError:pass
        for group,item in list(active.items()):
            child=children.get(group)
            if (child.poll() is None if child else worker.alive(item['identity'])):continue
            try:
                if child and child.returncode:raise RuntimeError('Worker failure')
                worker.finish(group);done.add(group)
            except Exception as exc:
                failures[group]=dict(lane=item['lane'],error_type=type(exc).__name__);disabled.add(item['lane'])
            active.pop(group);children.pop(group,None)
            if group in handles:handles.pop(group).close()
        for lane in LANES:
            if lane['id'] in disabled or any(x['lane']==lane['id'] for x in active.values()):continue
            group=worker.next_group(plan,assignments,done,active,lane['id'])
            if group is None:continue
            directory=OUT/'groups'/group;directory.mkdir(parents=True,exist_ok=True)
            handle=(directory/'parallel.lock').open('a+')
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assignments[group]=lane['id'];save(assign_path,assignments)
            with (directory/'processing.log').open('ab',buffering=0) as log:
                fds=[lock.fileno(),handle.fileno()]+[legacy_handles[i].fileno() for i in acquired]
                child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--group',group,'--lane',str(lane['id']),
                    '--lock-fd',str(lock.fileno()),'--group-lock-fd',str(handle.fileno())],cwd=ROOT/'DataFlow',env=ENV,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,close_fds=True,pass_fds=tuple(fds))
            children[group]=child;handles[group]=handle;active[group]=dict(pid=child.pid,lane=lane['id'],adopted=False)
        report(plan,active,done,failures)
        if not active:break
        time.sleep(20)
    report(plan,active,done,failures)
    if failures:raise RuntimeError('Incomplete failed groups; other groups preserved')


def main():
    p=argparse.ArgumentParser();p.add_argument('--background',action='store_true');p.add_argument('--group');p.add_argument('--lane',type=int);p.add_argument('--lock-fd',type=int);p.add_argument('--group-lock-fd',type=int);p.add_argument('--health-only',action='store_true');a=p.parse_args()
    SCALE.mkdir(parents=True,exist_ok=True)
    if a.health_only:health();print('All12 service pairs healthy');return
    if a.lock_fd is not None:lock=os.fdopen(a.lock_fd,'a+')
    else:
        lock=(SCALE/'scheduler.lock').open('a+')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('Twelve-lane job already active');return
    if a.group:
        if a.group_lock_fd is None:raise RuntimeError('Group lock required')
        group_lock=os.fdopen(a.group_lock_fd,'a+')
        worker.run_group(a.group,LANES[a.lane]);return
    if a.background:
        with (SCALE/'scheduler.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],
                cwd=ROOT/'DataFlow',env=ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True,pass_fds=(lock.fileno(),))
        save(SCALE/'worker.json',dict(pid=child.pid,launched_at=now()));print(json.dumps(dict(pid=child.pid,status=str(SCALE/'status.json'))));return
    run(lock)


if __name__=='__main__':main()
