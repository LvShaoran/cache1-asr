"""Parallel replica workers; preserves the original remaining-run scope and caches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

import process_remaining as serial
common = serial.common
ROOT, OUT, ENV = serial.ROOT, serial.OUT, serial.ENV
save, write, freeze, now, file_hash = serial.save, serial.write, serial.freeze, serial.now, serial.file_hash
group_rows, summarize_group = serial.group_rows, serial.summarize_group
PAR = OUT / 'parallel'
LANES = [
    dict(id=0, asr_gpu=4, aligner_gpu=5, asr_url='http://127.0.0.1:8002/v1/audio/transcriptions', aligner_url='http://127.0.0.1:8010/v1/align'),
    dict(id=1, asr_gpu=0, aligner_gpu=0, asr_url='http://127.0.0.1:8102/v1/audio/transcriptions', aligner_url='http://127.0.0.1:8110/v1/align'),
    dict(id=2, asr_gpu=1, aligner_gpu=1, asr_url='http://127.0.0.1:8202/v1/audio/transcriptions', aligner_url='http://127.0.0.1:8210/v1/align'),
    dict(id=3, asr_gpu=3, aligner_gpu=3, asr_url='http://127.0.0.1:8302/v1/audio/transcriptions', aligner_url='http://127.0.0.1:8310/v1/align')]


def run_group(group, lane):
    from dataflow.serving.qwen_asr_serving import QwenASRServing
    from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
    from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechBenchmarkPipeline
    from dataflow.utils.speech.benchmark import digest
    plan=json.loads((OUT/'plan.json').read_text());directory=OUT/'groups'/group
    directory.mkdir(parents=True,exist_ok=True)
    rows=group_rows(group)
    if len(rows)!=plan['groups'][group]['clips']:
        raise RuntimeError('Group coverage changed')
    freeze(directory/'plan.json',dict(records=rows,global_plan_sha256=file_hash(OUT/'plan.json')))
    revisions=json.loads((OUT/'model_revisions.json').read_text())
    completed=[];checks={}
    with ExitStack() as resources:
        model='/data/lsr/models/Qwen3-ASR-1.7B'
        asr=QwenASRServing(lane['asr_url'],model,language='zh',read_timeout=240)
        retry=QwenASRServing(lane['asr_url'],model,language='zh',read_timeout=240,repetition_penalty=1.1)
        aligner=QwenForcedAlignerServing(lane['aligner_url'],read_timeout=180)
        for service in (asr,retry,aligner):
            service.session.trust_env=False;resources.callback(service.cleanup)
        for number,batch in enumerate(common.batches(rows)):
            if shutil.disk_usage(OUT).free<plan['minimum_free_bytes']:
                raise RuntimeError('Free disk below50GiB; checkpoints retained')
            path=directory/'batches'/f'{number:04d}';path.mkdir(parents=True,exist_ok=True)
            save(directory/'status.json',dict(stage='preflight',batch=number,updated_at=now(),pid=os.getpid(),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            if (path/'preflight.json').exists():
                checked=json.loads((path/'preflight.json').read_text())
                if [(r['recording_id'],r['source_sha256']) for r in checked]!=[(r['recording_id'],r['source_audio_sha256']) for r in batch]:
                    raise RuntimeError('Preflight identity mismatch')
                for row in batch:
                    if file_hash(row['audio_path'])!=row['source_audio_sha256']:raise RuntimeError('Source changed')
            else:
                with ThreadPoolExecutor(max_workers=4) as pool:checked=list(pool.map(common.preflight,batch))
                save(path/'preflight.json',checked)
            checks.update((r['recording_id'],r) for r in checked)
            valid=[r for r in batch if checks[r['recording_id']]['status']=='passed']
            content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in valid)
            manifest=path/'input.jsonl'
            if manifest.exists() and manifest.read_text()!=content:raise RuntimeError('Frozen input changed')
            if not manifest.exists():write(manifest,content)
            if valid:
                save(directory/'status.json',dict(stage='full_pipeline',batch=number,total=len(rows),updated_at=now(),pid=os.getpid(),pipeline_status=str(path/'status.json'),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                summary=SpeechBenchmarkPipeline(asr,aligner,str(manifest),str(path),digest(revisions['asr']),digest(revisions['aligner']),retry_serving=retry,vad_backend='silero',enable_smoothing=False, enable_sed=False).forward()
                key=rows[0]['dataset']+'/zh/provided_segments/development'
                alias=dict(summary,groups={'emilia_b00001/zh/provided_segments/development':summary['groups'][key]})
                verified=common.verify_batch(path,valid,alias)
                completed.append((path,summary,verified))
            summarize_group(directory,rows,checks,completed,'running')
        stage='complete_with_decode_failures' if any(r['status']!='passed' for r in checks.values()) else 'complete'
        result=summarize_group(directory,rows,checks,completed,stage)
        save(directory/'status.json',dict(stage=stage,updated_at=now(),pid=os.getpid(),completed=result['processed_clips'],max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def identity(pid):
    try:
        root=Path('/proc')/str(pid)
        stat=(root/'stat').read_text().split(') ',1)[1].split()
        if stat[0]=='Z':return None
        return dict(pid=pid,start_ticks=stat[19],command=(root/'cmdline').read_bytes().replace(b'\0',b' ').decode())
    except FileNotFoundError:return None


def alive(record):
    found=identity(record['pid'])
    return found is not None and found['start_ticks']==record['start_ticks'] and found['command']==record['command']


def check_services():
    import requests
    results=[]
    with requests.Session() as session:
        session.trust_env=False
        for lane in LANES:
            a=session.get(lane['asr_url'].replace('/v1/audio/transcriptions','/v1/models'),timeout=15)
            a.raise_for_status()
            if '/data/lsr/models/Qwen3-ASR-1.7B' not in [r['id'] for r in a.json()['data']]:raise RuntimeError('ASR model mismatch')
            b=session.get(lane['aligner_url'].replace('/v1/align','/health'),timeout=15)
            b.raise_for_status()
            if b.json().get('model')!='/data/lsr/models/Qwen3-ForcedAligner-0.6B':raise RuntimeError('Aligner model mismatch')
            results.append(dict(lane=lane['id'],healthy=True))
    save(PAR/'health.json',dict(checked_at=now(),lanes=results))


def validate_done(group):
    directory=OUT/'groups'/group
    done_path=directory/'done.json'
    if not done_path.exists():return False
    done=json.loads(done_path.read_text())
    if done['plan_sha256']!=file_hash(OUT/'plan.json'):raise RuntimeError('Group done protocol mismatch')
    for name,digest in done['artifacts'].items():
        if file_hash(directory/name)!=digest:raise RuntimeError('Completed output hash differs')
    return True


def finish(group):
    directory=OUT/'groups'/group
    s=json.loads((directory/'summary.json').read_text())
    expected=json.loads((OUT/'plan.json').read_text())['groups'][group]['clips']
    if not s['status'].startswith('complete') or s['pending_clips'] or s['processed_clips']+s['decode_rejected']!=expected:
        raise RuntimeError('Group incomplete')
    save(directory/'done.json',dict(plan_sha256=file_hash(OUT/'plan.json'),artifacts={n:file_hash(directory/n) for n in ['summary.json','transcripts.jsonl','plan.json']}))


def next_group(plan, assignments, done, active, lane):
    # Bind every group permanently to its endpoint pair, so partial-run cache
    # manifests remain valid. Longest groups first reduces the final tail.
    candidates=[g for g in plan['groups'] if g not in done and g not in active
                and (g not in assignments or assignments[g]==lane)]
    return max(candidates,key=lambda g:(plan['groups'][g]['seconds'],g)) if candidates else None


def report(plan,active,done,failures,started, baseline_count):
    first=next(iter(active),None)
    serial.publish(plan,'parallel_running' if active or len(done)<len(plan['groups']) else 'complete',first,
                   active[first]['pid'] if first else None)
    state=json.loads((OUT/'status.json').read_text())
    state.update(stage='complete' if len(done)==len(plan['groups']) else ('parallel_running_with_failed_lanes' if failures else 'parallel_running'),
                 parallel_lanes=len(LANES),active_groups=active,completed_groups=sorted(done),failures=failures,
                 elapsed_seconds=time.time()-started,additional_processed_since_parallel_start=state['processed_clips']-baseline_count,
                 scheduler_script=str(Path(__file__).resolve()))
    for group,process in active.items():
        path=OUT/'groups'/group/'status.json'
        if path.exists():process['progress']=json.loads(path.read_text())
    save(PAR/'status.json',state);save(OUT/'status.json',state)
    marker='<!-- emilia-parallel -->';end='<!-- /emilia-parallel -->'
    rows='\n'.join(f"| {l['id']} | {l['asr_gpu']} | {l['aligner_gpu']} | {l['asr_url'].split(':')[2].split('/')[0]} / {l['aligner_url'].split(':')[2].split('/')[0]} |" for l in LANES)
    body=f'''{marker}
## Emilia 多 GPU 并行加速

更新：{now()}；状态 `{state['stage']}`。用户授权按实际资源尽量缩短处理时间，现配置4路独立ASR/Aligner副本，单卡小模型无需跨卡张量并行。

| 处理路 | ASR GPU | Aligner GPU | 端口 ASR / Aligner |
|---|---:|---:|---|
{rows}

保留原B00004正在运行的子任务，只接管旧串行调度器，原服务不重启。新增路独立输出组，组→端口固定，文件锁避免重复；原缓存/模型权重/计分规则不变。同组的失败只阻断对应路，其他路继续；失败记录须检查，不能当完成。按剩余组时长优先分配，避免所有大组留到末尾。

新增3套服务预计常驻显存约20GiB/套（ASR原实例约11838MiB，Aligner原实例约8628MiB；实际随负载变化）。各GPU仍有其他任务，4路不保证线性4倍加速。最终数据产物约333GB及500GiB磁盘预算不随并行路数翻倍；RAM由单组变为最多4组，同时记录各组max_rss_kib。吞吐与剩余时间须以持续实测为准。

累计已完成全流程 {state['processed_clips']:,}/470,376 条；完成组{len(done)}/19；活动组：{', '.join(active) or '无'}。失败路：{len(failures)}。

[并行实时状态](../evidence/capacity/emilia_remaining_processing/parallel/status.json) · [总复核入口](../evidence/capacity/emilia_remaining_processing/review.html) · [部署记录](../../local_services/emilia_parallel/)；各组处理结果继续使用原groups/Bxxxxx目录，不重复生成两份数据。后续续跑请用 `/data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/emilia_acquisition/process_parallel.py --background`，不要恢复旧串行调度器。
{end}'''
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=ROOT/'data_registry/CAPACITY.md';text=path.read_text()
        if marker in text:text=text[:text.index(marker)]+body+text[text.index(end)+len(end):]
        else:
            i=text.index('\n')+1;text=text[:i]+'\n'+body+'\n'+text[i:]
        write(path,text)


def supervise(lock):
    check_services()
    plan=json.loads((OUT/'plan.json').read_text())
    freeze(PAR/'protocol.json',dict(global_plan_sha256=file_hash(OUT/'plan.json'),parallel_runner_sha256=file_hash(__file__),
           serial_runner_sha256=file_hash(serial.__file__),lanes=LANES,
           inference_policy='Same weights/defaults/maxlen8192/maxseq1/eager/retry1.1; endpoints change only for new groups'))
    assign_path=PAR/'assignments.json'
    assignments=json.loads(assign_path.read_text()) if assign_path.exists() else {}
    adopted_path=PAR/'adoption.json'
    if not adopted_path.exists():
        old=json.loads((OUT/'status.json').read_text())
        if old.get('stage')!='running' or not old.get('child_pid') or not old.get('current_group'):
            raise RuntimeError('Cannot identify active serial supervisor/group; inspect before adoption')
        parent=identity(old['pid']);child=identity(old['child_pid'])
        if not parent or not child or 'process_remaining.py --lock-fd' not in parent['command'] or '--group '+old['current_group'] not in child['command']:
            raise RuntimeError('Supervisor/child PID identity mismatch')
        # A serial parent could finish a group during adoption. Freeze only the
        # scheduler for a moment; its current processing child keeps running.
        os.kill(parent['pid'],signal.SIGSTOP)
        try:
            current=json.loads((OUT/'status.json').read_text())
            if current['child_pid']!=child['pid'] or not alive(child):raise RuntimeError('Serial child changed during adoption')
            adopted=dict(parent=parent,child=child,group=old['current_group'],lane=0,adopted_at=now())
            save(adopted_path,adopted)
            assignments[adopted['group']]=0;save(assign_path,assignments)
            os.kill(parent['pid'],signal.SIGTERM)
        finally:
            try:os.kill(parent['pid'],signal.SIGCONT)
            except ProcessLookupError:pass
    adopted=json.loads(adopted_path.read_text())
    if alive(adopted['parent']):
        # Resume an interrupted handover only after matching the exact process.
        os.kill(adopted['parent']['pid'],signal.SIGTERM)
        try:os.kill(adopted['parent']['pid'],signal.SIGCONT)
        except ProcessLookupError:pass
    active={};children={};handles={};done=set();failures={};failed_lanes=set()
    for group in plan['groups']:
        if validate_done(group):done.add(group)
    group=adopted['group']
    if group not in done and alive(adopted['child']):
        active[group]=dict(pid=adopted['child']['pid'],lane=0,adopted=True,identity=adopted['child'])
    # Per-group locks survive supervisor failure because worker subprocesses
    # inherit them, preventing duplicate inference on a resume.
    started=time.time();baseline=json.loads((OUT/'status.json').read_text()).get('processed_clips',0)
    global_lock=(OUT/'worker.lock').open('a+')
    acquired_global=False
    while len(done)<len(plan['groups']):
        if not acquired_global and not alive(adopted['child']):
            fcntl.flock(global_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired_global=True
        for group,item in list(active.items()):
            process=children.get(group)
            running=process.poll() is None if process else alive(item['identity'])
            if running:continue
            code=process.returncode if process else 0
            try:
                if code:raise RuntimeError('Worker exit '+str(code))
                finish(group);done.add(group)
            except Exception as exc:
                failures[group]=dict(lane=item['lane'],error_type=type(exc).__name__,log=str(OUT/'groups'/group/'processing.log'))
                failed_lanes.add(item['lane'])
            if group in handles:handles.pop(group).close()
            active.pop(group);children.pop(group,None)
        for lane in LANES:
            if lane['id'] in failed_lanes or any(item['lane']==lane['id'] for item in active.values()):continue
            group=next_group(plan,assignments,done,active,lane['id'])
            if group is None:continue
            directory=OUT/'groups'/group;directory.mkdir(parents=True,exist_ok=True)
            handle=(directory/'parallel.lock').open('a+')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close();raise RuntimeError('Untracked active group; inspect before resume')
            assignments[group]=lane['id'];save(assign_path,assignments)
            with (directory/'processing.log').open('ab',buffering=0) as log:
                fds=[lock.fileno(),handle.fileno()]
                if acquired_global:fds.append(global_lock.fileno())
                process=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--group',group,'--lane',str(lane['id']),
                    '--lock-fd',str(lock.fileno()),'--group-lock-fd',str(handle.fileno())],cwd=ROOT/'DataFlow',env=ENV,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,close_fds=True,pass_fds=tuple(fds))
            children[group]=process;handles[group]=handle
            active[group]=dict(pid=process.pid,lane=lane['id'],adopted=False)
        report(plan,active,done,failures,started,baseline)
        if not active:break
        time.sleep(20)
    report(plan,active,done,failures,started,baseline)
    if failures:raise RuntimeError('Some groups failed; successful groups preserved')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--background',action='store_true');parser.add_argument('--group');parser.add_argument('--lane',type=int);parser.add_argument('--lock-fd',type=int);parser.add_argument('--group-lock-fd',type=int);args=parser.parse_args()
    PAR.mkdir(parents=True,exist_ok=True)
    if args.lock_fd is not None:lock=os.fdopen(args.lock_fd,'a+')
    else:
        lock=(PAR/'scheduler.lock').open('a+')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('Parallel task is active; no duplicate launch.');return
    if args.group:
        if args.group_lock_fd is None:raise RuntimeError('Group lock required')
        held=os.fdopen(args.group_lock_fd,'a+')
        run_group(args.group,LANES[args.lane]);return
    if args.background:
        with (PAR/'scheduler.log').open('ab',buffering=0) as log:
            process=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],
                cwd=ROOT/'DataFlow',env=ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True,close_fds=True,pass_fds=(lock.fileno(),))
        save(PAR/'worker.json',dict(pid=process.pid,started_at=now()));print(json.dumps(dict(pid=process.pid,status=str(PAR/'status.json'))));return
    supervise(lock)


if __name__=='__main__':main()

