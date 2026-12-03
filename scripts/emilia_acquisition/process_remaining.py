"""Sequential complete-pipeline processing of acquired Emilia groups except B00001.

Reuse the validated B00001 stage/verification helpers without modifying that
frozen run. One group child at a time; 250 clips per pipeline batch.
"""
import argparse
import collections
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import process_b00001 as common

ROOT = common.ROOT
OUT = ROOT / 'evidence/capacity/emilia_remaining_processing'
ACQUIRED = ROOT / 'evidence/capacity/emilia_zh_acquisition'
ENV = common.ENV
save, write, freeze, now, file_hash = common.save, common.write, common.freeze, common.now, common.file_hash


def scan_usage(path):
    size = allocated = files = 0
    for base, _, names in os.walk(path):
        for name in names:
            st = (Path(base) / name).stat()
            size += st.st_size
            allocated += st.st_blocks * 512
            files += 1
    return dict(logical_bytes=size, allocated_bytes=allocated, files=files)


def prepare_plan():
    groups = collections.defaultdict(lambda: dict(clips=0, seconds=0., audio_bytes=0))
    with sqlite3.connect(f'file:{ACQUIRED}/ledger.sqlite3?mode=ro', uri=True) as db:
        for payload, in db.execute('SELECT payload FROM clips ORDER BY sample_id'):
            row = json.loads(payload)
            group = row['sample_id'].split('_')[1]
            if group == 'B00001':
                continue
            g = groups[group]
            g['clips'] += 1
            g['seconds'] += row['duration_seconds']
            g['audio_bytes'] += row['audio_bytes']
    if len(groups) != 19 or sum(g['clips'] for g in groups.values()) != 470376:
        raise RuntimeError('Acquired remaining scope changed')
    plan = dict(version='emilia-remaining-1', groups=dict(sorted(groups.items())),
                count=sum(g['clips'] for g in groups.values()), seconds=sum(g['seconds'] for g in groups.values()),
                source_plan_sha256=file_hash(ACQUIRED / 'plan.json'),
                baseline_summary_sha256=file_hash(common.OUT / 'summary.json'),
                runner_sha256=file_hash(__file__), helper_sha256=file_hash(common.__file__),
                policy='All acquired groups except B00001; serial groups, fixed hashed clip order; first20 then250; source hash/strict decode; full existing pipeline; no quality filtering',
                reference='Automatic source text disagreement, not human gold accuracy',
                disk_reserve_bytes=500 * 1024**3, minimum_free_bytes=50 * 1024**3)
    freeze(OUT / 'plan.json', plan)
    if not (OUT / 'resource_estimate.json').exists():
        baseline = scan_usage(common.OUT)
        base = json.loads((common.OUT / 'summary.json').read_text())
        # Two PCM16 copies: normalized audio and pipeline cropped clips.
        audio_bytes = plan['seconds'] * 16000 * 2 * 2
        pcm_base = 0
        for directory in (common.OUT / 'batches').iterdir():
            for kind in ('normalized_audio', 'clips'):
                if (directory / kind).exists():
                    pcm_base += scan_usage(directory / kind)['allocated_bytes']
        overhead = max(0, baseline['allocated_bytes'] - pcm_base) * plan['count'] / base['processed_clips']
        meminfo = dict((line.split(':')[0], int(line.split()[1]) * 1024) for line in Path('/proc/meminfo').read_text().splitlines() if len(line.split()) >= 3 and line.split()[2] == 'kB')
        estimate = dict(updated_at=now(), remaining_groups=19, remaining_clips=plan['count'],
                        remaining_hours=plan['seconds']/3600, baseline=baseline,
                        projected_pcm_bytes=audio_bytes, projected_other_allocated_bytes=overhead,
                        projected_total_bytes=audio_bytes+overhead, planned_budget_bytes=plan['disk_reserve_bytes'],
                        filesystem_free_bytes=shutil.disk_usage(OUT).free,
                        ram_available_bytes=meminfo['MemAvailable'], incremental_ram_budget_gib=[8,16],
                        ram_estimate_is_not_measurement=True,
                        gpu_policy='Reuse existing 8002/8010; one group and one inference request at a time; no extra model workers; GPU memory not proportional to hours',
                        time_estimate='B00001~5h51m for77.95h; rough remaining~92h at same throughput, not a deadline',
                        estimated_files=round(baseline['files']*plan['count']/base['processed_clips']))
        save(OUT / 'resource_estimate.json', estimate)
    if shutil.disk_usage(OUT).free < plan['disk_reserve_bytes'] + plan['minimum_free_bytes']:
        raise RuntimeError('Disk below preflight budget plus safety reserve')
    return plan


def group_rows(group):
    rows = []
    with sqlite3.connect(f'file:{ACQUIRED}/ledger.sqlite3?mode=ro', uri=True) as db:
        for payload, in db.execute("SELECT payload FROM clips WHERE sample_id LIKE ?", ('ZH_' + group + '_%',)):
            p = json.loads(payload)
            if p['sample_id'].split('_')[1] != group:
                raise RuntimeError('Wrong source group')
            meta = p['source_metadata']
            if meta['language'] != 'zh' or not isinstance(meta.get('text'), str):
                raise RuntimeError('Missing source text or wrong language')
            path = Path(p['audio_path']).resolve()
            if path.parent != ROOT / 'datasets/emilia/zh/audio' / group or not path.is_file():
                raise RuntimeError('Wrong source audio location')
            rows.append(dict(dataset='emilia_' + group.lower(), recording_id=p['sample_id'],
                language='zh', strategy='provided_segments', split='development',
                usage='production_source_transcript_comparison_not_gold_benchmark',
                audio_path=str(path), text=meta['text'], speaker_id=meta['speaker'],
                source_audio_sha256=p['audio_sha256'], source_duration_seconds=p['duration_seconds'],
                source_repo=p['source_repo'], source_revision=p['source_revision'],
                source_shard=p['source_shard'], source_member=p['source_member'], source_metadata=meta))
    rows.sort(key=lambda r: hashlib.sha256(('emilia-remaining-v1:' + r['recording_id']).encode()).hexdigest())
    return rows


def summarize_group(directory, rows, checks, completed, stage):
    # The existing verifier aggregates by a historical dataset key. Give it an
    # in-memory alias only; original pipeline files retain their true dataset.
    totals = {}
    n = 0
    hours = 0.
    align = dict(asr=collections.Counter(), source=collections.Counter())
    for path, s, v in completed:
        key = rows[0]['dataset'] + '/zh/provided_segments/development'
        common.add_metrics(totals, s['groups'][key]['metrics'])
        n += s['recordings']
        hours += v['hours']
        align['asr'].update(s['asr_alignment_status'])
        align['source'].update(s['reference_alignment_status'])
    bad = [r for r in checks.values() if r['status'] != 'passed']
    result = dict(status=stage, updated_at=now(), requested_clips=len(rows), processed_clips=n,
        processed_hours=hours, decode_rejected=len(bad), pending_clips=len(rows)-n-len(bad),
        metrics=totals, alignment=align, retry_count=sum(s['retry_count'] for _,s,_ in completed),
        still_flagged=sum(s['still_flagged'] for _,s,_ in completed), qualified_hours_added=0,
        reference_kind='machine source text; disagreement not human gold',
        batches=[dict(batch=p.name, recordings=s['recordings']) for p,s,v in completed])
    if stage.startswith('complete') and result['pending_clips']:
        raise RuntimeError('Incomplete group coverage')
    save(directory/'summary.json',result)
    write(directory/'decode_failures.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in bad))
    # Rebuild once per group, not after every batch, to avoid quadratic I/O.
    if stage.startswith('complete'):
        temp=directory/'transcripts.jsonl.tmp'
        with temp.open('wb') as output:
            for path,_,_ in completed:
                with (path/'transcripts.jsonl').open('rb') as source:
                    shutil.copyfileobj(source,output,1024**2)
        temp.replace(directory/'transcripts.jsonl')
    links='\n'.join(f'<li><a href="batches/{p.name}/review.html">{p.name} ({s["recordings"]}条)</a></li>' for p,s,v in completed)
    write(directory/'review.html',f'<!doctype html><meta charset="utf-8"><h1>{rows[0]["dataset"]}</h1><p>已完成{n}/{len(rows)}条；来源自动转写差异，不是金标准错误率。</p><a href="summary.json">统计</a><ul>{links}</ul>')
    return result


def group_run(group):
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
        asr=QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions',model,language='zh',read_timeout=240)
        retry=QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions',model,language='zh',read_timeout=240,repetition_penalty=1.1)
        aligner=QwenForcedAlignerServing('http://127.0.0.1:8010/v1/align',read_timeout=180)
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


def publish(plan,stage,current=None,child_pid=None):
    groups={};metrics={};processed=0;hours=0.;rejected=0
    for group in plan['groups']:
        path=OUT/'groups'/group/'summary.json'
        if path.exists():
            s=json.loads(path.read_text());groups[group]={k:s[k] for k in ('status','processed_clips','processed_hours','decode_rejected','pending_clips')}
            processed+=s['processed_clips'];hours+=s['processed_hours'];rejected+=s['decode_rejected']
            common.add_metrics(metrics,s['metrics'])
    state=dict(stage=stage,updated_at=now(),pid=os.getpid(),child_pid=child_pid,current_group=current,
        current_group_status=str(OUT/'groups'/current/'status.json') if current else None,
        requested_clips=plan['count'],requested_hours=plan['seconds']/3600,processed_clips=processed,
        processed_hours=hours,decode_rejected=rejected,pending_clips=plan['count']-processed-rejected,
        groups=groups,metrics=metrics,disk_free_bytes=shutil.disk_usage(OUT).free,qualified_hours_added=0)
    save(OUT/'status.json',state);save(OUT/'summary.json',state)
    links='\n'.join(f'<li><a href="groups/{g}/review.html">{g}: {s["processed_clips"]}条</a></li>' for g,s in groups.items())
    write(OUT/'review.html',f'<!doctype html><meta charset="utf-8"><h1>Emilia其余19批次</h1><p>完成{processed}/{plan["count"]}条；源自动文字差异，不是人工金标准错误率。B00001结果独立保留。</p><a href="summary.json">汇总</a><ul>{links}</ul>')
    start='<!-- emilia-remaining-processing -->';end='<!-- /emilia-remaining-processing -->'
    body=f'''{start}
## Emilia 其余19批次完整流程处理

更新：{now()}；状态 `{stage}`，当前批次 `{current}`，后台PID `{os.getpid()}`。

范围：已获取候选中除B00001以外的19个目录，共470,376条、{plan['seconds']/3600:.6f}小时。不重复获取、不重跑已完成B00001。B00029/B00087/B00090仅处理已经入选的文件，不补齐源包。

容量预估：两份16k/单声道/PCM16派生音频约281.56 GB，加缓存/对齐/逐条结果/试听及文件系统分配开销，按B00001实测推算新增约333 GB，保守预算500 GiB；开跑时磁盘可用约5.6 TiB。每组独立子进程、每批250条、单请求复用现有8002/8010，不额外加载模型；RAM新增预算8–16GiB（初估，实际峰值见各组status的max_rss_kib），显存不随总小时数累积。详见resource_estimate.json。每批检查剩余磁盘，低于50GiB暂停并保留断点。

已完成全流程 {processed:,}/470,376 条（{hours:.6f} h），严格解码异常 {rejected} 条。归一化/VAD信号/默认Qwen及条件1.1/双路对齐/基础和数字字形差异；原边界、原文及全部正常/高差异行保留，解码失败原件保留单列。无SED/说话人/顺滑/语义/翻译和质量过滤。每批独立编辑距离与分母核验。这里的CER/WER是与来源自动转写的差异，不声称人工金标准CER＜4%，人工合格小时不自动增加。

[实时进度](../evidence/capacity/emilia_remaining_processing/status.json) · [复核入口](../evidence/capacity/emilia_remaining_processing/review.html) · [统计](../evidence/capacity/emilia_remaining_processing/summary.json) · [容量预估](../evidence/capacity/emilia_remaining_processing/resource_estimate.json)。各组groups/Bxxxxx有独立日志、transcripts.jsonl、review.html、summary及逐批完整证据；转写按批次即存，整组结束导出汇总清单。

后台断线继续；续跑 `/data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/emilia_acquisition/process_remaining.py --background`。同一任务文件锁覆盖子进程，已完成组复核清单哈希后跳过；中途组复用冻结pipeline缓存。运行耗时按B00001仅粗估约4天，实际取决于服务负载。
{end}'''
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=ROOT/'data_registry/CAPACITY.md';text=path.read_text()
        if start in text:text=text[:text.index(start)]+body+text[text.index(end)+len(end):]
        else:
            i=text.index('\n')+1;text=text[:i]+'\n'+body+'\n'+text[i:]
        write(path,text)
    return state


def supervise(plan,lock):
    import requests
    with requests.Session() as s:
        s.trust_env=False
        r=s.get('http://127.0.0.1:8002/v1/models',timeout=15);r.raise_for_status()
        if '/data/lsr/models/Qwen3-ASR-1.7B' not in [x['id'] for x in r.json()['data']]:raise RuntimeError('Unexpected ASR model')
        r=s.get('http://127.0.0.1:8010/health',timeout=15);r.raise_for_status()
        if r.json().get('model')!='/data/lsr/models/Qwen3-ForcedAligner-0.6B':raise RuntimeError('Unexpected aligner model')
    revisions=dict(asr=common.model_revision('/data/lsr/models/Qwen3-ASR-1.7B','/data/lsr/local_services/asr.json'),
        aligner=common.model_revision('/data/lsr/models/Qwen3-ForcedAligner-0.6B','/data/lsr/local_services/aligner.json'))
    freeze(OUT/'model_revisions.json',revisions)
    for group in plan['groups']:
        directory=OUT/'groups'/group;directory.mkdir(parents=True,exist_ok=True)
        if (directory/'done.json').exists():
            done=json.loads((directory/'done.json').read_text())
            for name,digest in done['artifacts'].items():
                if file_hash(directory/name)!=digest:raise RuntimeError('Completed group evidence changed')
            if done['plan_sha256']!=file_hash(OUT/'plan.json'):raise RuntimeError('Completed group protocol differs')
            continue
        with (directory/'processing.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--group',group,'--lock-fd',str(lock.fileno())],
                cwd=ROOT/'DataFlow',env=ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,close_fds=True,pass_fds=(lock.fileno(),))
        while True:
            publish(plan,'running',group,child.pid)
            try:code=child.wait(timeout=60);break
            except subprocess.TimeoutExpired:pass
        if code:
            publish(plan,'failed',group,child.pid)
            raise RuntimeError('Group failed; inspect group log; caches retained')
        summary=json.loads((directory/'summary.json').read_text())
        if not summary['status'].startswith('complete') or summary['pending_clips']:
            raise RuntimeError('Child did not complete scope')
        save(directory/'done.json',dict(plan_sha256=file_hash(OUT/'plan.json'),artifacts={n:file_hash(directory/n) for n in ['summary.json','transcripts.jsonl','plan.json']}))
    state=publish(plan,'complete')
    if state['pending_clips']:raise RuntimeError('Final coverage mismatch')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--estimate-only',action='store_true');parser.add_argument('--background',action='store_true');parser.add_argument('--lock-fd',type=int);parser.add_argument('--group');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.lock_fd is not None:lock=os.fdopen(args.lock_fd,'a+')
    else:
        lock=(OUT/'worker.lock').open('a+')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('Remaining Emilia worker already active.');return
    if args.group:
        group_run(args.group);return
    if args.background:
        with (OUT/'processing.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],cwd=ROOT/'DataFlow',env=ENV,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True,pass_fds=(lock.fileno(),))
        save(OUT/'worker.json',dict(pid=child.pid,started_at=now()));print(json.dumps(dict(pid=child.pid,status=str(OUT/'status.json'))));return
    plan=prepare_plan()
    if args.estimate_only:print((OUT/'resource_estimate.json').read_text());return
    try:supervise(plan,lock)
    except Exception:
        publish(plan,'failed');raise


if __name__=='__main__':main()
