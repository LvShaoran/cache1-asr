"""Current mandatory-SED pipeline on all 2712 local ChildMandarin development clips."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import collections
import fcntl
import html
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import wave

import run_aishell1_sed as core
from run_official_aishell1 import ROOT, ENV, now, save, freeze

OUT=ROOT/'evidence/capacity/childmandarin_sed_validation'
SOURCE=ROOT/'evidence/capacity/remaining_processing'
core.OUT=OUT
core.KEY='childmandarin/zh/provided_segments/development'
N=2712
PYTHON='/data/lsr/envs/dataflow/bin/python'
read=core.read


def prepare():
    if (OUT/'protocol.json').exists():
        protocol=read(OUT/'protocol.json')
        for p,h in protocol['code_sha256'].items():
            if core.file_hash(p)!=h:raise ValueError('Frozen file changed: '+p)
        rows=[json.loads(s) for s in (OUT/'input.jsonl').read_text().splitlines()]
        assert core.file_hash(OUT/'input.jsonl')==protocol['input_sha256'] and len(rows)==N
        return rows,protocol
    core.state('verifying_inputs',total=N)
    protected={}
    def protect(p,expected=None):
        p=Path(p);h=core.file_hash(p)
        if expected and h!=expected:raise ValueError('Hash mismatch: '+str(p))
        protected[str(p)]=h
    partition=SOURCE/'partition.json';protect(partition)
    assert read(partition)['childmandarin']['development']==N
    manifest=ROOT/'data_registry/childmandarin/candidates_20261029/candidate_manifest.jsonl';protect(manifest)
    candidates={r['sample_id']:r for r in [json.loads(s) for s in manifest.read_text().splitlines()]}
    rows=[];seconds=0;conflicts=0
    for p in sorted((SOURCE/'rows/childmandarin').glob('*.json')):
        protect(p);r=read(p)
        assert r['collection_role']=='development' and not r['redacted'] and r['official_split']=='train'
        c=candidates[r['sample_id']];assert c['annotation']['text']==r['reference_original']
        assert ' '.join(r['reference_lexical'].split())==' '.join(r['reference_original'].split())
        path=r['normalized_audio_path'];protect(path,r['normalized_audio_sha256'])
        with wave.open(path,'rb') as w:
            assert (w.getnchannels(),w.getsampwidth(),w.getframerate())==(1,2,16000)
            frames=w.getnframes();assert frames==r['end_sample'] and r['start_sample']==0
            assert len(w.readframes(frames))==frames*2
        seconds+=frames/16000;conflicts+=bool(r['metadata_conflicts'])
        rows.append(dict(dataset='childmandarin',recording_id=r['sample_id'],speaker_id=r['speaker_id'],language='zh',
            strategy='provided_segments',split='development',official_split='train',audio_path=path,
            source_audio_sha256=r['normalized_audio_sha256'],text=r['reference_original'],
            metadata_conflicts=r['metadata_conflicts'],speaker_metadata=c['speaker_metadata'],source_annotation=c['annotation'],
            legacy_transcript=r['transcript'],legacy_asr_status=r['asr_status']))
    assert len(rows)==N and len({r['recording_id'] for r in rows})==N
    dev_speakers={r['speaker_id'] for r in rows}
    held=[v for k,v in candidates.items() if k not in {r['recording_id'] for r in rows}]
    assert len(held)==197 and not dev_speakers & {r['speaker_id'] for r in held}
    inp=OUT/'input.jsonl';inp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));protect(inp)
    active=read('/data/lsr/local_services/active_asr_lanes.json')['lanes']
    lanes=[next(x for x in active if x['asr_url']==f'http://127.0.0.1:{port}/v1/audio/transcriptions') for port in [8202,8402]]
    models_path=ROOT/'evidence/capacity/official_benchmarks/aishell1_test/model_revisions.json';protect(models_path);models=read(models_path)
    for m in models.values():
        for name,h in m['model_files'].items():protect(Path(m['model_path'])/name,h)
    sed_paths=[Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]
    for p in sed_paths:protect(p)
    paths=[Path(__file__),Path(core.__file__),Path(__file__).with_name('run_official_aishell1.py'),Path(__file__).with_name('run_official_librispeech.py')]
    paths+=list((ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines').glob('core_speech*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/operators/core_speech').rglob('*.py'))
    paths+=[ROOT/'DataFlow/dataflow/serving'/x for x in ['qwen_asr_serving.py','api_asr_serving.py','qwen_forced_aligner_serving.py','atst_sed_serving.py']]
    for p in paths:protect(p)
    protocol=dict(version='childmandarin-local-sed-1',created_at=now(),total=N,speakers=len(dev_speakers),audio_seconds=seconds,
        metadata_conflict_samples=conflicts,sealed_samples=197,sealed_speakers_disjoint=True,
        input_sha256=core.file_hash(inp),code_sha256=protected,models=models,lanes=lanes,
        asr_revision=core.digest(models['asr']),aligner_revision=core.digest(models['aligner']),
        sed_revision=core.digest({str(p):core.file_hash(p) for p in sed_paths}),sed_required=True,policy=core.POLICY,
        retry_penalty=1.1,batch_size=100,smoothing=False,diarization=False,paid_calls=0,
        scope='All existing local train-derived development clips. Not full official test. Conflicting metadata flagged, not filtered.',
        scoring='Full original references retained; SED-skipped speech counted as deletions. Basic and numeric/glyph normalized micro CER/WER.',
        reuse='Existing verified normalized audio; no historical ASR reuse; compatible current caches resumable.')
    freeze(OUT/'protocol.json',protocol)
    return rows,protocol


def publish(results,stage,elapsed,error=None):
    totals={};coverage=collections.Counter()
    for v in results.values():core.add(totals,v['metrics']);coverage.update(v['coverage'])
    n=sum(v['samples'] for v in results.values())
    s=dict(stage=stage,updated_at=now(),completed=n,total=N,metrics=totals,coverage=dict(coverage),
           retries=sum(v['retries'] for v in results.values()),samples_with_sed_exclusion=sum(v['samples_with_sed_exclusion'] for v in results.values()),
           changed_segment_boundaries=sum(v['changed_segment_boundaries'] for v in results.values()),error=error,
           scoring_scope='Full local development references; not official test',protocol_sha256=core.file_hash(OUT/'protocol.json'))
    save(OUT/'summary.json',s)
    core.state(stage,completed=n,total=N,elapsed_seconds=elapsed,remaining_seconds_estimate=elapsed*(N-n)/n if n else None,error=error)
    table='| 口径 | CER | WER |\n|---|---:|---:|\n'
    for mode,label in [('basic','基础清洗'),('normalized','数字／字形规则')]:
        vals=[f"{totals['selected/'+mode+'/'+m]['rate']:.4%}" if totals else '待完成' for m in ['cer','wer']]
        table+=f'| {label} | {vals[0]} | {vals[1]} |\n'
    h=['<!doctype html><meta charset="utf-8"><title>ChildMandarin SED复测</title>',
       '<style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}pre{white-space:pre-wrap}</style>',
       f'<h1>ChildMandarin · SED完整流程</h1><p>{html.escape(stage)} · {n}/{N}</p>',
       '<p>本地train开发子集，非完整test；保留原短句边界及全部原始参考。SED跳过计删除，元数据冲突不自动过滤。未完成时仅为部分成绩。</p>',
       '<p><a href="summary.json">分数与SED覆盖率</a> · <a href="protocol.json">协议</a> · <a href="status.json">进度</a></p>',
       '<pre>'+table+'</pre>']
    for i in sorted(results):h.append(f'<a href="batches/{i:03d}/review.html">批次{i:03d}</a>　')
    (OUT/'review.html').write_text('\n'.join(h))
    protocol=read(OUT/'protocol.json');a='<!-- childmandarin-current-sed -->';b='<!-- /childmandarin-current-sed -->'
    body=f'{a}\n## ChildMandarin 本地开发范围：当前完整SED流程\n\n更新：{now()}；状态 `{stage}`，{n}/{N}条。{protocol["speakers"]}个说话人ID，{protocol["audio_seconds"]/3600:.6f}小时；来源train，非完整test。另197条按说话人隔离的封存样本未运行。SED前置、保留原短句、Qwen3-ASR＋异常1.1重试、双路对齐、统一计分，无顺滑或说话人分离。复用已验证规范化音频，原参考不改，{protocol["metadata_conflict_samples"]}条元数据冲突保留标记，原始参考完整计分，SED排除计删除。\n\n'+table+f'\nSED排除样本{s["samples_with_sed_exclusion"]}条，条件重试{s["retries"]}次；未完成时分数仅代表已完成部分。\n\n[复核页](../evidence/capacity/childmandarin_sed_validation/review.html) · [状态](../evidence/capacity/childmandarin_sed_validation/status.json) · [冻结协议](../evidence/capacity/childmandarin_sed_validation/protocol.json)\n'+b+'\n'
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);p=ROOT/'data_registry/CAPACITY.md';old=p.read_text()
        new=old[:old.index(a)]+body+old[old.index(b)+len(b):] if a in old else body+'\n'+old
        tmp=p.with_suffix('.child-sed.tmp');tmp.write_text(new);tmp.replace(p)


def run():
    started=time.monotonic();results={}
    try:
        rows,protocol=prepare();publish(results,'running',0)
        import requests
        with requests.Session() as s:
            s.trust_env=False
            s.get('http://127.0.0.1:8015/health',timeout=20).raise_for_status()
            for lane in protocol['lanes']:
                r=s.get(lane['asr_url'].replace('/audio/transcriptions','/models'),timeout=20);r.raise_for_status()
                assert protocol['models']['asr']['model_path'] in [x['id'] for x in r.json()['data']]
                r=s.get(lane['aligner_url'].replace('/v1/align','/health'),timeout=20);r.raise_for_status()
                assert r.json()['model']==protocol['models']['aligner']['model_path']
        mutex=threading.Lock()
        def progress(i,v):
            with mutex:results[i]=v;publish(results,'running',time.monotonic()-started)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for f in as_completed([pool.submit(core.worker,rows,protocol,i,progress) for i in range(2)]):f.result()
        assert sum(v['samples'] for v in results.values())==N
        save(OUT/'verification.json',dict(status='passed',samples=N,full_references_preserved=True,independent_edit_distance=True,
             source_and_code_hashes_verified=True,sed_required=True,sealed_speakers_excluded=True,protocol_sha256=core.file_hash(OUT/'protocol.json')))
        publish(results,'complete',time.monotonic()-started)
    except Exception as exc:
        if (OUT/'protocol.json').exists():publish(results,'failed',time.monotonic()-started,str(exc))
        else:core.state('failed',error=str(exc))
        raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--background',action='store_true');p.add_argument('--lock-fd',type=int);args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if args.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.prepare:prepare();publish({},'prepared',0);return
        if args.background:
            env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
            with (OUT/'runner.log').open('a') as log:
                child=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json',dict(pid=child.pid,started_at=now()));print('Started',child.pid);return
        run()

if __name__=='__main__':main()
