"""Acquire complete official test-clean/test-other and evaluate with mandatory SED.

Headline metrics use every official reference, including routed-out audio as no
output. Filtered-subset scores are diagnostic only. No test-driven tuning.
"""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

from run_official_aishell1 import ROOT,ENV,now,save,freeze
from dataflow.utils.speech.benchmark import file_hash,digest
from dataflow.utils.speech.sed_routing import POLICY
from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechProcessingPipeline
from dataflow.serving.qwen_asr_serving import QwenASRServing
from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
from dataflow.serving.atst_sed_serving import ATSTSEDServing

OUT=ROOT/'evidence/capacity/official_benchmarks/librispeech_test'
DATA=ROOT/'datasets/librispeech/official_test'
PYTHON='/data/lsr/envs/dataflow/bin/python'
SPLITS={'test-clean':dict(clips=2620,md5='32fa31d27d2e1cad72775fee3f4849a9'),
        'test-other':dict(clips=2939,md5='fb5a50374b501bb3bac4815ee91d3135')}


def read(p):return json.loads(Path(p).read_text())


def md5(p):
    h=hashlib.md5()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def status(stage,**extra):
    value=dict(stage=stage,updated_at=now(),pid=os.getpid(),**extra)
    save(OUT/'status.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True)


def protocol():
    paths=[Path(__file__),ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py',
        ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py',
        ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py',
        *sorted((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py'))]
    services=read(ROOT/'evidence/capacity/duplexconv_bulk/services.json')
    sed={str(p):file_hash(p) for p in [Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]}
    value=dict(version='librispeech-full-test-sed-1',splits=SPLITS,policy=POLICY,sed_required=True,
        code_sha256={str(p):file_hash(p) for p in paths},sed_revision=digest(sed),sed_hashes=sed,
        asr_revision=digest(services['models']['asr']),aligner_revision=digest(services['models']['aligner']),
        model=services['models']['asr']['model_path'],lanes=services['lanes'][:2],
        split='test',strategy='provided_segments',source='https://www.openslr.org/12/',
        transport='https://hf-mirror.com/datasets/k2-fsa/LibriSpeech/resolve/2dd4206a992cd7a475e1ce2e82b708b014319152/',
        primary_scope='Complete official split. All original references retained; skipped audio emits no text and deletions count.',
        scoring='Project basic and numeric/glyph-normalized CER/WER, explicitly named; not asserted to equal another leaderboard normalizer.',
        tuning='Rules frozen before evaluation; no reference-driven routing, smoothing, semantic exemption or test tuning',
        independence='Check IDs/speakers against local train-clean-100 candidates; cannot establish pretrained-model exposure')
    freeze(OUT/'protocol.json',value);return value


def acquire(split):
    import soundfile as sf
    folder=DATA/split;folder.mkdir(parents=True,exist_ok=True)
    archive=DATA/(split+'.tar.gz');part=archive.with_suffix('.gz.part')
    if not archive.exists():
        status('downloading',split=split,archive=str(archive))
        url='https://hf-mirror.com/datasets/k2-fsa/LibriSpeech/resolve/2dd4206a992cd7a475e1ce2e82b708b014319152/'+archive.name
        result=subprocess.run(['/usr/bin/curl','-fLsS','--connect-timeout','20','--max-time','900',
            '--retry','3','--retry-delay','2','--speed-limit','1024','--speed-time','60',
            '-C','-','-o',str(part),url],env=ENV)
        if result.returncode:raise RuntimeError('Download incomplete, resume retained: '+split)
        if md5(part)!=SPLITS[split]['md5']:raise RuntimeError('Official MD5 mismatch: '+split)
        part.replace(archive)
    if md5(archive)!=SPLITS[split]['md5']:raise RuntimeError('Official MD5 mismatch: '+split)
    status('extracting_verifying',split=split)
    # Extract only regular files within this exact official subset. No symlinks.
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            name=Path(member.name)
            if not member.isfile() or name.parts[:2]!=('LibriSpeech',split):continue
            relative=Path(*name.parts[2:])
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe archive member')
            target=folder/relative;target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as src:payload=src.read()
            if target.exists():
                if target.read_bytes()!=payload:raise RuntimeError('Extracted source changed')
            else:
                tmp=target.with_suffix(target.suffix+'.part');tmp.write_bytes(payload);tmp.replace(target)
    refs={}
    for path in sorted(folder.rglob('*.trans.txt')):
        for line in path.read_text().splitlines():
            sid,text=line.split(maxsplit=1)
            if sid in refs:raise ValueError('Duplicate reference ID')
            refs[sid]=text
    records=[];speakers=set()
    for path in sorted(folder.rglob('*.flac')):
        sid=path.stem;pcm,sr=sf.read(path,dtype='int16')
        if sr!=16000 or pcm.ndim!=1 or not len(pcm):raise ValueError('Invalid official audio')
        speaker=sid.split('-')[0];speakers.add(speaker)
        records.append(dict(dataset='librispeech_'+split.replace('-','_'),recording_id=sid,language='en',split='test',
            official_split=split,strategy='provided_segments',audio_path=str(path),text=refs.pop(sid),
            speaker_id=speaker,frames=len(pcm),source_duration_seconds=len(pcm)/sr,audio_sha256=file_hash(path)))
    assert not refs and len(records)==SPLITS[split]['clips']
    prior=ROOT/'data_registry/librispeech/candidates_20261101'
    old_ids=set();old_speakers=set()
    for p in [prior/'manifest.development.jsonl',prior/'manifest.sealed_holdout.jsonl']:
        for line in p.open():
            r=json.loads(line);old_ids.add(str(r['sample_id']));old_speakers.add(str(r['speaker_id']))
    assert not ({r['recording_id'] for r in records}&old_ids) and not (speakers&old_speakers)
    dest=OUT/split;dest.mkdir(exist_ok=True)
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records)
    p=dest/'input.jsonl'
    if p.exists():assert p.read_text()==content
    else:p.write_text(content)
    save(dest/'integrity.json',dict(official_md5=SPLITS[split]['md5'],archive_sha256=file_hash(archive),
        input_sha256=file_hash(p),clips=len(records),speakers=len(speakers),hours=sum(r['source_duration_seconds'] for r in records)/3600,
        full_decode=True,local_train_id_and_speaker_overlap=0))
    return records


def add(total,metrics):
    for key,m in metrics.items():
        t=total.setdefault(key,dict(errors=0,reference_units=0,substitutions=0,deletions=0,insertions=0))
        for k in ['errors','reference_units','substitutions','deletions','insertions']:t[k]+=m[k]
        t['rate']=t['errors']/t['reference_units'] if t['reference_units'] else None


def verify_batch(folder,rows):
    from rapidfuzz.distance import Levenshtein
    from dataflow.utils.speech.error_rates import normalize_text,character_tokens
    total={};seen=set()
    for src in rows:
        row=read(folder/'recordings'/(digest([src['dataset'],src['recording_id']])+'.json'))
        assert row['recording_id'] not in seen;seen.add(row['recording_id'])
        assert len(row['references'])==len(row['blocks'])==1
        block=row['blocks'][0];assert block['text']==src['text']
        assert file_hash(src['audio_path'])==src['audio_sha256']
        for version,field,scorefield in [('selected','transcript','scores'),('default','default_transcript','default_scores')]:
            for stage,rules in [('basic',False),('normalized',True)]:
                a,b=[normalize_text(x,language='en',normalize_numbers=rules,normalize_glyphs=rules) for x in [src['text'],block[field]]]
                for name,x,y in [('cer',character_tokens(a),character_tokens(b)),('wer',a.split(),b.split())]:
                    score=block[scorefield][stage][name]
                    assert score['errors']==Levenshtein.distance(x,y) and score['reference_units']==len(x)
                    assert score['errors']==sum(score[k] for k in ['substitutions','deletions','insertions'])
                    add(total,{version+'/'+stage+'/'+name:score})
    summary=read(folder/'summary.json');key=rows[0]['dataset']+'/en/provided_segments/test'
    assert total==summary['full_scope_diagnostic_groups'][key]['metrics']
    save(folder/'verification.json',dict(clips=len(rows),full_reference_independent_counts_verified=True,
        summary_sha256=file_hash(folder/'summary.json'),metrics=total))
    return summary


def evaluate_split(split,rows,config,lane):
    out=OUT/split;cfg=config['lanes'][lane];vad=evaluator=None
    with ExitStack() as resources:
        clients=[QwenASRServing(cfg['asr_url'],config['model'],language='en',read_timeout=240),
            QwenASRServing(cfg['asr_url'],config['model'],language='en',repetition_penalty=1.1,read_timeout=240),
            QwenForcedAlignerServing(cfg['aligner_url'],read_timeout=180),ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events',read_timeout=240)]
        for client in clients:client.session.trust_env=False;resources.callback(client.cleanup)
        totals={};subset={};coverage=collections.Counter();completed=0
        for index,start in enumerate(range(0,len(rows),100)):
            batch=rows[start:start+100];folder=out/'batches'/f'{index:03d}';folder.mkdir(parents=True,exist_ok=True)
            path=folder/'input.jsonl';content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in batch)
            if path.exists():assert path.read_text()==content
            else:path.write_text(content)
            if (folder/'verification.json').exists():
                v=read(folder/'verification.json');assert file_hash(folder/'summary.json')==v['summary_sha256'];summary=read(folder/'summary.json')
            else:
                pipeline=SpeechProcessingPipeline(clients[0],clients[2],str(path),str(folder),config['asr_revision'],config['aligner_revision'],
                    retry_serving=clients[1],sed_serving=clients[3],sed_revision=config['sed_revision'])
                if vad is not None:pipeline.vad=vad;pipeline.evaluator=evaluator
                pipeline.forward();vad,evaluator=pipeline.vad,pipeline.evaluator
                summary=verify_batch(folder,batch)
            key=rows[0]['dataset']+'/en/provided_segments/test'
            add(totals,summary['full_scope_diagnostic_groups'][key]['metrics'])
            add(subset,summary['groups'].get(key,{}).get('metrics',{}));coverage.update(summary['coverage']);completed+=len(batch)
            save(out/'summary.json',dict(stage='complete' if completed==len(rows) else 'running',updated_at=now(),split=split,
                completed=completed,total=len(rows),full_test_metrics=totals,filtered_subset_diagnostic_metrics=subset,coverage=dict(coverage),
                headline_scope='All official references, including routed-out audio; micro-averaged project CER/WER',
                official_leaderboard_normalizer_claimed=False))
        assert completed==SPLITS[split]['clips']
        return read(out/'summary.json')


def report(stage):
    summaries={s:read(OUT/s/'summary.json') for s in SPLITS if (OUT/s/'summary.json').exists()}
    h=html.escape;page=['<!doctype html><meta charset="utf-8"><title>LibriSpeech官方test</title>',
        '<style>body{max-width:1100px;margin:30px auto;font:16px/1.6 system-ui}td,th{border:1px solid #ccc;padding:8px}</style>',
        '<h1>LibriSpeech完整test-clean / test-other</h1>',
        '<p>SED开启，固定原单句范围。主成绩保留全部官方参考；被跳过的音频无输出仍计删除。筛后子集另报，不能代替完整test成绩。基础及规则归一化均为本项目声明口径，不声称等同其他排行榜分词。</p>',
        f'<p>状态：{h(stage)}；{now()}。<a href="status.json">进度</a> · <a href="protocol.json">冻结协议</a></p>',
        '<table><tr><th>子集</th><th>完成/总量</th><th>基础CER / WER</th><th>规则CER / WER</th></tr>']
    for split,expected in SPLITS.items():
        s=summaries.get(split);cells=[]
        for mode in ['basic','normalized']:
            cells.append(' / '.join(f"{s['full_test_metrics']['selected/'+mode+'/'+m]['rate']:.4%}" for m in ['cer','wer']) if s else '待完成')
        page.append(f'<tr><td>{split}</td><td>{s["completed"] if s else 0}/{expected["clips"]}</td><td>{cells[0]}</td><td>{cells[1]}</td></tr>')
    page.append('</table><p>未全部完成时表内数值仅为已处理部分，不是最终test成绩。</p>')
    for split in SPLITS:
        page.append('<h2>'+split+'</h2>')
        for p in sorted((OUT/split/'batches').glob('*/review.html')):
            page.append(f'<a href="{h(os.path.relpath(p,OUT))}">批次{h(p.parent.name)}</a>　')
    (OUT/'review.html').write_text('\n'.join(page))
    save(OUT/'summary.json',dict(stage=stage,updated_at=now(),splits=summaries))


def publish(stage):
    a='<!-- librispeech-official-test -->';b='<!-- /librispeech-official-test -->'
    text=f'''{a}
## LibriSpeech完整官方test补充验收

更新：{now()}；状态`{stage}`。完整test-clean2620条及test-other2939条；官方OpenSLR12整包MD5核验、全量解码、参考一一配对，与本地train候选ID/说话人隔离。SED必开、原官方单句范围、Qwen3-ASR-1.7B英文路由、异常时1.1重试、双路对齐。主成绩用全部官方参考（包括SED跳过后的删除），筛后子集仅作诊断；分别报告WER/CER，不调整test阈值，不改来源文字。使用现有两路服务，不重启服务，不中止DuplexConv后台任务。

[状态](../evidence/capacity/official_benchmarks/librispeech_test/status.json) · [复核及分数](../evidence/capacity/official_benchmarks/librispeech_test/review.html) · [冻结协议](../evidence/capacity/official_benchmarks/librispeech_test/protocol.json)。脚本`scripts/benchmark_evaluation/run_official_librispeech.py --background`支持断点缓存；完整结果出来前不能写成已达标。验收表结构与当前证据见[PROJECT_ACCEPTANCE_DRAFT.md](PROJECT_ACCEPTANCE_DRAFT.md)。
{b}
'''
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=ROOT/'data_registry/CAPACITY.md';old=p.read_text()
        new=old[:old.index(a)]+text+old[old.index(b)+len(b):] if a in old else text+'\n'+old
        tmp=p.with_suffix('.libri-test.tmp');tmp.write_text(new);tmp.replace(p)


def run():
    config=protocol();report('preparing');publish('preparing')
    if shutil.disk_usage(ROOT).free<20*1024**3:raise RuntimeError('Insufficient free space')
    records={s:acquire(s) for s in SPLITS}
    a,b=[{r['speaker_id'] for r in records[s]} for s in SPLITS];assert not a&b
    status('evaluating',total_clips=5559);publish('evaluating')
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(evaluate_split,s,records[s],config,i) for i,s in enumerate(SPLITS)]
        while not all(f.done() for f in futures):
            report('evaluating')
            done={s:read(OUT/s/'summary.json')['completed'] if (OUT/s/'summary.json').exists() else 0 for s in SPLITS}
            status('evaluating',completed=done,total_clips=5559)
            time.sleep(15)
        results=[f.result() for f in futures]
    assert sum(s['completed'] for s in results)==5559
    for p,h in config['code_sha256'].items():assert file_hash(p)==h
    save(OUT/'verification.json',dict(status='passed',complete_official_test=True,clips=5559,
        independent_per_batch_counts=True,all_reference_denominators_retained=True,parameters_frozen_before_testing=True))
    report('complete');status('complete',clips=5559);publish('complete')


def main():
    p=argparse.ArgumentParser();p.add_argument('--background',action='store_true');p.add_argument('--lock-fd',type=int)
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if args.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.background:
            env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            with (OUT/'controller.log').open('a') as log:
                child=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env,pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json',dict(pid=child.pid,started_at=now()));print('Started',child.pid);return
        try:run()
        except Exception as exc:
            status('failed',error_type=type(exc).__name__);report('failed');publish('failed');raise


if __name__=='__main__':main()
