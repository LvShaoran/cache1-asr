"""Full SeniorTalk dialogue test with mandatory SED and full-reference scoring."""
import argparse
import collections
from contextlib import ExitStack
import fcntl
import html
import json
import os
from pathlib import Path
import re
import subprocess
import time

from run_official_aishell1 import ROOT, ENV, now, save, freeze
import run_local_meeting_sed as common
from dataflow.utils.speech.benchmark import file_hash, digest, prepare_references
from dataflow.utils.speech.sed_routing import POLICY
from dataflow.utils.speech.error_rates import normalize_text, character_tokens

OUT=ROOT/'evidence/capacity/official_benchmarks/seniortalk_test/evaluation'
SOURCE=OUT.parent
PYTHON='/data/lsr/envs/dataflow/bin/python'
read,lines,add=common.read,common.lines,common.add


class Pipeline(common.SpeechProcessingPipeline):


    def __init__(self, *args, **kwargs):
        kwargs["enable_short_audio_transport"] = True
        super().__init__(*args, **kwargs)
    pass


def prepare():
    if (OUT/'plan.json').exists():
        plan=read(OUT/'plan.json')
        for path,h in plan['protected'].items():assert file_hash(path)==h,path
        return plan
    protected={}
    def protect(path,expected=None):
        h=file_hash(path)
        if expected is not None:assert h==expected,str(path)
        protected[str(path)]=h
    manifest=SOURCE/'manifest.jsonl';protect(manifest)
    acquisition=read(SOURCE/'acquisition_summary.json');protect(SOURCE/'acquisition_summary.json')
    assert acquisition['stage']=='complete' and acquisition['manifest_sha256']==file_hash(manifest)
    recordings=lines(manifest);assert len(recordings)==10
    fixes=[];jobs=[];total_refs=0;marked=0
    for src in recordings:
        protect(src['audio_path'],src['audio_sha256']);protect(src['annotation_path'],src['annotation_sha256'])
        assert src['sample_rate']==16000 and src['full_decode_verified']
        refs=[]
        for number,line in enumerate(Path(src['annotation_path']).read_text().splitlines(),1):
            if not line.strip():continue
            fields=line.split('\t',6)
            if len(fields)==6:
                match=re.fullmatch(r'(\d+)\s+(男|女)',fields[2])
                if not match:raise ValueError(f'Unrecognized malformed annotation: {src["recording_id"]}:{number}')
                fields=fields[:2]+[match[1],match[2]]+fields[3:]
                fixes.append(dict(recording_id=src['recording_id'],line=number,original_line=line,
                    parsed_fields=fields,rule='Separate speaker ID and gender joined by spaces; transcription unchanged.'))
            assert len(fields)==7
            a,b=map(float,fields[:2]);assert 0<=a<b<=src['duration_seconds']+1/16000
            original=fields[6];markers=re.findall(r'<[^>]*>|\[[^\]]*\]',original)
            text=re.sub(r'<[^>]*>|\[[^\]]*\]','',original).strip()
            marked+=bool(markers)
            refs.append(dict(id=f'line_{number:05d}',start_seconds=a,end_seconds=b,speaker_id=fields[2],
                text=text,source_text=original,source_line=number,source_markers=markers,
                reference_uncertain='[*]' in original or '[$]' in original))
        total_refs+=len(refs)
        record=dict(dataset='seniortalk',recording_id=src['recording_id'],session_id=src['recording_id'],
            language='zh',split='test',official_split='test',strategy='mixed_meeting_pauses',
            audio_path=src['audio_path'],source_audio_sha256=src['audio_sha256'],frames=src['frames'],references=refs)
        prepared,_,_=prepare_references(record,src['frames']);assert len(prepared)==len(refs)
        jid=digest(['seniortalk_test',src['recording_id']])[:16]
        path=OUT/'inputs'/(jid+'.jsonl');path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(record,ensure_ascii=False)+'\n');protect(path)
        jobs.append(dict(id=jid,input=str(path),recording_id=src['recording_id'],references=len(refs),seconds=src['duration_seconds']))
    assert len(fixes)==1
    save(OUT/'annotation_parse_fixes.json',fixes);protect(OUT/'annotation_parse_fixes.json')
    base=read(ROOT/'evidence/capacity/official_benchmarks/childmandarin_test/protocol.json')
    for model in base['models'].values():
        for name,h in model['model_files'].items():protect(Path(model['model_path'])/name,h)
    sed={str(p):file_hash(p) for p in [Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]}
    assert digest(sed)==base['sed_revision']
    for p,h in sed.items():protect(p,h)
    paths=[Path(__file__),Path(common.__file__),Path(__file__).with_name('run_official_aishell1.py')]
    paths+=list((ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines').glob('core_speech*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/operators/core_speech').rglob('*.py'))
    paths+=[ROOT/'DataFlow/dataflow/serving'/name for name in ['qwen_asr_serving.py','api_asr_serving.py','qwen_forced_aligner_serving.py','atst_sed_serving.py']]
    for p in paths:protect(p)
    active=read('/data/lsr/local_services/active_asr_lanes.json')['lanes']
    lanes=[next(x for x in active if x['asr_url']==f'http://127.0.0.1:{port}/v1/audio/transcriptions') for port in [8202,8402]]
    plan=dict(version='seniortalk-dialogue-test-sed-1',created_at=now(),jobs=jobs,protected=protected,
        models=base['models'],lanes=lanes,sed_revision=base['sed_revision'],asr_revision=base['asr_revision'],aligner_revision=base['aligner_revision'],
        policy=POLICY,sed_required=True,retry_penalty=1.1,smoothing=False,diarization=False,paid_calls=0,
        references=total_refs,marked_references=marked,hours=sum(j['seconds'] for j in jobs)/3600,
        scope='All 10 official dialogue test recordings; all reference rows retained, including empty event rows.',
        reference_policy='Preserve original text. Remove source event tags for lexical scoring as in prior SeniorTalk evaluation; keep ordinary parentheses and flag unknown-reference tags. No manual text correction.',
        scoring='Full-reference basic and numeric/glyph-normalized CER/WER; SED skips remain in full denominator. Subset scores diagnostic only.',
        normalization='Existing AudioFormatNormalizer: 16 kHz mono PCM from native stereo; no speaker separation.',
        resource_policy='Two existing lanes; fresh process per dialogue, thread caps=1, own worker RSS limit 8 GiB.',
        tuning='No test-dependent changes or score-based selection.')
    freeze(OUT/'plan.json',plan);return plan


def completed(job):
    folder=OUT/'tracks'/job['id'];path=folder/'verification.json'
    if not path.exists():return None
    v=read(path);src=lines(job['input'])[0]
    for p,h in [(job['input'],v['input_sha256']),(folder/'summary.json',v['summary_sha256']),
                (folder/'recordings'/(digest([src['dataset'],src['recording_id']])+'.json'),v['result_sha256'])]:
        assert file_hash(p)==h
    assert v['plan_sha256']==file_hash(OUT/'plan.json')
    return v


def verify(job,pipeline):
    from rapidfuzz.distance import Levenshtein
    folder=OUT/'tracks'/job['id'];src=lines(job['input'])[0]
    path=folder/'recordings'/(digest([src['dataset'],src['recording_id']])+'.json');r=read(path)
    assert r['annotations']['sed']['status']=='valid'
    assert r['source_sha256']==file_hash(src['audio_path'])==src['source_audio_sha256']
    refs={x['id']:x for x in src['references']};segments={x['id']:x for x in r['segments']}
    assert sorted(i for b in r['blocks'] for i in b['reference_ids'])==sorted(refs)
    assert sorted(i for b in r['blocks'] for i in b['segment_ids'])==sorted(segments)
    assert sum(b-a for a,b in r['scopes'])==sum(x['end_sample']-x['start_sample'] for x in r['segments']+r['skipped_intervals'])
    totals={}
    for block in r['blocks']:
        text=' '.join(refs[i]['text'] for i in block['reference_ids']);assert text==block['text']
        for version,field,scorefield in [('default','default_transcript','default_scores'),('selected','transcript','scores')]:
            assert block[field]==' '.join(segments[i][field] for i in block['segment_ids'])
            for mode,rules in [('basic',False),('normalized',True)]:
                a,b=[normalize_text(x,language='zh',normalize_numbers=rules,normalize_glyphs=rules) for x in [text,block[field]]]
                words=lambda t:[w for w in pipeline.evaluator.tokenizer.cut(''.join(t.split()),HMM=False) if w.strip()]
                for metric,x,y in [('cer',character_tokens(a),character_tokens(b)),('wer',words(a),words(b))]:
                    count=block[scorefield][mode][metric]
                    assert count['errors']==Levenshtein.distance(x,y) and count['reference_units']==len(x)
                    assert count['errors']==sum(count[k] for k in ['substitutions','deletions','insertions'])
                    add(totals,{f'{version}/{mode}/{metric}':count})
    summary=read(folder/'summary.json')
    assert totals==summary['full_scope_diagnostic_groups']['seniortalk/zh/mixed_meeting_pauses/test']['metrics']
    v=dict(status='passed',references=len(refs),segments=len(segments),full_metrics=totals,coverage=summary['coverage'],
        retries=sum(s['retry_triggered'] for s in r['segments']),input_sha256=file_hash(job['input']),
        result_sha256=file_hash(path),summary_sha256=file_hash(folder/'summary.json'),plan_sha256=file_hash(OUT/'plan.json'))
    save(folder/'verification.json',v)


def worker(index,lane):
    plan=read(OUT/'plan.json');job=plan['jobs'][index];cfg=plan['lanes'][lane]
    if completed(job):return
    with ExitStack() as stack:
        clients=[common.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language='zh',read_timeout=300),
            common.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language='zh',repetition_penalty=1.1,read_timeout=300),
            common.QwenForcedAlignerServing(cfg['aligner_url'],read_timeout=300),common.ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events',read_timeout=300)]
        for c in clients:c.session.trust_env=False;stack.callback(c.cleanup)
        p=Pipeline(clients[0],clients[2],job['input'],str(OUT/'tracks'/job['id']),plan['asr_revision'],plan['aligner_revision'],
            retry_serving=clients[1],sed_serving=clients[3],sed_revision=plan['sed_revision'])
        p.forward();verify(job,p)


def report(stage,active=None,error=None):
    plan=read(OUT/'plan.json');metrics={};coverage=collections.Counter();done=references=retries=0
    for job in plan['jobs']:
        v=completed(job)
        if v:
            done+=1;references+=v['references'];retries+=v['retries'];add(metrics,v['full_metrics']);coverage.update(v['coverage'])
    s=dict(stage=stage,updated_at=now(),pid=os.getpid(),completed=done,total=10,references_completed=references,
        references_total=plan['references'],full_test_metrics=metrics,coverage=dict(coverage),retries=retries,
        active=active or [],error=error,hours=plan['hours'])
    save(OUT/'summary.json',s);save(OUT/'status.json',{k:v for k,v in s.items() if k not in ['full_test_metrics','coverage']})
    score='待完成' if not metrics else ' / '.join(f"{metrics['selected/normalized/'+k]['rate']:.4%}" for k in ['cer','wer'])
    page=['<!doctype html><meta charset="utf-8"><title>SeniorTalk dialogue test</title><style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}</style>',
        f'<h1>SeniorTalk 完整对话test · SED流程</h1><p>{stage} · {done}/10场 · {now()}</p>',
        f'<p>归一化 CER / WER：{score}。未完成时仅为当前完成场次成绩。</p>',
        '<p>SED前置 → 可靠停顿切分 → ASR＋条件重试 → 双路对齐 → 统一计分。全部原参考词汇计分，SED跳过计删除；原事件标签保留为诊断。</p>',
        '<p><a href="summary.json">统计</a> · <a href="plan.json">冻结协议</a> · <a href="annotation_parse_fixes.json">标注解析修正</a></p>']
    for j in plan['jobs']:page.append(f'<p><a href="tracks/{j["id"]}/review.html">{html.escape(j["recording_id"])}</a></p>')
    (OUT/'review.html').write_text('\n'.join(page))
    start='<!-- seniortalk-official-test-evaluation -->';end='<!-- /seniortalk-official-test-evaluation -->'
    block=f'{start}\n## SeniorTalk 官方对话test：SED完整流程\n\n{now()}：状态`{stage}`，完成{done}/10场；20位来源说话人，{plan["hours"]:.6f}小时，完整词汇参考{plan["references"]}行（含纯事件空词汇行）。归一化CER / WER：{score}；未完成时仅为已完成场次。SED前置、可靠停顿切分、ASR与异常1.1重试、双路对齐、统一计分；无顺滑或说话人分离。保留全参考分母，SED跳过计删除。1行speaker/性别分隔符在派生解析中修正，原标注与转写内容未改。\n\n[实时状态](../evidence/capacity/official_benchmarks/seniortalk_test/evaluation/status.json) · [复核页](../evidence/capacity/official_benchmarks/seniortalk_test/evaluation/review.html) · [冻结协议](../evidence/capacity/official_benchmarks/seniortalk_test/evaluation/plan.json)\n{end}\n'
    lock=ROOT/'evidence/capacity/processing/capacity.lock'
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);path=ROOT/'data_registry/CAPACITY.md';old=path.read_text()
        new=old[:old.index(start)]+block+old[old.index(end)+len(end):] if start in old else block+'\n'+old
        temp=path.with_suffix('.senior-test.tmp');temp.write_text(new);temp.replace(path)


def run():
    import requests
    import psutil
    plan=prepare();report('starting')
    with requests.Session() as s:
        s.trust_env=False;s.get('http://127.0.0.1:8015/health',timeout=20).raise_for_status()
        for cfg in plan['lanes']:
            r=s.get(cfg['asr_url'].replace('/audio/transcriptions','/models'),timeout=20);r.raise_for_status()
            assert plan['models']['asr']['model_path'] in [x['id'] for x in r.json()['data']]
            r=s.get(cfg['aligner_url'].replace('/v1/align','/health'),timeout=20);r.raise_for_status()
            assert r.json()['model']==plan['models']['aligner']['model_path']
    queue=[i for i,j in enumerate(plan['jobs']) if not completed(j)];running={}
    env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
    try:
        while queue or running:
            for lane in range(2):
                if lane not in running and queue:
                    i=queue.pop(0)
                    with (OUT/(plan['jobs'][i]['id']+'.log')).open('a') as log:
                        child=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--worker',str(i),'--lane',str(lane)],
                            env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    running[lane]=(child,i)
            active=[]
            for lane,(p,i) in list(running.items()):
                if p.poll() is not None:
                    if p.returncode or not completed(plan['jobs'][i]):raise RuntimeError('Worker failed: '+plan['jobs'][i]['id'])
                    del running[lane];continue
                try:rss=psutil.Process(p.pid).memory_info().rss
                except psutil.NoSuchProcess:continue
                if rss>8*1024**3:raise RuntimeError('Own worker exceeded 8 GiB RSS')
                path=OUT/'tracks'/plan['jobs'][i]['id']/'status.json'
                active.append(dict(id=plan['jobs'][i]['id'],pid=p.pid,rss_bytes=rss,progress=read(path) if path.exists() else {}))
            report('running',active)
            if queue or running:time.sleep(15)
        for path,h in plan['protected'].items():assert file_hash(path)==h,path
        assert all(completed(j) for j in plan['jobs'])
        save(OUT/'verification.json',dict(status='passed',recordings=10,full_references_preserved=True,
            independent_edit_distance=True,sed_required=True,source_and_code_hashes_verified=True))
        report('complete')
    finally:
        for p,i in running.values():
            if p.poll() is None:p.terminate()
        for p,i in running.values():
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--background',action='store_true');parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--worker',type=int);parser.add_argument('--lane',type=int);parser.add_argument('--lock-fd',type=int)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.worker is not None:worker(args.worker,args.lane);return
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if args.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.prepare:prepare();report('prepared');return
        if args.background:
            env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
            with (OUT/'controller.log').open('a') as log:
                proc=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],
                    env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json',dict(pid=proc.pid,started_at=now()));print('Started',proc.pid)
        else:
            try:run()
            except Exception as exc:
                if (OUT/'plan.json').exists():report('failed',error=str(exc))
                else:save(OUT/'status.json',dict(stage='failed',updated_at=now(),error=str(exc)))
                raise


if __name__=='__main__':main()
