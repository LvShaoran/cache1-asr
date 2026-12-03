"""Frozen SED re-evaluation of the five existing meeting/dialogue development scopes.

No downloads, new model servers, holdout access, smoothing, or reference filtering.
Two existing service lanes; each recording runs in a fresh, resumable process.
"""
import argparse
import collections
import fcntl
import html
import json
import os
from pathlib import Path
import subprocess
import time
import wave

from run_official_aishell1 import ROOT, ENV, now, save, freeze
import run_local_meeting_sed as support
from dataflow.utils.speech.benchmark import digest, file_hash, prepare_references
from dataflow.utils.speech.sed_routing import POLICY

OUT = ROOT/'evidence/capacity/five_benchmarks_sed'
CAP = ROOT/'evidence/capacity'
PYTHON = '/data/lsr/envs/dataflow/bin/python'
DATASETS = ['aishell4', 'ami', 'icsi', 'seniortalk', 'magicdata_ramc']
EXPECTED = dict(zip(DATASETS, [11,39,6,7,33]))
read, lines, add = support.read, support.lines, support.add
support.OUT = OUT


def prepare():
    if (OUT/'plan.json').exists():
        plan = read(OUT/'plan.json')
        for p,h in plan['protected'].items():
            if file_hash(p)!=h: raise ValueError('Frozen evidence changed: '+p)
        return plan
    OUT.mkdir(parents=True,exist_ok=True)
    protected = {}
    def protect(p, expected=None):
        p=Path(p).resolve(); h=file_hash(p)
        if expected and h!=expected: raise ValueError('Hash mismatch: '+str(p))
        protected[str(p)]=h
        return h
    def load(p): protect(p); return read(p)
    paths=[Path(__file__), Path(support.__file__), Path(__file__).with_name('run_official_aishell1.py')]
    paths+=list((ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines').glob('core_speech*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/operators/core_speech').rglob('*.py'))
    paths+=[ROOT/'DataFlow/dataflow/serving'/s for s in ['qwen_asr_serving.py','api_asr_serving.py','qwen_forced_aligner_serving.py','atst_sed_serving.py']]
    for p in paths:protect(p)
    models=load(CAP/'official_benchmarks/aishell1_test/model_revisions.json')
    for model in models.values():
        for name,h in model['model_files'].items():protect(Path(model['model_path'])/name,h)
    sed_hashes={str(p):protect(p) for p in [Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]}
    active=read('/data/lsr/local_services/active_asr_lanes.json')['lanes']
    lanes=[next(x for x in active if x['asr_url']==f'http://127.0.0.1:{port}/v1/audio/transcriptions') for port in [8202,8402]]
    records=[]; historical={}
    # Reuse exact frozen source/reference inputs for the 40 complete dialogues.
    dp=load(CAP/'dialogue_pause_validation/plan.json')
    for job in dp['jobs']:
        protect(job['input'],dp['protected'][job['input']]);r=lines(job['input'])[0]
        r['references']=[dict(x,legacy_transcript=x.get('legacy_transcript') or '') for x in r['references']]
        records.append(r)
        folder=CAP/'dialogue_pause_validation/recordings'/job['id']
        result=load(folder/'recordings'/(digest([r['dataset'],r['recording_id']])+'.json'))
        assert result['source_sha256']==r['source_audio_sha256']
        historical[(r['dataset'],r['recording_id'])]=[dict(id=x['id'],start_sample=x['start_sample'],end_sample=x['end_sample'],text=x['transcript']) for x in result['segments']]
    # English source rows include lexical and event-only intervals, as in the completion run.
    ep=load(CAP/'english_pause_validation/completion/manifest.json')
    for t in ep['tracks']:
        ds,rid=t['dataset'],t['recording_id']
        rows=load(CAP/'english_pause_validation/tracks'/ds/rid/'old_rows.json')
        assert all(x['collection_role']=='development' and not x['redacted'] for x in rows)
        refs=[dict(id=x['sample_id'],start_seconds=x['start_sample']/16000,end_seconds=x['end_sample']/16000,
                   text=x['reference_lexical'],source_text=x['reference_original'],speaker_id=str(x['speaker_id']),
                   legacy_transcript=x['transcript']) for x in rows]
        r=dict(dataset=ds,recording_id=rid,session_id=t['session_id'],language='en',split='development',
               official_split='train',strategy='target_speaker_scope' if ds=='ami' else 'mixed_meeting_pauses',
               audio_path=t['normalized_audio_path'],source_audio_sha256=t['normalized_audio_sha256'],frames=t['frames'],references=refs)
        if ds=='ami':
            speakers={x['speaker_id'] for x in refs};assert len(speakers)==1;r['target_speaker']=next(iter(speakers))
        _,_,scopes=prepare_references(r,r['frames']);assert scopes==[tuple(x) for x in t['target_regions']]
        records.append(r)
        previous=[]
        for p in sorted((CAP/'english_pause_validation/completion/tracks'/ds/rid/'rows').glob('*.json')):
            x=load(p);previous.append(dict(id=x['segment_id'],start_sample=x['start_sample'],end_sample=x['end_sample'],text=x['selected_text']))
        assert len(previous)==t['new_segments']
        historical[(ds,rid)]=sorted(previous,key=lambda x:(x['start_sample'],x['id']))
    # AISHELL-4: the same 11 train-derived meetings and all 5437 source references.
    reg=ROOT/'data_registry/aishell4/candidates/manifest.development.jsonl';protect(reg)
    dev={x['meeting_id'] for x in lines(reg)}
    by_record=collections.defaultdict(list)
    for p in sorted((CAP/'remaining_processing/rows/aishell4').glob('*.json')):
        x=load(p);assert x['collection_role']=='development' and not x['redacted'] and x['recording_id'] in dev
        by_record[x['recording_id']].append(x)
    assert set(by_record)==dev and sum(map(len,by_record.values()))==5437
    a4hist=collections.defaultdict(list)
    for p in sorted((CAP/'aishell4_pause_validation/repetition_full/rows').glob('*.json')):
        x=load(p);a4hist[x['recording_id']].append(dict(id=x['segment_id'],start_sample=round(x['start_seconds']*16000),end_sample=round(x['end_seconds']*16000),text=x['texts']['conditional']))
    assert sum(map(len,a4hist.values()))==1182
    for rid,rows in sorted(by_record.items()):
        rec=load(CAP/'remaining_processing/recordings/aishell4'/(rid+'.json'))
        refs=[dict(id=x['sample_id'],start_seconds=x['start_sample']/16000,end_seconds=x['end_sample']/16000,
                   text=x['reference_lexical'],speaker_id=str(x['speaker_id']),legacy_transcript=x['transcript']) for x in rows]
        records.append(dict(dataset='aishell4',recording_id=rid,session_id=rid,language='zh',split='development',
            official_split='train',strategy='mixed_meeting_pauses',audio_path=rec['normalized_audio_path'],
            source_audio_sha256=rec['normalized_audio_sha256'],frames=rec['frames'],references=refs))
        historical[('aishell4',rid)]=sorted(a4hist[rid],key=lambda x:(x['start_sample'],x['id']))
    assert collections.Counter(r['dataset'] for r in records)==EXPECTED
    jobs=[];scope={}
    # Round robin between datasets; short recordings first, without using their scores.
    queues={ds:sorted([r for r in records if r['dataset']==ds],key=lambda r:r['frames']) for ds in DATASETS}
    while any(queues.values()):
        for ds,q in queues.items():
            if not q:continue
            r=q.pop(0);rid=r['recording_id'];jid=ds+'__'+rid
            protect(r['audio_path'],r['source_audio_sha256'])
            with wave.open(r['audio_path'],'rb') as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(1,2,16000,r['frames'])
            r['normalized_source_sha256']=r['source_audio_sha256']
            refs,_,scopes=prepare_references(r,r['frames']);assert len(refs)==len(r['references'])
            r['references']=sorted(r['references'],key=lambda x:(x['start_seconds'],x['id']))
            r['scope_seconds']=sum(b-a for a,b in scopes)/16000
            inp=OUT/'inputs'/(jid+'.jsonl');inp.parent.mkdir(exist_ok=True)
            inp.write_text(json.dumps(r,ensure_ascii=False)+'\n');protect(inp)
            hist=OUT/'historical'/(jid+'.json');save(hist,historical[(ds,rid)]);protect(hist)
            jobs.append(dict(id=jid,dataset=ds,input=str(inp),historical=str(hist),language=r['language'],references=len(refs),scope_seconds=r['scope_seconds']))
            g=scope.setdefault(ds,dict(tracks=0,references=0,audio_seconds=0,scope_seconds=0))
            g['tracks']+=1;g['references']+=len(refs);g['audio_seconds']+=r['frames']/16000;g['scope_seconds']+=r['scope_seconds']
    plan=dict(version='five-benchmarks-sed-1',created_at=now(),jobs=jobs,scope=scope,protected=protected,
        models=models,lanes=lanes,sed_revision=digest(sed_hashes),asr_revision=digest(models['asr']),aligner_revision=digest(models['aligner']),
        policy=POLICY,sed_required=True,diarization=False,smoothing=False,paid_calls=0,workers=2,
        resource_policy='Two fresh per-recording CPU clients, thread limits=1; existing GPU services only; stop own worker above 8 GiB RSS.',
        scoring='All original references, including SED skips as deletions; common blocks split neither references nor historical/current ASR segments. Native pipeline and retained-only metrics also saved separately.',
        cache='Verified normalized audio reused. Current SED/ASR/alignment caches resumable; historical ASR used only as comparison, not relabelled as current inference.',
        limitations=['Existing development subsets, not independent official test.', 'AMI uses official target time ranges; no source separation.',
                    'Mixed references ordered by start/id, not cpWER.', 'Paired block scores may differ from historical headline due to common boundaries/tokenization.',
                    'No source weighting, threshold tuning, reference-based output selection or quality filtering.'])
    freeze(OUT/'plan.json',plan)
    return plan


def common_blocks(refs,previous,current,frames):
    """Never split any complete reference or hypothesis; retain no-reference insertions."""
    intervals=[(x['start_sample'],x['end_sample']) for seq in [refs,previous,current] for x in seq]
    candidates=sorted({0,frames,*[v for ab in intervals for v in ab]})
    merged=[]
    for a,b in sorted(intervals):
        if merged and a<merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    cuts=[];i=0
    for t in candidates:
        while i<len(merged) and merged[i][1]<=t:i+=1
        if i==len(merged) or not merged[i][0]<t<merged[i][1]:cuts.append(t)
    return list(zip(cuts,cuts[1:]))


def paired_verify(job,pipeline):
    from rapidfuzz.distance import Levenshtein
    from dataflow.utils.speech.error_rates import normalize_text,character_tokens
    folder=OUT/'tracks'/job['id'];src=lines(job['input'])[0]
    r=read(folder/'recordings'/(digest([src['dataset'],src['recording_id']])+'.json'))
    assert r['annotations']['sed']['status']=='valid' and r['source_sha256']==src['source_audio_sha256']
    assert file_hash(src['audio_path'])==src['source_audio_sha256']
    refs=r['references'];old=read(job['historical']);current=r['segments']
    totals={};details=[];seen=[[],[],[]]
    for a,b in common_blocks(refs,old,current,src['frames']):
        rr,oo,nn=[[x for x in seq if a<=x['start_sample'] and x['end_sample']<=b] for seq in [refs,old,current]]
        for ids,seq in zip(seen,[rr,oo,nn]):ids.extend(x['id'] for x in seq)
        ref=' '.join(x['text'] for x in rr)
        texts=dict(legacy=' '.join(x.get('legacy_transcript') or '' for x in rr),
                   historical_no_sed=' '.join(x['text'] for x in oo),current_sed=' '.join(x['transcript'] for x in nn))
        metrics={}
        for version,hyp in texts.items():
            pair=pipeline.evaluator.evaluate(ref,hyp,src['language'])
            for mode,rules in [('basic',False),('normalized',True)]:
                x,y=[normalize_text(t,language=src['language'],normalize_numbers=rules,normalize_glyphs=rules) for t in [ref,hyp]]
                words=lambda t: [w for w in pipeline.evaluator.tokenizer.cut(''.join(t.split()),HMM=False) if w.strip()] if src['language']=='zh' else t.split()
                for metric,aa,bb in [('cer',character_tokens(x),character_tokens(y)),('wer',words(x),words(y))]:
                    counts=pair[mode][metric]
                    assert counts['errors']==Levenshtein.distance(aa,bb) and counts['reference_units']==len(aa)
                    assert counts['errors']==sum(counts[k] for k in ['substitutions','deletions','insertions'])
                    metrics[f'{version}/{mode}/{metric}']=counts
        add(totals,metrics)
        details.append(dict(start_sample=a,end_sample=b,reference=ref,texts=texts,metrics=metrics))
    for ids,seq in zip(seen,[refs,old,current]):assert sorted(ids)==sorted(x['id'] for x in seq)
    for mode in ['basic','normalized']:
        for metric in ['cer','wer']:assert len({totals[f'{v}/{mode}/{metric}']['reference_units'] for v in texts})==1
    save(folder/'paired_comparison.json',details)
    native=support.verify(job,pipeline)
    native.update(paired_metrics=totals,paired_blocks=len(details),paired_comparison_sha256=file_hash(folder/'paired_comparison.json'),
        valid_sed=True,skipped_intervals=len(r['skipped_intervals']),plan_sha256=file_hash(OUT/'plan.json'))
    save(folder/'verification.json',native)
    return native


def completed(job):
    v=support.completed(job)
    if v is None or 'paired_metrics' not in v:return None
    assert v['plan_sha256']==file_hash(OUT/'plan.json')
    assert v['paired_comparison_sha256']==file_hash(OUT/'tracks'/job['id']/'paired_comparison.json')
    return v


def worker(index,lane):
    from contextlib import ExitStack
    plan=read(OUT/'plan.json');j=plan['jobs'][index];cfg=plan['lanes'][lane]
    if completed(j):return
    with ExitStack() as stack:
        clients=[support.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language=j['language'],read_timeout=300),
            support.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language=j['language'],repetition_penalty=1.1,read_timeout=300),
            support.QwenForcedAlignerServing(cfg['aligner_url'],read_timeout=300),support.ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events',read_timeout=300)]
        for c in clients:c.session.trust_env=False;stack.callback(c.cleanup)
        p=support.LocalPipeline(clients[0],clients[2],j['input'],str(OUT/'tracks'/j['id']),plan['asr_revision'],plan['aligner_revision'],
            retry_serving=clients[1],sed_serving=clients[3],sed_revision=plan['sed_revision'])
        p.forward();paired_verify(j,p)


def report(stage,active=None,error=None):
    plan=read(OUT/'plan.json');groups={};done=0
    for j in plan['jobs']:
        g=groups.setdefault(j['dataset'],dict(completed=0,total=0,references=0,metrics={},native_full_metrics={},coverage=collections.Counter(),retries=0))
        g['total']+=1;v=completed(j)
        if v:
            done+=1;g['completed']+=1;g['references']+=v['references'];g['retries']+=v['retry_count']
            add(g['metrics'],v['paired_metrics']);add(g['native_full_metrics'],v['full_metrics']);g['coverage'].update(v['coverage'])
    s=dict(stage=stage,updated_at=now(),pid=os.getpid(),completed=done,total=len(plan['jobs']),groups=groups,active=active or [],error=error,
           scope=plan['scope'],plan_sha256=file_hash(OUT/'plan.json'),limitations=plan['limitations'])
    save(OUT/'summary.json',s);save(OUT/'status.json',{k:v for k,v in s.items() if k not in ['groups','limitations']})
    table=['| 数据集 | 完成音轨 | 旧切片 CER / WER | 无SED切分＋重试 CER / WER | 当前SED完整流程 CER / WER |','|---|---:|---:|---:|---:|']
    h=['<!doctype html><meta charset="utf-8"><title>五组会议对话 · 完整SED流程</title>',
       '<style>body{max-width:1200px;margin:30px auto;font:16px/1.7 system-ui}td,th{border:1px solid #ccc;padding:8px}</style>',
       '<h1>五组会议／对话：当前SED完整流程</h1>',f'<p>{html.escape(stage)} · {done}/96 音轨 · {now()}</p>',
       '<p>开发范围，非独立test。全参考计分，包括SED跳过造成的删除。三列均在共同块重算；数值可能与历史表略有差别。未完成时只代表已完成音轨。AMI保留官方目标人范围。</p>',
       '<p><a href="summary.json">汇总/错误数/分母/SED覆盖率</a> · <a href="plan.json">冻结协议</a> · <a href="status.json">进度</a></p>',
       '<table><tr><th>来源</th><th>完成音轨</th><th>旧切片</th><th>无SED切分＋重试</th><th>当前SED完整流程</th></tr>']
    for ds in DATASETS:
        g=groups[ds];m=g['metrics'];cells=[]
        for v in ['legacy','historical_no_sed','current_sed']:
            cells.append(' / '.join(f"{m[v+'/normalized/'+k]['rate']:.4%}" if m[v+'/normalized/'+k]['rate'] is not None else 'N/A' for k in ['cer','wer']) if m else '待完成')
        table.append(f'| {ds} | {g["completed"]}/{g["total"]} | '+' | '.join(cells)+' |')
        h.append('<tr>'+''.join('<td>'+x+'</td>' for x in [ds,f'{g["completed"]}/{g["total"]}',*cells])+'</tr>')
    h.append('</table><p>无新增说话人分离、顺滑、翻译或语义豁免。子集分数只作诊断；音轨时长不等于独立会议小时数。</p><ul>')
    for j in plan['jobs']:
        url=f'tracks/{j["id"]}/review.html'
        h.append(f'<li><a href="{html.escape(url)}">{html.escape(j["id"])}</a></li>')
    h.append('</ul>');(OUT/'review.html').write_text('\n'.join(h))
    a='<!-- five-benchmarks-current-sed -->';b='<!-- /five-benchmarks-current-sed -->'
    body=f'{a}\n## 五组会议／对话：当前完整SED流程复验\n\n更新：{now()}；状态 `{stage}`，完成{done}/96轨（67场）。SED必开；AMI官方目标人范围，其余混合可靠停顿；异常1.1重试、双路对齐、统一归一化。保留全部参考，SED跳过计删除；不调整来源比例。使用现有8202/8210与8402/8410，两路独立进程，复用规范化音频，历史输出保留。\n\n'+ '\n'.join(table)+'\n\n以上三列按共同块重新计分，未完成时仅为已完成子集，不与历史全量直接比较。原生pipeline分数和SED覆盖率另存summary；均为开发验证，不是独立test。\n\n[复核与对照](../evidence/capacity/five_benchmarks_sed/review.html) · [状态](../evidence/capacity/five_benchmarks_sed/status.json) · [冻结协议](../evidence/capacity/five_benchmarks_sed/plan.json)\n'+b+'\n'
    with (CAP/'processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);p=ROOT/'data_registry/CAPACITY.md';old=p.read_text()
        value=old[:old.index(a)]+body+old[old.index(b)+len(b):].lstrip('\n') if a in old else body+'\n'+old
        tmp=p.with_suffix('.five-sed.tmp');tmp.write_text(value);tmp.replace(p)
    return s


def run():
    import requests
    import psutil
    plan=prepare();report('starting')
    with requests.Session() as s:
        s.trust_env=False
        urls=['http://127.0.0.1:8015/health']
        for cfg in plan['lanes']:
            u=cfg['asr_url'].replace('/audio/transcriptions','/models');r=s.get(u,timeout=20);r.raise_for_status()
            assert plan['models']['asr']['model_path'] in [x['id'] for x in r.json()['data']]
            urls.append(cfg['aligner_url'].replace('/v1/align','/health'))
        for url in urls:r=s.get(url,timeout=20);r.raise_for_status()
    queue=[i for i,j in enumerate(plan['jobs']) if not completed(j)];running={};failures=[]
    env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR='/data/lsr/tmp',PYTHONDONTWRITEBYTECODE='1')
    try:
        while queue or running:
            for lane in range(2):
                if lane not in running and queue:
                    i=queue.pop(0);j=plan['jobs'][i]
                    with (OUT/(j['id']+'.log')).open('a') as log:
                        child=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--worker',str(i),'--lane',str(lane)],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    running[lane]=(child,i)
            activity=[]
            for lane,(p,i) in list(running.items()):
                if p.poll() is not None:
                    if p.returncode or not completed(plan['jobs'][i]):failures.append(plan['jobs'][i]['id'])
                    del running[lane];continue
                rss=psutil.Process(p.pid).memory_info().rss
                if rss>8*1024**3:raise RuntimeError('Own worker RSS exceeded 8 GiB: '+plan['jobs'][i]['id'])
                j=plan['jobs'][i];st=OUT/'tracks'/j['id']/'status.json'
                activity.append(dict(id=j['id'],pid=p.pid,rss_bytes=rss,progress=read(st) if st.exists() else {}))
            report('running',activity,error=failures or None)
            if queue or running:time.sleep(20)
        if failures:raise RuntimeError('Failed recordings (resumable): '+str(failures))
        for p,h in plan['protected'].items():
            if file_hash(p)!=h:raise ValueError('Frozen evidence changed: '+p)
        assert all(completed(j) for j in plan['jobs'])
        save(OUT/'verification.json',dict(status='passed',tracks=96,full_references_preserved=True,independent_edit_distance=True,
             source_and_code_hashes_verified=True,sed_required=True,plan_sha256=file_hash(OUT/'plan.json')))
        report('complete')
    except BaseException as exc:
        for p,i in running.values():
            if p.poll() is None:p.terminate()
        for p,i in running.values():
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        report('failed',error=str(exc));raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--background',action='store_true')
    parser.add_argument('--worker',type=int);parser.add_argument('--lane',type=int);parser.add_argument('--lock-fd',type=int)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.worker is not None:worker(args.worker,args.lane);return
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if args.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.prepare:prepare();report('prepared');return
        if args.background:
            with (OUT/'controller.log').open('a') as log:
                child=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],env=ENV,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json',dict(pid=child.pid,started_at=now()));print('Started',child.pid);return
        run()


if __name__=='__main__':main()
