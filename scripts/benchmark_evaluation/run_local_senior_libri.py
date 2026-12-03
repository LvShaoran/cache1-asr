"""Evaluate existing clear-reference development clips using SpeechBenchmarkPipeline.

No acquisition, source edits, held-out use, service restart, or score-based selection.
Four fixed lanes share existing local ASR/aligner services. Per-batch inference and
independent verification are resumable; historical references/results are immutable.
"""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from run_official_aishell1 import ROOT, ENV, now, save, freeze, model_revision
from dataflow.utils.speech.benchmark import file_hash, digest

OUT=ROOT/'evidence/capacity/local_senior_libri_validation'
SENIOR=ROOT/'data_registry/seniortalk/processing_20261029'
LIBRI=ROOT/'data_registry/librispeech/candidates_20261101'
MODEL='/data/lsr/models/Qwen3-ASR-1.7B'
ALIGN='/data/lsr/models/Qwen3-ForcedAligner-0.6B'


def read(p):return json.loads(Path(p).read_text())
def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


def mapped(path):
    for old,new in [('/data/user/lsr/datasets/',str(ROOT/'datasets')+'/'),('/data/user/lsr/dataflow/',str(ROOT)+'/')]:
        if path.startswith(old):path=new+path[len(old):];break
    p=Path(path).resolve()
    if not p.is_relative_to(ROOT) or not p.is_file():raise ValueError(f'Unavailable local source: {p}')
    return p


def senior_eligible(row):
    return row['pool']=='development_candidate' and row['sample_type']=='plain'


def validate_audio(row):
    import numpy as np
    import soundfile as sf
    path=Path(row['audio_path']);wave,sr=sf.read(path,dtype='int16')
    if sr!=16000 or wave.ndim!=1 or not len(wave):raise ValueError('Unexpected native clip: '+row['recording_id'])
    pcm=hashlib.sha256(wave.tobytes()).hexdigest()
    if pcm!=row['expected_pcm_sha256']:raise ValueError('Source PCM mismatch: '+row['recording_id'])
    if abs(len(wave)/sr-row['source_duration_seconds'])>1/sr:raise ValueError('Duration mismatch')
    actual=file_hash(path)
    if row.get('expected_file_sha256') and actual!=row['expected_file_sha256']:raise ValueError('Source file hash mismatch')
    oldpath=Path(row['legacy_normalized_audio'])
    oldwave,oldsr=sf.read(oldpath,dtype='int16')
    if oldsr!=sr or not np.array_equal(oldwave,wave):raise ValueError('Historical baseline audio differs')
    return dict(row,source_audio_sha256=actual,frames=len(wave),audio_verified=True)


def prepare():
    if (OUT/'plan.json').exists():
        plan=read(OUT/'plan.json')
        for p,h in plan['protected'].items():
            if file_hash(p)!=h:raise ValueError('Frozen input/code changed: '+p)
        return plan
    records=[];excluded=[];protected={}
    for p in [Path(__file__),SENIOR/'results.jsonl',SENIOR/'manifest.jsonl',SENIOR/'reviewed_results.jsonl',
              SENIOR/'protocol.json',LIBRI/'manifest.development.jsonl',LIBRI/'manifest.sealed_holdout.jsonl']:
        protected[str(p)]=file_hash(p)
    # All native session hashes checked, including the old-to-current explicit path mapping.
    for source in lines(ROOT/'data_registry/seniortalk/candidates_20261029/acquired_manifest.jsonl'):
        if source['pool']!='development_candidate':continue
        p=mapped(source['native_audio_path'])
        if file_hash(p)!=source['audio_sha256']:raise ValueError('Senior native recording differs')
        protected[str(p)]=source['audio_sha256']
    manual={x['sample_id']:x for x in lines(SENIOR/'reviewed_results.jsonl')}
    for x in lines(SENIOR/'results.jsonl'):
        if not senior_eligible(x):
            excluded.append(dict(sample_id=x['sample_id'],dataset='seniortalk',pool=x['pool'],
                reason='sealed_holdout' if x['pool']!='development_candidate' else 'source_'+x['sample_type'],
                source_reference=x['source_reference'],legacy_transcript=x.get('transcript'),
                audio_path=str(mapped(x['normalized_audio_path'])),manual_review=manual.get(x['sample_id'])))
            continue
        path=mapped(x['normalized_audio_path'])
        records.append(dict(dataset='seniortalk',recording_id=x['sample_id'],language='zh',split='development',
            strategy='provided_segments',audio_path=str(path),text=x['source_reference'],
            speaker_id=x['speaker_id'],session_id=x['session_id'],official_split=x['official_split'],
            source_duration_seconds=x['duration_seconds'],expected_pcm_sha256=x['normalized_pcm_sha256'],
            legacy_normalized_audio=str(path),legacy_transcript=x['transcript'],
            legacy_processing_errors=x['processing_errors'],manual_review=manual.get(x['sample_id']),
            source_type='plain',reference_policy='Original source text; human revisions displayed separately, never substituted'))
    sealed={x['sample_id'] for x in lines(LIBRI/'manifest.sealed_holdout.jsonl')}
    for x in lines(LIBRI/'manifest.development.jsonl'):
        assert x['collection_role']=='development' and x['sample_id'] not in sealed
        p=ROOT/'evidence/capacity/processing/rows/librispeech'/(x['sample_id']+'.json');old=read(p)
        protected[str(p)]=file_hash(p)
        assert old['reference_original']==x['reference_original'] and isinstance(old['transcript'],str)
        records.append(dict(dataset='librispeech',recording_id=x['sample_id'],language='en',split='development',
            strategy='provided_segments',audio_path=str(mapped(x['audio_path'])),text=x['reference_original'],
            speaker_id=x['speaker_id'],session_id=x['chapter_id'],book_id=x['book_id'],official_split=x['official_split'],
            source_duration_seconds=x['duration_seconds'],expected_pcm_sha256=x['decoded_pcm16le_sha256'],
            expected_file_sha256=x['audio_sha256'],legacy_normalized_audio=str(mapped(old['normalized_audio_path'])),
            legacy_transcript=old['transcript'],manual_review=old.get('reviewed_text')))
    assert collections.Counter(x['dataset'] for x in records)=={'seniortalk':4031,'librispeech':4282}
    with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(validate_audio,records))
    for x in records:protected[x['audio_path']]=x['source_audio_sha256']
    jobs=[]
    for ds,base in [('seniortalk',0),('librispeech',2)]:
        chosen=sorted([x for x in records if x['dataset']==ds],key=lambda x:digest('local-senior-libri-v1:'+x['recording_id']))
        for part in range(2):
            subset=chosen[part::2];chunks=[subset[:8]]+[subset[i:i+200] for i in range(8,len(subset),200)]
            for i,chunk in enumerate(chunks):
                directory=OUT/'batches'/f'{ds}_{part}_{i:03d}';directory.mkdir(parents=True,exist_ok=True)
                path=directory/'input.jsonl';path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in chunk))
                protected[str(path)]=file_hash(path)
                jobs.append(dict(lane=base+part,dataset=ds,batch=directory.name,count=len(chunk),input=str(path)))
    (OUT/'not_in_primary.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in excluded))
    scope={ds:dict(clips=sum(x['dataset']==ds for x in records),
        clip_hours=sum(x['source_duration_seconds'] for x in records if x['dataset']==ds)/3600,
        sessions=len({x['session_id'] for x in records if x['dataset']==ds}),
        speakers=len({x['speaker_id'] for x in records if x['dataset']==ds})) for ds in ['seniortalk','librispeech']}
    plan=dict(created_at=now(),protected=protected,jobs=jobs,scope=scope,
        excluded= dict(collections.Counter(x['reason'] for x in excluded)),libri_sealed_clips=len(sealed),
        scope_note='Existing development clips only. SeniorTalk plain-source-reference subset; not whole-dialogue/overlap capability. LibriSpeech train-clean-100 local subset, not full official test.',
        processing='Unchanged SpeechBenchmarkPipeline: provided_segments, normalization, Silero/signal, Qwen default/conditional1.1, dual alignment, basic/numeric/glyph counts; no quality filtering.',
        disabled=['SED','diarization','source_separation','smoothing','translation','semantic_exemptions'],
        comparison='Historical transcripts rescored on exactly the same clips/references/current rules; historical failure-as-empty retained. New default and selected both reported.',
        model_change_caveat='Same named Qwen model; historical and current service configuration/decoding stochasticity not guaranteed identical. Do not attribute all differences to one operator.')
    freeze(OUT/'plan.json',plan)
    return plan


def tokens(text,language,rules,tokenizer):
    from dataflow.utils.speech.error_rates import normalize_text,character_tokens
    value=normalize_text(text,language=language,normalize_numbers=rules,normalize_glyphs=rules)
    return dict(cer=character_tokens(value),wer=[x for x in tokenizer.cut(''.join(value.split()),HMM=False) if x.strip()] if language=='zh' else value.split())


def accumulate(total,metrics):
    for k,v in metrics.items():
        a=total.setdefault(k,dict(errors=0,reference_units=0))
        for name in ['errors','reference_units']:a[name]+=v[name]
        a['rate']=a['errors']/a['reference_units'] if a['reference_units'] else None


def verify(job):
    from rapidfuzz.distance import Levenshtein
    import jieba
    tok=jieba.Tokenizer();tok.tmp_dir='/data/lsr/.cache';tok.initialize()
    directory=OUT/'batches'/job['batch'];expected={x['recording_id']:x for x in lines(job['input'])}
    seen=set();totals={};export=[];retry_count=0
    for p in sorted((directory/'recordings').glob('*.json')):
        row=read(p);sid=row['recording_id'];assert sid in expected and sid not in seen;seen.add(sid);source=expected[sid]
        assert row['source_sha256']==source['source_audio_sha256']
        assert all(len(row[k])==1 for k in ['segments','references','blocks'])
        seg,ref,block=row['segments'][0],row['references'][0],row['blocks'][0]
        assert block['text']==ref['text']==source['text']
        assert seg['start_sample']==0 and seg['end_sample']==source['frames']
        texts=dict(legacy=source['legacy_transcript'],default=seg['default_transcript'],selected=seg['transcript'])
        metrics={}
        for stage,rules in [('basic',False),('normalized',True)]:
            a=tokens(source['text'],source['language'],rules,tok)
            for name,text in texts.items():
                b=tokens(text,source['language'],rules,tok)
                for m in ['cer','wer']:
                    count=dict(errors=Levenshtein.distance(a[m],b[m]),reference_units=len(a[m]))
                    if name!='legacy':
                        stored=block['scores' if name=='selected' else 'default_scores'][stage][m]
                        assert all(count[k]==stored[k] for k in count)
                        assert stored['errors']==sum(stored[k] for k in ['substitutions','deletions','insertions'])
                    count['rate']=count['errors']/count['reference_units'] if count['reference_units'] else None
                    metrics[f'{name}/{stage}/{m}']=count
        accumulate(totals,metrics);retry_count+=seg['retry_triggered']
        export.append(dict(dataset=source['dataset'],recording_id=sid,speaker_id=source['speaker_id'],
            session_id=source['session_id'],source_duration_seconds=source['source_duration_seconds'],
            audio_path=source['audio_path'],source_text=source['text'],manual_review=source.get('manual_review'),
            transcripts=texts,retry_transcript=seg['retry_transcript'],retry_triggered=seg['retry_triggered'],
            metrics=metrics,asr_alignment=seg['asr_alignment']['status'],reference_alignment=ref['reference_alignment']['status'],
            result_path=str(p)))
    assert seen==set(expected)
    summary=read(directory/'summary.json');assert summary['status']=='complete' and summary['recordings']==len(expected)
    first=next(iter(expected.values()));key=f'{job["dataset"]}/{first["language"]}/provided_segments/development'
    for k,v in totals.items():
        if k.startswith('legacy/'):continue
        assert all(v[f]==summary['groups'][key]['metrics'][k][f] for f in ['errors','reference_units','rate'])
    (directory/'comparison.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in export))
    value=dict(status='passed',count=len(expected),dataset=job['dataset'],metrics=totals,retry_count=retry_count,
        clip_hours=sum(x['source_duration_seconds'] for x in expected.values())/3600,
        input_sha256=file_hash(job['input']),summary_sha256=file_hash(directory/'summary.json'),
        comparison_sha256=file_hash(directory/'comparison.jsonl'),source_audio_text_and_coverage_verified=True,
        independent_distance_and_denominators_verified=True)
    save(directory/'verification.json',value);return value


def services():
    import requests
    revisions=OUT/'services.json'
    if revisions.exists():return read(revisions)
    lanes=[]
    with requests.Session() as session:
        session.trust_env=False
        for lane,(a,b) in enumerate([(8002,8010),(8102,8110),(8202,8210),(8302,8310)]):
            response=session.get(f'http://127.0.0.1:{a}/v1/models',timeout=20);response.raise_for_status()
            assert MODEL in [x['id'] for x in response.json()['data']]
            response=session.get(f'http://127.0.0.1:{b}/health',timeout=20);response.raise_for_status();assert response.json()['model']==ALIGN
            base=Path('/data/lsr/local_services')
            files=[base/'asr.json',base/'aligner.json'] if lane==0 else [base/'emilia_parallel'/f'asr_{a}.json',base/'emilia_parallel'/f'aligner_{b}.json']
            lanes.append(dict(asr_url=f'http://127.0.0.1:{a}/v1/audio/transcriptions',aligner_url=f'http://127.0.0.1:{b}/v1/align',records={str(p):file_hash(p) for p in files}))
    rev=dict(asr=model_revision(MODEL,Path('/data/lsr/local_services/asr.json')),
             aligner=model_revision(ALIGN,Path('/data/lsr/local_services/aligner.json')))
    value=dict(lanes=lanes,model_revisions=rev);freeze(revisions,value);return value


def lane_worker(lane):
    from dataflow.serving.qwen_asr_serving import QwenASRServing
    from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
    from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechBenchmarkPipeline
    plan=read(OUT/'plan.json');assert file_hash(__file__)==plan['protected'][str(Path(__file__))]
    pool=read(OUT/'services.json');config=pool['lanes'][lane];language='zh' if lane<2 else 'en'
    asr=QwenASRServing(config['asr_url'],MODEL,language=language,read_timeout=300)
    retry=QwenASRServing(config['asr_url'],MODEL,language=language,read_timeout=300,repetition_penalty=1.1)
    aligner=QwenForcedAlignerServing(config['aligner_url'],read_timeout=240)
    for obj in [asr,retry,aligner]:obj.session.trust_env=False
    try:
        for job in [j for j in plan['jobs'] if j['lane']==lane]:
            dest=OUT/'batches'/job['batch']
            if (dest/'verification.json').exists():
                v=read(dest/'verification.json')
                assert v['input_sha256']==file_hash(job['input']) and v['summary_sha256']==file_hash(dest/'summary.json') and v['comparison_sha256']==file_hash(dest/'comparison.jsonl')
                continue
            save(OUT/f'lane_{lane}_status.json',dict(stage='running',batch=job['batch'],pid=os.getpid(),updated_at=now()))
            SpeechBenchmarkPipeline(asr,aligner,job['input'],str(dest),
                digest(dict(weights=pool['model_revisions']['asr'],service=config)),
                digest(dict(weights=pool['model_revisions']['aligner'],service=config)),retry_serving=retry,
                vad_backend='silero',enable_smoothing=False, enable_sed=False).forward()
            verify(job)
        save(OUT/f'lane_{lane}_status.json',dict(stage='complete',pid=os.getpid(),updated_at=now()))
    finally:
        for obj in [asr,retry,aligner]:obj.cleanup()


def publish(plan,stage,failures=None):
    data={ds:dict(completed=0,requested=v['clips'],clip_hours=0,metrics={},retry_count=0) for ds,v in plan['scope'].items()}
    done=[]
    for job in plan['jobs']:
        dest=OUT/'batches'/job['batch'];p=dest/'verification.json'
        if not p.exists():continue
        v=read(p);d=data[job['dataset']];d['completed']+=v['count'];d['clip_hours']+=v['clip_hours'];d['retry_count']+=v['retry_count'];accumulate(d['metrics'],v['metrics']);done.append(job)
    summary=dict(updated_at=now(),stage=stage,datasets=data,verified_batches=len(done),total_batches=len(plan['jobs']),failures=failures or {},qualified_hours_added=0,scope=plan['scope'],not_in_primary=plan['excluded'])
    if stage=='complete':assert all(v['completed']==v['requested'] for v in data.values())
    save(OUT/'summary.json',summary);save(OUT/'status.json',dict(summary,pid=os.getpid()))
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><style>body{max-width:1100px;margin:30px auto;font:16px system-ui;line-height:1.7}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px}</style><h1>SeniorTalk / LibriSpeech 本地完整流程验证</h1>',
        '<p>保留原片段：标准化→VAD/信号→ASR/异常重试→双路对齐→基础/数字字形计分。SeniorTalk仅参考明确的开发片段，不代表全对话或重叠性能；LibriSpeech本地train-clean-100子集，不是完整官方test。封存、带标记及事件参考另列，不用高低错误率筛样本。</p>',
        f'<p>状态：{stage}；更新时间：{now()}</p><p><a href="plan.json">范围</a> · <a href="summary.json">统计</a> · <a href="not_in_primary.jsonl">未进入主评测的原记录</a></p>']
    rows=[]
    for ds,d in data.items():
        page.append(f'<h2>{ds} {d["completed"]}/{d["requested"]}条</h2><table><tr><th>方案</th><th>CER</th><th>WER</th></tr>')
        for n,label in [('legacy','旧转写，同口径重算'),('default','新流程默认转写'),('selected','新流程＋条件重试')]:
            vals=[d['metrics'].get(f'{n}/normalized/{m}',{}).get('rate') for m in ['cer','wer']]
            values=[f'{v:.4%}' if v is not None else '待完成' for v in vals]
            page.append('<tr><td>'+label+'</td>'+''.join('<td>'+v+'</td>' for v in values)+'</tr>')
            rows.append(f'| {ds} | {d["completed"]}/{d["requested"]} | {label} | '+' | '.join(values)+' |')
        page.append('</table>')
        for j in [j for j in done if j['dataset']==ds]:page.append(f'<p><a href="batches/{j["batch"]}/review.html">{j["batch"]}（{j["count"]}条）</a></p>')
    (OUT/'review.html').write_text('\n'.join(page)+'</html>')
    start,end='<!-- local-senior-libri-validation -->','<!-- /local-senior-libri-validation -->'
    body=f'{start}\n## SeniorTalk / LibriSpeech 本地片段完整pipeline验证\n\n更新：{now()}；状态 `{stage}`。仅本地数据、无新增下载；4条执行通道共享现有服务。\n\nSeniorTalk：7场开发对话中4031条plain参考片段；1510条marked、756条纯事件及350条封存单列保留；保留既有人工修订，不替换主分数原参考。LibriSpeech：4282条本地train-clean-100开发片段（14.825679h），202条封存不运行。此处保留原短句切分，不声称验证SeniorTalk整场可靠停顿/重叠效果，也不是完整官方测试集。\n\n使用未修改的SpeechBenchmarkPipeline，标准化、Silero/信号诊断、Qwen默认/异常1.1重试、双路对齐、基础及数字字形计分。无SED/说话人分离、顺滑、语义豁免或质量筛选。先按来源标注冻结范围，失败/空转写/无效对齐都不能因分数差而删除。每批独立核验音频、原参考、编辑距离、分母及覆盖。旧转写按同一参考和当前规则重算；历史部署细节不保证完全一致，不把全部差异归因单个算子。\n\n| 来源 | 完成/目标 | 当前规则 | CER | WER |\n|---|---:|---|---:|---:|\n'+'\n'.join(rows)+'\n\n[复核入口](../evidence/capacity/local_senior_libri_validation/review.html) · [状态](../evidence/capacity/local_senior_libri_validation/status.json) · [完整范围](../evidence/capacity/local_senior_libri_validation/plan.json) · [汇总](../evidence/capacity/local_senior_libri_validation/summary.json)。完成前仅为部分结果；无新增人工合格小时。\n'+end
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);p=ROOT/'data_registry/CAPACITY.md';text=p.read_text()
        if start in text:text=text[:text.index(start)]+body+text[text.index(end)+len(end):]
        else:text=body+'\n\n'+text
        tmp=p.with_suffix('.md.local.tmp');tmp.write_text(text);tmp.replace(p)
        p=ROOT/'RECOVERED_CONTEXT.md';text=p.read_text();a,b='<!-- local-senior-libri-current -->','<!-- /local-senior-libri-current -->'
        note=f'{a}\n更新：{now()}；用户授权本地SeniorTalk/LibriSpeech验证，脚本scripts/benchmark_evaluation/run_local_senior_libri.py，证据local_senior_libri_validation/。状态{stage}；Senior plain4031、Libri4282，保留原切片、完整pipeline、4执行通道复用服务。Senior marked1510/event756及holdout350不进主分；Libri封存202不运行。旧参考与人审保留，不下载、不改运行中依赖；状态summary.json为准。\n{b}'
        if a in text:text=text[:text.index(a)]+note+text[text.index(b)+len(b):]
        else:text=note+'\n\n'+text
        p.write_text(text)
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--background',action='store_true');parser.add_argument('--lane',type=int);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.lane is not None:
        try:lane_worker(args.lane)
        except Exception as exc:
            save(OUT/f'lane_{args.lane}_status.json',dict(stage='failed',error=str(exc),updated_at=now()));raise
        return
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.background:
            with (OUT/'processing.log').open('a') as log:
                child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve())],cwd=ROOT,env=ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            print(json.dumps(dict(pid=child.pid,status=str(OUT/'status.json'))));return
        plan=prepare()
        if args.prepare_only:publish(plan,'prepared');print(json.dumps(plan['scope']));return
        services();publish(plan,'running')
        children={};handles=[]
        for lane in range(4):
            handle=(OUT/f'lane_{lane}.log').open('a');handles.append(handle)
            children[lane]=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--lane',str(lane)],env=ENV,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=handle,stderr=handle,pass_fds=(lock.fileno(),))
        while any(p.poll() is None for p in children.values()):
            publish(plan,'running',{str(k):p.returncode for k,p in children.items() if p.poll() not in [None,0]});time.sleep(15)
        for h in handles:h.close()
        failures={str(k):p.returncode for k,p in children.items() if p.returncode!=0}
        if failures:publish(plan,'failed',failures);raise RuntimeError('Lane failure; caches retained')
        for p,h in plan['protected'].items():assert file_hash(p)==h,p
        publish(plan,'final_validation')
        class Links(HTMLParser):
            def handle_starttag(self,tag,attrs):
                for k,v in attrs:
                    if k in ['src','href']:assert (self.base/v.split('#')[0]).resolve().is_file(),v
        for p in OUT.rglob('review.html'):
            check=Links();check.base=p.parent;check.feed(p.read_text())
        save(OUT/'verification.json',dict(status='passed',updated_at=now(),clips=8313,
            source_hashes_unchanged=len(plan['protected']),all_batches_independently_verified=True,
            review_links_valid=True,qualified_hours_added=0))
        summary=publish(plan,'complete')
        print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    try:main()
    except Exception:traceback.print_exc();raise
