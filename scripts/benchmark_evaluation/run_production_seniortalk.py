"""Train-only SeniorTalk production on eight existing speech service lanes."""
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
from dataflow.utils.speech.error_rates import normalize_text, character_tokens
from dataflow.utils.speech.sed_routing import POLICY

OUT=ROOT/'evidence/capacity/production_1000h/seniortalk_processing'
ACQ=OUT.parent/'age_train_acquisition'
PYTHON='/data/lsr/envs/dataflow/bin/python'
read,lines,add=common.read,common.lines,common.add
PORTS=[9202,9302,9402,9502,9602,9702,9802,9902]


class Pipeline(common.SpeechProcessingPipeline):


    def __init__(self, *args, **kwargs):
        kwargs["enable_short_audio_transport"] = True
        super().__init__(*args, **kwargs)
    pass


def parse_annotations(src):
    refs=[];issues=[];lexical=[];source_rows=[]
    for number,line in enumerate(Path(src['annotation_path']).read_text().splitlines(),1):
        if not line.strip():continue
        fields=line.split('\t',6)
        if len(fields)==6:
            match=re.fullmatch(r'(\d+)\s+(男|女)',fields[2])
            if match:fields=fields[:2]+[match[1],match[2]]+fields[3:]
        if len(fields) not in [1,7]:
            raise ValueError(f'Unknown reference format {src["recording_id"]}:{number}')
        original=fields[6] if len(fields)==7 else line.strip()
        markers=re.findall(r'<[^>]*>|\[[^\]]*\]',original)
        text=re.sub(r'<[^>]*>|\[[^\]]*\]','',original).strip()
        lexical.append(text)
        source_rows.append(dict(line=number,original_line=line,source_text=original,lexical_text=text))
        try:
            assert len(fields)==7
            a,b=map(float,fields[:2])
            assert 0<=round(a*16000)<round(b*16000)<=src['frames']
        except (ValueError,AssertionError):
            issues.append(dict(line=number,original_line=line,reason='missing_or_invalid_source_timestamps'))
            continue
        refs.append(dict(id=f'line_{number:05d}',start_seconds=a,end_seconds=b,
            speaker_id=fields[2].strip(),text=text,source_text=original,source_line=number,
            source_markers=markers,reference_uncertain='[*]' in original or '[$]' in original))
    # No invented timing and no partial-reference headline: process the complete
    # recording without timed references, then score full source text separately.
    return ([] if issues else refs),issues,' '.join(lexical),source_rows


def prepare():
    if (OUT/'plan.json').exists():
        plan=read(OUT/'plan.json')
        for p,h in plan['protected'].items():assert file_hash(p)==h,p
        return plan
    OUT.mkdir(parents=True,exist_ok=True)
    protected={}
    def protect(p,expected=None):
        p=Path(p);h=file_hash(p)
        if expected is not None:assert h==expected,str(p)
        protected[str(p)]=h
    acquisition=read(ACQ/'plan.json')
    for p,h in acquisition['protected'].items():protect(p,h)
    summary=read(ACQ/'seniortalk/summary.json')
    manifest=ACQ/'seniortalk/manifest.jsonl'
    assert summary['stage']=='complete'
    protect(manifest,summary['manifest_sha256']);protect(ACQ/'plan.json')
    protect(ACQ/'seniortalk/summary.json')
    sources=lines(manifest);assert len(sources)==summary['recordings']==98
    ex=acquisition['exclusions']['seniortalk']
    assert not {r['recording_id'] for r in sources}&set(ex['ids'])
    assert not {s for r in sources for s in r['speaker_ids']}&set(ex['speakers'])
    assert not {r['audio_sha256'] for r in sources}&set(ex['audio_hashes'])
    assert len({r['pcm_sha256'] for r in sources})==len(sources)
    active=read('/data/lsr/local_services/active_asr_lanes.json')['lanes']
    lanes=[next(r for r in active if r['asr_url']==f'http://127.0.0.1:{p}/v1/audio/transcriptions') for p in PORTS]
    assert all(r['gpu'] in [6,7] and r.get('sed_url') for r in lanes)
    jobs=[];all_issues=[];reference_rows=0
    for i,src in enumerate(sorted(sources,key=lambda r:(r['duration_seconds'],r['recording_id']))):
        assert src['official_split']=='train' and src['full_decode_verified'] and src['sample_rate']==16000
        protect(src['audio_path'],src['audio_sha256']);protect(src['annotation_path'],src['annotation_sha256'])
        refs,issues,text,original=parse_annotations(src);reference_rows+=len(original)
        jid=digest(['seniortalk_train',src['recording_id']])[:16]
        record=dict(dataset='seniortalk_production',recording_id=src['recording_id'],
            session_id=src['recording_id'],language='zh',split='development',official_split='train',
            collection_role='production_candidate',strategy='mixed_meeting_pauses',
            audio_path=src['audio_path'],source_audio_sha256=src['audio_sha256'],
            frames=src['frames'],references=refs,source_annotation_path=src['annotation_path'],
            source_annotation_sha256=src['annotation_sha256'],source_reference_rows=original,
            source_reference_text=text,reference_timing_valid=not issues)
        prepare_references(record,src['frames'])
        path=OUT/'inputs'/(jid+'.jsonl');path.parent.mkdir(parents=True,exist_ok=True)
        content=json.dumps(record,ensure_ascii=False)+'\n'
        if path.exists():assert path.read_text()==content
        else:path.write_text(content)
        protect(path)
        all_issues.extend(dict(recording_id=src['recording_id'],**r) for r in issues)
        jobs.append(dict(id=jid,input=str(path),recording_id=src['recording_id'],
            lane=i%8,seconds=src['duration_seconds'],references=len(refs),source_reference_rows=len(original),
            reference_timing_valid=not issues))
    freeze(OUT/'annotation_issues.json',all_issues);protect(OUT/'annotation_issues.json')
    base_path=OUT.parent/'librispeech_processing/protocol.json';base=read(base_path);protect(base_path)
    paths=[Path(__file__),Path(common.__file__),Path(__file__).with_name('run_official_aishell1.py')]
    paths+=list((ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines').glob('core_speech*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/operators/core_speech').rglob('*.py'))
    paths+=[ROOT/'DataFlow/dataflow/serving'/p for p in
        ['qwen_asr_serving.py','api_asr_serving.py','qwen_forced_aligner_serving.py','atst_sed_serving.py']]
    for p in paths:protect(p)
    for m in base['models'].values():
        for n,h in m['model_files'].items():protect(Path(m['model_path'])/n,h)
    sed_paths=[Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]
    for p in sed_paths:protect(p)
    assert digest({str(p):protected[str(p)] for p in sed_paths})==base['sed_revision']
    plan=dict(version='seniortalk-production-eight-lanes-v1',created_at=now(),jobs=jobs,lanes=lanes,
        protected=protected,models=base['models'],asr_revision=base['asr_revision'],
        aligner_revision=base['aligner_revision'],sed_revision=base['sed_revision'],policy=POLICY,
        sed_required=True,diarization=False,smoothing=False,retry_penalty=1.1,
        hours=sum(j['seconds'] for j in jobs)/3600,source_reference_rows=reference_rows,
        timed_reference_recordings=sum(j['reference_timing_valid'] for j in jobs),
        annotation_issue_rows=len(all_issues),
        reference_policy='Source event tags removed for lexical diagnostics only; original rows retained. '
            'Any invalid timed row makes whole recording untimed: full audio still processed, '
            'no reference alignment or timed scores, full source text scored separately in source order.',
        processing='Existing SED routed pipeline, native stereo to 16k mono, pause segmentation, ASR, '
            'conditional repetition retry, ASR alignment and valid source reference alignment. No diarization.',
        resource_policy='One CPU client process per lane, fresh per recording, numerical threads=1, '
            '8 GiB RSS limit per worker tree. First whole-record pilot gates eight-lane scheduling.',
        counting='Original recording hours once; retained/skipped audio separate. Existing pilot sources not new hours.',
        benchmark=False,automatic_quality_acceptance=False)
    freeze(OUT/'plan.json',plan)
    save(OUT/'selection_verification.json',dict(stage='passed',recordings=len(jobs),hours=plan['hours'],
        benchmark_id_or_hash_overlap=0,reserved_speaker_overlap=0,duplicate_pcm=0,
        manifest_sha256=file_hash(manifest),timed_reference_recordings=plan['timed_reference_recordings'],
        annotation_issue_rows=len(all_issues),plan_sha256=file_hash(OUT/'plan.json')))
    return plan


def completed(job):
    folder=OUT/'tracks'/job['id'];p=folder/'verification.json'
    if not p.exists():return None
    v=read(p)
    for path,h in v['artifacts'].items():assert file_hash(path)==h,path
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
    assert sum(b-a for a,b in r['scopes'])==src['frames']
    assert sum(x['end_sample']-x['start_sample'] for x in r['segments']+r['skipped_intervals'])==src['frames']
    def counts(reference,hypothesis,pair,version):
        values={}
        for mode,rules in [('basic',False),('normalized',True)]:
            a,b=[normalize_text(x,language='zh',normalize_numbers=rules,normalize_glyphs=rules)
                 for x in [reference,hypothesis]]
            words=lambda x:[w for w in pipeline.evaluator.tokenizer.cut(''.join(x.split()),HMM=False) if w.strip()]
            for name,x,y in [('cer',character_tokens(a),character_tokens(b)),('wer',words(a),words(b))]:
                c=pair[mode][name]
                assert c['errors']==Levenshtein.distance(x,y) and c['reference_units']==len(x)
                assert c['errors']==sum(c[k] for k in ['substitutions','deletions','insertions'])
                values[f'{version}/{mode}/{name}']=c
        return values
    totals={}
    for block in r['blocks']:
        reference=' '.join(refs[i]['text'] for i in block['reference_ids']);assert reference==block['text']
        for version,field,score in [('default','default_transcript','default_scores'),('selected','transcript','scores')]:
            assert block[field]==' '.join(segments[i][field] for i in block['segment_ids'])
            add(totals,counts(reference,block[field],block[score],version))
    summary=read(folder/'summary.json')
    key='seniortalk_production/zh/mixed_meeting_pauses/development'
    assert totals==summary['full_scope_diagnostic_groups'][key]['metrics']
    untimed={}
    if not job['reference_timing_valid']:
        for version,field in [('default','default_transcript'),('selected','transcript')]:
            hyp=' '.join(x[field] for x in r['segments'])
            pair=pipeline.evaluator.evaluate(src['source_reference_text'],hyp,'zh')
            add(untimed,counts(src['source_reference_text'],hyp,pair,version))
        save(folder/'untimed_reference_diagnostics.json',dict(metrics=untimed,
            scope='Whole recording source-line order; invalid source times not repaired; not timed-block scores.',
            original_annotation=src['source_annotation_path']))
    v=dict(status='passed',references=len(refs),segments=len(segments),coverage=summary['coverage'],
        reference_timing_valid=job['reference_timing_valid'],full_metrics=totals if job['reference_timing_valid'] else {},
        untimed_metrics=untimed,asr_alignment_status=summary['asr_alignment_status'],
        reference_alignment_status=summary['reference_alignment_status'],
        retries=sum(x['retry_triggered'] for x in r['segments']),
        artifacts={str(p):file_hash(p) for p in [Path(job['input']),path,folder/'summary.json']},
        plan_sha256=file_hash(OUT/'plan.json'))
    if untimed:v['artifacts'][str(folder/'untimed_reference_diagnostics.json')]=file_hash(folder/'untimed_reference_diagnostics.json')
    save(folder/'verification.json',v)


def worker(index):
    plan=read(OUT/'plan.json');job=plan['jobs'][index];cfg=plan['lanes'][job['lane']]
    if completed(job):return
    with ExitStack() as stack:
        clients=[common.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language='zh',read_timeout=300),
            common.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language='zh',repetition_penalty=1.1,read_timeout=300),
            common.QwenForcedAlignerServing(cfg['aligner_url'],read_timeout=300),
            common.ATSTSEDServing(cfg['sed_url'],read_timeout=300)]
        for c in clients:c.session.trust_env=False;stack.callback(c.cleanup)
        p=Pipeline(clients[0],clients[2],job['input'],str(OUT/'tracks'/job['id']),
            plan['asr_revision'],plan['aligner_revision'],retry_serving=clients[1],
            sed_serving=clients[3],sed_revision=plan['sed_revision'])
        assert p.sed is not None and p.diarization is None
        p.forward();verify(job,p)


def report(plan,stage,active=None,failed=None):
    done=[];metrics={};untimed={};coverage=collections.Counter();seconds=0.
    for job in plan['jobs']:
        v=completed(job)
        if v:
            done.append(job['id']);seconds+=job['seconds']
            add(metrics,v['full_metrics']);add(untimed,v['untimed_metrics']);coverage.update(v['coverage'])
    status=dict(stage=stage,updated_at=now(),pid=os.getpid(),lanes=8,sed_required=True,diarization=False,
        completed=len(done),total=len(plan['jobs']),completed_input_hours=seconds/3600,
        total_input_hours=plan['hours'],active=active or [],failed=failed or [],
        annotation_issue_recordings=len(plan['jobs'])-plan['timed_reference_recordings'],
        official_split='train',benchmark=False)
    save(OUT/'status.json',status)
    save(OUT/'summary.json',dict(status,timed_reference_metrics=metrics,
        untimed_whole_recording_metrics=untimed,coverage=dict(coverage),automatic_quality_acceptance=False))
    page=['<!doctype html><meta charset="utf-8"><title>SeniorTalk train生产处理</title>',
        '<style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}</style>',
        f'<h1>SeniorTalk train · 8路SED流程</h1><p>{stage} · {len(done)}/98条 · {seconds/3600:.3f}/{plan["hours"]:.3f}小时 · {now()}</p>',
        '<p>SED→停顿切分→ASR／条件重试→对齐。无diarization。这是训练数据生产诊断，不是benchmark成绩或人工验收。</p>',
        f'<p>{len(plan["jobs"])-plan["timed_reference_recordings"]}条源时间标注异常的录音仍全量处理；不猜改时间，保留原文，另列整录音文本诊断。</p>',
        '<p><a href="status.json">状态</a> · <a href="summary.json">统计</a> · <a href="annotation_issues.json">源标注问题</a> · <a href="plan.json">冻结协议</a></p><ul>']
    for j in plan['jobs']:
        label=html.escape(j['recording_id'])
        page.append(f'<li><a href="tracks/{j["id"]}/review.html">{label}</a> · 完成</li>' if j['id'] in done else f'<li>{label} · 等待／处理中</li>')
    page.append('</ul>');p=OUT/'review.html.tmp';p.write_text('\n'.join(page));p.replace(OUT/'review.html')
    return status


def run():
    import requests,psutil
    plan=prepare()
    with requests.Session() as s:
        s.trust_env=False
        for cfg in plan['lanes']:
            for key in ['asr_url','aligner_url','sed_url']:
                s.get(cfg[key].split('/v1/')[0]+'/health',timeout=15).raise_for_status()
            models=s.get(cfg['asr_url'].split('/v1/')[0]+'/v1/models',timeout=15);models.raise_for_status()
            assert plan['models']['asr']['model_path'] in [r['id'] for r in models.json()['data']]
    queues={n:[i for i,j in enumerate(plan['jobs']) if j['lane']==n and not completed(j)] for n in range(8)}
    running={};failed=[]
    env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    pilot_done=bool(completed(plan['jobs'][0]))
    try:
        while any(queues.values()) or running:
            for lane in (range(8) if pilot_done else [0]):
                if lane not in running and queues[lane]:
                    index=queues[lane].pop(0);job=plan['jobs'][index]
                    with (OUT/(job['id']+'.log')).open('a') as log:
                        p=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--worker',str(index)],
                            env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    running[lane]=(p,index)
            active=[]
            for lane,(p,index) in list(running.items()):
                job=plan['jobs'][index]
                if p.poll() is not None:
                    if p.returncode or not completed(job):
                        failed.append(dict(id=job['id'],lane=lane,returncode=p.returncode,log=str(OUT/(job['id']+'.log'))))
                        if not pilot_done:raise RuntimeError('Initial whole-record pilot failed')
                    elif index==0:
                        pilot_done=True
                        save(OUT/'pilot_verification.json',dict(stage='passed',job=job['id'],
                            verification_sha256=file_hash(OUT/'tracks'/job['id']/'verification.json'),updated_at=now()))
                    del running[lane];continue
                try:
                    proc=psutil.Process(p.pid)
                    rss=sum(x.memory_info().rss for x in [proc]+proc.children(recursive=True))
                except psutil.NoSuchProcess:continue
                if rss>8*1024**3:raise RuntimeError('Own worker tree exceeded 8 GiB RSS')
                status=OUT/'tracks'/job['id']/'status.json'
                active.append(dict(id=job['id'],lane=lane,gpu=plan['lanes'][lane]['gpu'],pid=p.pid,
                    rss_bytes=rss,progress=read(status) if status.exists() else {}))
            report(plan,'processing' if pilot_done else 'pilot_processing',active,failed)
            if any(queues.values()) or running:time.sleep(10)
        for path,h in plan['protected'].items():assert file_hash(path)==h,path
        final=report(plan,'failed' if failed else 'complete',failed=failed)
        if not failed:
            assert final['completed']==len(plan['jobs'])
            save(OUT/'verification.json',dict(stage='passed',recordings=len(plan['jobs']),
                hours=plan['hours'],source_code_model_hashes_verified=True,all_input_audio_accounted=True,
                plan_sha256=file_hash(OUT/'plan.json'),benchmark=False))
    except Exception as exc:
        report(plan,'failed',failed=failed+[dict(error_type=type(exc).__name__,error=str(exc))])
        raise
    finally:
        for p,_ in running.values():
            if p.poll() is None:p.terminate()
        for p,_ in running.values():
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--background',action='store_true')
    parser.add_argument('--worker',type=int);parser.add_argument('--lock-fd',type=int)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.worker is not None:worker(args.worker);return
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (OUT/'controller.lock').open('a')
    with lock:
        if args.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.prepare:plan=prepare();report(plan,'prepared');return
        if args.background:
            with (OUT/'controller.log').open('a') as log:
                p=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],
                    env=ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    start_new_session=True,pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json',dict(pid=p.pid,started_at=now()));print('Started',p.pid)
        else:run()


if __name__=='__main__':main()
