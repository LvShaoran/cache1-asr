"""Local AliMeeting/SUMM-RE development evaluation with mandatory SED.

No acquisition; preserve sealed partitions. Separate near/far and French scores.
Full source references are the headline; retained subset is diagnostic only.
"""
import argparse
import collections
from contextlib import ExitStack
import fcntl
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from run_official_aishell1 import ROOT, ENV, now, save, freeze
from dataflow.utils.speech.benchmark import digest, file_hash, prepare_references
from dataflow.utils.speech.error_rates import normalize_text, character_tokens
from dataflow.utils.speech.sed_routing import POLICY
from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechProcessingPipeline

from dataflow.serving.qwen_asr_serving import QwenASRServing
from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
from dataflow.serving.atst_sed_serving import ATSTSEDServing

OUT = ROOT/'evidence/capacity/local_meeting_sed_validation'
OLD = ROOT/'evidence/capacity/meeting_processing'
PYTHON = '/data/lsr/envs/dataflow/bin/python'
LANES = 8


def read(path): return json.loads(Path(path).read_text())
def lines(path): return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


class LocalPipeline(SpeechProcessingPipeline):


    def __init__(self, *args, **kwargs):
        kwargs["enable_short_audio_transport"] = True
        super().__init__(*args, **kwargs)
    def _normalize(self, record):
        # Reuse the independently recorded 16 kHz mono PCM. Far uses channel 0;
        # never average the original multichannel recording here.
        path=record['audio_path']
        assert file_hash(path)==record['normalized_source_sha256']
        sr,pcm=self.vad.read_wav(path)
        assert sr==16000 and len(pcm)//2==record['frames']
        self.cache_hits['verified_normalized_audio']+=1
        return dict(path=path,sha256=record['normalized_source_sha256'])


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():
        plan=read(OUT/'plan.json')
        for p,h in plan['protected'].items():
            if file_hash(p)!=h: raise RuntimeError('Frozen input/code changed: '+p)
        return plan
    import soundfile as sf
    protected={}
    def protect(p,expected=None):
        p=Path(p);h=file_hash(p)
        if expected is not None and h!=expected: raise ValueError('Source hash differs: '+str(p))
        protected[str(p)]=h
        return h
    services=read(ROOT/'evidence/capacity/duplexconv_bulk/services.json')
    protect(ROOT/'evidence/capacity/duplexconv_bulk/services.json')
    paths=[Path(__file__), ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py',
        ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py',
        ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py',
        ROOT/'DataFlow/dataflow/utils/speech/stage_support.py',
        ROOT/'DataFlow/dataflow/operators/core_speech/eval/benchmark_error_rate_evaluator.py',
        *sorted((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py'))]
    for p in paths: protect(p)
    sed_hashes={str(p):protect(p) for p in [Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]}
    records=[];scope={};excluded={}
    for ds in ['alimeeting','summ_re']:
        reg=ROOT/'data_registry'/ds/'candidates'
        dev,held=[lines(reg/name) for name in ['manifest.development.jsonl','manifest.sealed_holdout.jsonl']]
        for name in ['manifest.development.jsonl','manifest.sealed_holdout.jsonl']:protect(reg/name)
        dev_ids={x['meeting_id'] for x in dev};held_ids={x['meeting_id'] for x in held}
        assert not dev_ids&held_ids
        assert not {s for x in dev for s in x['speaker_ids']}&{s for x in held for s in x['speaker_ids']}
        excluded[ds]=dict(sealed_meetings=len(held),sealed_ids=sorted(held_ids))
        by_track=collections.defaultdict(list)
        for p in sorted((OLD/'rows'/ds).glob('*.json')):
            protect(p);x=read(p)
            assert x['collection_role']=='development' and not x['redacted'] and x['session_id'] in dev_ids
            assert isinstance(x['transcript'],str) and x['asr_status'] in {'success','empty'}
            by_track[x['recording_id']].append(x)
        track_count=0;ref_count=0
        for p in sorted((OLD/'recordings'/ds).glob('*.json')):
            protect(p);source=read(p);rid=source['recording_id'];old=by_track.pop(rid)
            assert source['session_id'] in dev_ids
            path=source['normalized_audio_path'];protect(path,source['normalized_audio_sha256'])
            protect(source['audio_path'],source['audio_sha256'])
            wave,sr=sf.read(path,dtype='int16')
            assert wave.ndim==1 and sr==16000 and len(wave)==source['frames']
            views={x['view'] for x in old};assert len(views)==1;view=views.pop()
            refs=[]
            for x in old:
                a,b=x['start_sample'],x['end_sample']
                assert 0<=a<b<=len(wave)
                clip_path=x['normalized_audio_path'];protect(clip_path,x['normalized_audio_sha256'])
                clip,csr=sf.read(clip_path,dtype='int16')
                assert csr==sr and clip.tobytes()==wave[a:b].tobytes(),x['sample_id']
                refs.append(dict(id=x['sample_id'],speaker_id=str(x['speaker_id']),start_seconds=a/sr,end_seconds=b/sr,
                    text=x['reference_lexical'],source_text=x['reference_original'],reference_applicability=x['reference_applicability'],
                    legacy_transcript=x['transcript'],source_boundary_clipped_seconds=x['source_boundary_clipped_seconds']))
            refs.sort(key=lambda x:(x['start_seconds'],x['id']))
            target=view!='far';speakers={r['speaker_id'] for r in refs}
            if target: assert len(speakers)==1
            record=dict(dataset='alimeeting_'+view if ds=='alimeeting' else ds,source_dataset=ds,
                recording_id=rid,session_id=source['session_id'],view=view,language='zh' if ds=='alimeeting' else 'fr',
                split='development',official_split='train',strategy='target_speaker_scope' if target else 'mixed_meeting_pauses',
                audio_path=path,normalized_source_sha256=source['normalized_audio_sha256'],frames=len(wave),
                original_audio_path=source['audio_path'],original_audio_sha256=source['audio_sha256'],
                processing_channel=source['processing_channel'],references=refs,
                reference_provenance='Whisper source automatic, not human verified' if ds=='summ_re' else 'source TextGrid',
                french_scoring='whitespace WER; accents retained; no Chinese/English number rewrite; normalized adds NFC/width only')
            if target:record['target_speaker']=next(iter(speakers))
            _,_,scopes=prepare_references(record,len(wave))
            record['scope_seconds']=sum(b-a for a,b in scopes)/sr
            records.append(record);track_count+=1;ref_count+=len(refs)
        assert not by_track
        scope[ds]=dict(meetings=len(dev),tracks=track_count,references=ref_count,
            timeline_hours=sum(x['duration_seconds'] for x in dev)/3600)
    assert scope['alimeeting']['tracks']==45 and scope['alimeeting']['references']==17468
    assert scope['summ_re']['tracks']==23 and scope['summ_re']['references']==2854
    # Spread small and large jobs over existing service lanes. Each lane is a
    # separate process; torch VAD and clients are not shared across threads.
    queues={key:sorted([r for r in records if r['dataset']==key],key=lambda r:r['scope_seconds'])
        for key in ['alimeeting_near','alimeeting_far','summ_re']}
    jobs=[];loads=[0.]*LANES
    while any(queues.values()):
        for queue in queues.values():
            if not queue:continue
            r=queue.pop(0);lane=min(range(LANES),key=lambda n:loads[n]);loads[lane]+=r['scope_seconds']+len(r['references'])*2
            path=OUT/'inputs'/(r['recording_id']+'.jsonl');path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(r,ensure_ascii=False)+'\n');protect(path)
            jobs.append(dict(id=r['recording_id'],dataset=r['dataset'],language=r['language'],lane=lane,input=str(path),
                strategy=r['strategy'],references=len(r['references']),scope_seconds=r['scope_seconds']))
    plan=dict(version='local-meeting-sed-1',created_at=now(),jobs=jobs,scope=scope,excluded=excluded,protected=protected,
        policy=POLICY,sed_required=True,services=services,sed_revision=digest(sed_hashes),
        asr_revision=digest(services['models']['asr']),aligner_revision=digest(services['models']['aligner']),
        scoring='All original lexical references; skip outputs counted as deletions; empty references retain insertions; subset separate. Old outputs rescored on identical blocks.',
        limitations=['Local train-derived development subsets, not official test.',
            'Near/far independent views, not summed as extra data hours.',
            'Target-speaker scope uses official/source time information; no source separation.',
            'SUMM-RE source references are Whisper automatic; results measure agreement, not human-gold accuracy.',
            'French project whitespace/punctuation protocol; accents retained, no semantic or number-word equivalence.',
            'Mixed far-field reference ordered by start/id; not speaker-attributed cpWER.',
            'No reference-based selection of ASR output; no CER quality exclusion.'])
    freeze(OUT/'plan.json',plan)
    return plan


def add(total,metrics):
    for name,m in metrics.items():
        t=total.setdefault(name,{k:0 for k in ['errors','reference_units','substitutions','deletions','insertions']})
        for k in ['errors','reference_units','substitutions','deletions','insertions']:t[k]+=m[k]
        t['rate']=t['errors']/t['reference_units'] if t['reference_units'] else None


def verify(job,pipeline):
    from rapidfuzz.distance import Levenshtein
    folder=OUT/'tracks'/job['id'];src=lines(job['input'])[0]
    p=folder/'recordings'/(digest([src['dataset'],src['recording_id']])+'.json');r=read(p)
    refs={x['id']:x for x in src['references']};segments={x['id']:x for x in r['segments']}
    assert sorted(i for b in r['blocks'] for i in b['reference_ids'])==sorted(refs)
    assert sorted(i for b in r['blocks'] for i in b['segment_ids'])==sorted(segments)
    assert sum(b-a for a,b in r['scopes'])==sum(s['end_sample']-s['start_sample'] for s in r['segments']+r['skipped_intervals'])
    totals={};subset={};comparisons=[]
    for b in r['blocks']:
        reference=' '.join(refs[i]['text'] for i in b['reference_ids']);assert reference==b['text']
        values=dict(legacy=' '.join(refs[i]['legacy_transcript'] for i in b['reference_ids']),
            default=b['default_transcript'],selected=b['transcript'])
        assert values['selected']==' '.join(segments[i]['transcript'] for i in b['segment_ids'])
        scores={}
        for version,prediction in values.items():
            pair=pipeline.evaluator.evaluate(reference,prediction,src['language']) if version=='legacy' else b['scores' if version=='selected' else 'default_scores']
            for mode,rules in [('basic',False),('normalized',True)]:
                a,c=[normalize_text(x,language=src['language'],normalize_numbers=rules and src['language']!='fr',normalize_glyphs=rules) for x in [reference,prediction]]
                words=[[t for t in pipeline.evaluator.tokenizer.cut(''.join(x.split()),HMM=False) if t.strip()] for x in [a,c]] if src['language']=='zh' else [a.split(),c.split()]
                for metric,(x,y) in [('cer',[character_tokens(a),character_tokens(c)]),('wer',words)]:
                    m=pair[mode][metric]
                    assert m['errors']==Levenshtein.distance(x,y) and m['reference_units']==len(x)
                    assert m['errors']==sum(m[k] for k in ['substitutions','deletions','insertions'])
                    scores[f'{version}/{mode}/{metric}']=m
        add(totals,scores)
        if b['speech_score_eligible']:add(subset,scores)
        comparisons.append(dict(block_id=b['id'],reference_ids=b['reference_ids'],legacy_transcript=values['legacy'],metrics=scores))
    summary=read(folder/'summary.json');key=f"{src['dataset']}/{src['language']}/{src['strategy']}/development"
    assert {k:v for k,v in totals.items() if not k.startswith('legacy/')}==summary['full_scope_diagnostic_groups'][key]['metrics']
    for mode in ['basic','normalized']:
        for metric in ['cer','wer']:
            assert len({totals[f'{v}/{mode}/{metric}']['reference_units'] for v in ['legacy','default','selected']})==1
    save(folder/'comparison.json',comparisons)
    result=dict(status='passed',id=job['id'],dataset=job['dataset'],references=len(refs),segments=len(segments),
        full_metrics=totals,retained_subset_metrics=subset,coverage=summary['coverage'],
        retry_count=sum(s['retry_triggered'] for s in r['segments']),
        cache_hits=summary.get('cache_hits',{}),asr_alignment_status=summary['asr_alignment_status'],
        reference_alignment_status=summary['reference_alignment_status'],
        result_sha256=file_hash(p),summary_sha256=file_hash(folder/'summary.json'),input_sha256=file_hash(job['input']))
    save(folder/'verification.json',result)
    return result


def completed(job):
    folder=OUT/'tracks'/job['id'];p=folder/'verification.json'
    if not p.exists():return None
    v=read(p)
    assert v['input_sha256']==file_hash(job['input']) and v['summary_sha256']==file_hash(folder/'summary.json')
    src=lines(job['input'])[0]
    assert v['result_sha256']==file_hash(folder/'recordings'/(digest([src['dataset'],src['recording_id']])+'.json'))
    return v


def worker(lane):
    plan=read(OUT/'plan.json');cfg=plan['services']['lanes'][lane];model=plan['services']['models']['asr']['model_path']
    with ExitStack() as resources:
        clients={}
        for lang in ['zh','fr']:
            clients[lang]=[QwenASRServing(cfg['asr_url'],model,language=lang,read_timeout=300),
                QwenASRServing(cfg['asr_url'],model,language=lang,repetition_penalty=1.1,read_timeout=300)]
        align=QwenForcedAlignerServing(cfg['aligner_url'],read_timeout=240)
        sed=ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events',read_timeout=300)
        for c in [*clients['zh'],*clients['fr'],align,sed]:c.session.trust_env=False;resources.callback(c.cleanup)
        vad=None
        for job in plan['jobs']:
            if job['lane']!=lane or completed(job):continue
            save(OUT/f'lane_{lane}_status.json',dict(stage='running',updated_at=now(),job=job['id']))
            asr,retry=clients[job['language']]
            p=LocalPipeline(asr,align,job['input'],str(OUT/'tracks'/job['id']),plan['asr_revision'],plan['aligner_revision'],
                retry_serving=retry,sed_serving=sed,sed_revision=plan['sed_revision'])
            if vad is not None:p.vad=vad
            p.forward();vad=p.vad;verify(job,p)
        save(OUT/f'lane_{lane}_status.json',dict(stage='complete',updated_at=now()))


def report(stage):
    plan=read(OUT/'plan.json');groups={};done=[];progress=[]
    for j in plan['jobs']:
        g=groups.setdefault(j['dataset'],dict(completed_tracks=0,total_tracks=0,completed_references=0,total_references=0,
            full_metrics={},retained_subset_metrics={},coverage=collections.Counter(),retry_count=0))
        g['total_tracks']+=1;g['total_references']+=j['references']
        v=completed(j)
        if v:
            done.append(j['id']);g['completed_tracks']+=1;g['completed_references']+=v['references'];g['retry_count']+=v['retry_count']
            add(g['full_metrics'],v['full_metrics']);add(g['retained_subset_metrics'],v['retained_subset_metrics']);g['coverage'].update(v['coverage'])
        else:
            status=OUT/'tracks'/j['id']/'status.json'
            if status.exists():progress.append(dict(id=j['id'],**read(status)))
    summary=dict(stage=stage,updated_at=now(),completed_tracks=len(done),total_tracks=len(plan['jobs']),groups=groups,
        scope=plan['scope'],active_tracks=progress,headline='Full original reference scope, selected conditional ASR',limitations=plan['limitations'])
    save(OUT/'summary.json',summary)
    save(OUT/'status.json',{k:v for k,v in summary.items() if k!='groups'})
    page=['<!doctype html><meta charset="utf-8"><title>AliMeeting / SUMM-RE SED评测</title>',
        '<style>body{max-width:1200px;margin:30px auto;font:16px/1.7 system-ui}td,th{border:1px solid #ccc;padding:8px}</style>',
        '<h1>AliMeeting / SUMM-RE：SED前置＋按场景切分＋条件重试</h1>',
        '<p>本地开发范围；近场保留目标人标注范围，远场第0声道按混合会议处理。SUMM-RE为法语，来源参考由Whisper自动生成。主表保留全部参考；筛后语音子集仅在JSON中单列。音轨视图不累计为额外数据时长。</p>',
        f'<p>状态：{stage}；完成{len(done)}/{len(plan["jobs"])}轨；{now()}。未完成时分数仅代表已完成部分。</p>',
        '<p><a href="summary.json">统计与覆盖率</a> · <a href="plan.json">冻结范围和规则</a> · <a href="status.json">进度</a></p>',
        '<table><tr><th>数据</th><th>完成音轨</th><th>旧输出同口径CER / WER</th><th>新默认CER / WER</th><th>新条件重试CER / WER</th></tr>']
    for ds,g in groups.items():
        cells=[]
        for version in ['legacy','default','selected']:
            metrics=g['full_metrics'];cells.append(' / '.join(f"{metrics[version+'/normalized/'+m]['rate']:.4%}" for m in ['cer','wer']) if metrics else '待完成')
        page.append(f'<tr><td>{ds}</td><td>{g["completed_tracks"]}/{g["total_tracks"]}</td>'+''.join('<td>'+s+'</td>' for s in cells)+'</tr>')
    page.append('</table><p>中文规则归一化；法语仅基础清洗与NFC/字形归一化，保留重音，不应用中英文数字词转换。基础口径与S/D/I、分母见JSON。新旧解码环境不同，不将全部变化归因切分或SED。</p><ul>')
    for j in plan['jobs']:
        state='完成' if j['id'] in done else '处理中/等待'
        url=f'tracks/{j["id"]}/review.html'
        label=f'{j["dataset"]} · {j["id"]} · {state}'
        page.append('<li>'+ (f'<a href="{html.escape(url)}">{html.escape(label)}</a>' if j['id'] in done else html.escape(label))+'</li>')
    page.append('</ul>');temp=OUT/'review.html.tmp';temp.write_text('\n'.join(page));temp.replace(OUT/'review.html')
    return summary


def publish(summary):
    a='<!-- local-meeting-sed-validation -->';b='<!-- /local-meeting-sed-validation -->'
    body=f'''{a}
## AliMeeting / SUMM-RE 本地开发范围：当前SED流程验证

更新：{summary['updated_at']}；状态`{summary['stage']}`；完成{summary['completed_tracks']}/{summary['total_tracks']}音轨。AliMeeting10场45轨（近场35/远场第0声道10），17468条参考；SUMM-RE8场23轨，2854条参考。沿用开发/封存划分，封存各1场未运行。复用已验证16k单声道规范化音频；SED必开，近场和SUMM-RE保留目标人来源标注范围，远场可靠停顿切分，Qwen3-ASR-1.7B显式zh/fr＋异常时1.1重试，双路对齐；未做说话人/声音分离或顺滑。

主成绩保留全部原参考，SED跳过输出仍计删除；筛后子集另列。近远场不混算，SUMM-RE为Whisper自动来源参考的一致性诊断，不宣称人工真值正确率。法语保留重音，空白分词，不套用中英文数字词转换。历史转写按相同共同块重算，历史原文件保留。时长不重复累计，新增人工合格时长0。

| 范围 | 完成/总轨 | 旧输出CER / WER | 新条件重试CER / WER |
|---|---:|---:|---:|
'''
    for ds,g in summary['groups'].items():
        cells=[]
        for version in ['legacy','selected']:
            m=g['full_metrics'];cells.append(' / '.join(f"{m[version+'/normalized/'+k]['rate']:.4%}" for k in ['cer','wer']) if m else '待完成')
        body+=f'| {ds} | {g["completed_tracks"]}/{g["total_tracks"]} | {cells[0]} | {cells[1]} |\n'
    body+='\n未完成时仅为已完成音轨统计。'+ '[复核与分数](../evidence/capacity/local_meeting_sed_validation/review.html) · [状态](../evidence/capacity/local_meeting_sed_validation/status.json) · [冻结范围](../evidence/capacity/local_meeting_sed_validation/plan.json)。\n'+b+'\n'
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);p=ROOT/'data_registry/CAPACITY.md';old=p.read_text()
        new=old[:old.index(a)]+body+old[old.index(b)+len(b):] if a in old else body+'\n'+old
        temp=p.with_suffix('.local-meeting-sed.tmp');temp.write_text(new);temp.replace(p)


def run():
    plan=prepare();publish(report('starting'))
    import requests
    with requests.Session() as s:
        s.trust_env=False
        endpoints=['http://127.0.0.1:8015/health']
        for cfg in plan['services']['lanes'][:LANES]:
            endpoints.extend([cfg['asr_url'].split('/v1/')[0]+'/health',cfg['aligner_url'].split('/v1/')[0]+'/health'])
        for url in endpoints:
            r=s.get(url,timeout=15);r.raise_for_status()
    processes=[]
    env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
    for lane in range(LANES):
        with (OUT/f'lane_{lane}.log').open('a') as log:
            processes.append(subprocess.Popen([PYTHON,'-B',__file__,'--worker',str(lane)],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL))
    while any(p.poll() is None for p in processes):
        report('running');time.sleep(20)
    failed=[i for i,p in enumerate(processes) if p.returncode]
    if failed:raise RuntimeError('Worker lanes failed: '+str(failed))
    summary=report('verifying')
    assert summary['completed_tracks']==68
    for p,h in plan['protected'].items():assert file_hash(p)==h,p
    save(OUT/'verification.json',dict(status='passed',tracks=68,references=20322,independent_edit_distance=True,
        source_and_code_hashes_unchanged=True,sealed_partitions_preserved=True,full_reference_coverage=True))
    publish(report('complete'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--background',action='store_true');p.add_argument('--worker',type=int);p.add_argument('--lock-fd',type=int)
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.worker is not None:
        try:worker(args.worker)
        except Exception:
            save(OUT/f'lane_{args.worker}_status.json',dict(stage='failed',updated_at=now()));raise
        return
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if args.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.prepare:
            prepare();publish(report('prepared'));return
        if args.background:
            env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
            with (OUT/'controller.log').open('a') as log:
                child=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],env=env,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json',dict(pid=child.pid,started_at=now()));print('Started',child.pid);return
        try:run()
        except Exception:
            publish(report('failed'));raise


if __name__=='__main__':main()
