"""Re-run original single-clip operator chain on the identical official test.

Original ASRGenerator/empty prompt, no recutting or repetition penalty. Both
original whitespace scores and comparable fixed jieba scores are retained.
This reproduces processing behavior, not an unavailable historical GPU runtime.
"""
import argparse
import collections
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from run_official_aishell1 import ROOT, ENV, now, save, freeze, model_revision
from dataflow.utils.speech.benchmark import file_hash, digest

NEW=ROOT/'evidence/capacity/official_benchmarks/aishell1_test'
OUT=NEW/'legacy_comparison'
MODEL='/data/lsr/models/Qwen3-ASR-1.7B'
ALIGN='/data/lsr/models/Qwen3-ForcedAligner-0.6B'


def read(p):return json.loads(Path(p).read_text())
def lines(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def collect_metrics(total,scores):
    for k,v in scores.items():
        a=total.setdefault(k,dict(errors=0,reference_units=0))
        for f in ['errors','reference_units']:a[f]+=v[f]
        a['rate']=a['errors']/a['reference_units'] if a['reference_units'] else None


def prepare():
    if (OUT/'plan.json').exists():
        plan=read(OUT/'plan.json')
        for p,h in plan['protected'].items():assert file_hash(p)==h,p
        return plan
    import soundfile as sf
    import requests
    assert read(NEW/'evaluation/status.json')['stage']=='complete'
    records=lines(NEW/'input.jsonl');assert len(records)==7176
    resultmap={};protected={}
    for p in sorted((NEW/'evaluation/recordings').glob('*.json')):
        x=read(p);assert x['recording_id'] not in resultmap;resultmap[x['recording_id']]=str(p);protected[str(p)]=file_hash(p)
    for x in records:
        p=Path(x['audio_path']);assert file_hash(p)==x['source_audio_sha256']
        pcm,sr=sf.read(p,dtype='int16');assert sr==16000 and pcm.ndim==1 and len(pcm)>0
        x.update(frames=len(pcm),pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),new_result=resultmap[x['recording_id']])
        n=read(x['new_result']);assert len(n['segments'])==len(n['blocks'])==1 and n['blocks'][0]['text']==x['text']
        assert n['source_sha256']==x['source_audio_sha256']
        protected[str(p)]=x['source_audio_sha256']
    for p in [Path(__file__),NEW/'input.jsonl',NEW/'evaluation/summary.json',ROOT/'scripts/candidate_processing/run.py',ROOT/'evidence/capacity/processing/protocol.json']:
        protected[str(p)]=file_hash(p)
    for directory in ['operators/core_speech','serving','utils/speech']:
        for p in (ROOT/'DataFlow/dataflow'/directory).rglob('*.py'):protected[str(p)]=file_hash(p)
    lanes=[]
    with requests.Session() as session:
        session.trust_env=False
        for a,b in [(8002,8010),(8102,8110),(8202,8210),(8302,8310)]:
            response=session.get(f'http://127.0.0.1:{a}/v1/models',timeout=20);response.raise_for_status();assert MODEL in [v['id'] for v in response.json()['data']]
            response=session.get(f'http://127.0.0.1:{b}/health',timeout=20);response.raise_for_status();assert response.json()['model']==ALIGN
            lanes.append(dict(asr=f'http://127.0.0.1:{a}/v1/audio/transcriptions',aligner=f'http://127.0.0.1:{b}/v1/align'))
    revisions=dict(asr=model_revision(MODEL,Path('/data/lsr/local_services/asr.json')),aligner=model_revision(ALIGN,Path('/data/lsr/local_services/aligner.json')))
    plan=dict(created_at=now(),records=records,protected=protected,lanes=lanes,revisions=revisions,
        protocol='Original operator chain from candidate_processing/run.py: normalization, Silero/VAD signal diagnostics, ASRGenerator empty prompt zh, no retry, original short-clip bounds, ASR/source dual alignment, quality flags only. All7176 test records retained, empty transcript restored as original runner did.',
        scoring='Original basic whitespace WER retained separately; comparison uses identical current basic/numeric/glyph and jieba/HMM=False as new test. No semantic/style exemption.',
        runtime='Current named model/available service replicas; not reconstruction of historical weights/runtime. New test results immutable. No old ASR output reused.')
    freeze(OUT/'plan.json',plan);return plan


def run_lane(lane):
    import numpy as np
    import soundfile as sf
    import torch
    from dataflow.operators.core_speech.generate.audio_format_normalizer import AudioFormatNormalizer
    from dataflow.operators.core_speech.generate.asr_generator import ASRGenerator
    from dataflow.operators.core_speech.generate.speech_forced_alignment_generator import SpeechForcedAlignmentGenerator
    from dataflow.operators.core_speech.eval.voice_activity_evaluator import VoiceActivityEvaluator
    from dataflow.operators.core_speech.eval.audio_metadata_evaluator import AudioMetadataEvaluator
    from dataflow.operators.core_speech.eval.audio_interference_evidence_evaluator import AudioInterferenceEvidenceEvaluator
    from dataflow.operators.core_speech.eval.asr_quality_evaluator import ASRQualityEvaluator
    from dataflow.operators.core_speech.eval.benchmark_error_rate_evaluator import BenchmarkErrorRateEvaluator
    from dataflow.serving.qwen_asr_serving import QwenASRServing
    from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
    from dataflow.utils.speech.stage_support import FrameStorage
    from dataflow.utils.speech.error_rates import normalize_text,character_tokens
    from rapidfuzz.distance import Levenshtein
    torch.set_num_threads(1)
    plan=read(OUT/'plan.json');cfg=plan['lanes'][lane]
    dest=OUT/f'lane_{lane}';dest.mkdir(exist_ok=True)
    with (dest/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        asr=QwenASRServing(cfg['asr'],MODEL,language='zh',connect_timeout=8,read_timeout=300)
        align=QwenForcedAlignerServing(cfg['aligner'],connect_timeout=8,read_timeout=240)
        asr.session.trust_env=False;align.session.trust_env=False
        asrop=ASRGenerator(asr,system_prompt='')
        alignop=SpeechForcedAlignmentGenerator(align,language='Chinese',batch_size=1,end_tolerance_seconds=.08)
        normalizer=AudioFormatNormalizer(output_dir=str(dest/'normalized'))
        vad=VoiceActivityEvaluator(backend='silero');vad.detector.prepare()
        meta=AudioMetadataEvaluator();signal=AudioInterferenceEvidenceEvaluator();quality=ASRQualityEvaluator(require_alignment=True)
        evaluator=BenchmarkErrorRateEvaluator(str(dest/'tokenizer'))
        records=plan['records'][lane::4]
        try:
            for i,row in enumerate(records):
                sid=row['recording_id'];path=dest/'rows'/(sid+'.json')
                if path.exists():
                    old=read(path);assert old['source_sha256']==row['source_audio_sha256'];continue
                save(dest/'status.json',dict(stage='running',completed=i,total=len(records),recording_id=sid,updated_at=now(),pid=os.getpid()))
                cp=dest/'checkpoints'/(sid+'.json')
                out=read(cp) if cp.exists() else dict(recording_id=sid,source_sha256=row['source_audio_sha256'])
                assert file_hash(row['audio_path'])==row['source_audio_sha256']
                if 'normalized_audio_path' not in out:
                    st=FrameStorage([dict(audio_path=row['audio_path'])]);normalizer.run(st)
                    out['normalized_audio_path']=st.frame.iloc[0]['normalized_audio_path'];save(cp,out)
                normalized=out['normalized_audio_path'];pcm,sr=sf.read(normalized,dtype='int16')
                assert sr==16000 and len(pcm)==row['frames'] and hashlib.sha256(pcm.tobytes()).hexdigest()==row['pcm_sha256']
                new=read(row['new_result']);newpcm,newsr=sf.read(new['segments'][0]['audio_path'],dtype='int16');assert sr==newsr and np.array_equal(pcm,newpcm)
                if 'signal_evidence' not in out:
                    st=FrameStorage([dict(audio=normalized)]);meta.run(st,input_key='audio');out['audio_metadata']=st.frame.iloc[0]['audio_metadata']
                    rate,raw=vad.detector.read_wav(normalized);iv=vad.detector.detect(normalized,raw,rate)
                    out['vad_intervals_seconds']=[[a/rate,b/rate] for a,b in iv];out['speech_ratio']=sum(b-a for a,b in iv)/len(pcm)
                    out['signal_evidence']=signal.evaluate_path(normalized);save(cp,out)
                response_path=dest/'responses'/(sid+'.json');responses=read(response_path) if response_path.exists() else {};active=['']
                def capture(response,*args,**kwargs):
                    try:body=response.json()
                    except ValueError:body={'invalid_json':True}
                    responses[active[0]]=dict(status=response.status_code,body=body);save(response_path,responses)
                asr.session.hooks['response']=[capture];align.session.hooks['response']=[capture]
                if 'transcript' not in out:
                    active[0]='asr';st=FrameStorage([dict(audio=normalized)]);asrop.run(st,input_key='audio')
                    out['transcript']=st.frame.iloc[0]['transcript'] if len(st.frame) else '';save(cp,out)
                aligned={}
                for key,text in [('asr_alignment',out['transcript']),('reference_alignment',row['text'])]:
                    if key not in out:
                        if not text.strip():out[key]=None
                        elif text in aligned:out[key]=aligned[text]
                        else:
                            active[0]=key;st=FrameStorage([dict(audio=normalized,text=text)]);alignop.run(st,audio_key='audio',text_key='text');out[key]=st.frame.iloc[0]['alignment']
                        save(cp,out)
                    if out[key] is not None:aligned[text]=out[key]
                out['asr_quality']=quality.evaluate_row(out['transcript'],len(pcm)/16000,out['asr_alignment'])
                old_scores=evaluator.evaluate(row['text'],out['transcript'],'zh');scores={}
                for stage,rules in [('basic',False),('normalized',True)]:
                    ref=normalize_text(row['text'],language='zh',normalize_numbers=rules,normalize_glyphs=rules)
                    for version,text in [('old',out['transcript']),('new',new['segments'][0]['transcript'])]:
                        hyp=normalize_text(text,language='zh',normalize_numbers=rules,normalize_glyphs=rules)
                        words=lambda t:[w for w in evaluator.tokenizer.cut(''.join(t.split()),HMM=False) if w.strip()]
                        for metric,a,b in [('cer',character_tokens(ref),character_tokens(hyp)),('wer',words(ref),words(hyp))]:
                            v=dict(errors=Levenshtein.distance(a,b),reference_units=len(a));v['rate']=v['errors']/v['reference_units'] if v['reference_units'] else None
                            stored=old_scores[stage][metric] if version=='old' else new['blocks'][0]['scores'][stage][metric]
                            assert all(v[k]==stored[k] for k in v);scores[f'{version}/{stage}/{metric}']=v
                # Keep obsolete whitespace WER diagnostic distinct from comparable jieba WER.
                a,b=[normalize_text(t,language='zh',normalize_numbers=False,normalize_glyphs=False).split() for t in [row['text'],out['transcript']]]
                out.update(source_reference=row['text'],new_transcript=new['segments'][0]['transcript'],metrics=scores,original_whitespace_wer=dict(errors=Levenshtein.distance(a,b),reference_units=len(a)),
                    source_pcm_sha256=row['pcm_sha256'],same_new_pcm_verified=True,completed_at=now(),new_result=row['new_result'])
                save(path,out)
            save(dest/'status.json',dict(stage='complete',completed=len(records),total=len(records),updated_at=now()))
        finally:asr.cleanup();align.cleanup()


def publish(plan,stage,errors=None):
    totals={};count=0;align=collections.Counter();changes=collections.Counter()
    for p in OUT.glob('lane_*/rows/*.json'):
        x=read(p);count+=1;collect_metrics(totals,x['metrics']);changes['text_changed']+=x['transcript']!=x['new_transcript']
        for key in ['asr_alignment','reference_alignment']:align[key+'_valid']+=x[key] is not None
    s=dict(updated_at=now(),stage=stage,completed=count,total=7176,metrics=totals,alignment=align,changes=changes,errors=errors or {},qualified_hours_added=0)
    save(OUT/'status.json',s);save(OUT/'summary.json',s)
    page=['<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1100px;margin:30px auto}td,th{border:1px solid #ccc;padding:8px}</style><h1>AISHELL-1完整test：旧链路复跑对比</h1>',
        f'<p>状态：{stage}；{count}/7176。旧算子链独立ASR、无条件重试、原单句边界、双路对齐。比较统一数字字形与jieba分词；不复用新流程ASR，不复原历史服务环境。</p>',
        '<p><a href="summary.json">统计</a> · <a href="plan.json">协议</a></p><table><tr><th>方案</th><th>CER</th><th>WER</th></tr>']
    md=[]
    for n,label in [('old','旧流程独立复跑'),('new','新流程＋条件重试')]:
        vals=[totals.get(f'{n}/normalized/{m}',{}).get('rate') for m in ['cer','wer']];strings=[f'{v:.4%}' if v is not None else '待完成' for v in vals]
        page.append('<tr><td>'+label+'</td>'+''.join('<td>'+v+'</td>' for v in strings)+'</tr>');md.append('| '+label+' | '+' | '.join(strings)+' |')
    page.append('</table>')
    if stage=='complete':
        changed=[]
        for p in OUT.glob('lane_*/rows/*.json'):
            x=read(p)
            if x['transcript']!=x['new_transcript']:changed.append(x)
        for x in changed:
            page.append('<details><summary>'+x['recording_id']+'</summary><audio controls preload="none" src="'+os.path.relpath(x['normalized_audio_path'],OUT)+'"></audio><p>参考：'+html.escape(x['source_reference'])+'</p><p>旧：'+html.escape(x['transcript'])+'</p><p>新：'+html.escape(x['new_transcript'])+'</p></details>')
    (OUT/'review.html').write_text('\n'.join(page))
    start,end='<!-- aishell1-legacy-comparison -->','<!-- /aishell1-legacy-comparison -->'
    block=f'{start}\n## AISHELL-1 同完整test旧链路独立复跑\n\n更新：{now()}；状态 `{stage}`；完成{count}/7176。原算子链normalization→Silero/信号→ASRGenerator空prompt/zh、无重试、原边界→来源/ASR双路对齐→质量标记。相同7176条官方test、同音频PCM和参考；比较统一当前数字字形/jieba口径，不使用旧空白分词WER冒充可比指标。模型采用当前同名Qwen服务，不声称还原历史后端。\n\n| 方案 | CER | WER |\n|---|---:|---:|\n'+'\n'.join(md)+'\n\n[复核页](../evidence/capacity/official_benchmarks/aishell1_test/legacy_comparison/review.html) · [状态](../evidence/capacity/official_benchmarks/aishell1_test/legacy_comparison/status.json)。未完成时仅为已完成相同子集，不是全量结果。\n'+end
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);p=ROOT/'data_registry/CAPACITY.md';text=p.read_text()
        if start in text:text=text[:text.index(start)]+block+text[text.index(end)+len(end):]
        else:text=block+'\n\n'+text
        temp=p.with_suffix('.md.legacy.tmp');temp.write_text(text);temp.replace(p)
    return s


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--background',action='store_true');parser.add_argument('--lane',type=int);args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.lane is not None:
        try:run_lane(args.lane)
        except Exception as exc:save(OUT/f'lane_{args.lane}'/'status.json',dict(stage='failed',error=str(exc)));raise
        return
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.background:
            with (OUT/'processing.log').open('a') as log:
                p=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve())],cwd=ROOT/'DataFlow',env=ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            print(json.dumps(dict(pid=p.pid,status=str(OUT/'status.json'))));return
        plan=prepare();publish(plan,'running');children={};logs=[]
        for lane in range(4):
            log=(OUT/f'lane_{lane}.log').open('a');logs.append(log)
            children[lane]=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--lane',str(lane)],cwd=ROOT/'DataFlow',env=ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=log,pass_fds=(lock.fileno(),))
        while any(p.poll() is None for p in children.values()):
            publish(plan,'running',{str(k):p.returncode for k,p in children.items() if p.poll() not in [None,0]});time.sleep(30)
        for log in logs:log.close()
        errors={str(k):p.returncode for k,p in children.items() if p.returncode!=0}
        if errors:publish(plan,'failed',errors);raise RuntimeError('Failed lane; restart resumes checkpoints')
        s=publish(plan,'final_validation');assert s['completed']==7176
        rows=[read(p) for p in OUT.glob('lane_*/rows/*.json')];assert {x['recording_id'] for x in rows}=={x['recording_id'] for x in plan['records']}
        new=read(NEW/'evaluation/summary.json')['groups']['aishell1/zh/provided_segments/test']['metrics']
        for key,v in s['metrics'].items():
            if key.startswith('new/'):
                assert v=={k:new[key.replace('new/','selected/',1)][k] for k in ['errors','reference_units','rate']}
        for p,h in plan['protected'].items():assert file_hash(p)==h,p
        save(OUT/'verification.json',dict(status='passed',count=7176,all_ids_once=True,same_pcm_and_original_reference=True,independent_score_counts=True,new_full_test_totals_match=True,protected_hashes=len(plan['protected'])))
        publish(plan,'complete')


if __name__=='__main__':
    try:main()
    except Exception:traceback.print_exc();raise
