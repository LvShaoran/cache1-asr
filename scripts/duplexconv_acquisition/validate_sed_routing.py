"""Freeze a targeted SED diagnostic plus deterministic, unreviewed controls."""
import collections
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import sys

ROOT=Path('/data/lsr/dataflow')
sys.path.insert(0,str(ROOT/'scripts/benchmark_evaluation'))
from run_official_aishell1 import now, save, freeze
from dataflow.utils.speech.benchmark import file_hash, digest
from dataflow.utils.speech.sed_routing import route_events, POLICY
from dataflow.utils.speech.stage_support import FrameStorage
from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechSEDRoutedPipeline
from dataflow.operators.core_speech import SoundEventDetectionGenerator
from dataflow.serving.atst_sed_serving import ATSTSEDServing
from dataflow.serving.qwen_asr_serving import QwenASRServing
from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing

BASE=ROOT/'evidence/capacity/duplexconv_bulk'
OUT=BASE/'sed_routing_validation'
OBSERVATIONS=[
    '音乐，人声断断续续跟着哼唱',
    '像在砸什么东西',
    '弹奏乐器，一段曲子',
    '也是音乐',
    '像边吃饭边刷视频，录入的是视频音频，不清楚',
    '像跟着唱歌',
    '也是音乐',
    '弹奏音乐',
    '音乐',
    '撞击声，没有说话声音',
]


def prepare():
    if (OUT/'plan.json').exists():
        plan=json.loads((OUT/'plan.json').read_text())
        assert all(file_hash(p)==h for p,h in plan['protected'].items())
        return plan
    selection=json.loads((BASE/'high_cer_review/selection.json').read_text())
    top=selection['top_clips'];top_samples={r['sample_id'] for r in top}
    records=[dict(r,group='user_reviewed_high_cer',user_observation=OBSERVATIONS[i]) for i,r in enumerate(top)]
    controls=[];seen=set();counts=collections.Counter()
    with (BASE/'transcripts.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line)
            if r['sample_id'] in top_samples or r['sample_id'] in seen or counts[r['domain']]>=5:
                continue
            # No quality/score/text selection; only bound the service's upload size.
            if not 0<r['source_duration_seconds']<=120:continue
            keys=['recording_id','sample_id','domain','normalized_audio_path','source_text','start_seconds',
                  'end_seconds','source_duration_seconds','transcript']
            controls.append(dict({k:r[k] for k in keys},group='unreviewed_control',user_observation=None))
            seen.add(r['sample_id']);counts[r['domain']]+=1
            if len(controls)==10:break
    assert len(top)==len(controls)==10
    records+=controls
    code=[Path(__file__),ROOT/'DataFlow/dataflow/utils/speech/sed_routing.py',
          ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py',
          ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py']
    protected={str(p):file_hash(p) for p in [*code,BASE/'summary.json',BASE/'verification.json',
        Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]}
    for r in records:protected[r['normalized_audio_path']]=file_hash(r['normalized_audio_path'])
    plan=dict(created_at=now(),records=records,protected=protected,policy=POLICY,
        selection='User-reviewed Top10 plus first eligible clip from five other samples per domain, ordered by existing export; no control selection by CER or text.',
        limitations='Targeted diagnostic, not representative of 130h. Controls have not been manually confirmed as clean speech. Observations do not override model routing.')
    freeze(OUT/'plan.json',plan)
    return plan


def annotate(plan):
    import soundfile as sf
    serving=ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events')
    serving.session.trust_env=False
    operator=SoundEventDetectionGenerator(serving,threshold=.3)
    results=[]
    try:
        labels=serving.get_labels();save(OUT/'labels.json',labels)
        for index,r in enumerate(plan['records']):
            sid=r['recording_id'];path=OUT/'rows'/f'{sid}.json'
            request=dict(audio_sha256=file_hash(r['normalized_audio_path']),policy=POLICY)
            save(OUT/'status.json',dict(stage='sed_routing',completed=index,total=len(plan['records']),recording_id=sid,updated_at=now()))
            if path.exists():
                value=json.loads(path.read_text());assert value['request']==request
                assert digest(value['result'])==value['result_sha256']
                results.append(value['result']);continue
            storage=FrameStorage([dict(audio_path=r['normalized_audio_path'])])
            operator.run(storage,audio_key='audio_path',output_key='events')
            events=storage.frame.iloc[0]['events'];assert events is not None
            info=sf.info(r['normalized_audio_path'])
            routing=route_events(events,info.frames,info.samplerate)
            seconds=collections.Counter()
            for interval in routing['timeline']:seconds[interval['route']]+=(interval['end_sample']-interval['start_sample'])/info.samplerate
            value=dict(recording_id=sid,group=r['group'],user_observation=r['user_observation'],
                duration_seconds=info.duration,events=events,routing=routing,route_seconds=dict(seconds),
                fully_bypasses_asr=seconds['asr']==0,labels_detected=sorted({e['label'] for e in events}))
            save(path,dict(request=request,result=value,result_sha256=digest(value)))
            results.append(value)
        return results
    finally:serving.cleanup()


def smoke(plan,results):
    # Exercise actual production entry, not a score-only simulation. One fully
    # routed-out example and one entirely retained control; frozen order, no CER.
    skip=next((r for r in results if r['group']=='user_reviewed_high_cer' and r['fully_bypasses_asr']),None)
    keep=next((r for r in results if r['group']=='unreviewed_control' and
               abs(r['route_seconds'].get('asr',0)-r['duration_seconds'])<1e-6),None)
    selected=[x for x in [skip,keep] if x]
    records={x['recording_id']:x for x in plan['records']}
    model='/data/lsr/models/Qwen3-ASR-1.7B'
    asr=QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions',model,language='zh')
    retry=QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions',model,language='zh',repetition_penalty=1.1)
    aligner=QwenForcedAlignerServing('http://127.0.0.1:8010/v1/align')
    sed=ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events')
    for client in [asr,retry,aligner,sed]:client.session.trust_env=False
    pool=json.loads((BASE/'services.json').read_text())
    ran=[]
    try:
        for case in selected:
            sid=case['recording_id'];r=records[sid];folder=OUT/'pipeline_examples'/sid
            inp=folder/'input.jsonl';folder.mkdir(parents=True,exist_ok=True)
            content=json.dumps(dict(dataset='duplexconv_sed_probe',recording_id=sid,language='zh',split='development',
                strategy='provided_segments',audio_path=r['normalized_audio_path'],text=r['source_text']),ensure_ascii=False)+'\n'
            if inp.exists():assert inp.read_text()==content
            else:inp.write_text(content)
            save(OUT/'status.json',dict(stage='pipeline_smoke',recording_id=sid,updated_at=now()))
            result=SpeechSEDRoutedPipeline(asr,aligner,str(inp),str(folder/'run'),
                digest(pool['models']['asr']),digest(pool['models']['aligner']),retry_serving=retry,
                sed_serving=sed,sed_revision=digest({k:v for k,v in plan['protected'].items() if 'atst' in k})).forward()
            if case['fully_bypasses_asr']:
                assert result['segments']==0 and result['groups']=={} and result['coverage']['asr_seconds']==0
                assert not list((folder/'run/cache/asr').glob('*.json'))
            else:
                assert result['segments']==1 and result['coverage']['included_references']==1
            ran.append(dict(recording_id=sid,fully_bypasses_asr=case['fully_bypasses_asr'],
                            coverage=result['coverage'],review=str(folder/'run/review.html')))
    finally:
        for client in [asr,retry,aligner,sed]:client.cleanup()
    save(OUT/'pipeline_examples.json',ran)
    return ran


def report(plan,results,examples):
    h=html.escape
    groups={}
    for r in results:
        g=groups.setdefault(r['group'],dict(clips=0,fully_bypasses_asr=0,seconds=0,route_seconds={}))
        g['clips']+=1;g['fully_bypasses_asr']+=r['fully_bypasses_asr'];g['seconds']+=r['duration_seconds']
        for key,value in r['route_seconds'].items():g['route_seconds'][key]=g['route_seconds'].get(key,0)+value
    summary=dict(status='complete',updated_at=now(),groups=groups,examples=examples,
        results=results,limitations=plan['limitations'],global_130h_results_changed=False)
    save(OUT/'summary.json',summary);save(OUT/'status.json',dict(stage='complete',updated_at=now(),groups=groups))
    records={r['recording_id']:r for r in plan['records']}
    page=['<!doctype html><meta charset="utf-8"><title>DuplexConv SED前置路由验证</title>',
        '<style>body{max-width:1200px;margin:30px auto;font:16px/1.7 system-ui}td,th{border:1px solid #ccc;padding:8px}pre{white-space:pre-wrap}audio{width:100%}</style>',
        '<h1>SED前置：事件路由验证</h1><p>用户试听Top10＋按固定顺序选取的10条未人审对照；不是全量130小时验证。用户意见与模型预测分别保存；规则不读取参考、ASR文本或CER。</p>',
        '<p>SED阈值0.3用于保护弱讲话证据；非语音证据需≥0.5；语音/不明人声前后保护0.5秒。≤120秒场景非讲话事件覆盖≥70%且无讲话证据时整段跳过/暂存，否则仅跳过明确事件区间；未知保留ASR。歌唱/哼唱为人声，单列待核。不能保证无漏检。</p>',
        '<p><a href="summary.json">完整结果</a> · <a href="plan.json">固定规则与输入</a></p>',
        '<table><tr><th>片段</th><th>用户反馈</th><th>检出标签</th><th>保留ASR秒</th><th>非讲话跳过秒</th><th>歌唱待核秒</th></tr>']
    for x in results:
        times=x['route_seconds'];sid=x['recording_id']
        page.append(f'<tr><td><a href="#{h(sid)}">{h(sid)}</a></td><td>{h(x["user_observation"] or "未人审对照")}</td><td>{h(", ".join(x["labels_detected"]))}</td><td>{times.get("asr",0):.3f}</td><td>{times.get("skip_non_speech",0):.3f}</td><td>{times.get("review_vocals",0):.3f}</td></tr>')
    page.append('</table>')
    for x in results:
        sid=x['recording_id'];r=records[sid];url=os.path.relpath(r['normalized_audio_path'],OUT)
        page.extend([f'<details id="{h(sid)}"><summary>{h(sid)}</summary><audio controls preload="none" src="{h(url)}"></audio>',
            '<p>来源参考（不参与路由）：'+h(r['source_text'])+'</p><pre>'+h(json.dumps(dict(events=x['events'],routing=x['routing']['timeline']),ensure_ascii=False,indent=2))+'</pre></details>'])
    page.append('<h2>真实pipeline调用验证</h2>')
    for e in examples:page.append('<p><a href="'+h(os.path.relpath(e['review'],OUT))+'">'+h(e['recording_id'])+'</a></p>')
    (OUT/'review.html').write_text('\n'.join(page))
    assert all(file_hash(p)==h for p,h in plan['protected'].items())
    save(OUT/'verification.json',dict(status='passed',source_hashes_unchanged=True,clips=len(results),
         real_pipeline_examples=len(examples),no_asr_cache_for_fully_skipped_example=True))
    print(json.dumps(dict(groups=groups,examples=examples),ensure_ascii=False,indent=2))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=prepare();results=annotate(plan);examples=smoke(plan,results);report(plan,results,examples)


if __name__=='__main__':main()
