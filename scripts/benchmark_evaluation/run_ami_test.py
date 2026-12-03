"""AMI Full-ASR eval IHM acquisition and mandatory-SED evaluation, complete fixed scope."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
import zipfile

from run_official_aishell1 import ROOT, ENV, now, save, freeze
import run_local_meeting_sed as common
from dataflow.utils.speech.benchmark import file_hash, digest, prepare_references
from dataflow.utils.speech.sed_routing import POLICY
from dataflow.utils.speech.error_rates import normalize_text, character_tokens

sys.path.insert(0,str(ROOT/'scripts/candidate_processing'))
from english_meeting_inputs import NS, HREF, ami_parts, unit_text
sys.path.insert(0,str(ROOT/'scripts/candidate_acquisition'))
from range_audio import download, TransientDownloadError

BASE=ROOT/'evidence/capacity/official_benchmarks/ami_test'
OUT=BASE/'evaluation'
DATA=ROOT/'datasets/ami/official_test'
PYTHON='/data/lsr/envs/dataflow/bin/python'
read,lines,add=common.read,common.lines,common.add


def state(stage,**kwargs):
    save(BASE/'status.json',dict(stage=stage,updated_at=now(),pid=os.getpid(),**kwargs))


class Pipeline(common.SpeechProcessingPipeline):


    def __init__(self, *args, **kwargs):
        kwargs["enable_short_audio_transport"] = True
        super().__init__(*args, **kwargs)
    pass


def prepare_scope():
    path=BASE/'scope.json'
    if path.exists():
        scope=read(path)
        for p,h in scope['protected'].items():assert file_hash(p)==h,p
        return scope
    protected={}
    def protect(p):protected[str(p)]=file_hash(p)
    splitdir=ROOT/'data_registry/ami/candidates/upstream'
    splitsets={}
    for name in ['train','dev','eval']:
        source=splitdir/f'split_{name}.orig';protect(source)
        data=source.read_text();target=BASE/'upstream'/source.name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(data);protect(target)
        splitsets[name]=set(data.split())
    assert not splitsets['eval']&(splitsets['train']|splitsets['dev']) and len(splitsets['eval'])==16
    api=Path('/data/lsr/tmp/candidate_acquisition/ami_split_eval.orig.api.json');api_data=read(api);protect(api)
    b=(splitdir/'split_eval.orig').read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==api_data['sha']
    archive=Path('/data/lsr/tmp/candidate_acquisition/ami_manual.zip');protect(archive)
    tracks=[];sessions=[];anomalies=[];speakers=set()
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        meetings=ET.fromstring(z.read('corpusResources/meetings.xml'))
        metadata=BASE/'upstream/meetings.xml';metadata.write_bytes(z.read('corpusResources/meetings.xml'));protect(metadata)
        for m in sorted(meetings,key=lambda e:e.get('observation','')):
            sid=m.get('observation')
            if sid not in splitsets['eval']:continue
            owners={s.get('nxt_agent'):dict(s.attrib) for s in m.findall('speaker') if s.get('channel') is not None}
            sessions.append(dict(session_id=sid,metadata_duration_seconds=float(m.get('duration')),speaker_metadata=owners))
            for agent in 'ABCD':
                wn=f'words/{sid}.{agent}.words.xml';sn=f'segments/{sid}.{agent}.segments.xml'
                for name in [wn,sn]:
                    p=BASE/'upstream'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name));protect(p)
                units=list(ET.fromstring(z.read(wn)));segments=list(ET.fromstring(z.read(sn)))
                for u in units:
                    if u.tag=='transformerror':
                        assert u.get('errortype')=='multiple vocal sound error' and not list(u) and not (u.text or '').strip()
                        anomalies.append(dict(kind='nonlexical_annotation_transformerror',session=sid,agent=agent,
                            attributes=dict(u.attrib),action='Preserve XML diagnostic; score only lexical w nodes.'))
                if agent not in owners:
                    assert not units and not segments
                    anomalies.append(dict(kind='empty_agent_without_headset_owner',session=sid,agent=agent));continue
                owner=owners[agent];speaker=owner['global_name'];speakers.add(speaker)
                ids={u.get(NS+'id'):i for i,u in enumerate(units)};assert len(ids)==len(units)
                used=collections.Counter();refs=[];source_channels=set()
                for index,segment in enumerate(segments):
                    assert segment.tag=='segment'
                    source_channels.add(segment.get('channel'))
                    selected=[]
                    for child in segment:
                        assert child.tag==NS+'child'
                        hit=HREF.fullmatch(child.get('href'));assert hit and hit[1]==Path(wn).name
                        a,b=ids[hit[2]],ids[hit[3] or hit[2]];assert b>=a
                        for i in range(a,b+1):used[i]+=1;selected.append(units[i])
                    start,end=float(segment.get('transcriber_start')),float(segment.get('transcriber_end'))
                    assert selected and 0<=start<end
                    for part,(a,b,i,j) in enumerate(ami_parts(selected,start,end)):
                        subset=selected[i:j]
                        refs.append(dict(id=f'{agent}_seg{index:05d}_part{part:03d}',start_seconds=a,end_seconds=b,
                            speaker_id=speaker,text=' '.join(''.join(u.itertext()).strip() for u in subset if u.tag=='w').strip(),
                            source_text=' '.join('[transformerror:'+u.get('w','')+']' if u.tag=='transformerror' else unit_text(u) for u in subset),source_segment_id=segment.get(NS+'id'),
                            source_unit_ids=[u.get(NS+'id') for u in subset],source_segment_channel=segment.get('channel')))
                assert all(n==1 for n in used.values())
                missing=[u for i,u in enumerate(units) if not used[i]]
                if missing:
                    assert sid=='TS3003d' and agent=='A' and [u.text for u in missing]==['Good','afternoon','.']
                    assert all(float(u.get('starttime'))==float(u.get('endtime'))==0 for u in missing)
                    anomalies.append(dict(kind='unreferenced_zero_duration_word_units',session=sid,agent=agent,
                        units=[dict(tag=u.tag,attributes=dict(u.attrib),text=u.text) for u in missing],
                        action='Retain diagnostic evidence; not in official segment-linked scoring scope. No invented timestamps.'))
                if source_channels!={owner['channel']}:
                    assert sid=='EN2002c'
                    anomalies.append(dict(kind='segment_vs_meeting_channel_mismatch',session=sid,agent=agent,
                        segment_channels=sorted(source_channels),headset_channel=owner['channel'],
                        action='Use official meetings.xml physical headset ownership; preserve source segment channel.'))
                rid=sid+'.Headset-'+owner['channel'];target=DATA/sid/(rid+'.wav')
                tracks.append(dict(id=rid,session_id=sid,agent=agent,speaker_id=speaker,channel=owner['channel'],
                    audio_path=str(target),references=refs,
                    url=f'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{sid}/audio/{rid}.wav'))
    assert len(sessions)==16 and len(tracks)==63
    local=lines(ROOT/'data_registry/ami/candidates/manifest.jsonl')
    assert not splitsets['eval']&{r['meeting_id'] for r in local}
    local_speakers={s for r in local for s in r['speaker_ids']}
    overlap=sorted(local_speakers&speakers)
    scope=dict(version='ami-full-asr-eval-ihm-1',split='Kaldi AMI Full-ASR split_eval.orig',split_git_blob=api_data['sha'],
        split_source=api_data['html_url'],annotation_version='AMI public manual 1.6.2',sessions=sessions,tracks=tracks,
        speakers=len(speakers),metadata_timeline_hours=sum(s['metadata_duration_seconds'] for s in sessions)/3600,
        local_development_meeting_overlap=0,local_development_speaker_overlap=overlap,
        anomalies=anomalies,protected=protected,
        selection='All 16 eval meetings and all 63 headset owners. No outcome-based filtering.',
        scoring='Project normalized CER/WER on official segment-linked word references, not an asserted Kaldi scoring reproduction.',
        duration='Meeting timeline once; summed headset hours and official target-scope hours reported separately.')
    freeze(path,scope);save(BASE/'source_anomalies.json',anomalies)
    return scope


def acquire(scope):
    import soundfile as sf
    folder=BASE/'acquired';folder.mkdir(exist_ok=True)
    def one(track):
        receipt=folder/(track['id']+'.json');p=Path(track['audio_path'])
        if receipt.exists():
            v=read(receipt);assert file_hash(p)==v['audio_sha256'];return v
        # Existing complete test files are reused; these IDs were absent in the prior local inventory.
        for attempt in range(3):
            try:download(track['url'],p);break
            except TransientDownloadError:
                if attempt==2:raise
                time.sleep(15)
        h=hashlib.sha256();count=0
        with sf.SoundFile(p) as f:
            assert f.samplerate==16000 and f.channels==1
            expected=f.frames
            for block in f.blocks(blocksize=65536,dtype='int16',always_2d=True):count+=len(block);h.update(block.astype('<i2').tobytes())
        assert count==expected and count>0
        v=dict(id=track['id'],session_id=track['session_id'],audio_path=str(p),audio_sha256=file_hash(p),
            pcm_sha256=h.hexdigest(),frames=count,duration_seconds=count/16000,full_decode_verified=True,
            upstream_hash_available=False)
        save(receipt,v);return v
    state('downloading',completed_tracks=len(list(folder.glob('*.json'))),total_tracks=63,total_meetings=16)
    records=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in as_completed([pool.submit(one,t) for t in scope['tracks']]):
            records.append(result.result())
            state('downloading',completed_tracks=len(records),total_tracks=63,total_meetings=16)
    assert len(records)==63
    timeline={}
    for r in records:timeline[r['session_id']]=max(timeline.get(r['session_id'],0),r['duration_seconds'])
    save(BASE/'acquisition_summary.json',dict(stage='complete',tracks=63,meetings=16,
        meeting_timeline_hours=sum(timeline.values())/3600,headset_track_hours=sum(r['duration_seconds'] for r in records)/3600,
        full_decode_verified=True,hash_scope='Local SHA256; HTTP byte ranges validated; no upstream audio checksum.'))


def prepare():
    path=OUT/'plan.json'
    if path.exists():
        plan=read(path)
        for p,h in plan['protected'].items():assert file_hash(p)==h,p
        return plan
    scope=prepare_scope();protected=dict(scope['protected']);protected[str(BASE/'scope.json')]=file_hash(BASE/'scope.json')
    jobs=[];boundary_notes=[]
    for t in scope['tracks']:
        v=read(BASE/'acquired'/(t['id']+'.json'));assert file_hash(t['audio_path'])==v['audio_sha256']
        protected[t['audio_path']]=v['audio_sha256']
        refs=[]
        for r in t['references']:
            r=dict(r)
            if r['end_seconds']>v['duration_seconds']:
                excess=r['end_seconds']-v['duration_seconds']
                if excess>.100001:raise ValueError('Annotation substantially outside audio: '+t['id'])
                boundary_notes.append(dict(track=t['id'],reference=r['id'],original_end=r['end_seconds'],audio_end=v['duration_seconds']))
                r['end_seconds']=v['duration_seconds']
            assert r['start_seconds']<r['end_seconds'];refs.append(r)
        record=dict(dataset='ami',recording_id=t['id'],session_id=t['session_id'],language='en',split='test',
            official_split='Full-ASR eval',strategy='target_speaker_scope',target_speaker=t['speaker_id'],
            audio_path=t['audio_path'],source_audio_sha256=v['audio_sha256'],frames=v['frames'],references=refs)
        rr,_,regions=prepare_references(record,v['frames']);assert len(rr)==len(refs)
        inp=OUT/'inputs'/(t['id']+'.jsonl');inp.parent.mkdir(parents=True,exist_ok=True);inp.write_text(json.dumps(record,ensure_ascii=False)+'\n')
        protected[str(inp)]=file_hash(inp)
        jobs.append(dict(id=t['id'],input=str(inp),references=len(refs),scope_seconds=sum(b-a for a,b in regions)/16000))
    save(OUT/'boundary_notes.json',boundary_notes)
    base=read(ROOT/'evidence/capacity/official_benchmarks/childmandarin_test/protocol.json')
    paths=[Path(__file__),Path(common.__file__),Path(__file__).with_name('run_official_aishell1.py'),
        ROOT/'scripts/candidate_processing/english_meeting_inputs.py',ROOT/'scripts/candidate_processing/remaining_inputs.py',ROOT/'scripts/candidate_acquisition/range_audio.py']
    paths+=list((ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines').glob('core_speech*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/operators/core_speech').rglob('*.py'))
    paths+=[ROOT/'DataFlow/dataflow/serving'/name for name in ['qwen_asr_serving.py','api_asr_serving.py','qwen_forced_aligner_serving.py','atst_sed_serving.py']]
    for p in paths:protected[str(p)]=file_hash(p)
    for model in base['models'].values():
        for name,h in model['model_files'].items():
            p=Path(model['model_path'])/name;assert file_hash(p)==h;protected[str(p)]=h
    sed={str(p):file_hash(p) for p in [Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]}
    assert digest(sed)==base['sed_revision'];protected.update(sed)
    active=read('/data/lsr/local_services/active_asr_lanes.json')['lanes']
    lanes=[next(x for x in active if x['asr_url']==f'http://127.0.0.1:{port}/v1/audio/transcriptions') for port in [8202,8402]]
    plan=dict(version='ami-full-asr-test-sed-1',created_at=now(),jobs=jobs,protected=protected,models=base['models'],lanes=lanes,
        asr_revision=base['asr_revision'],aligner_revision=base['aligner_revision'],sed_revision=base['sed_revision'],
        policy=POLICY,sed_required=True,retry_penalty=1.1,diarization=False,smoothing=False,paid_calls=0,
        references=sum(j['references'] for j in jobs),target_scope_hours=sum(j['scope_seconds'] for j in jobs)/3600,
        acquisition=read(BASE/'acquisition_summary.json'),anomalies=scope['anomalies'],
        scoring='All segment-linked references; SED skips count in full denominator. Source orphan zero-time words retained separately. Project normalized CER/WER, not official leaderboard normalization.',
        tuning='Existing rules fixed; no test-score selection. Meetings.xml maps headset owners; official target scopes preserved.',
        resource_policy='Two existing service lanes, per-track fresh worker, one CPU thread per library, worker RSS cap 8 GiB.')
    freeze(path,plan);return plan


def completed(job):
    folder=OUT/'tracks'/job['id'];p=folder/'verification.json'
    if not p.exists():return None
    v=read(p);assert v['plan_sha256']==file_hash(OUT/'plan.json')
    for path,h in [(job['input'],v['input_sha256']),(folder/'summary.json',v['summary_sha256']),
                   (folder/'recordings'/(digest(['ami',job['id']])+'.json'),v['result_sha256'])]:assert file_hash(path)==h
    return v


def verify(job,pipeline):
    from rapidfuzz.distance import Levenshtein
    folder=OUT/'tracks'/job['id'];src=lines(job['input'])[0]
    path=folder/'recordings'/(digest(['ami',job['id']])+'.json');r=read(path)
    assert r['annotations']['sed']['status']=='valid' and r['source_sha256']==file_hash(src['audio_path'])==src['source_audio_sha256']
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
                a,b=[normalize_text(x,language='en',normalize_numbers=rules,normalize_glyphs=rules) for x in [text,block[field]]]
                for metric,x,y in [('cer',character_tokens(a),character_tokens(b)),('wer',a.split(),b.split())]:
                    c=block[scorefield][mode][metric]
                    assert c['errors']==Levenshtein.distance(x,y) and c['reference_units']==len(x)
                    assert c['errors']==sum(c[k] for k in ['substitutions','deletions','insertions'])
                    add(totals,{f'{version}/{mode}/{metric}':c})
    summary=read(folder/'summary.json')
    assert totals==summary['full_scope_diagnostic_groups']['ami/en/target_speaker_scope/test']['metrics']
    save(folder/'verification.json',dict(status='passed',references=len(refs),segments=len(segments),full_metrics=totals,
        coverage=summary['coverage'],retries=sum(s['retry_triggered'] for s in r['segments']),input_sha256=file_hash(job['input']),
        result_sha256=file_hash(path),summary_sha256=file_hash(folder/'summary.json'),plan_sha256=file_hash(OUT/'plan.json')))


def worker(index,lane):
    plan=read(OUT/'plan.json');job=plan['jobs'][index];cfg=plan['lanes'][lane]
    if completed(job):return
    with ExitStack() as stack:
        clients=[common.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language='en',read_timeout=300),
            common.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language='en',repetition_penalty=1.1,read_timeout=300),
            common.QwenForcedAlignerServing(cfg['aligner_url'],read_timeout=300),common.ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events',read_timeout=300)]
        for c in clients:c.session.trust_env=False;stack.callback(c.cleanup)
        p=Pipeline(clients[0],clients[2],job['input'],str(OUT/'tracks'/job['id']),plan['asr_revision'],plan['aligner_revision'],
            retry_serving=clients[1],sed_serving=clients[3],sed_revision=plan['sed_revision'])
        p.forward();verify(job,p)


def report(stage,active=None,error=None):
    plan=read(OUT/'plan.json');metrics={};coverage=collections.Counter();done=0;refs=0;retries=0
    for job in plan['jobs']:
        v=completed(job)
        if v:done+=1;refs+=v['references'];retries+=v['retries'];add(metrics,v['full_metrics']);coverage.update(v['coverage'])
    s=dict(stage=stage,updated_at=now(),completed=done,total=63,references_completed=refs,references_total=plan['references'],
        full_test_metrics=metrics,coverage=dict(coverage),retries=retries,active=active or [],error=error,
        scoring=plan['scoring'],acquisition=plan['acquisition'])
    save(OUT/'summary.json',s);save(OUT/'status.json',{k:v for k,v in s.items() if k not in ['full_test_metrics','coverage','scoring','acquisition']})
    state(stage,completed_tracks=done,total_tracks=63,total_meetings=16,active=active or [],error=error)
    score='待完成' if not metrics else ' / '.join(f"{metrics['selected/normalized/'+k]['rate']:.4%}" for k in ['cer','wer'])
    page=['<!doctype html><meta charset="utf-8"><title>AMI Full-ASR test IHM</title><style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}</style>',
        f'<h1>AMI Full-ASR test · 个人耳麦</h1><p>{stage} · {done}/63轨，16场 · {now()}</p>',
        f'<p>项目归一化CER / WER：{score}。未完成时仅代表已完成音轨。</p>',
        '<p>SED必开；官方目标人发言范围、可靠停顿、ASR/异常重试、双路对齐。全句段参考计分，SED跳过计删除。不是其他榜单计分的复现。</p>',
        '<p><a href="summary.json">统计</a> · <a href="plan.json">协议</a> · <a href="../source_anomalies.json">源标注异常</a></p>']
    for j in plan['jobs']:page.append(f'<p><a href="tracks/{j["id"]}/review.html">{j["id"]}</a></p>')
    (OUT/'review.html').write_text('\n'.join(page))


def evaluate():
    import requests,psutil
    plan=prepare()
    with requests.Session() as s:
        s.trust_env=False;s.get('http://127.0.0.1:8015/health',timeout=20).raise_for_status()
        for cfg in plan['lanes']:
            r=s.get(cfg['asr_url'].replace('/audio/transcriptions','/models'),timeout=20);r.raise_for_status()
            assert plan['models']['asr']['model_path'] in [x['id'] for x in r.json()['data']]
            r=s.get(cfg['aligner_url'].replace('/v1/align','/health'),timeout=20);r.raise_for_status();assert r.json()['model']==plan['models']['aligner']['model_path']
    queue=[i for i,j in enumerate(plan['jobs']) if not completed(j)];running={}
    env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
    try:
        while queue or running:
            for lane in range(2):
                if lane not in running and queue:
                    i=queue.pop(0)
                    with (OUT/(plan['jobs'][i]['id']+'.log')).open('a') as log:
                        p=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--worker',str(i),'--lane',str(lane)],
                            env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    running[lane]=(p,i)
            active=[]
            for lane,(p,i) in list(running.items()):
                if p.poll() is not None:
                    if p.returncode or not completed(plan['jobs'][i]):raise RuntimeError('Failed track: '+plan['jobs'][i]['id'])
                    del running[lane];continue
                try:rss=psutil.Process(p.pid).memory_info().rss
                except psutil.NoSuchProcess:continue
                if rss>8*1024**3:raise RuntimeError('Own worker RSS over 8 GiB')
                path=OUT/'tracks'/plan['jobs'][i]['id']/'status.json'
                active.append(dict(id=plan['jobs'][i]['id'],pid=p.pid,rss_bytes=rss,progress=read(path) if path.exists() else {}))
            report('running',active)
            if queue or running:time.sleep(15)
        for p,h in plan['protected'].items():assert file_hash(p)==h,p
        assert all(completed(j) for j in plan['jobs'])
        save(OUT/'verification.json',dict(status='passed',tracks=63,meetings=16,full_segment_linked_references_preserved=True,
            independent_edit_distance=True,source_and_code_hashes_verified=True,sed_required=True))
        report('complete')
    finally:
        for p,i in running.values():
            if p.poll() is None:p.terminate()
        for p,i in running.values():
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()


def main():
    p=argparse.ArgumentParser();p.add_argument('--background',action='store_true');p.add_argument('--scope-only',action='store_true')
    p.add_argument('--worker',type=int);p.add_argument('--lane',type=int);p.add_argument('--lock-fd',type=int);args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.worker is not None:worker(args.worker,args.lane);return
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (BASE/'run.lock').open('a')
    with lock:
        if args.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.scope_only:
            scope=prepare_scope();state('scope_prepared',total_tracks=63,total_meetings=16,metadata_timeline_hours=scope['metadata_timeline_hours']);return
        if args.background:
            with (BASE/'controller.log').open('a') as log:
                proc=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],
                    env=ENV,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            save(BASE/'launcher.json',dict(pid=proc.pid,started_at=now()));print('Started',proc.pid)
        else:
            try:scope=prepare_scope();acquire(scope);evaluate()
            except Exception as exc:
                state('failed',error=str(exc),error_type=type(exc).__name__)
                if (OUT/'plan.json').exists():report('failed',error=str(exc))
                raise


if __name__=='__main__':main()
