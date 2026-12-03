"""Isolated train production controllers using existing mandatory-SED pipeline."""
import argparse
from contextlib import ExitStack
import collections
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from run_official_aishell1 import ROOT, ENV, now, save, freeze
import run_local_meeting_sed as common
from dataflow.utils.speech.benchmark import file_hash, digest, prepare_references
from dataflow.utils.speech.error_rates import normalize_text, character_tokens
sys.path.insert(0,str(ROOT/'scripts/candidate_processing'))
from english_meeting_inputs import NS,HREF,ami_parts

BASE=ROOT/'evidence/capacity/production_1000h'
PYTHON='/data/lsr/envs/dataflow/bin/python'
MIN_FREE=500*1024**3
read,lines=common.read,common.lines

class Pipeline(common.SpeechProcessingPipeline):

    def __init__(self, *args, **kwargs):
        kwargs["enable_short_audio_transport"] = True
        super().__init__(*args, **kwargs)
    pass

def space():
    free=shutil.disk_usage(ROOT).free
    if free<MIN_FREE:raise RuntimeError('Paused: free disk below 500 GiB')
    return free

def write_rows(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    if path.exists():assert path.read_text()==content,path
    else:path.write_text(content)

def prepare(kind,out):
    if (out/'plan.json').exists():
        plan=read(out/'plan.json')
        for p,h in plan['protected'].items():assert file_hash(p)==h,p
        return plan
    save(out/'status.json',dict(stage='preparing',updated_at=now(),pid=os.getpid(),free_bytes=space()))
    protected={};jobs=[];notes=[];blocked=[]
    def protect(p,h=None):
        v=file_hash(p)
        if h is not None:assert v==h,str(p)
        protected[str(p)]=v
    previous=read(BASE/'seniortalk_processing/plan.json')
    for p,h in previous['protected'].items():
        if '/models/' in p:protect(p,h)
    paths=[Path(__file__),Path(common.__file__),Path(__file__).with_name('run_official_aishell1.py'),
           ROOT/'scripts/candidate_processing/english_meeting_inputs.py']
    paths+=list((ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines').glob('core_speech*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/operators/core_speech').rglob('*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/serving').glob('*asr*.py'))
    paths += [ROOT/'DataFlow/dataflow/serving'/n for n in ['qwen_forced_aligner_serving.py','atst_sed_serving.py']]
    for p in paths:protect(p)
    active=read('/data/lsr/local_services/active_asr_lanes.json')['lanes']
    ports=[9202,9302,9402,9502] if kind=='ami' else [9602,9702,9802,9902]
    lanes=[next(r for r in active if r['asr_url'].split(':')[-1].split('/')[0]==str(p)) for p in ports]
    assert all(x['gpu'] in [6,7] and x.get('sed_url') for x in lanes)
    if kind=='childmandarin':
        acq=BASE/'age_train_acquisition';manifest=acq/'childmandarin/manifest.jsonl'
        summary=read(acq/'childmandarin/summary.json');protect(manifest,summary['manifest_sha256'])
        protect(acq/'plan.json');aplan=read(acq/'plan.json');ex=aplan['exclusions']['childmandarin']
        indexpath=aplan['childmandarin']['index_path'];protect(indexpath)
        with gzip.open(indexpath,'rt') as f:source_index={r['sample_id']:r for r in map(json.loads,f)}
        rows=[]
        for r in lines(manifest):
            assert r['official_split']=='train' and r['full_decode_verified']
            assert r['recording_id'] not in ex['ids'] and r['speaker_id'] not in ex['speakers']
            assert r['audio_sha256'] not in ex['audio_hashes']
            protect(r['audio_path'],r['audio_sha256']);protect(r['annotation_path'])
            # Export was reserialized; original archive-byte hash belongs to the pinned index.
            ix=source_index[r['recording_id']]
            assert ix['annotation_sha256']==r['source_annotation_sha256']
            assert read(r['annotation_path'])==ix['annotation'] and r['text']==ix['annotation']['text']
            rows.append(dict(r,dataset=kind,split='development',collection_role='production_candidate',
                strategy='provided_segments',source_audio_sha256=r['audio_sha256']))
        assert len(rows)==summary['recordings'] and len({r['pcm_sha256'] for r in rows})==len(rows)
        for i,start in enumerate(range(0,len(rows),100)):
            batch=rows[start:start+100];p=out/'inputs'/f'{i:04d}.jsonl';write_rows(p,batch);protect(p)
            jobs.append(dict(id=f'{i:04d}',input=str(p),records=len(batch),seconds=sum(r['duration_seconds'] for r in batch)))
        hours=sum(j['seconds'] for j in jobs)/3600
        meetings={};scope_hours=hours
    else:
        acq=BASE/'english_acquisition';manifest=acq/'ami/manifest.jsonl';protect(manifest)
        protect(acq/'exclusions.json');ex=read(acq/'exclusions.json');meetings={};scope_hours=0
        for m in sorted(lines(manifest),key=lambda x:x['duration_seconds']):
            sid=m['meeting_id'];assert m['source_split']=='train'
            assert sid not in ex['ami_excluded_sessions'] and not set(m['speaker_ids'])&set(ex['ami_excluded_speakers'])
            meetings[sid]=dict(seconds=m['duration_seconds'],tracks=[t['id'] for t in m['audio_files']])
            for ann in m['annotations']:protect(ann['path'],ann['sha256'])
            owners={x['channel']:x for x in m['speaker_metadata']}
            for t in m['audio_files']:
                protect(t['path'],t['audio_sha256']);assert t['audio_sha256'] not in ex['benchmark_audio_hashes']
                agent=owners[t['channel']]['nxt_agent'];up=acq/'ami/upstream'
                wn=f'{sid}.{agent}.words.xml'
                units=list(ET.parse(up/'words'/wn).getroot());segs=list(ET.parse(up/'segments'/f'{sid}.{agent}.segments.xml').getroot())
                if any(float(seg.get('transcriber_end'))>t['duration_seconds']+.100001 or float(seg.get('transcriber_end'))<=float(seg.get('transcriber_start')) for seg in segs):
                    blocked.append(dict(track=t['id'],reason='source_annotation_invalid_time_or_outside_audio',audio_seconds=t['duration_seconds'],annotation_end=max(float(seg.get('transcriber_end')) for seg in segs),words_path=str(up/'words'/wn),segments_path=str(up/'segments'/f'{sid}.{agent}.segments.xml')))
                    continue
                ids={u.get(NS+'id'):i for i,u in enumerate(units)};used=collections.Counter();refs=[]
                for index,seg in enumerate(segs):
                    selected=[]
                    for child in seg:
                        hit=HREF.fullmatch(child.get('href'));assert hit and hit[1]==wn
                        a,b=ids[hit[2]],ids[hit[3] or hit[2]];assert b>=a
                        for i in range(a,b+1):used[i]+=1;selected.append(units[i])
                    a,b=float(seg.get('transcriber_start')),float(seg.get('transcriber_end'))
                    assert selected and 0<=a<b
                    if b-a>30 and not any(u.tag=='w' and u.get('punc')!='true' for u in selected):
                        parts=[(a,b,0,len(selected))]
                        notes.append(dict(track=t['id'],kind='long_nonlexical_segment',start=a,end=b,action='Keep source scope; pipeline pause cuts apply'))
                    else:parts=ami_parts(selected,a,b)
                    for part,(a,b,i,j) in enumerate(parts):
                        original_b=b
                        if b>t['duration_seconds']:
                            assert b-t['duration_seconds']<=.100001
                            b=t['duration_seconds'];notes.append(dict(track=t['id'],original_end=original_b,end=b))
                        assert a<b
                        refs.append(dict(id=f'{agent}_{index:05d}_{part:03d}',start_seconds=a,end_seconds=b,
                            speaker_id=t['speaker_id'],text=' '.join(''.join(u.itertext()).strip() for u in selected[i:j] if u.tag=='w').strip(),
                            source_unit_ids=[u.get(NS+'id') for u in selected[i:j]]))
                assert all(n==1 for n in used.values())
                missing=[u for i,u in enumerate(units) if i not in used]
                if missing:
                    notes.append(dict(track=t['id'],kind='unlinked_units',units=[dict(tag=u.tag,attributes=u.attrib,text=u.text) for u in missing]))
                    # Nonzero timed lexical omissions need inspection before processing.
                    assert all(u.tag!='w' or float(u.get('starttime','0'))==float(u.get('endtime','0'))==0 for u in missing)
                record=dict(dataset='ami',recording_id=t['id'],session_id=sid,language='en',split='development',official_split='train',
                    collection_role='production_candidate',strategy='target_speaker_scope',target_speaker=t['speaker_id'],
                    audio_path=t['path'],source_audio_sha256=t['audio_sha256'],frames=t['frames'],references=refs)
                _,_,regions=prepare_references(record,t['frames']);seconds=sum(b-a for a,b in regions)/16000;scope_hours+=seconds/3600
                p=out/'inputs'/(t['id']+'.jsonl');write_rows(p,[record]);protect(p)
                jobs.append(dict(id=t['id'],input=str(p),records=1,seconds=t['duration_seconds'],scope_seconds=seconds,session_id=sid))
        hours=sum(m['seconds'] for m in meetings.values())/3600
        assert len(jobs)+len(blocked)==341 and len(meetings)==85
    save(out/'source_notes.json',notes);save(out/'source_issues.json',blocked)
    plan=dict(version='production-ami-child-v1',kind=kind,created_at=now(),jobs=jobs,lanes=lanes,protected=protected,
        models=previous['models'],asr_revision=previous['asr_revision'],aligner_revision=previous['aligner_revision'],
        sed_revision=previous['sed_revision'],sed_required=True,diarization=False,original_input_hours=hours,
        target_scope_hours=scope_hours,meetings=meetings,source_blocked_tracks=blocked,minimum_free_bytes=MIN_FREE,
        policy=previous['policy'],benchmark=False,automatic_quality_acceptance=False,
        scope='All eligible downloaded train; existing child subset reprocessed in isolated batch, never added twice to capacity')
    freeze(out/'plan.json',plan);return plan

def completed(out,job):
    folder=out/'jobs'/job['id'];f=folder/'verification.json'
    if not f.exists():return None
    v=read(f)
    assert v['plan_sha256']==file_hash(out/'plan.json') and v['input_sha256']==file_hash(job['input'])
    assert v['summary_sha256']==file_hash(folder/'summary.json')
    return v

def worker(kind,out,index,lane):
    from rapidfuzz.distance import Levenshtein
    plan=read(out/'plan.json');job=plan['jobs'][index];cfg=plan['lanes'][lane];space()
    if completed(out,job):return
    folder=out/'jobs'/job['id'];lang='en' if kind=='ami' else 'zh'
    with ExitStack() as stack:
        clients=[common.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language=lang,read_timeout=300),
            common.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language=lang,repetition_penalty=1.1,read_timeout=300),
            common.QwenForcedAlignerServing(cfg['aligner_url'],read_timeout=300),common.ATSTSEDServing(cfg['sed_url'],read_timeout=300)]
        for c in clients:c.session.trust_env=False;stack.callback(c.cleanup)
        p=Pipeline(clients[0],clients[2],job['input'],str(folder),plan['asr_revision'],plan['aligner_revision'],
            retry_serving=clients[1],sed_serving=clients[3],sed_revision=plan['sed_revision'])
        assert p.sed is not None and p.diarization is None
        p.forward()
    total={};hashes={};coverage=read(folder/'summary.json')['coverage']
    tokenizer=None
    if lang=='zh':
        import jieba
        tokenizer=jieba.Tokenizer();tokenizer.tmp_dir=str(folder);tokenizer.initialize()
    for src in lines(job['input']):
        f=folder/'recordings'/(digest([src['dataset'],src['recording_id']])+'.json');r=read(f);hashes[str(f)]=file_hash(f)
        assert r['annotations']['sed']['status']=='valid'
        assert r['source_sha256']==src['source_audio_sha256']==file_hash(src['audio_path'])
        assert r['annotations']['diarization']['status']=='not_run'
        assert sum(b-a for a,b in r['scopes'])==sum(s['end_sample']-s['start_sample'] for s in r['segments']+r['skipped_intervals'])
        segs={s['id']:s for s in r['segments']}
        if kind=='ami':
            refs={x['id']:x for x in src['references']}
            assert sorted(i for b in r['blocks'] for i in b['reference_ids'])==sorted(refs)
            assert sorted(i for b in r['blocks'] for i in b['segment_ids'])==sorted(segs)
        else:assert len(r['blocks'])==len(r['references'])==1
        for b in r['blocks']:
            ref=' '.join(refs[i]['text'] for i in b['reference_ids']) if kind=='ami' else src['text']
            assert b['text']==ref
            for version,field,scores in [('selected','transcript','scores'),('default','default_transcript','default_scores')]:
                assert b[field]==' '.join(segs[i][field] for i in b['segment_ids'])
                for mode,rules in [('basic',False),('normalized',True)]:
                    a,z=[normalize_text(x,language=lang,normalize_numbers=rules,normalize_glyphs=rules) for x in [ref,b[field]]]
                    words=lambda x:x.split() if lang=='en' else [w for w in tokenizer.cut(''.join(x.split()),HMM=False) if w.strip()]
                    for metric,x,y in [('cer',character_tokens(a),character_tokens(z)),('wer',words(a),words(z))]:
                        c=b[scores][mode][metric]
                        assert c['errors']==Levenshtein.distance(x,y) and c['reference_units']==len(x)
                        common.add(total,{f'{version}/{mode}/{metric}':c})
    summary=read(folder/'summary.json');key=f'{kind}/{lang}/'+('target_speaker_scope' if kind=='ami' else 'provided_segments')+'/development'
    assert total==summary['full_scope_diagnostic_groups'][key]['metrics']
    save(folder/'verification.json',dict(status='passed',metrics=total,coverage=coverage,result_hashes=hashes,
        plan_sha256=file_hash(out/'plan.json'),input_sha256=file_hash(job['input']),summary_sha256=file_hash(folder/'summary.json')))

def report(out,plan,stage,running,failed):
    done=[];metrics={}
    for job in plan['jobs']:
        v=completed(out,job)
        if v:done.append(job);common.add(metrics,v['metrics'])
    ids={j['id'] for j in done};meetings=[m for m in plan['meetings'].values() if set(m['tracks'])<=ids]
    hours=(sum(m['seconds'] for m in meetings) if plan['kind']=='ami' else sum(j['seconds'] for j in done))/3600
    state=dict(stage=stage,updated_at=now(),pid=os.getpid(),completed_jobs=len(done),total_jobs=len(plan['jobs']),
        completed_records=sum(j['records'] for j in done),completed_input_hours=hours,total_input_hours=plan['original_input_hours'],
        completed_meetings=len(meetings),active=running,failed=failed,free_bytes=shutil.disk_usage(ROOT).free,
        sed_required=True,diarization=False,benchmark=False,source_blocked_tracks=plan.get('source_blocked_tracks',[]))
    save(out/'status.json',state);save(out/'summary.json',dict(state,metrics=metrics))
    links=''.join(f'<li><a href="jobs/{j["id"]}/review.html">{j["id"]}</a></li>' for j in done)
    (out/'review.html').write_text(f'<!doctype html><meta charset="utf-8"><h1>{plan["kind"]} train</h1><p>{stage}: {len(done)}/{len(plan["jobs"])} jobs; {hours:.3f}/{plan["original_input_hours"]:.3f} h</p><a href="summary.json">Summary</a><ul>{links}</ul>')

def run(kind,out):
    import requests,psutil
    plan=prepare(kind,out);running={};failed=[];queue=[i for i,j in enumerate(plan['jobs']) if not completed(out,j)]
    with requests.Session() as s:
        s.trust_env=False
        for cfg in plan['lanes']:
            for k in ['asr_url','aligner_url','sed_url']:s.get(cfg[k].split('/v1/')[0]+'/health',timeout=15).raise_for_status()
            r=s.get(cfg['asr_url'].split('/v1/')[0]+'/v1/models',timeout=15);r.raise_for_status()
            assert plan['models']['asr']['model_path'] in [x['id'] for x in r.json()['data']]
    pilot=any(completed(out,j) for j in plan['jobs'])
    try:
        while queue or running:
            space()
            for lane in range(4 if pilot else 1):
                if queue and lane not in running:
                    i=queue.pop(0)
                    with (out/(plan['jobs'][i]['id']+'.log')).open('a') as log:
                        p=subprocess.Popen([PYTHON,'-B',__file__,kind,'--worker',str(i),'--lane',str(lane)],env=ENV,
                            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    running[lane]=(p,i)
            for lane,(p,i) in list(running.items()):
                if p.poll() is not None:
                    if p.returncode or not completed(out,plan['jobs'][i]):
                        failed.append(dict(job=plan['jobs'][i]['id'],returncode=p.returncode));raise RuntimeError('Worker failed; inspect job log')
                    pilot=True;del running[lane]
                else:
                    try:proc=psutil.Process(p.pid);rss=sum(c.memory_info().rss for c in [proc]+proc.children(recursive=True))
                    except psutil.NoSuchProcess:continue
                    if rss>8*1024**3:raise RuntimeError('Worker process tree above 8 GiB RSS')
            report(out,plan,'processing',[dict(lane=l,pid=p.pid,job=plan['jobs'][i]['id']) for l,(p,i) in running.items()],failed)
            if queue or running:time.sleep(10)
        for p,h in plan['protected'].items():assert file_hash(p)==h,p
        report(out,plan,'complete_with_source_issues' if plan.get('source_blocked_tracks') else 'complete',[],[]);save(out/'verification.json',dict(status='passed',jobs=len(plan['jobs']),plan_sha256=file_hash(out/'plan.json')))
    except Exception as exc:
        report(out,plan,'failed',[],failed+[dict(error=str(exc))]);raise
    finally:
        for p,_ in running.values():
            if p.poll() is None:p.terminate()
        for p,_ in running.values():
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('kind',choices=['ami','childmandarin']);parser.add_argument('--background',action='store_true')
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--worker',type=int);parser.add_argument('--lane',type=int);parser.add_argument('--lock-fd',type=int)
    a=parser.parse_args();out=BASE/(a.kind+'_processing');out.mkdir(parents=True,exist_ok=True)
    ENV.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    os.environ.update(ENV)
    if a.worker is not None:worker(a.kind,out,a.worker,a.lane);return
    lock=os.fdopen(a.lock_fd,'a') if a.lock_fd is not None else (out/'run.lock').open('a')
    with lock:
        if a.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.background:
            with (out/'controller.log').open('a') as log:
                p=subprocess.Popen([PYTHON,'-B',__file__,a.kind,'--lock-fd',str(lock.fileno())],env=ENV,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            save(out/'launcher.json',dict(pid=p.pid,started_at=now()));print(p.pid);return
        if a.prepare:prepare(a.kind,out);return
        try:run(a.kind,out)
        except Exception as exc:
            if not (out/'plan.json').exists():save(out/'status.json',dict(stage='preparation_failed',error=str(exc),updated_at=now()))
            raise

if __name__=='__main__':main()
