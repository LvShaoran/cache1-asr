"""Frozen Chinese train meeting inputs; mandatory SED and eight existing lanes."""
import argparse
import collections
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import run_production_ami_train as base
from run_official_aishell1 import ROOT, ENV, now, save, freeze
from dataflow.utils.speech.benchmark import file_hash, digest, prepare_references
from dataflow.utils.speech.error_rates import normalize_text, character_tokens
sys.path.insert(0, str(ROOT/'scripts/candidate_processing'))
from remaining_inputs import textgrid, lexical

common = base.common
read, lines = common.read, common.lines
BASE = base.BASE
OUT = BASE/'zh_meeting_processing'
ACQ = BASE/'zh_meeting_acquisition'
PYTHON = base.PYTHON
space, completed = base.space, base.completed


class Pipeline(common.SpeechProcessingPipeline):


    def __init__(self, *args, **kwargs):
        kwargs["enable_short_audio_transport"] = True
        super().__init__(*args, **kwargs)
    def _normalize(self, record):
        if record['source_channels'] == 1:
            return super()._normalize(record)
        # Preserve the established AISHELL-4 channel-0 policy, never average mics.
        import soundfile as sf
        assert record['source_channels'] == 8 and record['processing_channel'] == 0
        assert file_hash(record['audio_path']) == record['source_audio_sha256']
        target = self.out/'normalized'/(record['source_audio_sha256']+'_channel0.wav')
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.tmp.wav')
        frames = 0
        with sf.SoundFile(record['audio_path']) as src:
            assert src.samplerate == 16000 and src.channels == 8
            with sf.SoundFile(temporary, 'w', samplerate=16000, channels=1, subtype='PCM_16') as dst:
                for block in src.blocks(65536, dtype='int16', always_2d=True):
                    dst.write(block[:, 0]); frames += len(block)
        assert frames == record['frames']
        if target.exists():
            assert file_hash(target) == file_hash(temporary)
            temporary.unlink()
        else:
            temporary.replace(target)
        return dict(path=str(target), sha256=file_hash(target))


def prepare():
    if (OUT/'plan.json').exists():
        p = read(OUT/'plan.json')
        for path, sha in p['protected'].items():
            assert file_hash(path) == sha, path
        return p
    import soundfile as sf
    save(OUT/'status.json', dict(stage='preparing', updated_at=now(), pid=os.getpid(), free_bytes=space()))
    assert read(ACQ/'status.json')['stage'] == 'complete'
    ap = read(ACQ/'plan.json')
    av = read(ACQ/'verification.json')
    assert av['stage'] == 'passed' and av['plan_sha256'] == file_hash(ACQ/'plan.json')
    protected = {}
    def protect(path, expected=None):
        actual = file_hash(path)
        if expected is not None:
            assert actual == expected, str(path)
        protected[str(path)] = actual
        return actual
    for path, sha in ap['protected'].items():
        protect(path, sha)
    for path in [Path(__file__), Path(base.__file__), Path(common.__file__),
                 ROOT/'scripts/benchmark_evaluation/run_official_aishell1.py',
                 ROOT/'scripts/candidate_processing/remaining_inputs.py',
                 ACQ/'manifest.jsonl', ACQ/'plan.json', ACQ/'verification.json']:
        protect(path)
    old = read(BASE/'ami_processing/plan.json')
    for path, sha in old['protected'].items():
        if '/models/' in path or '/DataFlow/dataflow/' in path:
            protect(path, sha)
    registry = Path('/data/lsr/local_services/active_asr_lanes.json')
    protect(registry)
    lanes = sorted([r for r in read(registry)['lanes'] if r['gpu'] in [6, 7]], key=lambda x:x['asr_url'])
    assert len(lanes) == 8 and all(r.get('sed_url') for r in lanes)
    for kind in ['ami', 'childmandarin', 'seniortalk']:
        assert read(BASE/(kind+'_processing')/'status.json')['stage'] in ['complete', 'complete_with_source_issues']
    meetings = {}; jobs = []; notes = []; total_refs = 0; scope_hours = 0
    records = lines(ACQ/'manifest.jsonl'); assert len(records) == 226
    forbidden = {(r['dataset'],r['id']) for r in ap['excluded']}
    for m in records:
        ds, sid = m['dataset'], m['meeting_id']
        assert (ds,sid) not in forbidden and m['full_decode_verified']
        receipt = read(ACQ/'receipts'/(ds+'_'+sid+'.json'))
        assert receipt['plan_sha256'] == av['plan_sha256'] and receipt['record'] == m
        protect(ACQ/'receipts'/(ds+'_'+sid+'.json'))
        if ds == 'aishell4':
            assert m['official_split'].startswith('train_')
            assert sid.split('S')[0] not in ap['benchmark_aishell4_groups']
            tracks = [dict(path=m['audio_path'], sha256=m['audio_sha256'], frames=m['frames'],
                           channels=8, annotation=m['annotation_path'], annotation_sha256=m['annotation_sha256'])]
        else:
            assert ds == 'alimeeting' and m['official_split'] == 'Train'
            assert sid not in ap['benchmark_alimeeting_sessions']
            assert not set(m['speaker_ids']) & set(ap['reserved_alimeeting_speakers'])
            tracks = []
            for t in m['near']:
                ann = next(a for a in m['annotations'] if Path(a['path']).stem == Path(t['path']).stem)
                tracks.append(dict(path=t['local_path'], sha256=t['sha256'], frames=t['frames'], channels=t['channels'],
                                   speaker=t['speaker_id'], annotation=ann['local_path'], annotation_sha256=ann['sha256']))
        native_durations = []
        track_ids = []
        for t in tracks:
            assert t['sha256'] not in ap['benchmark_hashes']
            protect(t['path'], t['sha256']); protect(t['annotation'], t['annotation_sha256'])
            info = sf.info(t['path'])
            assert info.samplerate == 16000 and info.frames == t['frames'] and info.channels == t['channels']
            native_durations.append(info.duration)
            rid = ds+'_'+Path(t['path']).stem
            assert rid not in {j['id'] for j in jobs}; track_ids.append(rid)
            refs = []; blank = 0
            for a in textgrid(Path(t['annotation'])):
                original = a['reference_original']
                if not original.strip():
                    blank += 1; continue
                speaker = a['speaker_id']
                if ds == 'alimeeting':
                    match = re.search(r'SPK\d+', speaker)
                    speaker = match.group() if match else t['speaker']
                    assert speaker == t['speaker']
                start, end = a['start_seconds'], a['end_seconds']
                # Same bounded <=100ms source-tail policy as existing AMI/Ali processing.
                original_end = end
                if round(end*16000) > info.frames:
                    assert 0 < end-info.duration <= .100001, (rid, a)
                    end = info.duration
                    notes.append(dict(recording_id=rid, annotation_line=a['annotation_line'],
                                      original_start=start, original_end=original_end, end=end,
                                      clipped_seconds=original_end-end, source_text=original))
                assert 0 <= round(start*16000) < round(end*16000) <= info.frames, (rid,a)
                refs.append(dict(id=f'{speaker}_{a["annotation_index"]:06d}', speaker_id=speaker,
                                 start_seconds=start, end_seconds=end, source_end_seconds=original_end,
                                 text=lexical(original), source_text=original, source_tier=a['speaker_id'],
                                 annotation_line=a['annotation_line']))
            assert refs
            record = dict(dataset=ds if ds=='aishell4' else 'alimeeting_near', source_dataset=ds,
                          recording_id=rid, session_id=sid, language='zh', split='development',
                          official_split=m['official_split'], collection_role='production_candidate',
                          strategy='mixed_meeting_pauses' if ds=='aishell4' else 'target_speaker_scope',
                          audio_path=t['path'], source_audio_sha256=t['sha256'], frames=info.frames,
                          source_channels=info.channels, processing_channel=0, references=refs,
                          source_annotation_path=t['annotation'], source_annotation_sha256=t['annotation_sha256'],
                          empty_annotation_intervals=blank, reference_provenance='Original train TextGrid; lexical markers removed only in scoring text')
            if ds == 'alimeeting':
                record['target_speaker'] = t['speaker']
            _,_,regions = prepare_references(record, info.frames)
            seconds = sum(b-a for a,b in regions)/16000
            scope_hours += seconds/3600; total_refs += len(refs)
            path = OUT/'inputs'/(rid+'.jsonl'); base.write_rows(path,[record]); protect(path)
            jobs.append(dict(id=rid,input=str(path),records=1,seconds=info.duration,scope_seconds=seconds,
                             session_id=sid,dataset=ds,references=len(refs)))
        meetings[sid] = dict(dataset=ds, seconds=max(native_durations), tracks=track_ids)
        save(OUT/'status.json',dict(stage='preparing',updated_at=now(),pid=os.getpid(),
                                  prepared_meetings=len(meetings),total_meetings=len(records),prepared_jobs=len(jobs),free_bytes=space()))
    assert len(jobs) == 488 and len(meetings) == 226
    pilots = [min((j for j in jobs if j['dataset']==ds),key=lambda j:j['seconds']) for ds in ['aishell4','alimeeting']]
    pilot_ids = [j['id'] for j in pilots]
    jobs = pilots + sorted((j for j in jobs if j['id'] not in pilot_ids),key=lambda j:(j['seconds'],j['id']))
    save(OUT/'source_boundary_notes.json',notes)
    p = dict(version='production-zh-meetings-v1',kind='zh_meetings',created_at=now(),jobs=jobs,lanes=lanes,
             protected=protected,models=old['models'],asr_revision=old['asr_revision'],aligner_revision=old['aligner_revision'],
             sed_revision=old['sed_revision'],policy=old['policy'],sed_required=True,diarization=False,
             original_input_hours=sum(m['seconds'] for m in meetings.values())/3600,target_scope_hours=scope_hours,
             meetings=meetings,pilot_ids=pilot_ids,total_references=total_refs,minimum_free_bytes=base.MIN_FREE,
             benchmark=False,automatic_quality_acceptance=False,
             counting='One decoded native meeting timeline; complete only after every required track verifies',
             normalization='AISHELL4 channel0 only; AliMeeting each original mono headset; no mixing',
             source_boundary_policy='<=100ms source tail clipping recorded with original text/time; larger problems fail',
             repeated_source_policy='Existing eligible source files reused; isolated production results; do not double count old subsets')
    freeze(OUT/'plan.json',p)
    save(OUT/'preflight_verification.json',dict(status='passed',meetings=len(meetings),jobs=len(jobs),references=total_refs,
         source_boundary_notes=len(notes),plan_sha256=file_hash(OUT/'plan.json'),benchmark_hash_overlap=0,
         acquisition_exclusions_checked=True,aishell4_global_speaker_identity='unavailable; recording groups isolated'))
    return p


def worker(index, lane):
    from rapidfuzz.distance import Levenshtein
    import jieba
    plan=read(OUT/'plan.json');job=plan['jobs'][index];cfg=plan['lanes'][lane];space()
    if completed(OUT,job):return
    folder=OUT/'jobs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        clients=[common.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language='zh',read_timeout=300),
                 common.QwenASRServing(cfg['asr_url'],plan['models']['asr']['model_path'],language='zh',repetition_penalty=1.1,read_timeout=300),
                 common.QwenForcedAlignerServing(cfg['aligner_url'],read_timeout=300),common.ATSTSEDServing(cfg['sed_url'],read_timeout=300)]
        for client in clients:client.session.trust_env=False;stack.callback(client.cleanup)
        pipeline=Pipeline(clients[0],clients[2],job['input'],str(folder),plan['asr_revision'],plan['aligner_revision'],
                          retry_serving=clients[1],sed_serving=clients[3],sed_revision=plan['sed_revision'])
        assert pipeline.sed is not None and pipeline.diarization is None
        pipeline.forward()
    total={};hashes={};summary=read(folder/'summary.json')
    tokenizer=jieba.Tokenizer();tokenizer.tmp_dir=str(folder);tokenizer.initialize()
    for src in lines(job['input']):
        path=folder/'recordings'/(digest([src['dataset'],src['recording_id']])+'.json');result=read(path);hashes[str(path)]=file_hash(path)
        assert result['annotations']['sed']['status']=='valid'
        assert result['source_sha256']==src['source_audio_sha256']==file_hash(src['audio_path'])
        assert result['annotations']['diarization']['status']=='not_run'
        assert sum(b-a for a,b in result['scopes'])==sum(s['end_sample']-s['start_sample'] for s in result['segments']+result['skipped_intervals'])
        refs={r['id']:r for r in src['references']};segments={s['id']:s for s in result['segments']}
        assert sorted(i for b in result['blocks'] for i in b['reference_ids'])==sorted(refs)
        assert sorted(i for b in result['blocks'] for i in b['segment_ids'])==sorted(segments)
        for block in result['blocks']:
            ref=' '.join(refs[i]['text'] for i in block['reference_ids']);assert block['text']==ref
            for version,field,scores in [('selected','transcript','scores'),('default','default_transcript','default_scores')]:
                assert block[field]==' '.join(segments[i][field] for i in block['segment_ids'])
                for mode,rules in [('basic',False),('normalized',True)]:
                    a,z=[normalize_text(s,language='zh',normalize_numbers=rules,normalize_glyphs=rules) for s in [ref,block[field]]]
                    words=lambda s:[w for w in tokenizer.cut(''.join(s.split()),HMM=False) if w.strip()]
                    for metric,x,y in [('cer',character_tokens(a),character_tokens(z)),('wer',words(a),words(z))]:
                        counts=block[scores][mode][metric]
                        assert counts['errors']==Levenshtein.distance(x,y) and counts['reference_units']==len(x)
                        common.add(total,{f'{version}/{mode}/{metric}':counts})
        key=f'{src["dataset"]}/zh/{src["strategy"]}/development'
        assert total==summary['full_scope_diagnostic_groups'][key]['metrics']
    save(folder/'verification.json',dict(status='passed',metrics=total,coverage=summary['coverage'],result_hashes=hashes,
         plan_sha256=file_hash(OUT/'plan.json'),input_sha256=file_hash(job['input']),summary_sha256=file_hash(folder/'summary.json')))


def report(plan,stage,running,failed):
    done=[];metrics={}
    for job in plan['jobs']:
        v=completed(OUT,job)
        if v:done.append(job);common.add(metrics,v['metrics'])
    ids={j['id'] for j in done};meetings=[m for m in plan['meetings'].values() if set(m['tracks'])<=ids]
    by_dataset={}
    for ds in ['aishell4','alimeeting']:
        ms=[m for m in meetings if m['dataset']==ds]
        by_dataset[ds]=dict(completed_jobs=sum(j['dataset']==ds for j in done),completed_meetings=len(ms),completed_hours=sum(m['seconds'] for m in ms)/3600)
    state=dict(stage=stage,updated_at=now(),pid=os.getpid(),completed_jobs=len(done),total_jobs=len(plan['jobs']),
               completed_meetings=len(meetings),total_meetings=len(plan['meetings']),completed_input_hours=sum(m['seconds'] for m in meetings)/3600,
               total_input_hours=plan['original_input_hours'],by_dataset=by_dataset,active=running,failed=failed,
               free_bytes=space(),sed_required=True,diarization=False,benchmark=False,pilots_verified=set(plan['pilot_ids'])<=ids)
    save(OUT/'status.json',state);save(OUT/'summary.json',dict(state,metrics=metrics))
    links=''.join(f'<li><a href="jobs/{j["id"]}/review.html">{j["id"]}</a></li>' for j in done)
    (OUT/'review.html').write_text(f'<!doctype html><meta charset="utf-8"><h1>Chinese train meetings</h1><p>{stage}: {len(done)}/{len(plan["jobs"])} tracks</p><a href="summary.json">Summary</a><ul>{links}</ul>')
    return state


def run():
    import requests,psutil
    plan=prepare();running={};failed=[];queue=[i for i,j in enumerate(plan['jobs']) if not completed(OUT,j)]
    with requests.Session() as session:
        session.trust_env=False
        health=[]
        for cfg in plan['lanes']:
            for key in ['asr_url','aligner_url','sed_url']:
                r=session.get(cfg[key].split('/v1/')[0]+'/health',timeout=15);r.raise_for_status();health.append(dict(lane=cfg['lane_id'],service=key,status=r.status_code))
            r=session.get(cfg['asr_url'].split('/v1/')[0]+'/v1/models',timeout=15);r.raise_for_status()
            assert plan['models']['asr']['model_path'] in [x['id'] for x in r.json()['data']]
        save(OUT/'service_health.json',dict(checked_at=now(),endpoints=health))
    try:
        while queue or running:
            space()
            verified={j['id'] for j in plan['jobs'] if completed(OUT,j)}
            pilot=set(plan['pilot_ids'])<=verified
            for lane in range(8 if pilot else 1):
                if queue and lane not in running:
                    index=queue.pop(0)
                    with (OUT/(plan['jobs'][index]['id']+'.log')).open('a') as log:
                        p=subprocess.Popen([PYTHON,'-B',__file__,'--worker',str(index),'--lane',str(lane)],env=ENV,
                                           stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    running[lane]=(p,index)
            for lane,(p,index) in list(running.items()):
                if p.poll() is not None:
                    if p.returncode or not completed(OUT,plan['jobs'][index]):
                        failed.append(dict(job=plan['jobs'][index]['id'],returncode=p.returncode));raise RuntimeError('Worker failed; inspect job log')
                    del running[lane]
                else:
                    try:proc=psutil.Process(p.pid);rss=sum(c.memory_info().rss for c in [proc]+proc.children(recursive=True))
                    except psutil.NoSuchProcess:continue
                    if rss>8*1024**3:raise RuntimeError('Worker process tree above 8 GiB RSS')
            state=report(plan,'processing',[dict(lane=l,pid=p.pid,job=plan['jobs'][i]['id']) for l,(p,i) in running.items()],failed)
            if state['pilots_verified'] and not (OUT/'pilot_verification.json').exists():
                save(OUT/'pilot_verification.json',dict(status='passed',checked_at=now(),pilot_ids=plan['pilot_ids'],plan_sha256=file_hash(OUT/'plan.json')))
            if queue or running:time.sleep(10)
        for path,sha in plan['protected'].items():assert file_hash(path)==sha,path
        report(plan,'complete',[],[])
        save(OUT/'verification.json',dict(status='passed',jobs=len(plan['jobs']),meetings=len(plan['meetings']),plan_sha256=file_hash(OUT/'plan.json')))
    except Exception as exc:
        report(plan,'failed',[],failed+[dict(error=str(exc))]);raise
    finally:
        for p,_ in running.values():
            if p.poll() is None:
                import signal
                os.killpg(p.pid,signal.SIGTERM)
        for p,_ in running.values():
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(p.pid,signal.SIGKILL);p.wait()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--background',action='store_true');parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--worker',type=int);parser.add_argument('--lane',type=int);parser.add_argument('--lock-fd',type=int)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    ENV.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
    os.environ.update(ENV)
    if args.worker is not None:worker(args.worker,args.lane);return
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if args.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.background:
            with (OUT/'controller.log').open('a') as log:
                p=subprocess.Popen([PYTHON,'-B',__file__,'--lock-fd',str(lock.fileno())],env=ENV,stdin=subprocess.DEVNULL,
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json',dict(pid=p.pid,started_at=now()));print(p.pid);return
        try:
            if args.prepare:prepare()
            else:run()
        except Exception as exc:
            if not (OUT/'plan.json').exists():save(OUT/'status.json',dict(stage='preparation_failed',updated_at=now(),pid=os.getpid(),error=str(exc)))
            raise


if __name__=='__main__':main()
