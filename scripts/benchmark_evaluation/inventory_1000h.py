"""Read-only source inventory for >1000 raw input hours; no inference/downloads."""
import collections
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path('/data/lsr/dataflow')
BASE=ROOT/'evidence/capacity'
REG=ROOT/'data_registry'
OUT=BASE/'production_1000h'


def main():
    OUT.mkdir(exist_ok=True)
    sources={}
    def register(p):
        p=Path(p)
        if str(p) not in sources:
            h=hashlib.sha256()
            with p.open('rb') as f:
                for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
            sources[str(p)]=h.hexdigest()
    def read(p):
        register(p);return json.loads(Path(p).read_text())
    def rows(p):
        register(p)
        with Path(p).open() as f:
            for i,l in enumerate(f,1):
                if l.strip():yield i,json.loads(l)
    def family(ds):
        if ds.startswith('librispeech'):return 'librispeech'
        if ds.startswith('kespeech'):return 'kespeech'
        if ds.startswith('alimeeting'):return 'alimeeting'
        return ds.removesuffix('_test').removesuffix('_official')
    bench_ids=set();bench_sessions=set();bench_hashes=set();bench_speakers=collections.defaultdict(set)
    for _,b in rows(BASE/'benchmark_composition/reproduction/recordings.jsonl'):
        ds=family(b['composition_dataset']);r=b['input_record']
        bench_ids.add((ds,r['recording_id']))
        if r.get('session_id'):bench_sessions.add((ds,r['session_id']))
        bench_hashes.add(b['audio_sha256_recorded'])
        for key in ['source_audio_sha256','audio_sha256','original_audio_sha256','normalized_source_sha256']:
            if r.get(key):bench_hashes.add(r[key])
        for sid in [r.get('speaker_id'),r.get('target_speaker')]+[q.get('speaker_id') for q in r.get('references',[])]:
            if sid and sid not in ['unknown','G00000000']:bench_speakers[ds].add(str(sid))
    sed_ids=set();sed_hashes=set()
    for name in ['five_benchmarks_sed','local_meeting_sed_validation']:
        p=BASE/name
        assert read(p/'status.json')['stage']=='complete'
        for j in read(p/'plan.json')['jobs']:
            assert read(p/'tracks'/j['id']/'verification.json')['status']=='passed'
            r=read(j['input']);ds=family(r['dataset'])
            sed_ids.add((ds,r.get('session_id',r['recording_id'])))
            for k in ['source_audio_sha256','normalized_source_sha256','original_audio_sha256']:
                if r.get(k):sed_hashes.add(r[k])
    assert read(BASE/'childmandarin_sed_validation/status.json')['stage']=='complete'
    for _,r in rows(BASE/'childmandarin_sed_validation/input.jsonl'):sed_ids.add(('childmandarin',r['recording_id']))
    duplex=read(BASE/'duplexconv_bulk_sed_recovery/summary.json')
    assert duplex['stage']=='complete' and read(BASE/'duplexconv_bulk_sed_recovery/verification.json')['status']=='passed'
    emilia=read(BASE/'emilia_zh_acquisition/status.json')
    old=read(BASE/'emilia_remaining_processing/summary.json')
    assert old['pending_clips']==0 and all(g['status']=='complete' for g in old['groups'].values())
    read(BASE/'emilia_b00001_processing/summary.json')
    summary={};excluded=[];seen=set();seen_hashes={}
    def resolved(path):
        p=Path(path)
        if p.exists():return str(p)
        if str(p).startswith('/data/user/lsr/'):
            q=Path(str(p).replace('/data/user/lsr/','/data/lsr/dataflow/',1))
            if q.exists():return str(q)
        return None
    def add(ds,scope,uid,seconds,paths,hashes=(),speakers=(),role='',test=False,
            lang='zh',scene='single',age='unknown',state='needs_sed_or_pipeline',source='',line=None):
        fam=family(ds);key=ds+'/'+scope
        s=summary.setdefault(key,dict(dataset=ds,scope=scope,language=lang,scene=scene,age=age,
             records=0,raw_seconds=0.,disposition_seconds=collections.defaultdict(float),
             disposition_count=collections.Counter(),available_by_processing_seconds=collections.defaultdict(float),
             speaker_overlap_available_seconds=0.,source_manifests=set()))
        s['source_manifests'].add(str(source));s['records']+=1;s['raw_seconds']+=seconds
        identity=(fam,uid)
        reason='available'
        if identity in seen:reason='duplicate_id'
        elif identity in bench_ids or identity in bench_sessions or set(hashes)&bench_hashes:reason='benchmark_excluded'
        elif any(t in role for t in ['sealed','holdout']):reason='existing_holdout_reserved'
        elif test:reason='other_test_reserved'
        elif not paths or any(not resolved(p) for p in paths):reason='missing_audio'
        elif any(h in seen_hashes for h in hashes if h):reason='duplicate_audio_hash'
        seen.add(identity)
        for h in hashes:
            if h:seen_hashes.setdefault(h,identity)
        s['disposition_seconds'][reason]+=seconds;s['disposition_count'][reason]+=1
        speaker_overlap=bool(set(map(str,speakers))&bench_speakers[fam])
        if reason=='available':
            if identity in sed_ids or set(hashes)&sed_hashes:state='sed_complete_evidence'
            s['available_by_processing_seconds'][state]+=seconds
            if speaker_overlap:s['speaker_overlap_available_seconds']+=seconds
        else:
            excluded.append(dict(dataset=ds,scope=scope,id=uid,seconds=seconds,reason=reason,manifest=str(source),line=line))
    specs=[('aishell1','candidates_20261101','manifest.jsonl','zh','single','unknown'),
           ('librispeech','candidates_20261101','manifest.jsonl','en','single','unknown'),
           ('childmandarin','candidates_20261029','candidate_manifest.jsonl','zh','single','child'),
           ('seniortalk','candidates_20261029','acquired_manifest.jsonl','zh','dialogue','senior'),
           ('magicdata_ramc','candidates','manifest.jsonl','zh','dialogue','unknown'),
           ('aishell4','candidates','manifest.jsonl','zh','meeting','unknown'),
           ('alimeeting','candidates','manifest.jsonl','zh','meeting','unknown'),
           ('ami','candidates','manifest.jsonl','en','meeting','unknown'),
           ('icsi','candidates','manifest.jsonl','en','meeting','unknown'),
           ('japanese_duplex','candidates_20261029','manifest.jsonl','ja','dialogue','unknown'),
           ('zeroth','candidates','manifest.jsonl','ko','single','unknown'),
           ('mls_french','candidates','manifest.jsonl','fr','single','unknown'),
           ('summ_re','candidates','manifest.jsonl','fr','meeting','unknown')]
    unparsed=[]
    for ds,sub,name,lang,scene,age in specs:
        p=REG/ds/sub/name
        if not p.exists():unparsed.append(str(p));continue
        for line,r in rows(p):
            uid=r.get('sample_id',r.get('meeting_id',r.get('session_id')))
            if ds=='seniortalk':uid=r['filename'].removesuffix('.wav')
            paths=[];hs=[]
            if ds=='alimeeting':
                tracks=r['near']+r['far'];paths=[x['local_path'] for x in tracks];hs=[x['sha256'] for x in tracks]
            elif 'audio_files' in r and isinstance(r['audio_files'],list):
                paths=[x['path'] for x in r['audio_files']];hs=[x.get('audio_sha256','') for x in r['audio_files']]
            else:
                path=r.get('audio_path',r.get('native_audio_path'))
                if path:paths=[path]
                hs=[r[k] for k in ['audio_sha256','source_audio_sha256'] if r.get(k)]
            if uid is None or 'duration_seconds' not in r:
                unparsed.append(str(p)+':'+str(line));continue
            add(ds,'local_train_candidates',str(uid),r['duration_seconds'],paths,hs,
                r.get('speaker_ids',[r.get('speaker_id','')]),r.get('collection_role',r.get('pool','')),
                lang=lang,scene=scene,age=age,source=p,line=line)
    # GLOBE acquisition excludes the reused 50 pilot rows; account separately from summary.
    p=REG/'globe/candidates_20261028/downloaded_audio.jsonl'
    for line,r in rows(p):
        add('globe','new_candidates',r['sample_id'],r['duration_seconds'],[r['audio_path']],[r['audio_sha256']],
            [r['client_id']],r['collection_role'],lang='en',age='senior' if r['stratum']=='senior' else 'unknown',source=p,line=line)
    p=REG/'globe/candidates_20261028/acquisition_summary.json';g=read(p)
    # Preserve mixed-age stratum subtotals separately, rather than assign whole GLOBE age.
    globe_strata={k:dict(total_hours=v['native_seconds']/3600,pilot_hours=v['user_confirmed_seconds']/3600) for k,v in g['by_stratum'].items()}
    p=REG/'otospeech/pilot/session_manifest.json'
    for r in read(p):add('otospeech','pilot',r['session_id'],r['duration_seconds'],[r['audio_path']],speakers=r['speaker_ids'],lang='en',scene='dialogue',state='not_processed',source=p)
    p=BASE/'duplexconv_bulk/manifest.jsonl'
    for line,r in rows(p):add('duplexconv','bulk',r['sample_id'],r['duration_seconds'],[r['audio_path']],[r['audio_sha256']],lang='source_language_audit_pending',scene='dialogue_candidate',state='sed_complete_evidence',source=p,line=line)
    p=BASE/'emilia_zh_acquisition/manifest.jsonl'
    for line,r in rows(p):add('emilia','zh',r['sample_id'],r['duration_seconds'],[r['audio_path']],[r['audio_sha256']],lang='zh',scene='single_candidate',state='historical_no_sed_complete',source=p,line=line)
    p=BASE/'wenetspeech_unlabel_pilot/manifest.jsonl'
    for line,r in rows(p):add('wenetspeech','full_pilot_sources',r['aid'],r['source_duration_seconds'],[r['audio_path']],lang='zh_source_label',scene='unknown',state='not_processed',source=p,line=line)
    # Full formal test partitions are inventoried but reserved, beyond the minimum benchmark exclusion.
    official=[('aishell1','official_benchmarks/aishell1_test/input.jsonl','zh','single','unknown'),
        ('librispeech','official_benchmarks/librispeech_test/test-clean/input.jsonl','en','single','unknown'),
        ('librispeech','official_benchmarks/librispeech_test/test-other/input.jsonl','en','single','unknown'),
        ('childmandarin','official_benchmarks/childmandarin_test/input.jsonl','zh','single','child'),
        ('kespeech','kespeech_mirror_test/evaluation/input.jsonl','zh','single','unknown'),
        ('seniortalk','official_benchmarks/seniortalk_test/manifest.jsonl','zh','dialogue','senior')]
    for ds,rel,lang,scene,age in official:
        p=BASE/rel
        for line,r in rows(p):
            seconds=r.get('duration_seconds',r.get('source_duration_seconds'))
            if seconds is None and 'frames' in r:seconds=r['frames']/r.get('sample_rate',16000)
            if seconds is None:
                import wave
                with wave.open(r['audio_path']) as f:seconds=f.getnframes()/f.getframerate()
            add(ds,'formal_test_reserve',r['recording_id'],seconds,[r['audio_path']],
                [r.get('source_audio_sha256',r.get('audio_sha256',''))],r.get('speaker_ids',[r.get('speaker_id','')]),
                test=True,lang=lang,scene=scene,age=age,state='sed_complete_evidence',source=p,line=line)
    groups=collections.defaultdict(list)
    for p in (BASE/'official_benchmarks/ami_test/acquired').glob('*.json'):
        r=read(p);groups[r['session_id']].append(r)
    for sid,rs in groups.items():add('ami','formal_test_reserve',sid,max(r['duration_seconds'] for r in rs),[r['audio_path'] for r in rs],[r['audio_sha256'] for r in rs],test=True,lang='en',scene='meeting',state='sed_complete_evidence',source=BASE/'official_benchmarks/ami_test/evaluation/plan.json')
    for p in (ROOT/'evidence/translation/qwen25_local_test/inputs').glob('*.jsonl'):
        for line,r in rows(p):add('covost2','translation_test_reserve',r['sample_id'],r['duration_seconds'],[r['speech']['audio_path']],[r['source_audio_sha256']],[r['speaker_id']],test=True,lang=r['direction'].split('-')[0],state='translation_test_evidence',source=p,line=line)
    for s in summary.values():
        s['source_manifests']=sorted(s['source_manifests'])
        assert abs(sum(s['disposition_seconds'].values())-s['raw_seconds'])<1e-4
    policy=dict(required_processed_raw_hours_strictly_greater_than=1000,
        counting='Distinct original input duration; SED-skipped time is retained in input processing hours. Meetings counted once on shared timeline; track-input hours separate. Retries/cache reuse not additive.',
        benchmark_exclusion='Dataset+recording ID, whole session including alternative near/far tracks, and recorded audio file hashes.',
        additional_reserve='Existing sealed holdouts and all other downloaded formal test audio provisionally reserved; not a user-mandated exclusion beyond benchmark.',
        limitations='Metadata/manifest audit and audio path existence; no fresh full audio decode/hash or cross-corpus acoustic near-duplicate search. Speaker overlaps are diagnostics, not silently treated as fully isolated. Mixed-age and uncertain scene/language not forced into quotas.',
        preferred_plan_hours=1020,proposed_ratios=dict(zh=.75,en=.25,single=.67,dialogue=.20,meeting=.13,child=.05,senior=.05))
    data=dict(policy=policy,sources=summary,globe_strata=globe_strata,unparsed_sources=unparsed,source_sha256=sources)
    (OUT/'inventory.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    with (OUT/'exclusions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['dataset','scope','id','seconds','reason','manifest','line']);w.writeheader();w.writerows(excluded)
    with (OUT/'inventory.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['dataset','scope','language','scene','raw_hours','benchmark_excluded_hours','holdout_hours','other_test_hours','available_hours','sed_evidence_hours','missing_hours']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for s in summary.values():
            d=s['disposition_seconds'];w.writerow(dict(dataset=s['dataset'],scope=s['scope'],language=s['language'],scene=s['scene'],raw_hours=s['raw_seconds']/3600,benchmark_excluded_hours=d.get('benchmark_excluded',0)/3600,holdout_hours=d.get('existing_holdout_reserved',0)/3600,other_test_hours=d.get('other_test_reserved',0)/3600,available_hours=d.get('available',0)/3600,sed_evidence_hours=s['available_by_processing_seconds'].get('sed_complete_evidence',0)/3600,missing_hours=d.get('missing_audio',0)/3600))
    print('Unparsed',unparsed)
    for key,s in summary.items():print(key, 'raw',round(s['raw_seconds']/3600,4),'available',round(s['disposition_seconds'].get('available',0)/3600,4),'sed',round(s['available_by_processing_seconds'].get('sed_complete_evidence',0)/3600,4),'missing',s['disposition_count'].get('missing_audio',0),'speaker_overlap_h',round(s['speaker_overlap_available_seconds']/3600,4))


if __name__=='__main__':main()
