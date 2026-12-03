"""Bounded alignment-only retry using frozen source records and one existing service.

No ASR/SED rerun, no model startup, no historical result changes. Preparation is
offline; --run bypasses failure caches and keeps raw HTTP output for diagnosis.
"""
import argparse
import ast
import base64
import collections
import hashlib
import io
import json
import math
from numbers import Real
from pathlib import Path
import time
import wave

ROOT=Path('/data/lsr/dataflow')
SELECTION=ROOT/'evidence/capacity/production_1000h/composition/coverage_delivery'
OUT=SELECTION/'alignment_retry'
VALIDATOR=ROOT/'DataFlow/dataflow/operators/core_speech/generate/speech_forced_alignment_generator.py'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def prepare():
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'plan.json').exists(), 'Existing pilot: inspect instead of overwriting'
    records={}
    for line in (SELECTION/'source_annotation_mapping.jsonl').open():
        r=json.loads(line)
        records[r['record_path']]=r
    failed_units={(r['dataset'],r['unit']) for r in map(json.loads,(SELECTION/'source_annotation_audit_issues.jsonl').open())}
    candidates=[];controls={};not_run=collections.Counter()
    for path,m in records.items():
        if (m['dataset'],m['unit']) not in failed_units:continue
        r=json.loads(Path(path).read_text())
        assert sha(path)==m['record_sha256']
        sed=r.get('annotations',{}).get('sed',{}).get('status')
        assert sed=='valid' or (m['dataset']=='Emilia' and sed=='not_run'), (m['dataset'],sed)
        for field,side,textkey,alignkey in [('segments','asr','transcript','asr_alignment'),('references','reference','text','reference_alignment')]:
            for x in r.get(field,[]):
                status=(x.get(alignkey) or {}).get('status')
                if status not in ['valid','invalid_alignment']:
                    not_run[(side,status)]+=1;continue
                seconds=(x['end_sample']-x['start_sample'])/16000
                if status=='valid' and (r['language'] in controls or side!='asr' or not .5<=seconds<=10):continue
                item=dict(dataset=m['dataset'],unit=m['unit'],record_path=path,record_sha256=m['record_sha256'],
                    side=side,item_id=x['id'],text=x[textkey],language=r['language'],duration_seconds=seconds,
                    start_sample=x['start_sample'],end_sample=x['end_sample'],
                    audio_path=x['audio_path'],normalized_path=r['normalized_audio']['path'],normalized_sha256=r['normalized_audio']['sha256'],
                    sed_status=sed,original_status=status)
                if status=='invalid_alignment':candidates.append(item)
                else:controls[r['language']]=item
    assert collections.Counter(x['side'] for x in candidates)=={'asr':807,'reference':3415}
    groups=collections.defaultdict(list)
    for x in candidates:groups[(x['dataset'],x['side'])].append(x)
    pilot=[]
    for key,g in sorted(groups.items()):
        eligible=sorted((x for x in g if .1<=x['duration_seconds']<=30),key=lambda x:x['duration_seconds'])
        if eligible:pilot.append(dict(eligible[len(eligible)//2],role='failed_pilot'))
    markers={(x['record_path'],x['side'],x['item_id']) for x in pilot}
    for low,high in [(0.1,0.5),(.5,2),(2,10),(10,30)]:
        extra=sorted((x for x in candidates if low<=x['duration_seconds']<high),key=lambda x:(x['dataset'],x['unit'],x['item_id']))
        for x in extra:
            marker=(x['record_path'],x['side'],x['item_id'])
            if marker not in markers:
                pilot.append(dict(x,role='failed_pilot'));markers.add(marker);break
        if len(pilot)>=24:break
    pilot=pilot[:24]
    pilot=[dict(x,role='known_valid_control') for _,x in sorted(controls.items())]+pilot
    for name,rs in [('candidates.jsonl',candidates),('pilot.jsonl',pilot)]:
        with (OUT/name).open('w') as f:
            for x in rs:f.write(json.dumps(x,ensure_ascii=False)+'\n')
    save('plan.json',dict(selection_sha256=sha(SELECTION/'selected_units.csv'),candidates=len(candidates),pilot=len(pilot),
        failed_pilot=sum(x['role']=='failed_pilot' for x in pilot),controls=len(controls),
        validator_sha256=sha(VALIDATOR),deadline_seconds=180,endpoint='http://127.0.0.1:9210/v1/align',
        purpose='Test unchanged-input retries without reading failed cache; no automatic application',
        not_run_counts_in_affected_units={str(k):v for k,v in not_run.items()},
        no_new_models=True,no_asr_rerun=True,no_sed_rerun=True,source_members_unchanged=True))
    print(json.dumps(dict(candidates=len(candidates),pilot=len(pilot),controls=len(controls))))


def run():
    import requests
    plan=json.loads((OUT/'plan.json').read_text())
    assert sha(SELECTION/'selected_units.csv')==plan['selection_sha256']
    assert sha(VALIDATOR)==plan['validator_sha256']
    assert not (OUT/'results.jsonl').exists(), 'Do not repeat GPU work accidentally'
    tree=ast.parse(VALIDATOR.read_text())
    fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_validate_alignment')
    fn.decorator_list=[]
    scope={'math':math,'Real':Real}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(VALIDATOR),'exec'),scope)
    validate=scope['_validate_alignment']
    samples=list(map(json.loads,(OUT/'pilot.jsonl').open()))
    # Preflight hashes and exact crop PCM before submitting any inference request.
    checked=set();payloads=[]
    for x in samples:
        if x['normalized_path'] not in checked:
            assert sha(x['normalized_path'])==x['normalized_sha256'];checked.add(x['normalized_path'])
        assert sha(x['record_path'])==x['record_sha256']
        audio=Path(x['audio_path']).read_bytes()
        with wave.open(io.BytesIO(audio),'rb') as f:
            assert (f.getframerate(),f.getnchannels(),f.getsampwidth())==(16000,1,2)
            frames=f.getnframes();pcm=f.readframes(frames)
        with wave.open(x['normalized_path'],'rb') as f:
            f.setpos(x['start_sample']);parent_pcm=f.readframes(x['end_sample']-x['start_sample'])
        assert pcm==parent_pcm and frames==x['end_sample']-x['start_sample']
        payloads.append(dict(audio='data:audio/wav;base64,'+base64.b64encode(audio).decode(),text=x['text'],language={'zh':'Chinese','en':'English'}[x['language']]))
    s=requests.Session();s.trust_env=False
    health=s.get(plan['endpoint'].replace('/v1/align','/health'),timeout=(2,3));health.raise_for_status()
    save('service_health.json',health.json())
    start=time.monotonic();results=[]
    with (OUT/'results.jsonl').open('w') as f:
        for x,payload in zip(samples,payloads):
            remaining=plan['deadline_seconds']-(time.monotonic()-start)
            if remaining<3:break
            row=dict(x,audio_sha256=sha(x['audio_path']));t=time.monotonic()
            try:
                response=s.post(plan['endpoint'],json=payload,timeout=(2,min(20,remaining)),allow_redirects=False)
                row['http_status']=response.status_code
                try:raw=response.json()
                except ValueError:raw={'body':response.text[:2000]}
                row['raw_response']=raw
                if response.status_code!=200:raise ValueError('HTTP_'+str(response.status_code))
                raw_items=[dict(text=v['text'],start_seconds=v['start_time'],end_seconds=v['end_time']) for v in raw['items']]
                row['validated_items']=validate(raw_items,x['duration_seconds'],end_tolerance_seconds=.08)
                row['status']='valid'
            except Exception as e:
                row.update(status='failed',reason=f'{type(e).__name__}: {e}')
            row['seconds']=time.monotonic()-t;results.append(row)
            f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
            print(x['role'],x['dataset'],x['side'],row['status'],round(row['seconds'],3),flush=True)
            if x['role']=='known_valid_control' and row['status']!='valid':break
            if row.get('http_status') not in [200,400,422]:break
    summary=dict(attempted=len(results),failed_items_attempted=sum(x['role']=='failed_pilot' for x in results),
        recovered=sum(x['role']=='failed_pilot' and x['status']=='valid' for x in results),
        valid_controls=sum(x['role']=='known_valid_control' and x['status']=='valid' for x in results),
        request_wall_seconds=time.monotonic()-start,endpoint=plan['endpoint'],
        selection_unchanged=sha(SELECTION/'selected_units.csv')==plan['selection_sha256'],
        applied_to_historical_results=False,all_successful_results_preserved=True,
        errors=dict(collections.Counter(x.get('reason') for x in results if x['status']!='valid')))
    save('summary.json',summary);print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    if a.run:run()
