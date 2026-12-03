"""Build isolated, offline two-stage reannotation; no inference or old writes."""
import base64
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import wave
from datetime import datetime
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
OLD=HERE.parent
ROOT=Path('/data/lsr/dataflow/evidence/capacity/asr_audio_evidence_feasibility')
OUT=ROOT/'reannotation_v2'
FROZEN=ROOT/'q0_annotation_pilot/runs/38f2197be41b3186ba02'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def encoded(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
def uri(b):return 'data:audio/wav;base64,'+base64.b64encode(b).decode()

def main():
    OUT.mkdir(exist_ok=True)
    protected=[ROOT/'human_annotation.html',ROOT/'idea1_annotations_1-120.json',ROOT/'annotation_candidates.jsonl',
        OLD/'build_page.py',OLD/'core.js',OLD/'app.js',OLD/'page.html']
    protected+=list(p for p in FROZEN.rglob('*') if p.is_file())
    hashes={str(p):sha(p) for p in protected}
    seed=json.loads((ROOT/'idea1_annotations_1-120.json').read_text())
    original={r['candidate_id']:r for r in [json.loads(l) for l in (ROOT/'annotation_candidates.jsonl').read_text().splitlines()]}
    frozen={r['candidate_id']:r for r in json.loads((FROZEN/'manifest.json').read_text())}
    assert len(seed['cases'])==len(seed['annotations'])==120
    assert Counter(a['status'] for a in seed['annotations'].values())=={'confirmed':114,'draft':6}
    cases=[]
    for i,c in enumerate(seed['cases']):
        o=original[c['candidate_id']];f=frozen[c['candidate_id']]
        for key in ('candidate_id','recording_id','reference','hypothesis','span','audio_path'):
            assert c[key]==o[key]
        for s in ('reference','hypothesis'):
            a,b=c['span'][s+'_char_range'];assert c[s][a:b]==c['span'][s+'_span']
        expected=('reference','hypothesis')[int(hashlib.sha256(('annotation-order-v1:'+c['candidate_id']).encode()).hexdigest()[-1],16)%2]
        assert c['a_side']==expected
        audio=Path(c['audio_path']).read_bytes();assert hashlib.sha256(audio).hexdigest()==c['audio_sha256']==f['audio_sha256']
        source=json.loads(Path(f['source_record_path']).read_text());assert source['annotations']['sed']['status']=='valid'
        w=f['diagnostic_window'];local={'available':False,'reason':w.get('reason','not available'),'provenance':w}
        with wave.open(io.BytesIO(audio),'rb') as wf:
            params=wf.getparams();n=wf.getnframes();rate=wf.getframerate()
            assert abs(n/rate-c['duration_sec'])<.01
            if w['available']:
                lo=max(0,int(w['seconds'][0]*rate));hi=min(n,int(w['seconds'][1]*rate))
                assert hi>lo
                wf.setpos(lo);frames=wf.readframes(hi-lo);buf=io.BytesIO()
                with wave.open(buf,'wb') as dst:dst.setparams(params);dst.writeframes(frames)
                clip=buf.getvalue()
                local={'available':True,'seconds':[lo/rate,hi/rate],'source_sample_range':[lo,hi],'sample_rate':rate,
                    'sha256':hashlib.sha256(clip).hexdigest(),'audio_data':uri(clip),'provenance':w,
                    'caution':'INSERTION_OR_DELETION_ESTIMATED' if not c['span']['reference_span'] or not c['span']['hypothesis_span'] else 'FORCED_ALIGNMENT_ESTIMATE'}
        cases.append({**c,'page_index':i+1,'difference_id':c['candidate_id'],'audio_data':uri(audio),'local_audio':local,
            'context_metadata':{'scope':'SINGLE_SENTENCE','turns_available':False,'asr_visibility':'UNKNOWN','reason':'provided transcript views; no verified visibility metadata'}})
    contract=[{k:c[k] for k in ('candidate_id','difference_id','recording_id','audio_sha256','a_side','reference','hypothesis','span')} for c in cases]
    dataset_id=hashlib.sha256(encoded({'version':'2.0.0','legacy_id':seed['dataset_id'],'contract':contract}).encode()).hexdigest()
    data={'schema_version':'2.0.0','dataset_id':dataset_id,'legacy_dataset_id':seed['dataset_id'],
          'source_sha256':seed['source_sha256'],'cases':cases,'legacy_seed_sha256':sha(ROOT/'idea1_annotations_1-120.json')}
    legacy_dataset={'dataset_id':seed['dataset_id'],'cases':cases}
    template=(HERE/'page.html').read_text()
    replacements={'__DATA__':encoded(data),'__HISTORY__':encoded(seed),'__OLD_CORE__':(OLD/'core.js').read_text(),
                  '__CORE__':(HERE/'core.js').read_text(),'__APP__':(HERE/'app.js').read_text()}
    import re
    page=re.sub('|'.join(re.escape(k) for k in replacements),lambda m:replacements[m[0]],template)
    (OUT/'human_annotation_v2.html').write_text(page)
    public_meta={**data,'cases':[{k:v for k,v in c.items() if k!='audio_data' and k!='local_audio'}|{'local_audio':{k:v for k,v in c['local_audio'].items() if k!='audio_data'}} for c in cases]}
    save(OUT/'dataset.metadata.json',public_meta)
    save(OUT/'history.input.snapshot.json',seed)
    save(OUT/'protected_files.json',hashes)
    save(OUT/'build_verification.json',{'built_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'cases':len(cases),'historical_states':dict(Counter(a['status'] for a in seed['annotations'].values())),
        'initial_v2_completed':0,'local_audio_available':sum(c['local_audio']['available'] for c in cases),
        'unavailable_pages':[c['page_index'] for c in cases if not c['local_audio']['available']],
        'A_B_mapping_and_audio_validated':True,'protected_files_unchanged':all(sha(p)==h for p,h in hashes.items()),
        'no_inference':True,'html_sha256':sha(OUT/'human_annotation_v2.html'),'code_hashes':{str(p):sha(p) for p in HERE.glob('*') if p.is_file()}})
    print(json.dumps({'html':str(OUT/'human_annotation_v2.html'),'cases':len(cases),'bytes':len(page.encode()),'dataset_id':dataset_id},ensure_ascii=False))

if __name__=='__main__':main()
