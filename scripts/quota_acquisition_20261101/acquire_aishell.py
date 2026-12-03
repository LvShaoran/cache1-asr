import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from audio_utils import decode,file_sha,select_balanced

ROOT=Path('/data/lsr/dataflow');REG=ROOT/'data_registry/aishell1/candidates_20261101';UP=REG/'upstream'
PLAN=json.loads((REG/'sampling_plan.frozen.json').read_text());SEED=PLAN['seed']
def load(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def mapped(p):return p.replace('/data/user/lsr/',str(ROOT)+'/') if p.startswith('/data/user/lsr/') else p
sp={r['speaker_id']:r for r in PLAN['selected_speakers']}
pilot={r['sample_id']:r for r in load(ROOT/'data_registry/aishell1/pilot_20261030/manifest.jsonl')}
reviews={r['sample_id']:r for r in load(ROOT/'data_registry/aishell1/pilot_20261030/reviewed_manifest.jsonl')}
trans={}
for l in (UP/'aishell_transcript_v0.8.txt').read_text().splitlines():
    r=l.strip().split(maxsplit=1)
    if len(r)==2:
        assert r[0] not in trans
        trans[r[0]]=r[1]
rows=[];excluded=collections.Counter()
for r in json.loads((UP/'audio_tree.selected_speakers.json').read_text()):
    sid=r['path'].split('/')[-2];sample=Path(r['path']).stem
    if r['size']<=44:excluded['empty_wav_header_only']+=1;continue
    if sample not in trans:excluded['no_source_transcript']+=1;continue
    assert (r['size']-44)%2==0
    rows.append({'sample_id':sample,'speaker_id':sid,'duration_seconds':(r['size']-44)/32000,'source_path':r['path'],'source_bytes':r['size'],'source_audio_sha256':r['lfs']['oid']})
selected=select_balanced(rows,list(sp),46800,SEED,set(pilot))
for r in selected:
    sid=r['speaker_id'];review=reviews.get(r['sample_id'])
    r.update({'source_id':'zh01','dataset':'aishell1','language':'zh','official_split':'train','source_repo':PLAN['source_repo'],'source_revision':PLAN['revision'],'source_gender':sp[sid]['source_gender'],'source_age':'unknown','collection_role':sp[sid]['collection_role'],'reference_original':trans[r['sample_id']],'reviewed_text':review['reviewed_text'] if review else None,'transcript_review_status':review['transcript_review_status'] if review else 'not_reviewed','audio_review_status':review['audio_review_status'] if review else 'not_reviewed','reused_pilot':r['sample_id'] in pilot,'asr_status':'not_run','alignment_status':'not_run','final_qualified_hours_credited':0})
    if r['reused_pilot']:
        r['audio_path']=mapped(pilot[r['sample_id']]['audio_path'])
        r['review_evidence']=str(ROOT/'data_registry/aishell1/pilot_20261030/reviewed_manifest.jsonl')
    else:r['audio_path']=str(ROOT/'datasets/aishell1/candidates_20261101'/r['collection_role']/sid/(r['sample_id']+'.wav'))
selection=REG/'selection.frozen.jsonl'
data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected)
if selection.exists():assert selection.read_text()==data,'Do not overwrite changed selection'
else:selection.write_text(data)
assert sum(r['source_bytes'] for r in selected)<2_000_000_000
print(json.dumps({'selection_frozen':len(selected),'seconds':sum(r['duration_seconds'] for r in selected),'bytes':sum(r['source_bytes'] for r in selected),'excluded':dict(excluded)}),flush=True)
pending=[]
for r in selected:
    p=Path(r['audio_path'])
    if p.exists():
        assert file_sha(p)==r['source_audio_sha256'],'Existing file differs: '+str(p)
        continue
    if r['reused_pilot']:raise RuntimeError('Existing pilot missing, do not redownload')
    p.parent.mkdir(parents=True,exist_ok=True)
    part=Path(str(p)+'.part')
    if part.exists() and part.stat().st_size==r['source_bytes'] and file_sha(part)==r['source_audio_sha256']:part.replace(p)
    else:pending.append(r)
if pending:
    # The batch LFS mirror has inconsistent CDN signatures. Use the verified paced
    # standard transport; it calls this script again after all natives are present.
    print(json.dumps({'pending_native_files':len(pending),'transport':'paced_standard_urls'}),flush=True)
    subprocess.run(['/usr/bin/python3','-B',str(Path(__file__).with_name('download_aishell_standard.py'))],check=True)
    raise SystemExit(0)
results=[];pcm=collections.defaultdict(list)
for i,r in enumerate(selected):
    d=decode(r['audio_path']);assert d['audio_sha256']==r['source_audio_sha256'];assert d['duration_seconds']==r['duration_seconds']
    r.update(d);results.append(r);pcm[d['decoded_pcm16le_sha256']].append(r['sample_id'])
    if i%1000==0:print(json.dumps({'decoded':i,'total':len(selected)}),flush=True)
dups={k:v for k,v in pcm.items() if len(v)>1}
assert not dups,'PCM duplicates found: preserve records and resolve counting before declaring complete'
for role in ['development','sealed_holdout']:
    (REG/('manifest.'+role+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results if r['collection_role']==role))
(REG/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
summary={'status':'candidate_quota_acquired_and_integrity_verified','dataset':'aishell1','samples':len(results),'candidate_seconds':sum(r['duration_seconds'] for r in results),'candidate_hours':sum(r['duration_seconds'] for r in results)/3600,'speakers':len(sp),'source_gender_counts':dict(collections.Counter(r['source_gender'] for r in sp.values())),'role_seconds':{role:sum(r['duration_seconds'] for r in results if r['collection_role']==role) for role in ['development','sealed_holdout']},'reused_pilot_samples':len(pilot),'new_samples':len(results)-len(pilot),'native_bytes':sum(r['source_bytes'] for r in results),'full_decode_passed':len(results),'source_sha256_matches':len(results),'pcm_duplicate_groups':len(dups),'new_qualified_hours_credited':0,'asr_run':False,'alignment_run':False,'new_manual_review_completed':False,'selection_sha256':file_sha(selection),'plan_sha256':file_sha(REG/'sampling_plan.frozen.json'),'basic_metadata_exclusions':dict(excluded),'completed_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
(REG/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');(REG/'acquisition_status.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False),flush=True)
