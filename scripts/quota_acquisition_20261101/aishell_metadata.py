import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT=Path('/data/lsr')
REG=ROOT/'dataflow/data_registry/aishell1/candidates_20261101'
UP=REG/'upstream'
UP.mkdir(exist_ok=True)
PLAN=json.loads((REG/'sampling_plan.frozen.json').read_text())
BASE='https://hf-mirror.com/api/datasets/shenyunhang/AISHELL-1/tree/'+PLAN['revision']+'/data_aishell/wav/train/'
def get(s):
    sid=s['speaker_id'];f=UP/(sid+'.tree.json')
    if not f.exists():
        for attempt in range(3):
            r=subprocess.run(['/usr/bin/curl','-fLsS','--connect-timeout','15','--max-time','60',BASE+sid+'?limit=1000', '-o',str(f)+'.part'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            if r.returncode==0:
                Path(str(f)+'.part').replace(f);break
        else:raise RuntimeError('Metadata request failed for '+sid)
    a=json.loads(f.read_text())
    assert len(a)>100 and all(x['type']=='file' and x['path'].endswith('.wav') and '/train/'+sid+'/' in x['path'] for x in a)
    print(json.dumps({'speaker':sid,'files':len(a)}),flush=True)
    return a
with cf.ThreadPoolExecutor(max_workers=8) as pool:all_rows=[x for a in pool.map(get,PLAN['selected_speakers']) for x in a]
assert len({x['path'] for x in all_rows})==len(all_rows)
(UP/'audio_tree.selected_speakers.json').write_text(json.dumps(all_rows,indent=2)+'\n')
url='https://hf-mirror.com/datasets/shenyunhang/AISHELL-1/resolve/'+PLAN['revision']+'/data_aishell/transcript/aishell_transcript_v0.8.txt?download=true'
trans=UP/'aishell_transcript_v0.8.txt'
if not trans.exists():
    subprocess.run(['/usr/bin/curl','-fLsS','--connect-timeout','15','--max-time','120',url,'-o',str(trans)+'.part'],check=True)
    Path(str(trans)+'.part').replace(trans)
old=ROOT/'dataflow/data_registry/aishell1/pilot_20261030/transcript.upstream.txt'
assert hashlib.sha256(trans.read_bytes()).digest()==hashlib.sha256(old.read_bytes()).digest(),'Mirror transcript differs: retain and investigate'
print(json.dumps({'metadata_complete':True,'audio_files':len(all_rows),'transcript_matches_pilot_source':True}),flush=True)
