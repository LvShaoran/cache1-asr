import collections
import hashlib
import json
from pathlib import Path

ROOT = Path('/data/lsr/dataflow')
REG = ROOT/'data_registry/librispeech'
OUT = REG/'candidates_20261101'
SEED = 'dataflow:20261101:librispeech:candidate-v1'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rank(s): return hashlib.sha256((SEED+':'+s).encode()).hexdigest()
def rows(n):
    for l in (REG/'upstream_metadata'/n).read_text().splitlines():
        if l.strip() and not l.startswith(';'): yield [s.strip() for s in l.split('|')]
speakers = {r[0]:r for r in rows('SPEAKERS.TXT') if r[2]=='train-clean-100'}
chapters = [r for r in rows('CHAPTERS.TXT') if r[3]=='train-clean-100']
parent = {}
def find(a):
    parent.setdefault(a,a)
    if parent[a]!=a: parent[a]=find(parent[a])
    return parent[a]
for r in chapters: parent[find('speaker:'+r[1])] = find('book:'+r[5])
members = collections.defaultdict(list)
for a in list(parent): members[find(a)].append(a)
ids = {k:'ls_group_'+hashlib.sha256('|'.join(sorted(v)).encode()).hexdigest()[:20] for k,v in members.items()}
pilot_group = ids[find('speaker:374')]
roles = {g:('sealed_holdout' if int(rank('role:'+g)[:8],16)/2**32 < .1 else 'development') for g in ids.values()}
roles[pilot_group] = 'development'
selected = []
for role,sex,n in [('development','M',29),('development','F',28),('sealed_holdout','M',1),('sealed_holdout','F',2)]:
    pool = [s for s,r in speakers.items() if r[1]==sex and roles[ids[find('speaker:'+s)]]==role and float(r[3])*60>=950]
    pool.sort(key=lambda s:(0 if s=='374' else 1,rank('speaker:'+s)))
    assert len(pool)>=n,(role,sex,len(pool),n)
    for s in pool[:n]:selected.append({'speaker_id':s,'source_gender':sex,'group_id':ids[find('speaker:'+s)],'collection_role':role,'source_minutes_rounded':float(speakers[s][3])})
assert len(selected)==60 and any(s['speaker_id']=='374' for s in selected)
plan = {
    'frozen_before_quality_scoring':True,'seed':SEED,'version':1,'source':'LibriSpeech',
    'official_split':'train-clean-100','source_repo':'k2-fsa/LibriSpeech','revision':'2dd4206a992cd7a475e1ce2e82b708b014319152',
    'archive_bytes':6387309499,'archive_sha256':'d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2',
    'candidate_target_seconds':56160,'qualified_target_seconds':43200,'new_qualified_hours_credited':0,
    'selected_speakers':selected,'speaker_count':60,'selected_sex_counts':{'M':30,'F':30},
    'group_assignment':[{'group_id':ids[k],'members':sorted(v),'collection_role':roles[ids[k]]} for k,v in sorted(members.items())],
    'group_scope':'speaker/book connected components of all train-clean-100 chapter metadata; official splits preserved, not claims about unseen model training',
    'selection':'Reuse all 20 pilot IDs and reviewed scope. Within each selected speaker rank all utterance IDs by SHA256(seed + utterance ID), select complete utterances up to 936 seconds including reused pilot. Fill residual in seeded round-robin across speakers until total >=56160s. Duration-only selection, no ASR/quality scores. Record exact overshoot.',
    'holdout':'Three selected speakers (~5% candidate time); linked book/speaker groups never straddle development and holdout. No model scoring or tuning on holdout.',
    'metadata_sha256':{n:sha(REG/'upstream_metadata'/n) for n in ['SPEAKERS.TXT','CHAPTERS.TXT','BOOKS.TXT','LICENSE.TXT','README.TXT']},
    'pilot_manifest_sha256':sha(REG/'pilot_20261029/manifest.jsonl'),
    'review_scope':'Pilot audio and approximate audio/reference correspondence accepted; new audio/text not manually reviewed; no exhaustive pilot verbatim claim.',
    'resource_bounds':'Only this archive: 6.39GB transfer; <=14GB archive+chunks cache, <3GB selected audio expected; streaming tar/gzip scans; no full corpus extraction. Keep verified cache for reuse; cleanup only with a separate retention decision.'
}
path=OUT/'sampling_plan.frozen.json'
if path.exists():assert json.loads(path.read_text())==plan,'Frozen plan differs; do not overwrite'
else:path.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'plan':str(path),'sha256':sha(path),'speakers':60,'groups':len(members),'roles':dict(collections.Counter(x['collection_role'] for x in selected))}))
