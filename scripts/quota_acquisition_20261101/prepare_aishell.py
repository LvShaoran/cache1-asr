import collections
import hashlib
import json
from pathlib import Path
ROOT=Path('/data/lsr')
TMP=ROOT/'tmp/quota_acquisition_20261101'
OUT=ROOT/'dataflow/data_registry/aishell1/candidates_20261101'
SEED='dataflow:20261101:aishell1:candidate-v1'
def rank(s):return hashlib.sha256((SEED+':'+s).encode()).hexdigest()
sp={'S'+l.split()[0]:l.split()[1] for l in (TMP/'aishell_speaker.info').read_text().splitlines()}
tree=json.loads((TMP/'aishell_train_speakers.json').read_text())
train={x['path'].split('/')[-1] for x in tree if x['type']=='directory'}
assert len(train)==340 and train<=sp.keys()
selected=[]
for sex,n in [('M',30),('F',30)]:
    pool=sorted([s for s in train if sp[s]==sex],key=lambda s:(0 if s=='S0002' else 1,rank('speaker:'+s)))
    for s in pool[:n]:selected.append({'speaker_id':s,'source_gender':sex})
# 3/60 selected speakers reserved before acquisition/quality scoring; exposed pilot remains development.
hold=[]
for sex,n in [('M',2),('F',1)]:
    hold+=sorted([s['speaker_id'] for s in selected if s['source_gender']==sex and s['speaker_id']!='S0002'],key=lambda s:rank('holdout:'+s))[:n]
for s in selected:s['collection_role']='sealed_holdout' if s['speaker_id'] in hold else 'development'
plan={'version':1,'seed':SEED,'frozen_before_quality_scoring':True,'source':'AISHELL-1','official_split':'train','source_repo':'shenyunhang/AISHELL-1','revision':'2724409d538167445e43ebf846990319f12a1cbf','candidate_target_seconds':46800,'qualified_target_seconds':36000,'new_qualified_hours_credited':0,'selected_speakers':selected,'speaker_count':60,'source_train_speakers':340,'sex_counts':{'M':30,'F':30},'holdout_speakers':hold,'selection':'Reuse all 20 reviewed pilot IDs, keep corrected reference separately. Rank utterance IDs by SHA256(seed + utterance ID) within each speaker; choose whole utterances up to 780 seconds per speaker. Fill duration-only residual by seeded speaker round-robin until >=46800s; record overshoot. Do not select on ASR/quality scores.','source_layout_note':'Previously pinned AISHELL/AISHELL-1 revision contains only S0002-S0101 (100 male speakers); new fixed mirror has native WAVs with official train/dev/test folder identity.','mirror_identity_evidence':{'sample_id':'BAC009S0002W0122','mirror_wav_sha256':hashlib.sha256((TMP/'aishell_alternate_pilot.wav').read_bytes()).hexdigest(),'expected_pilot_sha256':'71bc9f1a1cdd3ba115c0fc6cb10c67cfdafa2e104df4c92dd6f29f962b82c0f1'},'source_speaker_info_sha256':hashlib.sha256((TMP/'aishell_speaker.info').read_bytes()).hexdigest(),'native_audio_policy':'Download only selected native WAVs; keep raw source transcript, manual reviewed text and ASR distinct. No normalization/model jobs.','resource_bounds':'At most 2GB selected WAV transfer expected; metadata queries limited to 60 speaker folders and text/speaker provenance. No complete source archive.'}
assert plan['mirror_identity_evidence']['mirror_wav_sha256']==plan['mirror_identity_evidence']['expected_pilot_sha256']
f=OUT/'sampling_plan.frozen.json'
if f.exists():assert json.loads(f.read_text())==plan,'Do not overwrite different frozen plan'
else:f.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'plan':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'selected':len(selected),'holdout':hold}))
