"""Frozen, bounded AISHELL-4 meeting acquisition; no model processing."""
import concurrent.futures,datetime,hashlib,json,re
from pathlib import Path
import soundfile as sf
from transport import TMP,download_hf,sha

ROOT=Path('/data/lsr/dataflow');REG=ROOT/'data_registry/aishell4/candidates';DATA=ROOT/'datasets/aishell4/candidates'
def save(p,obj):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def order(s):return hashlib.sha256(('capacity-candidates-v1:'+s).encode()).hexdigest()
def main():
 rows=[json.loads(l) for l in (REG/'metadata.jsonl').read_text().splitlines()]
 tree={x['path']:x for x in json.loads((TMP/'aishell4_tree.json').read_text()) if x['type']=='file'}
 rev=json.loads((TMP/'aishell4.source').read_text())['sha']
 for r in rows:r['group_id']=r['meeting_id'].split('S')[0]
 chosen=[];used=set()
 pilot='20200706_L_R001S01C01'
 for split in ['train_L','train_M','train_S']:
  pool=sorted([r for r in rows if r['split']==split],key=lambda r:(r['meeting_id']!=pilot,order(r['meeting_id'])))
  seconds=0
  for row in pool:
   if row['group_id'] in used:continue
   chosen.append(dict(row));used.add(row['group_id']);seconds+=row['duration_seconds']
   if seconds>=5.85*3600/3:break
  assert seconds>=5.85*3600/3
 holdout=min([r for r in chosen if r['meeting_id']!=pilot],key=lambda r:order(r['group_id']))['group_id']
 for r in chosen:
  r['collection_role']='sealed_holdout' if r['group_id']==holdout else 'development'
  member=f"{r['split']}/flac/{r['meeting_id']}.flac"
  if member not in tree:member=next(p for p in tree if p.startswith(r['split']+'/') and p.endswith(r['meeting_id']+'.flac'))
  r['source_member']=member;r['source_bytes']=tree[member]['size'];r['source_sha256']=tree[member]['lfs']['oid']
  r['audio_path']=str(REG.parent/'pilot_20261030/raw'/Path(member).name) if r['meeting_id']==pilot else str(DATA/r['collection_role']/Path(member).name)
  r['reused_existing_meeting']=r['meeting_id']==pilot
 plan={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_repo':'AISHELL/AISHELL-4','revision':rev,'target_hours':4.5,'candidate_budget_hours':5.85,'selection':'Fixed SHA256 ordering, one whole meeting per date/room/recording group, equal minimum duration across train_L/M/S, existing pilot meeting reused once. No ASR scores used.', 'isolation':'Date/room/recording groups disjoint; tier labels are local, not global speaker IDs. Cross-recording speaker independence is unverified.', 'holdout_group':holdout,'selected':chosen,'new_qualified_hours':0}
 pp=REG/'sampling_plan.frozen.json'
 if pp.exists():
  old=json.loads(pp.read_text());assert old['selected']==chosen;plan=old
 else:save(pp,plan)
 def one(r):
  p=download_hf('AISHELL/AISHELL-4',tree[r['source_member']],r['audio_path'])
  info=sf.info(p);assert info.channels==8 and info.samplerate==16000
  frames=0
  with sf.SoundFile(p) as f:
   for block in f.blocks(blocksize=65536,dtype='int16',always_2d=True):frames+=len(block)
  assert frames==info.frames and abs(info.duration-r['duration_seconds'])<.01
  text=Path(r['textgrid_path']).read_text(encoding='utf-8-sig')
  intervals=re.findall(r'intervals \[\d+\]:\s*xmin\s*=\s*([\d.]+)\s*xmax\s*=\s*([\d.]+)',text)
  assert intervals and all(0<=float(a)<=float(b)<=info.duration+.01 for a,b in intervals)
  result=dict(r,frames=frames,sample_rate=info.samplerate,channels=info.channels,full_decode_passed=True,audio_sha256=sha(p),duration_seconds=info.duration,annotation_intervals=len(intervals),asr_status='not_run',alignment_status='not_run',new_qualified_hours_credited=0,manual_review_status='whole_meeting_pending')
  save(REG/(r['meeting_id']+'.verification.json'),result)
  print(json.dumps({'meeting':r['meeting_id'],'verified_hours':info.duration/3600,'reused':r['reused_existing_meeting']}),flush=True)
  return result
 done=[]
 save(REG/'status.json',{'status':'downloading','planned_meetings':len(chosen),'planned_hours':sum(r['duration_seconds'] for r in chosen)/3600,'planned_bytes_new':sum(r['source_bytes'] for r in chosen if not r['reused_existing_meeting'])})
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  for row in pool.map(one,chosen):
   done.append(row);save(REG/'status.json',{'status':'downloading','verified_meetings':len(done),'planned_meetings':len(chosen)})
 for role in ['all','development','sealed_holdout']:
  selected=done if role=='all' else [r for r in done if r['collection_role']==role]
  (REG/('manifest.jsonl' if role=='all' else f'manifest.{role}.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
 summary={'status':'candidate_acquired_integrity_verified','meetings':len(done),'candidate_hours':sum(r['duration_seconds'] for r in done)/3600,'source_channels':8,'group_count':len({r['group_id'] for r in done}),'reused_meetings':sum(r['reused_existing_meeting'] for r in done),'new_qualified_hours_credited':0,'speaker_independence':'not_verified_across_recording_groups','full_decode_passed':True,'source_hashes_verified':True,'holdout_meetings':sum(r['collection_role']=='sealed_holdout' for r in done)}
 save(REG/'summary.json',summary);save(REG/'status.json',summary)
 print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
