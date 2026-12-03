"""Select complete train conversations from verified archive; preserve original transcripts."""
from pathlib import Path
import collections,datetime,hashlib,io,json,re,tarfile,wave
from transport import CACHE,TMP,sha
import soundfile as sf
ROOT=Path('/data/lsr/dataflow');REG=ROOT/'data_registry/magicdata_ramc/candidates';DATA=ROOT/'datasets/magicdata_ramc/candidates'
def save(p,v):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def rank(s):return hashlib.sha256(('capacity-candidates-v1:'+s).encode()).hexdigest()
def main():
 REG.mkdir(parents=True,exist_ok=True);archive=CACHE/'ramc_train.tar.gz'
 expected=next(r['lfs']['oid'] for r in json.loads((TMP/'ramc_tree.json').read_text()) if r['path']=='train.tar.gz')
 assert sha(archive)==expected
 metadata=REG/'metadata.json';rows={}
 if metadata.exists():rows=json.loads(metadata.read_text())
 else:
  save(REG/'status.json',{'status':'indexing_verified_archive'})
  with tarfile.open(archive,'r|gz') as tar:
   for m in tar:
    if not m.isfile():continue
    assert m.name.startswith('train/') and '..' not in Path(m.name).parts
    sid=Path(m.name).stem;r=rows.setdefault(sid,{'session_id':sid})
    if m.name.endswith('.txt'):
     b=tar.extractfile(m).read();p=REG/'upstream'/m.name;p.parent.mkdir(parents=True,exist_ok=True)
     if p.exists():assert p.read_bytes()==b
     else:p.write_bytes(b)
     entries=[]
     for i,line in enumerate(b.decode('utf-8-sig').splitlines(),1):
      fields=line.split('\t');assert len(fields)>=4,(sid,i)
      times=json.loads(fields[0]);assert len(times)==2 and 0<=times[0]<=times[1]
      entries.append({'start':times[0],'end':times[1],'speaker_id':fields[1],'source_attributes':fields[2],'reference_original':'\t'.join(fields[3:])})
     r.update(transcript_path=str(p),transcript_sha256=hashlib.sha256(b).hexdigest(),segments=entries,speaker_ids=sorted({x['speaker_id'] for x in entries}))
    elif m.name.endswith('.wav'):
     head=tar.extractfile(m).read(65536)
     with wave.open(io.BytesIO(head)) as w:
      r.update(source_member=m.name,source_bytes=m.size,frames=w.getnframes(),sample_rate=w.getframerate(),channels=w.getnchannels(),duration_seconds=w.getnframes()/w.getframerate())
  assert rows and all('segments' in r and 'source_member' in r for r in rows.values())
  save(metadata,rows)
 parent={s:s for r in rows.values() for s in r['speaker_ids']}
 def find(s):
  if parent[s]!=s:parent[s]=find(parent[s])
  return parent[s]
 for r in rows.values():
  for s in r['speaker_ids'][1:]:parent[find(s)]=find(r['speaker_ids'][0])
 for r in rows.values():r['group_id']=find(r['speaker_ids'][0])
 selected=[];seconds=0;seen=set()
 ordered=sorted(rows.values(),key=lambda r:rank(r['session_id']))
 for unique_pass in (True,False):
  for r in ordered:
   if r in selected or unique_pass and r['group_id'] in seen:continue
   selected.append(r);seen.add(r['group_id']);seconds+=r['duration_seconds']
   if seconds>=17.55*3600:break
  if seconds>=17.55*3600:break
 assert seconds>=17.55*3600
 pilot=json.loads((REG.parent/'pilot_20261030/summary.json').read_text())
 pilot_rows=[json.loads(l) for l in (REG.parent/'pilot_20261030/manifest.jsonl').read_text().splitlines()]
 pilot_speakers={r['speaker_id'] for r in pilot_rows}
 blocked_groups={find(s) for s in pilot_speakers if s in parent}
 hold_candidates=set(r['group_id'] for r in selected)-blocked_groups
 assert len(seen)>1 and hold_candidates,'Cannot isolate holdout speakers'
 hold=min(hold_candidates,key=rank)
 selection=[]
 for r in selected:
  item={k:v for k,v in r.items() if k!='segments'};item.update(collection_role='sealed_holdout' if r['group_id']==hold else 'development',source_split='train',source_archive_sha256=expected)
  item['audio_path']=str(DATA/item['collection_role']/Path(r['source_member']).name);selection.append(item)
 plan={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'repo':'EaseZh/magicdata_ramc','revision':json.loads((TMP/'ramc.source').read_text())['sha'],'target_hours':13.5,'candidate_budget_hours':17.55,'selection':'Deterministic SHA256 session order, distinct speaker connected groups first, whole sessions until duration budget reached. No quality scores.','holdout_group':hold,'selected':selection,'existing_dev_pilot':'Preserved as dev, not reclassified as train and not counted toward candidate train hours.','new_qualified_hours':0}
 pp=REG/'sampling_plan.frozen.json'
 if pp.exists():assert json.loads(pp.read_text())['selected']==selection
 else:save(pp,plan)
 wanted={r['source_member']:r for r in selection};done=[]
 save(REG/'status.json',{'status':'extracting_selected_conversations','selected_sessions':len(selection),'planned_hours':seconds/3600})
 with tarfile.open(archive,'r|gz') as tar:
  for m in tar:
   if m.name not in wanted:continue
   r=wanted[m.name];p=Path(r['audio_path']);p.parent.mkdir(parents=True,exist_ok=True)
   h=hashlib.sha256();part=p.with_suffix('.wav.part')
   with tar.extractfile(m) as source:
    if p.exists():
     for b in iter(lambda:source.read(1024*1024),b''):h.update(b)
     assert sha(p)==h.hexdigest()
    else:
     with part.open('wb') as out:
      for b in iter(lambda:source.read(1024*1024),b''):out.write(b);h.update(b)
     part.rename(p)
   info=sf.info(p);assert info.frames==r['frames'] and p.stat().st_size==m.size
   frames=0;pcm=hashlib.sha256()
   with sf.SoundFile(p) as f:
    for block in f.blocks(blocksize=65536,dtype='int16',always_2d=True):frames+=len(block);pcm.update(block.astype('<i2').tobytes())
   assert frames==info.frames
   entries=rows[r['session_id']]['segments'];bad=[x for x in entries if x['end']>info.duration+.02]
   out=dict(r,audio_sha256=h.hexdigest(),decoded_pcm16le_sha256=pcm.hexdigest(),full_decode_passed=True,annotation_segments=len(entries),annotation_outside_audio_count=len(bad),asr_status='not_run',alignment_status='not_run',new_qualified_hours_credited=0,manual_review_status='not_reviewed')
   done.append(out);save(REG/(r['session_id']+'.verification.json'),out)
   save(REG/'status.json',{'status':'extracting_selected_conversations','verified_sessions':len(done),'selected_sessions':len(selection)})
 assert len(done)==len(selection);assert len({r['decoded_pcm16le_sha256'] for r in done})==len(done)
 devsp={s for r in done if r['collection_role']=='development' for s in r['speaker_ids']};holdsp={s for r in done if r['collection_role']=='sealed_holdout' for s in r['speaker_ids']};assert not devsp&holdsp
 for role in ['all','development','sealed_holdout']:
  view=done if role=='all' else [r for r in done if r['collection_role']==role]
  (REG/('manifest.jsonl' if role=='all' else f'manifest.{role}.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in sorted(view,key=lambda r:r['session_id'])))
 summary={'status':'candidate_acquired_integrity_verified','sessions':len(done),'candidate_hours':sum(r['duration_seconds'] for r in done)/3600,'speakers':len(devsp|holdsp),'speaker_overlap_development_holdout':0,'holdout_sessions':sum(r['collection_role']=='sealed_holdout' for r in done),'annotation_outside_audio_count':sum(r['annotation_outside_audio_count'] for r in done),'full_decode_passed':True,'archive_sha256_verified':expected,'new_qualified_hours_credited':0,'official_split':'train','old_dev_pilot_counted_in_train':False}
 save(REG/'summary.json',summary);save(REG/'status.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
