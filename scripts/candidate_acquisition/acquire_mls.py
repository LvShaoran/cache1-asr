"""Select native French audio from verified small training subsets, no ASR."""
from pathlib import Path
import collections,datetime,hashlib,io,json
from urllib.parse import urlsplit
import pyarrow.parquet as pq
import soundfile as sf
from transport import CACHE,TMP,sha

ROOT=Path('/data/lsr/dataflow');REG=ROOT/'data_registry/mls_french/candidates';DATA=ROOT/'datasets/mls_french/candidates'
def rank(s):return hashlib.sha256(('capacity-candidates-v1:'+s).encode()).hexdigest()
def main():
 REG.mkdir(parents=True,exist_ok=True)
 tree={r['path']:r for r in json.loads((TMP/'mls_tree.json').read_text())}
 rows={}
 for split,p in [('1_hours',REG.parent/'pilot_20261030/raw/french_1_hours.parquet'),('9_hours',CACHE/'mls_french_9_hours.parquet')]:
  assert sha(p)==tree[f'french/{split}-00000-of-00001.parquet']['lfs']['oid']
  for r in pq.read_table(p).to_pylist():
   r['source_split']=split;r['speaker_id']=str(r['speaker_id']);r['chapter_id']=str(r['chapter_id'])
   if r['id'] in rows:assert r['audio']['bytes']==rows[r['id']]['audio']['bytes'];continue
   rows[r['id']]=r
 pilot={r['sample_id']:r for r in map(json.loads,(REG.parent/'pilot_20261030/manifest.jsonl').read_text().splitlines())}
 parent={}
 def find(a):
  parent.setdefault(a,a)
  if parent[a]!=a:parent[a]=find(parent[a])
  return parent[a]
 for r in rows.values():
  book=urlsplit(r['original_path']).path.rsplit('/',1)[0]
  r['book_id']=book;parent[find('s:'+r['speaker_id'])]=find('b:'+book)
 for r in rows.values():r['group_id']=find('s:'+r['speaker_id'])
 exposed={rows[k]['group_id'] for k in pilot}
 groups=collections.defaultdict(list)
 for r in rows.values():groups[r['group_id']].append(r)
 eligible=[g for g in groups if g not in exposed]
 assert eligible,'No unexposed connected group for holdout'
 hold=min(eligible,key=lambda g:(len({r['speaker_id'] for r in groups[g]}),rank(g)))
 chosen=[rows[k] for k in pilot];seconds=sum(r['audio_duration'] for r in chosen)
 used=set(pilot);spseconds=collections.Counter()
 for r in chosen:spseconds[r['speaker_id']]+=r['audio_duration']
 queues=collections.defaultdict(list)
 for r in rows.values():
  if r['id'] not in used:queues[r['speaker_id']].append(r)
 for q in queues.values():q.sort(key=lambda r:rank(r['id']))
 speakers=sorted(queues,key=rank)
 # Ensure holdout coverage before round-robin filling; no quality scores involved.
 for r in sorted(groups[hold],key=lambda r:rank(r['id'])):
  if r['id'] in used:continue
  chosen.append(r);used.add(r['id']);seconds+=r['audio_duration'];spseconds[r['speaker_id']]+=r['audio_duration']
  if sum(x['audio_duration'] for x in chosen if x['group_id']==hold)>=1.3*3600*.05:break
 while seconds<1.3*3600:
  progress=False
  for speaker in speakers:
   q=queues[speaker]
   while q and q[0]['id'] in used:q.pop(0)
   if not q:continue
   r=q.pop(0)
   if spseconds[speaker]+r['audio_duration']>240:continue
   chosen.append(r);used.add(r['id']);seconds+=r['audio_duration'];spseconds[speaker]+=r['audio_duration'];progress=True
   if seconds>=1.3*3600:break
  assert progress,'Insufficient balanced source capacity'
 selection=[{k:v for k,v in r.items() if k!='audio'}|{'collection_role':'sealed_holdout' if r['group_id']==hold else 'development','reused_pilot':r['id'] in pilot} for r in chosen]
 plan={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'repo':'facebook/multilingual_librispeech','revision':json.loads((TMP/'mls.source').read_text())['sha'],'target_hours':1,'candidate_budget_hours':1.3,'selection':'Reuse pilot once, then fixed SHA256 order and speaker round robin, maximum 240 metadata seconds per speaker. Holdout uses unexposed speaker/book connected group. No quality scores used.','book_proxy':'Original archive.org recording directory; proxy rather than bibliographic book ID.','source_splits':['1_hours','9_hours'],'split_note':'Named limited-training subsets; do not relabel original split fields.','selected':selection,'new_qualified_hours':0}
 pp=REG/'sampling_plan.frozen.json'
 if pp.exists():assert json.loads(pp.read_text())['selected']==selection
 else:pp.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
 results=[];seen_pcm={}
 for r,s in zip(chosen,selection):
  b=r['audio']['bytes'];digest=hashlib.sha256(b).hexdigest()
  if s['reused_pilot']:
   p=Path(pilot[r['id']]['audio_path'].replace('/data/user/lsr/','/data/lsr/dataflow/',1));assert sha(p)==digest
  else:
   p=DATA/s['collection_role']/r['speaker_id']/(r['id']+'.opus');p.parent.mkdir(parents=True,exist_ok=True)
   if p.exists():assert sha(p)==digest
   else:p.write_bytes(b)
  with sf.SoundFile(io.BytesIO(b)) as f:
   info={'frames':len(f),'sample_rate':f.samplerate,'channels':f.channels};pcm=f.read(dtype='int16',always_2d=True);assert len(pcm)==info['frames']
  duration=info['frames']/info['sample_rate'];assert abs(duration-r['audio_duration'])<.02
  pcmhash=hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest();assert pcmhash not in seen_pcm,(r['id'],seen_pcm.get(pcmhash));seen_pcm[pcmhash]=r['id']
  out=dict(s,audio_path=str(p),audio_sha256=digest,decoded_pcm16le_sha256=pcmhash,duration_seconds=duration,full_decode_passed=True,reference_original=r['transcript'],reviewed_text=None,transcript_review_status='french_text_not_verified',audio_review_status='pilot_audio_confirmed' if s['reused_pilot'] else 'not_reviewed',asr_status='not_run',alignment_status='not_run',new_qualified_hours_credited=0,**info)
  results.append(out)
 for role in ['all','development','sealed_holdout']:
  view=results if role=='all' else [r for r in results if r['collection_role']==role]
  (REG/('manifest.jsonl' if role=='all' else f'manifest.{role}.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in view))
 summary={'status':'candidate_acquired_integrity_verified','samples':len(results),'candidate_hours':sum(r['duration_seconds'] for r in results)/3600,'speakers':len({r['speaker_id'] for r in results}),'groups':len({r['group_id'] for r in results}),'reused_pilot_samples':sum(r['reused_pilot'] for r in results),'sealed_holdout_hours':sum(r['duration_seconds'] for r in results if r['collection_role']=='sealed_holdout')/3600,'full_decode_passed':True,'pcm_duplicates':0,'new_qualified_hours_credited':0,'text_review':'pending_French_review','native_codec':'Opus; preserve source codec, do not claim lossless recording'}
 (REG/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
