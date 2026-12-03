"""Native Korean train candidates with source speaker IDs, no text acceptance."""
from pathlib import Path
import hashlib,io,json,sys
import pyarrow.parquet as pq
import soundfile as sf
from transport import CACHE,sha
sys.path.insert(0,'/data/lsr/dataflow/scripts/quota_acquisition_20261101')
from audio_utils import select_balanced
ROOT=Path('/data/lsr/dataflow');REG=ROOT/'data_registry/zeroth/candidates';DATA=ROOT/'datasets/zeroth/candidates'
def rank(s):return hashlib.sha256(('capacity-candidates-v1:'+s).encode()).hexdigest()
def main():
 source=json.loads((REG/'source_pool.frozen.json').read_text());rows=[];audio={}
 for item in source['selected_shards']:
  p=CACHE/('zeroth_'+Path(item['path']).name);assert sha(p)==item['lfs']['oid']
  for r in pq.read_table(p).to_pylist():
   b=r['audio']['bytes'];info=sf.info(io.BytesIO(b));sid=str(r['id']);audio[sid]=b
   rows.append({'sample_id':sid,'speaker_id':str(r['speaker_id']),'chapter_id':str(r['chapter_id']),'source_path':r['path'],'source_shard':item['path'],'reference_original':r['text'],'duration_seconds':info.duration,'frames':info.frames,'sample_rate':info.samplerate,'channels':info.channels,'source_split':'train'})
 assert len(audio)==len(rows)
 speakers=sorted({r['speaker_id'] for r in rows},key=rank)
 selected=select_balanced(rows,speakers,3.9*3600,'capacity-candidates-v1',set());hold=set(speakers[:2])
 for r in selected:r['collection_role']='sealed_holdout' if r['speaker_id'] in hold else 'development'
 plan={'source_pool':'source_pool.frozen.json','selection':'Equal duration quota over all speakers in the two frozen shards; SHA256 utterance order; no quality scoring. Two speakers sealed. Subset coverage is not a whole-corpus representativeness claim.','selected':selected,'target_hours':3,'candidate_budget_hours':3.9,'holdout_speakers':sorted(hold),'source_speaker_count':len(speakers)}
 pp=REG/'sampling_plan.frozen.json'
 if pp.exists():assert json.loads(pp.read_text())==plan
 else:pp.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
 done=[];seen=set()
 for r in selected:
  b=audio[r['sample_id']];p=DATA/r['collection_role']/r['speaker_id']/(r['sample_id']+'.flac');p.parent.mkdir(parents=True,exist_ok=True);digest=hashlib.sha256(b).hexdigest()
  if p.exists():assert sha(p)==digest
  else:p.write_bytes(b)
  with sf.SoundFile(io.BytesIO(b)) as f:pcm=f.read(dtype='int16',always_2d=True)
  assert len(pcm)==r['frames'];h=hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest();assert h not in seen;seen.add(h)
  done.append(dict(r,audio_path=str(p),audio_sha256=digest,decoded_pcm16le_sha256=h,full_decode_passed=True,reviewed_text=None,manual_review_status='new_train_audio_and_Korean_text_pending',asr_status='not_run',alignment_status='not_run',new_qualified_hours_credited=0))
 for role in ['all','development','sealed_holdout']:
  view=done if role=='all' else [r for r in done if r['collection_role']==role]
  (REG/('manifest.jsonl' if role=='all' else f'manifest.{role}.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in view))
 summary={'status':'candidate_acquired_integrity_verified','samples':len(done),'speakers':len(speakers),'candidate_hours':sum(r['duration_seconds'] for r in done)/3600,'holdout_speakers':len(hold),'speaker_overlap_development_holdout':0,'source_shards':2,'official_split':'train','old_test_pilot_counted_in_train':False,'new_qualified_hours_credited':0,'full_decode_passed':True,'source_shard_sha256_verified':True,'text_review':'pending_Korean_review'}
 (REG/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
