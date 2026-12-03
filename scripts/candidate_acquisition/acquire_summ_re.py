"""SUMM-RE: metadata-first selection of complete Train meetings.

Updated 2026-11-01. Native audio and automatic annotations are preserved.
Only metadata ranges and selected sub-GB parquet shards are downloaded.
"""
import argparse
import collections
import concurrent.futures
import datetime
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import urlsplit

import pyarrow.parquet as pq
import requests
import soundfile as sf

ROOT=Path('/data/lsr/dataflow')
REG=ROOT/'data_registry/summ_re/candidates'
TMP=Path('/data/lsr/tmp/summ_re_acquisition')
PREV=Path('/data/lsr/tmp/candidate_acquisition')
CACHE=Path('/data/lsr/.cache/dataflow_downloads/candidates/summ_re')
DATA=ROOT/'datasets/summ_re/candidates'
REV=json.loads((PREV/'summ_re.source').read_text())['sha']
TREE=json.loads((PREV/'summ_re_tree.json').read_text())
COLS=['meeting_id','speaker_id','audio_id','segments','transcript']
LOCK=threading.Lock()

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def rank(s):return hashlib.sha256(('summ-re-candidates-v1:'+s).encode()).hexdigest()
def status(phase,**kw):
 save(REG/'status.json',dict(status=phase,updated_at=now(),target_hours=2,candidate_budget_hours=2.6,
       new_qualified_hours_credited=0,prior_pilot_review_repeated=False,**kw))

class Remote(io.RawIOBase):
 def __init__(self,r):
  self.r=r;self.pos=0;self.windows=[];self.etag=None;self.network_bytes=0
  self.base=f'https://hf-mirror.com/datasets/linagora/SUMM-RE/resolve/{REV}/{r["path"]}'
  self.folder=TMP/'ranges'/Path(r['path']).stem;self.folder.mkdir(parents=True,exist_ok=True)
  self.session=requests.Session()
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset+(0 if whence==0 else self.pos if whence==1 else self.r['size']);assert self.pos>=0
  return self.pos
 def fetch(self,start,size):
  assert 0<size<=5*1024*1024 and start+size<=self.r['size'],'Metadata range bound exceeded'
  for a,b in self.windows:
   if a<=start and start+size<=a+len(b):return b[start-a:start-a+size]
  dest=self.folder/f'{start}-{size}.bin';receipt=dest.with_suffix('.json')
  if dest.exists():
   d=json.loads(receipt.read_text());data=dest.read_bytes()
   assert len(data)==size and hashlib.sha256(data).hexdigest()==d['sha256']
   assert d['revision']==REV and d['source_lfs_sha256']==self.r['lfs']['oid']
   etag=d['etag']
  else:
   end=start+size-1
   for attempt in range(4):
    try:
     headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
     with self.session.get(self.base+f'?range={start}-{end}',headers=headers,stream=True,timeout=(15,60)) as resp:
      assert resp.status_code==206,f'HTTP {resp.status_code}'
      assert resp.headers.get('Content-Range')==f'bytes {start}-{end}/{self.r["size"]}','Range mismatch'
      etag=resp.headers.get('ETag');assert etag
      data=resp.raw.read(size+1);assert len(data)==size,'Range length mismatch'
     break
    except Exception:
     if attempt==3:raise RuntimeError(f'Metadata range failed: {Path(self.r["path"]).name}, offset={start}, size={size}') from None
     time.sleep(attempt+1)
   dest.write_bytes(data);save(receipt,dict(sha256=hashlib.sha256(data).hexdigest(),etag=etag,revision=REV,source_lfs_sha256=self.r['lfs']['oid'],response_hostname=urlsplit(resp.url).hostname))
   self.network_bytes+=size
  assert self.etag is None or etag==self.etag,'Source ETag changed'
  self.etag=etag;self.windows.append((start,data));return data
 def read(self,size=-1):
  if size<0:size=self.r['size']-self.pos
  size=min(size,self.r['size']-self.pos)
  if size==0:return b''
  b=self.fetch(self.pos,size);self.pos+=size;return b
 def close(self):self.session.close();super().close()

def inventory_shard(r):
 out=REG/'metadata_shards'/(Path(r['path']).stem+'.json')
 if out.exists():
  d=json.loads(out.read_text());assert d['revision']==REV and d['source_lfs_sha256']==r['lfs']['oid'];return d
 with Remote(r) as remote:
  parquet=pq.ParquetFile(remote)
  intervals=[]
  for i in range(parquet.num_row_groups):
   group=parquet.metadata.row_group(i)
   for j in range(group.num_columns):
    c=group.column(j)
    if c.path_in_schema.split('.')[0] not in COLS:continue
    start=min(x for x in (c.dictionary_page_offset,c.data_page_offset) if x is not None and x>=0)
    intervals.append((start,start+c.total_compressed_size))
  merged=[]
  for a,b in sorted(intervals):
   if merged and a<=merged[-1][1]+4096:merged[-1]=(merged[-1][0],max(merged[-1][1],b))
   else:merged.append((a,b))
  for a,b in merged:remote.fetch(a,b-a)
  rows=parquet.read(columns=COLS,use_threads=False).to_pylist()
  for index,row in enumerate(rows):
   row.update(source_shard=r['path'],source_row=index,source_split='train',source_revision=REV)
   assert row['audio_id']==row['meeting_id']+'_'+row['speaker_id']
   row['annotation_extent_seconds']=max((float(x['end']) for x in row['segments']),default=0)
  d=dict(revision=REV,source_path=r['path'],source_lfs_sha256=r['lfs']['oid'],source_bytes=r['size'],
         num_row_groups=parquet.num_row_groups,rows=rows,etag=remote.etag,metadata_network_bytes=remote.network_bytes)
 save(out,d);return d

def inventory():
 REG.mkdir(parents=True,exist_ok=True);status('inventorying_train_metadata',candidate_hours=0,shards_total=len(TREE))
 count=0;allrows=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
  for d in pool.map(inventory_shard,TREE):
   allrows.extend(d['rows']);count+=1
   if count%10==0 or count==len(TREE):
    status('inventorying_train_metadata',candidate_hours=0,shards_complete=count,shards_total=len(TREE),tracks_seen=len(allrows))
    print(json.dumps(dict(metadata_shards=count,tracks=len(allrows))),flush=True)
 assert len(allrows)==684 and len({r['audio_id'] for r in allrows})==684,'Unexpected train inventory'
 assert len({r['meeting_id'] for r in allrows})==210,'Unexpected meeting count'
 status('train_metadata_complete',candidate_hours=0,shards_complete=len(TREE),train_tracks=len(allrows),train_meetings=210)
 return allrows

def freeze(rows):
 dest=REG/'sampling_plan.frozen.json'
 if dest.exists():
  p=json.loads(dest.read_text());assert p['revision']==REV;return p
 parent={}
 def find(a):
  parent.setdefault(a,a)
  if parent[a]!=a:parent[a]=find(parent[a])
  return parent[a]
 meetings=collections.defaultdict(list)
 for r in rows:
  experiment=r['meeting_id'].split('_')[0][:-1]
  assert experiment.isdigit()
  for key in ('speaker:'+r['speaker_id'],'experiment:'+experiment):parent[find(key)]=find('meeting:'+r['meeting_id'])
  meetings[r['meeting_id']].append(r)
 components=collections.defaultdict(list)
 for m in meetings:components[find('meeting:'+m)].append(m)
 component_id={m:min(group) for group in components.values() for m in group}
 pilot=pq.read_table(REG.parent/'pilot_20261030/raw/example-00000-of-00001.parquet',columns=['meeting_id','speaker_id']).to_pylist()
 pilot_speakers={r['speaker_id'] for r in pilot};pilot_experiments={r['meeting_id'].split('_')[0][:-1] for r in pilot}
 excluded_hold={component_id[r['meeting_id']] for r in rows if r['speaker_id'] in pilot_speakers or r['meeting_id'].split('_')[0][:-1] in pilot_experiments}
 eligible=[]
 for m,tracks in meetings.items():
  speakers=sorted(r['speaker_id'] for r in tracks);assert len(speakers)==len(set(speakers))
  assert 2<=len(tracks)<=4 and all(r['annotation_extent_seconds']>0 for r in tracks)
  eligible.append(dict(meeting_id=m,group_id=component_id[m],experiment_id=m.split('_')[0][:-1],
       speaker_ids=speakers,location_code=m[-1],estimated_seconds=max(r['annotation_extent_seconds'] for r in tracks),
       tracks=[{k:v for k,v in r.items() if k not in ('segments','transcript')} for r in sorted(tracks,key=lambda r:r['audio_id'])]))
 group_sizes=collections.Counter(g['group_id'] for g in eligible)
 hold=min((g for g in eligible if g['group_id'] not in excluded_hold),key=lambda g:(group_sizes[g['group_id']],rank(g['meeting_id'])))
 selected=[hold];pool=[g for g in eligible if g['group_id']!=hold['group_id']]
 tree={r['path']:r for r in TREE}
 selected_shards={r['source_shard'] for r in hold['tracks']}
 while sum(g['estimated_seconds'] for g in selected)<2.6*3600:
  locations={g['location_code'] for g in selected};counts={len(g['tracks']) for g in selected}
  experiments={g['experiment_id'] for g in selected}
  def order(g):
   coverage=int(g['location_code'] not in locations)+int(len(g['tracks']) not in counts)
   extra=sum(tree[s]['size'] for s in {r['source_shard'] for r in g['tracks']}-selected_shards)
   return (-coverage,g['experiment_id'] in experiments,extra/max(g['estimated_seconds'],1),rank(g['meeting_id']))
  g=min((g for g in pool if g not in selected),key=order);selected.append(g)
  selected_shards.update(r['source_shard'] for r in g['tracks'])
 for g in selected:
  g['collection_role']='sealed_holdout' if g['group_id']==hold['group_id'] else 'development';g['source_split']='train'
  for r in g['tracks']:r['collection_role']=g['collection_role']
 shards=[tree[s] for s in sorted(selected_shards)];total=sum(r['size'] for r in shards)
 assert total<10*1024**3,'Selected shard transfer exceeds bounded candidate scope'
 plan=dict(created_at=now(),revision=REV,repo='linagora/SUMM-RE',source_split='train',target_hours=2,candidate_budget_hours=2.6,
  selected=selected,shards=shards,shard_bytes=total,metadata_estimated_hours=sum(g['estimated_seconds'] for g in selected)/3600,
  selection='Before model processing: smallest unexposed connected group for holdout (SHA256 tie-break); cover locations and 2/3/4 tracks; prefer distinct experiments and lower incremental shard bytes per annotated second; complete meetings only.',
  separation='Connected components across all 684 Train tracks using global speaker IDs and experiment IDs; selected holdout component excluded from development. Pilot-exposed speaker/experiment components excluded from holdout.',
  counting='Maximum native track duration once per meeting, not sum of individual tracks; source shared meeting time axis presumed, physical alignment not independently verified.',
  annotation_provenance='Source train automatically transcribed/aligned by Whisper pipeline; not human ground truth.',
  previous_pilot='Keep 12 reviewed example extracts and original evidence; do not redo review or add their duration to formal train candidates.',
  metadata_inventory=dict(train_meetings=len(meetings),train_tracks=len(rows),shards=len(TREE),connected_groups=len(components)),
  metadata_sha256={Path(s).stem:sha(REG/'metadata_shards'/(Path(s).stem+'.json')) for s in selected_shards})
 save(REG/'group_inventory.json',dict(revision=REV,meetings=[{k:v for k,v in g.items() if k!='tracks'} for g in eligible]))
 save(dest,plan);status('selection_frozen',candidate_hours=0,planned_meetings=len(selected),planned_shards=len(shards),planned_shard_bytes=total,metadata_estimated_hours=plan['metadata_estimated_hours'])
 print(json.dumps(dict(selected_meetings=len(selected),selected_tracks=sum(len(g['tracks']) for g in selected),shards=len(shards),shard_bytes=total,metadata_estimated_hours=plan['metadata_estimated_hours'])),flush=True)
 return plan

def download(plan):
 CACHE.mkdir(parents=True,exist_ok=True)
 status('downloading_frozen_shard_ranges',candidate_hours=0,total_shards=len(plan['shards']),planned_shard_bytes=plan['shard_bytes'])
 block=4*1024*1024;records=[];jobs=[];prefixes={};pending=[]
 def remote_for(r):
  source=Remote(r);source.folder=CACHE/'ranges'/Path(r['path']).stem;source.folder.mkdir(parents=True,exist_ok=True)
  source.etag=json.loads((REG/'metadata_shards'/(Path(r['path']).stem+'.json')).read_text())['etag']
  return source
 for r in plan['shards']:
  p=CACHE/Path(r['path']).name
  if p.exists():
   assert p.stat().st_size==r['size'] and sha(p)==r['lfs']['oid'],'Existing shard differs; preserved'
   records.append(dict(path=str(p),source_path=r['path'],bytes=r['size'],sha256=r['lfs']['oid'],upstream_lfs_sha256_verified=True));continue
  part=p.with_suffix(p.suffix+'.part');prefix=part.stat().st_size if part.exists() else 0
  assert prefix<=r['size']
  if prefix:
   with remote_for(r) as source,part.open('rb') as f:
    for at in sorted({0,max(0,prefix-4096)}):
     size=min(4096,prefix-at);f.seek(at)
     assert source.fetch(at,size)==f.read(size),'Existing partial edges mismatch; preserved'
  prefixes[r['path']]=prefix;pending.append(r)
  jobs.extend((r,start,min(block,r['size']-start)) for start in range(0,r['size'],block))
 def transfer(job):
  r,start,size=job
  with remote_for(r) as source:
   file=source.folder/f'{start}-{size}.bin';receipt=file.with_suffix('.json')
   if file.exists():source.fetch(start,size);return size
   take=min(size,max(0,prefixes[r['path']]-start))
   if take:
    with (CACHE/(Path(r['path']).name+'.part')).open('rb') as f:f.seek(start);data=f.read(take)
    assert len(data)==take
    if take<size:data+=source.fetch(start+take,size-take)
    file.write_bytes(data);save(receipt,dict(sha256=hashlib.sha256(data).hexdigest(),etag=source.etag,revision=REV,source_lfs_sha256=r['lfs']['oid'],reused_prefix_bytes=take,verification_scope='Partial prefix edge checked; final whole-shard SHA256 required before extraction'))
   else:source.fetch(start,size)
  return size
 completed_bytes=sum(r['bytes'] for r in records);complete=0
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
  futures=[pool.submit(transfer,job) for job in jobs]
  for future in concurrent.futures.as_completed(futures):
   completed_bytes+=future.result();complete+=1
   if complete%20==0 or complete==len(jobs):
    status('downloading_frozen_shard_ranges',candidate_hours=0,completed_ranges=complete,total_ranges=len(jobs),received_or_reused_bytes=completed_bytes,planned_shard_bytes=plan['shard_bytes'])
    print(json.dumps(dict(completed_ranges=complete,total_ranges=len(jobs),received_or_reused_GB=round(completed_bytes/1e9,3))),flush=True)
 for r in pending:
  p=CACHE/Path(r['path']).name;assembled=p.with_suffix('.range.part');h=hashlib.sha256()
  with assembled.open('wb') as output:
   for start in range(0,r['size'],block):
    size=min(block,r['size']-start);b=(CACHE/'ranges'/Path(r['path']).stem/f'{start}-{size}.bin').read_bytes()
    assert len(b)==size;h.update(b);output.write(b)
  assert assembled.stat().st_size==r['size'] and h.hexdigest()==r['lfs']['oid'],'Full shard SHA256 mismatch; all parts preserved'
  assembled.replace(p)
  records.append(dict(path=str(p),source_path=r['path'],bytes=r['size'],sha256=h.hexdigest(),upstream_lfs_sha256_verified=True,reused_sequential_partial_bytes=prefixes[r['path']]))
  save(REG/'download_verification.json',records)
 save(REG/'download_verification.json',records)
 return records

def extract(plan):
 wanted={r['audio_id']:(g,r) for g in plan['selected'] for r in g['tracks']};verified={};issues=[];seen_pcm={}
 status('extracting_and_auditing',candidate_hours=0,expected_tracks=len(wanted))
 for shard in plan['shards']:
  p=CACHE/Path(shard['path']).name;assert sha(p)==shard['lfs']['oid']
  parquet=pq.ParquetFile(p)
  for batch in parquet.iter_batches(batch_size=1):
   row=batch.to_pylist()[0]
   if row['audio_id'] not in wanted:continue
   g,meta=wanted[row['audio_id']];assert row['meeting_id']==g['meeting_id'] and row['speaker_id']==meta['speaker_id']
   assert meta['source_shard']==shard['path'] and re.fullmatch(r'[A-Za-z0-9_]+',row['audio_id'])
   original=next(r for r in json.loads((REG/'metadata_shards'/(Path(shard['path']).stem+'.json')).read_text())['rows'] if r['audio_id']==row['audio_id'])
   assert all(row[k]==original[k] for k in COLS),'Full shard differs from ranged metadata'
   folder=DATA/g['collection_role']/g['meeting_id'];folder.mkdir(parents=True,exist_ok=True)
   b=row['audio']['bytes'];assert b,'External audio paths not supported without explicit provenance'
   if b[:4]==b'RIFF':extension='.wav'
   elif b[:4]==b'fLaC':extension='.flac'
   elif b[:4]==b'OggS':extension='.ogg'
   else:raise AssertionError('Unexpected native codec; inspect before saving')
   audio=folder/(row['audio_id']+extension);digest=hashlib.sha256(b).hexdigest()
   if audio.exists():assert sha(audio)==digest,'Existing native audio differs; preserved'
   else:
    part=audio.with_suffix(extension+'.part');part.write_bytes(b);part.replace(audio)
   pcm=hashlib.sha256();frames=0
   with sf.SoundFile(audio) as f:
    rate=f.samplerate;channels=f.channels;expected=f.frames;subtype=f.subtype
    assert channels==1 and rate>0 and expected>0
    for block in f.blocks(blocksize=65536,dtype='float32',always_2d=True):
     import numpy as np
     assert np.isfinite(block).all(),'Nonfinite decoded audio'
     frames+=len(block);pcm.update(block.astype('<f4').tobytes())
   assert frames==expected;duration=frames/rate;pcmhash=pcm.hexdigest()
   assert pcmhash not in seen_pcm,'Duplicate PCM across selected tracks';seen_pcm[pcmhash]=row['audio_id']
   annotation={k:row[k] for k in COLS};ann=folder/(row['audio_id']+'.source.json')
   payload=json.dumps(annotation,ensure_ascii=False,indent=2)+'\n'
   if ann.exists():assert ann.read_text()==payload,'Existing source annotation differs; preserved'
   else:ann.write_text(payload)
   track_issues=[]
   def check_interval(item,kind,index,parent=None):
    a,b=item.get('start'),item.get('end')
    assert isinstance(a,(float,int)) and isinstance(b,(float,int)) and math.isfinite(a) and math.isfinite(b),'Invalid timestamp type'
    flags=[]
    if a<0 or b<a:flags.append('negative_or_reversed_interval')
    if b>duration:flags.append('beyond_native_audio')
    if parent and (a<parent['start'] or b>parent['end']):flags.append('outside_parent_segment')
    if flags:track_issues.append(dict(audio_id=row['audio_id'],kind=kind,index=index,start=a,end=b,audio_seconds=duration,flags=flags))
   words=0
   for i,segment in enumerate(row['segments']):
    check_interval(segment,'segment',i)
    for j,word in enumerate(segment['words']):check_interval(word,'word',f'{i}:{j}',segment);words+=1
   issues.extend(track_issues)
   result=dict(meta,audio_path=str(audio),source_audio_path=row['audio']['path'],audio_sha256=digest,
     decoded_pcm_float32le_sha256=pcmhash,annotation_path=str(ann),annotation_sha256=sha(ann),duration_seconds=duration,
     frames=frames,sample_rate=rate,channels=channels,subtype=subtype,segments=len(row['segments']),words=words,
     full_decode_passed=True,annotation_structure_checked=True,annotation_issue_count=len(track_issues),
     transcript_provenance='Whisper automatic transcript/alignment from source train; not human-verified',
     audio_review_status='new_full_meeting_not_reviewed; previous_example_review_retained',
     normalization_status='not_run',asr_status='not_run',alignment_status='not_run',new_qualified_hours_credited=0)
   verified[row['audio_id']]=result
   save(REG/'track_verification'/(row['audio_id']+'.json'),result)
   print(json.dumps(dict(verified_tracks=len(verified),total=len(wanted),audio_id=row['audio_id'],annotation_issues=len(track_issues))),flush=True)
 assert set(verified)==set(wanted)
 manifests=[]
 for g in plan['selected']:
  tracks=[verified[r['audio_id']] for r in g['tracks']];durations=[r['duration_seconds'] for r in tracks]
  manifests.append(dict(g,tracks=tracks,duration_seconds=max(durations),track_duration_spread_seconds=max(durations)-min(durations),
       annotation_issue_count=sum(r['annotation_issue_count'] for r in tracks),new_qualified_hours_credited=0))
 dev={s for g in manifests if g['collection_role']=='development' for s in g['speaker_ids']}
 hold={s for g in manifests if g['collection_role']=='sealed_holdout' for s in g['speaker_ids']}
 assert not dev&hold
 for key in ('group_id','experiment_id'):
  assert not {g[key] for g in manifests if g['collection_role']=='development'} & {g[key] for g in manifests if g['collection_role']=='sealed_holdout'}
 for role in ('all','development','sealed_holdout'):
  selected=manifests if role=='all' else [g for g in manifests if g['collection_role']==role]
  path=REG/('manifest.jsonl' if role=='all' else f'manifest.{role}.jsonl');path.write_text(''.join(json.dumps(g,ensure_ascii=False)+'\n' for g in selected))
 (REG/'annotation_issues.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in issues))
 hours=sum(g['duration_seconds'] for g in manifests)/3600;assert hours>=2.6,'Actual duration below candidate budget; keep frozen selection, inspect before supplementing'
 preserved=json.loads((REG/'pilot_preservation.json').read_text())
 assert all(sha(ROOT/k)==v for k,v in preserved['before_sha256'].items()),'Pilot evidence changed'
 preserved.update(after_checked_at=now(),all_unchanged=True);save(REG/'pilot_preservation.json',preserved)
 summary=dict(status='candidate_acquired_integrity_verified',updated_at=now(),target_hours=2,candidate_budget_hours=2.6,
    source_split='train',revision=REV,meetings=len(manifests),tracks=len(verified),speakers=len(dev|hold),
    candidate_hours=hours,sealed_holdout_hours=sum(g['duration_seconds'] for g in manifests if g['collection_role']=='sealed_holdout')/3600,
    full_decode_passed=True,all_selected_shards_lfs_sha256_verified=True,all_meeting_tracks_present=True,
    selected_shards=len(plan['shards']),shard_bytes=plan['shard_bytes'],annotation_issue_count=len(issues),
    annotation_structure_checked=True,annotation_bounds_all_passed=not issues,annotation_values_preserved=True,
    speaker_experiment_component_overlap_development_holdout=0,prior_pilot_review_repeated=False,pilot_evidence_unchanged=True,
    transcript_quality='automatic; French text unverified',new_qualified_hours_credited=0,
    physical_time_alignment='source meeting axis preserved; not independently verified',counting=plan['counting'])
 save(REG/'summary.json',summary);save(REG/'status.json',summary);print(json.dumps(summary),flush=True)

def xet_file(r):
 os.environ.update(HF_HOME='/data/lsr/.cache/huggingface',HF_XET_CACHE='/data/lsr/.cache/huggingface/xet',
     HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HUB_VERBOSITY='error',HF_XET_HIGH_PERFORMANCE='1')
 from huggingface_hub import hf_hub_download
 source=Path(hf_hub_download(repo_id='linagora/SUMM-RE',repo_type='dataset',revision=REV,filename=r['path'],
      cache_dir=str(CACHE/'hf'),endpoint='https://hf-mirror.com',token=False,etag_timeout=30))
 assert source.stat().st_size==r['size'] and sha(source)==r['lfs']['oid'],'Xet full shard SHA256 mismatch'
 return source

def download_xet(plan):
 status('downloading_frozen_shards_xet',candidate_hours=0,total_shards=len(plan['shards']),planned_shard_bytes=plan['shard_bytes'])
 def get(r):
  p=CACHE/Path(r['path']).name;reused=p.exists()
  if reused:assert p.stat().st_size==r['size'] and sha(p)==r['lfs']['oid'],'Existing shard differs; preserved'
  else:
   source=xet_file(r)
   os.link(source.resolve(),p)
  return dict(path=str(p),source_path=r['path'],bytes=r['size'],sha256=r['lfs']['oid'],
       upstream_lfs_sha256_verified=True,reused_complete_file=reused,transport='existing_verified_file' if reused else 'HF_Xet_native')
 records=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  futures=[pool.submit(get,r) for r in plan['shards']]
  for future in concurrent.futures.as_completed(futures):
   records.append(future.result());save(REG/'download_verification.json',records)
   status('downloading_frozen_shards_xet',candidate_hours=0,verified_shards=len(records),total_shards=len(plan['shards']),
          verified_source_bytes=sum(r['bytes'] for r in records),planned_shard_bytes=plan['shard_bytes'])
   print(json.dumps(dict(verified_shards=len(records),total=9,verified_GB=round(sum(r['bytes'] for r in records)/1e9,3))),flush=True)
 return records

def main():
 os.environ.update(TMPDIR='/data/lsr/tmp',XDG_CACHE_HOME='/data/lsr/.cache')
 parser=argparse.ArgumentParser();parser.add_argument('--inventory',action='store_true');parser.add_argument('--download',action='store_true');parser.add_argument('--download-xet',action='store_true');parser.add_argument('--probe-range',action='store_true');parser.add_argument('--probe-origin',action='store_true');parser.add_argument('--xet-probe',action='store_true');args=parser.parse_args()
 REG.mkdir(parents=True,exist_ok=True)
 if args.xet_probe:
  plan=json.loads((REG/'sampling_plan.frozen.json').read_text())
  r=min((r for r in plan['shards'] if not (CACHE/Path(r['path']).name).exists()),key=lambda r:r['size'])
  start=time.monotonic();source=xet_file(r)
  save(REG/'xet_probe.json',dict(source_path=r['path'],cache_path=str(source),bytes=r['size'],sha256=r['lfs']['oid'],elapsed_seconds=time.monotonic()-start))
  print(json.dumps(dict(xet_probe_verified=True,bytes=r['size'],elapsed_seconds=time.monotonic()-start)),flush=True);return
 if args.probe_origin:
  plan=json.loads((REG/'sampling_plan.frozen.json').read_text());r=plan['shards'][0]
  url=f'https://hf-mirror.com/datasets/linagora/SUMM-RE/resolve/{REV}/{r["path"]}?range=0-1023'
  with requests.get(url,headers={'Range':'bytes=0-1023'},stream=True,timeout=(15,30)) as response:
   print(json.dumps(dict(redirect_host=urlsplit(response.url).hostname,status=response.status_code)),flush=True)
   sys.path.insert(0,str(ROOT/'scripts/quota_acquisition_20261101'))
   from lfs_transport import origin_url
   direct=origin_url(response.url)
   if direct==response.url:print('No documented origin translation available.',flush=True);return
  size=1024*1024;start=time.monotonic()
  with requests.get(direct,headers={'Range':f'bytes=0-{size-1}'},stream=True,timeout=(15,30)) as response:
   if response.status_code!=206:print(json.dumps(dict(origin_status=response.status_code)),flush=True);return
   assert response.headers.get('Content-Range')==f'bytes 0-{size-1}/{r["size"]}'
   b=response.raw.read(size+1);assert len(b)==size
  private=TMP/'origin_probe_url.json';private.write_text(json.dumps(dict(source_path=r['path'],url=direct)));private.chmod(0o600)
  print(json.dumps(dict(origin_probe_bytes=size,elapsed_seconds=time.monotonic()-start)),flush=True);return
 if args.probe_range:
  plan=json.loads((REG/'sampling_plan.frozen.json').read_text());start=time.monotonic()
  with Remote(plan['shards'][0]) as source:source.fetch(0,1024*1024)
  print(json.dumps(dict(probe_bytes=1024*1024,elapsed_seconds=time.monotonic()-start)),flush=True);return
 with (REG/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  rows=inventory()
  if not args.inventory:
   plan=freeze(rows)
   if args.download_xet:download_xet(plan);extract(plan)
   elif args.download:download(plan);extract(plan)

if __name__=='__main__':
 try:main()
 except Exception as exc:
  if any(x in sys.argv for x in ('--probe-origin','--probe-range','--xet-probe')):
   print(json.dumps(dict(probe_error=type(exc).__name__,detail='Probe failed; active acquisition state unchanged')),flush=True);raise SystemExit(1)
  status('stopped_on_download_or_validation_error',error_type=type(exc).__name__,
         error=str(exc) if isinstance(exc,(AssertionError,RuntimeError)) else 'Metadata parse or network error; URLs suppressed')
  raise SystemExit(1)
