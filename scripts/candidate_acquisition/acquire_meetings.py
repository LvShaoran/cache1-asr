"""Frozen AMI / ICSI complete-meeting candidates with original annotations."""
import argparse,concurrent.futures,datetime,hashlib,json,re,subprocess,zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import soundfile as sf
from transport import TMP,sha
ROOT=Path('/data/lsr/dataflow')
def rank(s):return hashlib.sha256(('capacity-candidates-v1:'+s).encode()).hexdigest()
def save(p,o):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def fetch_audio(url,p):
 url=url.replace('http://groups.inf.ed.ac.uk/ami/AMIsignals/','https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/')
 from range_audio import download
 return download(url,p)
def retired_whole_file_fetch(url,p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():return p
 part=p.with_suffix('.wav.part')
 for attempt in range(3):
  r=subprocess.run(['/usr/bin/curl','-fLsS','--connect-timeout','15','--max-time','240','--retry','2','--max-filesize','500000000','-C','-',url,'-o',str(part)],capture_output=True)
  if r.returncode==0:part.rename(p);return p
  print(json.dumps({'audio':p.name,'curl_exit':r.returncode,'attempt':attempt}),flush=True)
 raise RuntimeError('Official audio unavailable: '+p.name)
def main(ds):
 reg=ROOT/f'data_registry/{ds}/candidates';reg.mkdir(parents=True,exist_ok=True)
 data=ROOT/f'datasets/{ds}/candidates';train=set((TMP/f'{ds}_split_train.orig').read_text().split());test=set((TMP/f'{ds}_split_eval.orig').read_text().split());dev=set((TMP/f'{ds}_split_dev.orig').read_text().split());assert not train&(test|dev)
 for name in ['split_train.orig','split_dev.orig','split_eval.orig','split_REAMDE.txt']:
  p=reg/'upstream'/name;p.parent.mkdir(exist_ok=True);b=(TMP/(ds+'_'+name)).read_bytes()
  if p.exists():assert p.read_bytes()==b
  else:p.write_bytes(b)
 archive=TMP/('ami_manual.zip' if ds=='ami' else 'icsi_full_transcripts.zip');rows=[];payload={}
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  if ds=='ami':
   tree=ET.fromstring(z.read('corpusResources/meetings.xml'))
   for m in tree.findall('meeting'):
    sid=m.get('observation')
    if sid not in train:continue
    sp=[dict(x.attrib) for x in m.findall('speaker')];sp=[s for s in sp if s.get('channel') is not None]
    if not sp:continue
    rows.append({'meeting_id':sid,'duration_seconds':float(m.get('duration')),'speaker_ids':sorted({s['global_name'] for s in sp}),'speaker_metadata':sp,'scenario':m.get('type'),'recording_date':m.get('dateOnly')})
  else:
   for name in z.namelist():
    if not name.endswith('.mrt') or Path(name).stem not in train:continue
    t=ET.fromstring(z.read(name));sid=Path(name).stem
    seg=t.findall('.//Segment')
    rows.append({'meeting_id':sid,'duration_seconds':max(float(s.get('EndTime')) for s in seg),'speaker_ids':sorted({s.get('Name') for s in t.findall('.//Participant')}),'source_member':name})
    payload[sid]=z.read(name)
  pilot='EN2001a' if ds=='ami' else 'Bdb001';pinned=next(r for r in rows if r['meeting_id']==pilot)
  # Hold out a complete meeting with no direct speaker overlap with the exposed pilot.
  holds=[r for r in rows if not set(r['speaker_ids'])&set(pinned['speaker_ids'])]
  assert holds,'No eligible holdout meeting'
  hold=min(holds,key=lambda r:rank(r['meeting_id']));holdsp=set(hold['speaker_ids'])
  chosen=[dict(pinned),dict(hold)];seconds=sum(r['duration_seconds'] for r in chosen)
  pool=sorted([r for r in rows if r['meeting_id'] not in {pilot,hold['meeting_id']} and not set(r['speaker_ids'])&holdsp],key=lambda r:rank(r['meeting_id']))
  seen=set(pinned['speaker_ids'])
  target=6.5*3600 if ds=='ami' else 5.2*3600
  # Spread first across new speaker groups; allow recurrent speakers only if necessary.
  for unique in (True,False):
   for r in pool:
    if any(x['meeting_id']==r['meeting_id'] for x in chosen) or unique and set(r['speaker_ids'])&seen:continue
    chosen.append(dict(r));seen.update(r['speaker_ids']);seconds+=r['duration_seconds']
    if seconds>=target and len(chosen)>=5:break
   if seconds>=target and len(chosen)>=5:break
  assert seconds>=target and len(chosen)>=5
  for r in chosen:
   r['collection_role']='sealed_holdout' if r['meeting_id']==hold['meeting_id'] else 'development';r['source_split']='train';r['split_evidence']='Kaldi split_train.orig; original identity retained';r['annotations']=[]
   sid=r['meeting_id']
   if ds=='ami':
    names=[n for n in z.namelist() if n.startswith(('words/','segments/')) and Path(n).name.startswith(sid+'.') and n.endswith('.xml')]
    assert names
   else:names=[r['source_member']]
   for name in names:
    p=reg/'upstream'/name;p.parent.mkdir(parents=True,exist_ok=True);b=z.read(name)
    if p.exists():assert p.read_bytes()==b
    else:p.write_bytes(b)
    r['annotations'].append({'path':str(p),'sha256':hashlib.sha256(b).hexdigest()})
   if ds=='ami':
    r['audio_files']=[{'channel':s['channel'],'speaker_id':s['global_name'],'url':f'http://groups.inf.ed.ac.uk/ami/AMIsignals/{sid}/audio/{sid}.Headset-{s["channel"]}.wav','path':str(data/r['collection_role']/sid/f'{sid}.Headset-{s["channel"]}.wav')} for s in r['speaker_metadata']]
   else:r['audio_files']=[{'url':f'https://groups.inf.ed.ac.uk/ami/ICSIsignals/NXT/{sid}.interaction.wav','path':str(data/r['collection_role']/sid/f'{sid}.interaction.wav'),'representation':'Official mixed close-talking interaction WAV; no fabricated individual channels'}]
  plan={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'dataset':ds,'target_hours':5 if ds=='ami' else 4,'candidate_budget_hours':target/3600,'selection':'Fixed SHA256 meeting order and speaker coverage. Pilot meeting included once; disjoint-speaker holdout selected before scoring. Whole conversations retained.','selected':chosen,'annotation_archive_sha256':sha(archive),'holdout_scope':'Disjoint selected speakers only. Future acquisitions must honor these identities; not an independence guarantee against all unselected source meetings.','local_pilot':'Existing clips/reviews unchanged and counted inside their source meeting once; completing full meeting does not re-review existing clips.','upstream_audio_hash':'No authoritative audio checksum supplied by this endpoint; retain local SHA256, header/frame checks and full decode evidence.'}
  pp=reg/'sampling_plan.frozen.json'
  if pp.exists():assert json.loads(pp.read_text())['selected']==chosen
  else:save(pp,plan)
  save(reg/'status.json',{'status':'downloading','planned_meetings':len(chosen),'planned_hours':seconds/3600})
 def one(r):
  existing=reg/(r['meeting_id']+'.verification.json')
  if existing.exists():
   old=json.loads(existing.read_text())
   assert old['collection_role']==r['collection_role'] and old['speaker_ids']==r['speaker_ids']
   assert {a['path'] for a in old['audio_files']}=={a['path'] for a in r['audio_files']}
   assert all(Path(a['path']).exists() and sha(a['path'])==a['audio_sha256'] for a in old['audio_files'])
   assert all(sha(a['path'])==a['sha256'] for a in old['annotations'])
   print(json.dumps({'event':'reuse_verified_meeting','dataset':ds,'meeting':r['meeting_id']}),flush=True)
   return old
  result=dict(r);tracks=[]
  for af in r['audio_files']:
   p=fetch_audio(af['url'],af['path']);info=sf.info(p);count=0;h=hashlib.sha256()
   with sf.SoundFile(p) as f:
    for b in f.blocks(blocksize=65536,dtype='int16',always_2d=True):count+=len(b);h.update(b.astype('<i2').tobytes())
   assert count==info.frames and info.samplerate==16000
   tracks.append(dict(af,download_url=af['url'].replace('http://groups.inf.ed.ac.uk/ami/AMIsignals/','https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/'),frames=count,sample_rate=info.samplerate,channels=info.channels,duration_seconds=info.duration,audio_sha256=sha(p),decoded_pcm16le_sha256=h.hexdigest(),full_decode_passed=True))
  actual=max(t['duration_seconds'] for t in tracks)
  result.update(audio_files=tracks,metadata_duration_seconds=r['duration_seconds'],duration_seconds=actual,asr_status='not_run',alignment_status='not_run',new_qualified_hours_credited=0,manual_review_status='whole_meeting_pending')
  save(reg/(r['meeting_id']+'.verification.json'),result);print(json.dumps({'dataset':ds,'meeting':r['meeting_id'],'hours':actual/3600,'tracks':len(tracks)}),flush=True);return result
 done=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
  for r in pool.map(one,chosen):done.append(r);save(reg/'status.json',{'status':'downloading','verified_meetings':len(done),'planned_meetings':len(chosen)})
 devsp={s for r in done if r['collection_role']=='development' for s in r['speaker_ids']};hsp={s for r in done if r['collection_role']=='sealed_holdout' for s in r['speaker_ids']};assert not devsp&hsp
 for role in ['all','development','sealed_holdout']:
  view=done if role=='all' else [r for r in done if r['collection_role']==role]
  (reg/('manifest.jsonl' if role=='all' else f'manifest.{role}.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in view))
 summary={'status':'candidate_acquired_integrity_verified','meetings':len(done),'candidate_hours':sum(r['duration_seconds'] for r in done)/3600,'speakers':len(devsp|hsp),'audio_files':sum(len(r['audio_files']) for r in done),'speaker_overlap_development_holdout':0,'full_decode_passed':True,'new_qualified_hours_credited':0,'source_split':'train','audio_hash_scope':'local_SHA256_not_upstream_checksum','counting':'maximum track duration per meeting, aligned common time axis; pilot clips not additive'}
 save(reg/'summary.json',summary);save(reg/'status.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('dataset',choices=['ami','icsi']);ds=parser.parse_args().dataset
 try:main(ds)
 except Exception as error:
  reg=ROOT/f'data_registry/{ds}/candidates';done=[json.loads(p.read_text()) for p in reg.glob('*.verification.json')]
  from range_audio import TransientDownloadError
  save(reg/'status.json',{'status':'stopped_on_download_or_validation_error','error':str(error),'error_type':type(error).__name__,'retryable':isinstance(error,TransientDownloadError),'verified_meetings':len(done),'verified_hours':sum(r['duration_seconds'] for r in done)/3600,'quota_complete':False,'new_qualified_hours_credited':0})
  raise
