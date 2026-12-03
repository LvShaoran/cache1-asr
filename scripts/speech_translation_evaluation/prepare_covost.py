"""Pinned CoVoST2 validation-shard pilot, checked against official split TSVs."""
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import pyarrow.parquet as pq
import soundfile as sf

ROOT=Path('/data/lsr/dataflow')
OUT=ROOT/'evidence/translation/covost2_dev_pilot'
CACHE=Path('/data/lsr/.cache/dataflow_downloads/covost2_dev_pilot')
DATA=ROOT/'datasets/covost2/dev_pilot'
REPO='fixie-ai/covost2'
REV='17c8c81e331e7a6929118121771a58c7ef7331d8'
FILES={
 'zh-CN_en':('2f2b150948a01423f8d90f5b7732dce5997c99285be6a965fbc5b2c92cd84c57',28513971,'zh-en'),
 'en_zh-CN':('d92d4cff0a39d3ed39eee3fef316c0ff32843469c28c7263ac576c382c7f02a5',89989737,'en-zh')}


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()


def main():
 for p in [OUT,CACHE,DATA,OUT/'upstream']:p.mkdir(parents=True,exist_ok=True)
 rows=[];inventory=[]
 for cfg,(expected,size,direction) in FILES.items():
  remote=f'{cfg}/validation-00000-of-00008.parquet'
  archive=CACHE/(cfg+'.parquet')
  if not archive.exists():
   part=archive.with_suffix('.part')
   subprocess.run(['curl','-fLsS','--max-time','240','--connect-timeout','20','--retry','2','-C','-',
    '-o',str(part),f'https://hf-mirror.com/datasets/{REPO}/resolve/{REV}/{remote}?download=true'],check=True)
   assert part.stat().st_size==size and sha(part)==expected
   part.replace(archive)
  assert archive.stat().st_size==size and sha(archive)==expected
  official=Path('/data/lsr/tmp')/f'covost_v2.{cfg}.tsv.tar.gz'
  shutil.copyfile(official,OUT/'upstream'/official.name)
  with tarfile.open(official,'r:gz') as tar:
   members=[m for m in tar if m.isfile() and m.name.endswith('.tsv')];assert len(members)==1
   text=tar.extractfile(members[0]).read().decode('utf-8')
  reference={r['path']:r for r in csv.DictReader(io.StringIO(text),delimiter='\t')}
  items=pq.read_table(archive).to_pylist();seen=set();mismatches=[]
  for item in items:
   name=Path(item['file']).name
   assert name not in seen;seen.add(name)
   assert reference[name]['split']=='dev',name
   if reference[name]['translation']!=item['translation']:
    mismatches.append(dict(file=name,mirror=item['translation'],official=reference[name]['translation']))
   assert isinstance(item['sentence'],str) and item['sentence'].strip()
  selected=sorted(items,key=lambda r:hashlib.sha256(('20261108/'+cfg+'/'+Path(r['file']).name).encode()).hexdigest())[:5]
  chosen=[]
  for item in selected:
   name=Path(item['file']).name;payload=item['audio']['bytes'];assert payload
   assert reference[name]['translation']==item['translation'],name
   data,sr=sf.read(io.BytesIO(payload),dtype='float32');assert data.ndim==1 and len(data)>0
   fmt=sf.info(io.BytesIO(payload)).format
   suffix={'FLAC':'.flac','WAV':'.wav','MP3':'.mp3','MPEG-1/2 Audio':'.mp3'}.get(fmt)
   if suffix is None:raise ValueError('Unsupported embedded format: '+fmt)
   sid=cfg+'__'+Path(name).stem;path=DATA/(sid+suffix)
   if path.exists():assert path.read_bytes()==payload
   else:path.write_bytes(payload)
   record=dict(sample_id=sid,dataset='covost2',split='development',direction=direction,
    speech=dict(audio_path=str(path),strategy='provided_segments',text=item['sentence']),
    translation_references=[item['translation']],source_file=name,speaker_id=item['client_id'],
    source_audio_sha256=sha(path),duration_seconds=len(data)/sr,sample_rate=sr,
    official_split='dev',mirror_revision=REV,mirror_path=remote,mirror_row_id=item['id'])
   rows.append(record);chosen.append(name)
  inventory.append(dict(config=cfg,shard=remote,shard_rows=len(items),shard_sha256=expected,bytes=size,
   official_tsv_sha256=sha(official),all_shard_rows_match_official_dev=True,
   shard_translation_mismatches=mismatches,all_selected_translations_match_official=True,selected=chosen))
  print(cfg,'verified rows',len(items),'selected',len(chosen),flush=True)
 rows.sort(key=lambda r:(r['direction'],r['sample_id']))
 content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
 p=OUT/'input.jsonl'
 if p.exists():assert p.read_text()==content
 else:p.write_text(content)
 manifest=dict(dataset='CoVoST2',repository=REPO,revision=REV,official_loader_revision='369b47c4c20aff1193b8edeeedc37d14ae28226b',
  sampling='5 per direction from first validation shard, ordered by SHA256(seed/config/source filename); fixed seed 20261108; no model-output selection; NOT uniform over entire dev',
  records=10,devtest_used=False,test_used=False,inventory=inventory,input_sha256=sha(p),
  audio_seconds=sum(r['duration_seconds'] for r in rows),
  license='CoVoST2 CC-BY-NC-4.0 metadata; source Common Voice audio CC0; pilot evaluation only, not production corpus delivery',
  provenance='Third-party audio repack pinned and SHA256 verified; selected source filenames/splits/translation references checked against official TSV; source transcripts from repack Common Voice metadata')
 (OUT/'sample_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 for name in ['covost2_official.py','covost_facebook_covost2.json','covost_fixie-ai_covost2.json','covost_zh_tree.json','covost_en_tree.json']:
  shutil.copyfile(Path('/data/lsr/tmp')/name,OUT/'upstream'/name)
 print('Prepared',len(rows),'records, seconds',manifest['audio_seconds'],flush=True)

if __name__=='__main__':main()
