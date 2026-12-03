"""Freeze a deterministic 20-pair FLORES-200 dev sample; never use devtest."""
import hashlib,json,tarfile
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path('/data/lsr/dataflow')
DATA=ROOT/'datasets/flores200'
OUT=ROOT/'evidence/translation/flores200_dev_pilot'
SOURCE='https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz'
def sha(b):return hashlib.sha256(b).hexdigest()
def freeze(path,data):
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():
  if path.read_bytes()!=data:raise ValueError('Frozen file differs: '+str(path))
 else:path.write_bytes(data)
def prepare():
 archive=DATA/'flores200_dataset.tar.gz'
 if not archive.exists():
  source=Path('/data/lsr/tmp/flores_pilot/flores200_dataset.tar.gz.part')
  with tarfile.open(source,'r:gz') as t:t.getmembers()
  DATA.mkdir(parents=True,exist_ok=True);source.rename(archive)
 with tarfile.open(archive,'r:gz') as t:
  for name in ['README','dev/eng_Latn.dev','dev/zho_Hans.dev','metadata_dev.tsv']:
   member=t.getmember('./flores200_dataset/'+name)
   if not member.isfile():raise ValueError('Not a regular source file')
   freeze(DATA/name,t.extractfile(member).read())
 en=(DATA/'dev/eng_Latn.dev').read_text().splitlines();zh=(DATA/'dev/zho_Hans.dev').read_text().splitlines()
 assert len(en)==len(zh)==997
 seed='flores200-zh-en-dev-pilot-20-v1'
 ids=sorted(sorted(range(1,998),key=lambda i:sha(f'{seed}:{i}'.encode()))[:20])
 rows=[]
 for i in ids:
  for direction,source,target in [('zh-en',zh[i-1],en[i-1]),('en-zh',en[i-1],zh[i-1])]:
   rows.append(dict(sample_id=f'dev-{i:04d}',dataset='flores200',split='development',official_split='dev',
       direction=direction,source=source,references=[target],source_line=i,
       source_language='zho_Hans' if direction=='zh-en' else 'eng_Latn',target_language='eng_Latn' if direction=='zh-en' else 'zho_Hans'))
 freeze(OUT/'input.jsonl',(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)).encode())
 plan=dict(source_url=SOURCE,archive_sha256=sha(archive.read_bytes()),archive_bytes=archive.stat().st_size,
   source_files={name:sha((DATA/name).read_bytes()) for name in ['README','dev/eng_Latn.dev','dev/zho_Hans.dev','metadata_dev.tsv']},
   selection='Lowest SHA256(seed:1-based-line-id), then source order; no length/quality/reference-based filtering',
   seed=seed,line_ids=ids,total_dev_pairs=997,selected_pairs=20,requests=40,devtest_used=False,
   authorized_budget_cny=5,model='gpt-5.6-sol',input_sha256=sha((OUT/'input.jsonl').read_bytes()),
   interpretation='Development pilot only, not a full benchmark result; current BLEU is not FLORES spBLEU')
 freeze(OUT/'sample_manifest.json',(json.dumps(plan,ensure_ascii=False,indent=2)+'\n').encode())
 print(json.dumps(dict(pairs=len(ids),requests=len(rows),line_ids=ids,max_source_utf8_bytes=max(len(r['source'].encode()) for r in rows)),ensure_ascii=False))
if __name__=='__main__':prepare()
