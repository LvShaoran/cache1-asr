"""Acquire the small TextGrid inventory before selecting any new meeting audio."""
from pathlib import Path
import concurrent.futures,hashlib,json,re
from transport import TMP,download_url

REG=Path('/data/lsr/dataflow/data_registry/aishell4/candidates')
REPO='AISHELL/AISHELL-4'
def get(item):
 p=REG/'upstream'/item['path']
 rev=json.loads((TMP/'aishell4.source').read_text())['sha']
 if item['path'].endswith('20200706_L_R001S01C01.TextGrid') and not p.exists():
  old=REG.parent/'pilot_20261030/raw/20200706_L_R001S01C01.TextGrid'
  p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(old.read_bytes())
 download_url(f'https://hf-mirror.com/datasets/{REPO}/resolve/{rev}/'+item['path'],p,1000000)
 b=p.read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==item['oid']
 text=b.decode('utf-8-sig')
 duration=float(re.search(r'^xmax\s*=\s*([0-9.]+)',text,re.M).group(1))
 speakers=re.findall(r'^\s*name\s*=\s*"([^"]+)"',text,re.M)
 return {'meeting_id':p.stem,'split':item['path'].split('/')[0],'duration_seconds':duration,'source_speaker_tiers':speakers,'textgrid_path':str(p),'sha256':hashlib.sha256(b).hexdigest()}

if __name__=='__main__':
 REG.mkdir(parents=True,exist_ok=True)
 tree=json.loads((TMP/'aishell4_tree.json').read_text())
 items=[x for x in tree if x['type']=='file' and x['path'].startswith('train') and x['path'].endswith('.TextGrid')]
 rows=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
  for row in pool.map(get,items):
   rows.append(row)
   if len(rows)%20==0:print(json.dumps({'textgrids':len(rows),'total':len(items)}),flush=True)
 p=REG/'metadata.jsonl';text=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
 if p.exists():assert p.read_text()==text
 else:p.write_text(text)
 print(json.dumps({'textgrids':len(rows),'hours':sum(r['duration_seconds'] for r in rows)/3600}),flush=True)
