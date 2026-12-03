"""Download only: one curl at a time, pinned files, bounded-memory verification."""
import json,hashlib,fcntl,subprocess
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path('/data/lsr');OUT=ROOT/'dataflow/evidence/translation/qwen25_local_pilot';MODEL=ROOT/'models/Qwen2.5-1.5B-Instruct';REV='989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
def save(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def digest(p,git=False):
 h=hashlib.sha1() if git else hashlib.sha256()
 if git:h.update(f'blob {p.stat().st_size}\0'.encode())
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 OUT.mkdir(parents=True,exist_ok=True);MODEL.mkdir(parents=True,exist_ok=True)
 with (OUT/'download.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  items=[x for x in json.loads((ROOT/'tmp/qwen25_15b_tree.json').read_text()) if x['type']=='file' and not x['path'].startswith('.')]
  save(OUT/'source_manifest.json',dict(repository='Qwen/Qwen2.5-1.5B-Instruct',revision=REV,files=items))
  results=[]
  try:
   for item in items:
    p=MODEL/item['path'];part=p.with_suffix(p.suffix+'.part');expected=item.get('lfs',{}).get('oid',item['oid']);git='lfs' not in item
    save(OUT/'status.json',dict(stage='downloading',file=item['path'],completed=len(results),total=len(items),total_bytes=sum(x['size'] for x in items),model_loaded=False))
    if not p.exists():
     subprocess.run(['curl','-fLsS','--connect-timeout','15','--max-time','1800','--retry','2','-C','-','-o',str(part),f'https://hf-mirror.com/Qwen/Qwen2.5-1.5B-Instruct/resolve/{REV}/{item["path"]}?download=true'],check=True)
     if part.stat().st_size!=item['size'] or digest(part,git)!=expected:raise RuntimeError('File integrity failed: '+item['path'])
     part.replace(p)
    if p.stat().st_size!=item['size'] or digest(p,git)!=expected:raise RuntimeError('File integrity failed: '+item['path'])
    results.append(dict(path=item['path'],bytes=p.stat().st_size,sha256=digest(p)));print('verified',item['path'],flush=True)
   save(MODEL/'local_manifest.json',dict(repository='Qwen/Qwen2.5-1.5B-Instruct',revision=REV,files=results))
   save(OUT/'status.json',dict(stage='download_complete',files=len(results),bytes=sum(x['bytes'] for x in results),model_loaded=False,service_started=False,updated_at=datetime.now(timezone.utc).isoformat()))
  except BaseException as exc:
   save(OUT/'status.json',dict(stage='interrupted_or_failed',error_type=type(exc).__name__,completed=len(results),model_loaded=False,resume_supported=True));raise
if __name__=='__main__':main()
