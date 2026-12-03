"""Resumable, pinned Qwen3-4B acquisition; no inference or paid API calls."""
import concurrent.futures
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

REV = '1cfa9a7208912126459214e8b04321603b3df60c'
MODEL = Path('/data/lsr/models/Qwen3-4B')
OUT = Path('/data/lsr/dataflow/evidence/translation/covost2_local_pilot')

def sha(path, git=False):
    h=hashlib.sha1() if git else hashlib.sha256()
    if git: h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def save(path, value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def get(item):
    path=MODEL/item['path'];part=path.with_suffix(path.suffix+'.part')
    expected=item.get('lfs',{}).get('oid',item['oid']);git='lfs' not in item
    if not path.exists():
        subprocess.run(['curl','-fLsS','--connect-timeout','20','--max-time','7200',
            '--retry','4','--retry-delay','3','-C','-','-o',str(part),
            f'https://hf-mirror.com/Qwen/Qwen3-4B/resolve/{REV}/{item["path"]}?download=true'],check=True)
        assert part.stat().st_size==item['size'] and sha(part,git)==expected, item['path']
        part.replace(path)
    assert path.stat().st_size==item['size'] and sha(path,git)==expected, item['path']
    print('verified',item['path'],path.stat().st_size,flush=True)
    return dict(path=item['path'],bytes=path.stat().st_size,sha256=sha(path))

def main():
    MODEL.mkdir(exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'download.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        items=json.loads(Path('/data/lsr/tmp/qwen3_4b_tree.json').read_text())
        files=[i for i in items if i['type']=='file' and not i['path'].startswith('.')]
        save(OUT/'download_status.json',dict(stage='downloading',revision=REV,expected_bytes=sum(i['size'] for i in files)))
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                results=list(pool.map(get,files))
            save(MODEL/'local_manifest.json',dict(repository='Qwen/Qwen3-4B',revision=REV,files=results))
            save(OUT/'download_status.json',dict(stage='complete',revision=REV,files=len(results),bytes=sum(i['bytes'] for i in results),updated_at=datetime.now(timezone.utc).isoformat()))
        except Exception as exc:
            save(OUT/'download_status.json',dict(stage='failed',error_type=type(exc).__name__,resume_supported=True));raise

if __name__=='__main__':main()
