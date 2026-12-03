"""Bounded, resumable, anonymous acquisition of the pinned train-clean-100 archive."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path('/data/lsr')
CACHE = ROOT / '.cache/dataflow_downloads/librispeech_2dd4206a'
CACHE.mkdir(parents=True, exist_ok=True)
SIZE = 6387309499
CHUNK = 32 * 1024 * 1024
EXPECTED = 'd4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2'
URL = 'https://hf-mirror.com/datasets/k2-fsa/LibriSpeech/resolve/2dd4206a992cd7a475e1ce2e82b708b014319152/train-clean-100.tar.gz'
REG = ROOT / 'dataflow/data_registry/librispeech/candidates_20261101'
ENV = dict(os.environ, TMPDIR=str(ROOT/'tmp'), TMP=str(ROOT/'tmp'), TEMP=str(ROOT/'tmp'), XDG_CACHE_HOME=str(ROOT/'.cache'), HF_HOME=str(ROOT/'.cache/huggingface'), PYTHONDONTWRITEBYTECODE='1')

def existing_transport_url():
    # Reuse the anonymous object's unexpired CDN redirect; do not resolve the same object per range.
    from urllib.parse import urlsplit,parse_qs
    for f in sorted(CACHE.glob('*.headers'),key=lambda f:f.stat().st_mtime,reverse=True):
        t=f.read_text(errors='replace')
        if not re.search(r'^HTTP/\S+ 206',t,re.M):continue
        links=re.findall(r'^location:\s*(https?://[^\r\n]+)',t,re.I|re.M)
        if links:
            u=links[-1];q=parse_qs(urlsplit(u).query)
            if int(q.get('Expires',['0'])[0])>time.time()+600:return u
    raise RuntimeError('No reusable unexpired CDN redirect; refresh source metadata once before retry')

TRANSPORT_URL=None

def digest(p, name='sha256'):
    h = hashlib.new(name)
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def chunk(i):
    start = i*CHUNK
    end = min(SIZE, start+CHUNK)-1
    p = CACHE/f'{i:04d}.chunk'
    receipt = CACHE/f'{i:04d}.json'
    if p.exists() and receipt.exists():
        old = json.loads(receipt.read_text())
        if p.stat().st_size == end-start+1 and digest(p) == old['sha256']: return i
        raise RuntimeError(f'Previously completed chunk changed: {i}')
    probe = ROOT/'.cache/dataflow_downloads/libri_probe.part'
    if i == 0 and probe.exists() and probe.stat().st_size == CHUNK:
        p.write_bytes(probe.read_bytes())
        assert digest(p) == digest(probe)
    else:
        partial = CACHE/f'{i:04d}.partial'
        for attempt in range(12):
            offset=partial.stat().st_size if partial.exists() else 0
            assert offset<=end-start+1
            if offset==end-start+1:
                partial.replace(p);break
            req_start=start+offset
            headers = CACHE/f'{i:04d}.resume.headers'
            tail=CACHE/f'{i:04d}.tail'
            cmd = ['/usr/bin/curl','-fLsS','--connect-timeout','20','--max-time','120','--max-filesize',str(end-req_start+1),'--range',f'{req_start}-{end}', '-D',str(headers),TRANSPORT_URL, '-o',str(tail)]
            r = subprocess.run(cmd,env=ENV,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            text = headers.read_text(errors='replace') if headers.exists() else ''
            ranges = re.findall(r'(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$',text)
            valid=ranges and tuple(map(int,ranges[-1])) == (req_start,end,SIZE)
            if valid and tail.exists() and tail.stat().st_size<=end-req_start+1:
                with partial.open('ab') as out,tail.open('rb') as f:
                    for b in iter(lambda:f.read(1024*1024),b''):out.write(b)
                tail.unlink()
                if partial.stat().st_size==end-start+1:
                    partial.replace(p);break
            # Error messages may contain redirected URLs; keep user-facing output sanitized.
            print(json.dumps({'chunk':i,'attempt':attempt,'curl_exit':r.returncode,'valid_range':bool(ranges)}),flush=True)
            retry=re.findall(r'(?im)^retry-after:\s*(\d+)',text)
            time.sleep(min(60,max(int(retry[-1]) if retry else 2,2**min(attempt,5))))
        else: raise RuntimeError(f'Chunk {i} failed after bounded retries')
    receipt.write_text(json.dumps({'start':start,'end':end,'total':SIZE,'sha256':digest(p)}))
    print(json.dumps({'completed_chunk':i,'bytes':p.stat().st_size}),flush=True)
    return i

def main():
    global TRANSPORT_URL
    archive = CACHE/'train-clean-100.tar.gz'
    if not archive.exists():
        if any(not (CACHE/f'{i:04d}.chunk').exists() for i in range((SIZE+CHUNK-1)//CHUNK)):
            TRANSPORT_URL=existing_transport_url()
        with cf.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(chunk,range((SIZE+CHUNK-1)//CHUNK)))
        output = CACHE/'train-clean-100.assembling'
        with output.open('wb') as out:
            for i in range((SIZE+CHUNK-1)//CHUNK):
                with (CACHE/f'{i:04d}.chunk').open('rb') as f:
                    for b in iter(lambda:f.read(1024*1024),b''):out.write(b)
        assert output.stat().st_size == SIZE
        assert digest(output) == EXPECTED, 'Full archive SHA256 mismatch; evidence retained'
        output.replace(archive)
    assert digest(archive) == EXPECTED
    md5 = digest(archive,'md5')
    assert md5 == '2a93770f6d5c6c964bc36631d331a522'
    result = {'status':'archive_verified','archive_path':str(archive),'bytes':SIZE,'sha256':EXPECTED,'official_md5':md5,'verified_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    (REG/'download_status.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__ == '__main__':
    os.umask(0o077)
    try: main()
    except Exception as e:
        (REG/'download_status.json').write_text(json.dumps({'status':'failed','error':str(e)},indent=2)+'\n')
        raise
