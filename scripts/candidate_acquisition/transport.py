"""Bounded, checksum-verified downloads; existing complete files are reused."""
import hashlib, json, os, subprocess, sys
from pathlib import Path

BASE=Path('/data/lsr')
TMP=BASE/'tmp/candidate_acquisition'
CACHE=BASE/'.cache/dataflow_downloads/candidates'
CACHE.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(BASE/'dataflow/scripts/quota_acquisition_20261101'))
from lfs_transport import get_links

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def download_hf(repo, record, destination):
 p=Path(destination);p.parent.mkdir(parents=True,exist_ok=True)
 size=record['size'];digest=record['lfs']['oid']
 if p.exists():
  assert p.stat().st_size==size and sha(p)==digest, 'Existing file differs; preserved'
  return p
 names={'facebook/multilingual_librispeech':'mls','AISHELL/AISHELL-4':'aishell4','Bingsu/zeroth-korean':'zeroth','linagora/SUMM-RE':'summ_re','EaseZh/magicdata_ramc':'ramc'}
 revision='1fe937899f828af822293d05e086200946088bdf' if repo=='kresnik/zeroth_korean' else json.loads((TMP/(names[repo]+'.source')).read_text())['sha']
 url=f'https://hf-mirror.com/datasets/{repo}/resolve/{revision}/'+record['path']
 config=TMP/(digest+'.curl.conf');config.write_text('url = '+json.dumps(url)+'\n');config.chmod(0o600)
 part=p.with_suffix(p.suffix+'.part')
 for attempt in range(4):
  args=['/usr/bin/curl','-fLsS','--connect-timeout','20','--max-time','600','--retry','2',
        '--max-filesize',str(size),'-C','-','-K',str(config),'-o',str(part)]
  result=subprocess.run(args,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
  if part.exists() and part.stat().st_size==size:
   assert sha(part)==digest,'Source hash mismatch; partial retained'
   part.rename(p);return p
  print(json.dumps({'file':p.name,'attempt':attempt,'curl_exit':result.returncode,'received_bytes':part.stat().st_size if part.exists() else 0}),flush=True)
 raise RuntimeError('Download incomplete: '+p.name)

def download_url(url,p,max_bytes=20000000):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():return p
 part=p.with_suffix(p.suffix+'.part')
 r=subprocess.run(['/usr/bin/curl','-fLsS','--connect-timeout','15','--max-time','90','--retry','2','--max-filesize',str(max_bytes),url,'-o',str(part)],capture_output=True)
 if r.returncode:raise RuntimeError('Public metadata fetch failed: '+p.name+' code '+str(r.returncode))
 part.rename(p);return p

if __name__=='__main__':
 os.umask(0o077)
 tree=json.loads((TMP/'mls_tree.json').read_text())
 record=next(x for x in tree if x.get('path')=='french/9_hours-00000-of-00001.parquet')
 p=download_hf('facebook/multilingual_librispeech',record,CACHE/'mls_french_9_hours.parquet')
 print(json.dumps({'file':str(p),'sha256':sha(p),'bytes':p.stat().st_size}),flush=True)
