"""Verified HTTP ranges with durable append-only partial progress for public audio."""
import hashlib,json,re,subprocess,time,datetime
from pathlib import Path
TMP=Path('/data/lsr/tmp/candidate_acquisition/ranges')
TMP.mkdir(parents=True,exist_ok=True)
class TransientDownloadError(RuntimeError):
 pass

def get_range(url,start,end,key,expected_etag=None,allow_partial=False):
 headers=TMP/(key+'.active.headers');tail=TMP/(key+'.active.tail')
 last={}
 for attempt in range(4):
  headers.unlink(missing_ok=True);tail.unlink(missing_ok=True)
  variant=url if attempt%2==0 else url+('&' if '?' in url else '?')+f'download=1&range={start}-{end}'
  extra=['-H','Accept-Encoding: identity']
  if expected_etag:extra+=['-H','If-Match: '+expected_etag]
  r=subprocess.run(['/usr/bin/curl','-fLsS','--connect-timeout','25','--max-time','180','--range',f'{start}-{end}',
       '--max-filesize',str(end-start+1),'-D',str(headers),*extra,variant,'-o',str(tail)],capture_output=True)
  h=headers.read_text(errors='replace') if headers.exists() else ''
  statuses=re.findall(r'(?im)^HTTP/\S+\s+(\d+)',h);code=int(statuses[-1]) if statuses else None
  tags=re.findall(r'(?im)^etag:\s*(.*?)\s*$',h);etag=tags[-1] if tags else None
  match=re.findall(r'(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$',h)
  if code==206 and match:
   a,b,total=map(int,match[-1]);n=tail.stat().st_size if tail.exists() else 0
   if expected_etag and etag!=expected_etag:raise AssertionError('Remote ETag changed; partial preserved for inspection')
   if a==start and b==min(end,total-1) and 0<n<=b-a+1 and (allow_partial or n==b-a+1) and r.returncode in [0,28,18]:
    return tail.read_bytes(),total,etag
  last=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),key=key,offset=start,http_status=code,curl_exit=r.returncode,attempt=attempt+1)
  print(json.dumps(dict(event='range_retry',**last)),flush=True)
  if attempt<3:time.sleep([5,15,45][attempt])
 raise TransientDownloadError(f'Temporary HTTP transfer failure for {key} at {start}: HTTP={last.get("http_status")}, curl={last.get("curl_exit")}')
def download(url,p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():return p
 key=hashlib.sha256(url.encode()).hexdigest()[:20]
 first,total,etag=get_range(url,0,65535,key);assert len(first)==65536 and first[:4] in [b'RIFF',b'RF64']
 part=p.with_suffix('.wav.part');receipt=p.with_suffix('.download.json')
 if part.exists() and part.stat().st_size:
  length=part.stat().st_size;assert length<=total
  with part.open('rb') as f:prefix=f.read(min(len(first),length))
  assert prefix==first[:len(prefix)],'Partial prefix mismatch; preserve for inspection'
  start=max(0,length-65536);boundary,other_total,_=get_range(url,start,length-1,key,etag)
  assert other_total==total,'Remote length changed; partial preserved'
  with part.open('rb') as f:f.seek(start);local=f.read()
  assert boundary==local,'Partial suffix mismatch; preserve for inspection'
 else:part.write_bytes(first)
 print(json.dumps({'event':'resume_audio','file':p.name,'received_bytes':part.stat().st_size,'total_bytes':total}),flush=True)
 while part.stat().st_size<total:
  start=part.stat().st_size;end=min(total-1,start+4*1024*1024-1)
  b,n,_=get_range(url,start,end,key,etag,allow_partial=True);assert n==total
  with part.open('ab') as f:f.write(b);f.flush()
  receipt.write_text(json.dumps({'url':url,'etag':etag,'total_bytes':total,'received_bytes':part.stat().st_size,'range_validation':True,'status':'downloading'})+'\n')
 assert part.stat().st_size==total
 part.rename(p);receipt.write_text(json.dumps({'url':url,'etag':etag,'total_bytes':total,'received_bytes':total,'range_validation':True,'status':'transfer_complete_pending_decode'})+'\n')
 return p
