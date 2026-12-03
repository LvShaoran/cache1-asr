"""Standard anonymous Git LFS batch transport; keep temporary signed URLs out of reports."""
import json
import base64
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit,parse_qs,unquote
TMP=Path('/data/lsr/tmp/quota_acquisition_20261101/lfs_private')
TMP.mkdir(exist_ok=True,mode=0o700)

def origin_url(href):
    u=urlsplit(href)
    if not u.hostname.endswith('.cdn.hf-mirror.org'):return href
    q=parse_qs(u.query)
    s=q['Policy'][0].replace('-','+').replace('_','=').replace('~','/');s+='='*((-len(s))%4)
    resource=json.loads(base64.b64decode(s))['Statement'][0]['Resource'];v=urlsplit(resource)
    assert v.scheme=='https' and v.hostname=='us.aws.cdn.hf.co' and '*' not in resource
    # CloudFront's resource query must retain its exact original percent encoding.
    # Hash-Algorithm is a signature parameter and is required for SHA256 signatures.
    auth='&'.join(x for x in u.query.split('&') if unquote(x.split('=',1)[0]) in {'Expires','Policy','Signature','Key-Pair-Id','Hash-Algorithm'})
    return resource+('&' if '?' in resource else '?')+auth

def get_links(records,repo,round_number):
    result={}
    expected_all={r['source_audio_sha256']:r['source_bytes'] for r in records}
    for f in TMP.glob('*.response.json'):
        for o in json.loads(f.read_text()).get('objects',[]):
            if o['oid'] not in expected_all or o.get('error'):continue
            d=o.get('actions',{}).get('download',{})
            if d.get('header') or not d.get('href'):continue
            expires=int(parse_qs(urlsplit(d['href']).query).get('Expires',['0'])[0])
            if expires>time.time()+600 and o['size']==expected_all[o['oid']]:result[o['oid']]=origin_url(d['href'])
    records=[r for r in records if r['source_audio_sha256'] not in result]
    print(json.dumps({'reused_unexpired_transport_addresses':len(result),'remaining_address_lookups':len(records)}),flush=True)
    for i in range(0,len(records),500):
        batch=records[i:i+500];prefix=TMP/f'round{round_number}_{int(time.time())}_batch{i//500:03d}'
        req=prefix.with_suffix('.request.json');resp=prefix.with_suffix('.response.json')
        req.write_text(json.dumps({'operation':'download','transfers':['basic'],'objects':[{'oid':r['source_audio_sha256'],'size':r['source_bytes']} for r in batch],'hash_algo':'sha256'}));req.chmod(0o600)
        p=subprocess.run(['/usr/bin/curl','-fLsS','--retry','3','--retry-max-time','120','--connect-timeout','15','--max-time','60','-H','Accept: application/vnd.git-lfs+json','-H','Content-Type: application/vnd.git-lfs+json','--data-binary','@'+str(req),'https://hf-mirror.com/datasets/'+repo+'.git/info/lfs/objects/batch','-o',str(resp)],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        if p.returncode:raise RuntimeError('LFS batch transport failed; return code '+str(p.returncode))
        resp.chmod(0o600);data=json.loads(resp.read_text());expected={r['source_audio_sha256']:r['source_bytes'] for r in batch}
        assert {o['oid'] for o in data['objects']}==set(expected)
        for o in data['objects']:
            assert o['size']==expected[o['oid']] and not o.get('error')
            d=o['actions']['download'];assert not d.get('header'),'Unexpected credential header; inspect without printing it'
            assert urlsplit(d['href']).scheme=='https'
            result[o['oid']]=origin_url(d['href'])
        print(json.dumps({'lfs_batch_objects':len(batch),'resolved_objects':len(result)}),flush=True)
        time.sleep(.2)
    return result

def write_config(records,links,round_number):
    p=TMP/f'transfers_round{round_number}.curl.conf'
    def quote(s):return s.replace('\\','\\\\').replace('"','\\"')
    p.write_text(''.join('url = "'+quote(links[r['source_audio_sha256']])+'"\noutput = "'+quote(r['audio_path']+'.part')+'"\n' for r in records));p.chmod(0o600)
    return p
