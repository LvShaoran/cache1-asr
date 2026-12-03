"""Check normal Baidu share access using public extraction code; no login bypass."""
import json
import os
from pathlib import Path
from urllib.parse import unquote
import shutil
import requests
from datetime import datetime,timezone

BASE=Path('/data/lsr');PRIVATE=BASE/'tmp/kespeech_download'
OUT=BASE/'dataflow/evidence/capacity/production_1000h/kespeech_acquisition'

def main():
    s=requests.Session();s.headers['User-Agent']='Mozilla/5.0'
    cookies=json.loads((PRIVATE/'cookies.json').read_text())
    for k,v in cookies.items():s.cookies.set(k,v,domain='.baidu.com')
    d=json.loads((PRIVATE/'share_data.json').read_text());url='https://pan.baidu.com/s/1VaHniaQDVht30TZg3RAwCA'
    s.headers['Referer']=url
    found=[];queue=[d['file_list'][0]['path']];probes=[]
    while queue:
        path=queue.pop(0)
        r=s.get('https://pan.baidu.com/share/list',params={'uk':d['share_uk'],'shareid':d['shareid'],'dir':path,
            'page':1,'num':100,'order':'name','desc':0,'showempty':0,'web':1,'channel':'chunlei','clienttype':0},timeout=30)
        a=r.json();probes.append(dict(operation='list',http=r.status_code,errno=a.get('errno'),path=path))
        if a.get('errno')!=0:break
        for f in a.get('list',[]):
            if f['isdir']:queue.append(f['path'])
            else:found.append({k:f.get(k) for k in ['fs_id','path','server_filename','size','md5']})
        assert len(queue)<20 and len(found)<100
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'file_list.json').write_text(json.dumps(found,ensure_ascii=False,indent=2))
    status=dict(stage='download_access_pending',updated_at=datetime.now(timezone.utc).isoformat(),files=len(found),
        archive_bytes=sum(f['size'] for f in found),free_bytes=shutil.disk_usage(BASE).free,minimum_free_bytes=500*1024**3,
        probes=probes,downloaded_audio_bytes=0)
    if found:
        f=min(found,key=lambda x:x['size'])
        params={'shareid':d['shareid'],'uk':d['share_uk'],'channel':'chunlei','web':1,'clienttype':0,'app_id':250528}
        body={'encrypt':0,'product':'share','uk':d['share_uk'],'primaryid':d['shareid'],'fid_list':json.dumps([f['fs_id']]),
              'extra':json.dumps({'sekey':unquote(cookies.get('BDCLND',''))})}
        r=s.post('https://pan.baidu.com/api/sharedownload',params=params,data=body,timeout=30)
        try:a=r.json()
        except ValueError:a={}
        probe=dict(operation='sharedownload',http=r.status_code,errno=a.get('errno'),errmsg=a.get('errmsg'),has_dlink=bool(a.get('list') and a['list'][0].get('dlink')))
        probes.append(probe)
        if probe['has_dlink']:
            status.update(stage='download_link_available',reason='Public standard share download link returned; ready for bounded acquisition')
            p=PRIVATE/'download_probe.json';p.write_text(json.dumps(a));os.chmod(p,0o600)
        else:status.update(stage='blocked_download_access',reason='Share listing available, but standard sharedownload did not return a download link; authenticated client or user transfer required')
    else:status.update(stage='blocked_share_listing',reason='Normal share API did not return file list')
    (OUT/'status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2));print(json.dumps(status,ensure_ascii=False))

if __name__=='__main__':main()
