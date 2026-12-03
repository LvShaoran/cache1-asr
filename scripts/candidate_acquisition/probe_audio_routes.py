import concurrent.futures,json,subprocess
from transport import TMP
urls={
 'ami_mirror':'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/EN2001a/audio/EN2001a.Headset-0.wav',
 'ami_mirror_query':'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/EN2001a/audio/EN2001a.Headset-0.wav?download=1',
 'icsi_query':'https://groups.inf.ed.ac.uk/ami/ICSIsignals/NXT/Bdb001.interaction.wav?download=1',
 'icsi_http':'http://groups.inf.ed.ac.uk/ami/ICSIsignals/NXT/Bdb001.interaction.wav',
}
def one(item):
 name,url=item
 r=subprocess.run(['/usr/bin/curl','-fLsS','--connect-timeout','10','--max-time','35','--range','0-65535','--max-filesize','1000000',url,'-o',str(TMP/(name+'.audio_probe')),'-w','%{http_code}'],capture_output=True,text=True)
 return {'name':name,'exit':r.returncode,'http':r.stdout}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for r in pool.map(one,urls.items()):print(json.dumps(r),flush=True)
