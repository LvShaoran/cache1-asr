import concurrent.futures,json,subprocess
from transport import TMP
TASKS={
 'ami_annotations_http': 'http://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip',
 'ami_annotations_alt': 'https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip?download=1',
 'icsi_transcripts': 'https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_original_transcripts.zip',
 'ami_example_audio': 'https://groups.inf.ed.ac.uk/ami/AMIsignals/EN2001a/audio/EN2001a.Mix-Headset.wav',
 'zeroth_named': 'https://hf-mirror.com/api/datasets/kresnik/zeroth_korean',
}
def one(item):
 name,url=item;p=TMP/(name+'.probe')
 r=subprocess.run(['/usr/bin/curl','-fLsS','--connect-timeout','10','--max-time','40','--range','0-65535','--max-filesize','2000000',url,'-o',str(p),'-w','%{http_code}'],capture_output=True,text=True)
 return {'source':name,'code':r.returncode,'http':r.stdout,'bytes':p.stat().st_size if p.exists() else 0}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(one,TASKS.items()):print(json.dumps(result),flush=True)
