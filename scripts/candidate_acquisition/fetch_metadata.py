"""Bounded source metadata acquisition; no audio. Updated 2026-11-01."""
from pathlib import Path
import json, subprocess, concurrent.futures
OUT=Path('/data/lsr/tmp/candidate_acquisition')
tasks={}
for name,repo,sub in [('aishell4','AISHELL/AISHELL-4',''),('mls','facebook/multilingual_librispeech','french'),('zeroth','Bingsu/zeroth-korean','data'),('summ_re','linagora/SUMM-RE','data/train'),('ramc','EaseZh/magicdata_ramc','')]:
    d=json.loads((OUT/(name+'.source')).read_text());rev=d['sha']
    tasks[name+'_tree.json']=f'https://hf-mirror.com/api/datasets/{repo}/tree/{rev}/{sub}?recursive=true&limit=1000'
    if name!='ramc':tasks[name+'_README.md']=f'https://hf-mirror.com/datasets/{repo}/resolve/{rev}/README.md'
tasks.update({
 'icsi_page.html':'https://groups.inf.ed.ac.uk/ami/icsi/',
 'ami_page.html':'https://groups.inf.ed.ac.uk/ami/download/',
 'icsi_kaldi.sh':'https://raw.githubusercontent.com/kaldi-asr/kaldi/master/egs/icsi/s5/local/icsi_data_prep.sh',
 'ami_kaldi.sh':'https://raw.githubusercontent.com/kaldi-asr/kaldi/master/egs/ami/s5/local/ami_split_train_dev_test.sh',
 'zeroth_official.html':'https://www.openslr.org/40/',
 'ramc_official.html':'https://www.openslr.org/123/',
})
def get(item):
 name,url=item;p=OUT/name
 if p.exists():return {'file':name,'cached':True,'bytes':p.stat().st_size}
 r=subprocess.run(['/usr/bin/curl','-fLsS','--connect-timeout','15','--max-time','50',url,'-o',str(p)],capture_output=True)
 return {'file':name,'returncode':r.returncode,'bytes':p.stat().st_size if p.exists() else 0}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(get,tasks.items()):print(json.dumps(result),flush=True)
