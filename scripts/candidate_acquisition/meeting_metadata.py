"""Fetch bounded official meeting annotations and public split definitions."""
import concurrent.futures,json
from transport import TMP,download_url
TASKS={
 'icsi_download.html':('https://groups.inf.ed.ac.uk/ami/icsi/download/',2000000),
 'ami_manual.zip':('https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip?download=1',35000000),
 'icsi_full_transcripts.zip':('http://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_original_transcripts.zip',20000000),
 'icsi_data_split.py':('https://hf-mirror.com/datasets/edinburghcstr/icsi/resolve/main/icsi.py',1000000),
 'ami_data_split.py':('https://hf-mirror.com/datasets/edinburghcstr/ami/resolve/main/ami.py',1000000),
 'icsi_kaldi.sh':('https://cdn.jsdelivr.net/gh/kaldi-asr/kaldi@master/egs/icsi/s5/local/icsi_data_prep.sh',1000000),
 'ami_kaldi.sh':('https://cdn.jsdelivr.net/gh/kaldi-asr/kaldi@master/egs/ami/s5/local/ami_split_train_dev_test.sh',1000000),
}
def one(item):
 name,(url,budget)=item
 try:
  p=download_url(url,TMP/name,budget);return {'name':name,'bytes':p.stat().st_size}
 except Exception as e:return {'name':name,'error':str(e)}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(one,TASKS.items()):print(json.dumps(result),flush=True)
