import concurrent.futures,json
from transport import TMP,download_url
TASKS={
 'icsi_kaldi_api.json':'https://api.github.com/repos/kaldi-asr/kaldi/contents/egs/icsi/s5/local/icsi_data_prep.sh',
 'ami_kaldi_api.json':'https://api.github.com/repos/kaldi-asr/kaldi/contents/egs/ami/s5/local/ami_split_train_dev_test.sh',
 'zeroth_named_README.md':'https://hf-mirror.com/datasets/kresnik/zeroth_korean/resolve/1fe937899f828af822293d05e086200946088bdf/README.md',
 'aishell4_official.html':'https://www.openslr.org/111/',
}
def one(item):
 name,url=item
 try:
  p=download_url(url,TMP/name,2000000);return {'file':name,'bytes':p.stat().st_size}
 except Exception as e:return {'file':name,'error':str(e)}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(one,TASKS.items()):print(json.dumps(result),flush=True)
