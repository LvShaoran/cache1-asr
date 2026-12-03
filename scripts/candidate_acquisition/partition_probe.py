import concurrent.futures,json
from transport import TMP,download_url
TASKS={
 'ami_partitions.html':'https://groups.inf.ed.ac.uk/ami/corpus/partitions.shtml',
 'icsi_partitions.html':'https://groups.inf.ed.ac.uk/ami/icsi/partitions.shtml',
 'icsi_github_dir.json':'https://api.github.com/repos/kaldi-asr/kaldi/contents/egs/icsi/s5/local',
 'ami_github_dir.json':'https://api.github.com/repos/kaldi-asr/kaldi/contents/egs/ami/s5/local',
 'zeroth_original_api.json':'https://hf-mirror.com/api/datasets/kresnik/zeroth_korean/tree/1fe937899f828af822293d05e086200946088bdf?recursive=true&limit=1000',
}
def one(item):
 name,url=item
 try:
  p=download_url(url,TMP/name,2000000);return {'file':name,'bytes':p.stat().st_size}
 except Exception as e:return {'file':name,'error':str(e)}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(one,TASKS.items()):print(json.dumps(result),flush=True)
