import base64,concurrent.futures,hashlib,json
from pathlib import Path
from transport import TMP,CACHE,download_hf,download_url
def split(ds):
 tree=json.loads((TMP/(ds+'_github_dir.json')).read_text())
 for name in ['split_train.orig','split_dev.orig','split_eval.orig','split_REAMDE.txt']:
  item=next(r for r in tree if r['name']==name)
  p=download_url(item['url'],TMP/(ds+'_'+name+'.api.json'))
  d=json.loads(p.read_text());b=base64.b64decode(d['content']);assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==item['sha']
  (TMP/(ds+'_'+name)).write_bytes(b)
 return {'source':ds,'split_files':4}
def zeroth():
 tree=json.loads((TMP/'zeroth_original_api.json').read_text());pool=[x for x in tree if x['type']=='file' and '/train-' in x['path']]
 pool.sort(key=lambda r:hashlib.sha256(('capacity-candidates-v1:'+r['path']).encode()).hexdigest())
 selected=pool[:2]
 reg=Path('/data/lsr/dataflow/data_registry/zeroth/candidates');reg.mkdir(parents=True,exist_ok=True)
 plan={'repo':'kresnik/zeroth_korean','revision':'1fe937899f828af822293d05e086200946088bdf','selected_shards':selected,'selection':'First two train shards by fixed SHA256 order; source fields retain speaker_id. Bounded subset, not whole-corpus representativeness.','candidate_budget_hours':3.9,'target_hours':3,'test_audio_downloaded':False}
 p=reg/'source_pool.frozen.json'
 if p.exists():assert json.loads(p.read_text())==plan
 else:p.write_text(json.dumps(plan,indent=2)+'\n')
 for item in selected:download_hf('kresnik/zeroth_korean',item,CACHE/('zeroth_'+Path(item['path']).name))
 return {'source':'zeroth','verified_train_shards':len(selected)}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  futures=[pool.submit(split,ds) for ds in ['ami','icsi']]+[pool.submit(zeroth)]
  for f in futures:
   try:print(json.dumps(f.result()),flush=True)
   except Exception as e:print(json.dumps({'error':str(e)}),flush=True)
