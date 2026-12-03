"""Fetch the single train archive required by RAMC's published layout; never dev/test."""
import json
from transport import TMP,CACHE,download_hf,sha
if __name__=='__main__':
 item=next(r for r in json.loads((TMP/'ramc_tree.json').read_text()) if r['path']=='train.tar.gz')
 p=download_hf('EaseZh/magicdata_ramc',item,CACHE/'ramc_train.tar.gz')
 print(json.dumps({'status':'archive_sha256_verified','bytes':p.stat().st_size,'sha256':sha(p)}),flush=True)
