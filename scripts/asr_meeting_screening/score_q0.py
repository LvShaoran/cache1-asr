"""CPU q0 scoring with exact frozen scorer, per-segment caching and checkpoints."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import time

for k,v in {'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','CUDA_VISIBLE_DEVICES':'',
            'TMPDIR':'/data/lsr/tmp','HF_HOME':'/data/lsr/.cache/huggingface','NUMBA_CACHE_DIR':'/data/lsr/.cache/numba',
            'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'}.items():os.environ[k]=v
from prepare import ROOT,read,save,sha

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--lane',type=int,choices=[0,1],required=True);args=ap.parse_args()
    p=read(ROOT/'protocol.json');assert sha(p['q0_scorer'])==p['q0_scorer_sha256']
    cases=read(ROOT/'cases.json');groups={}
    for c in cases:
        if c['q0_available'] and int(hashlib.sha256(c['q0_segment_key'].encode()).hexdigest(),16)%2==args.lane:
            groups.setdefault(c['q0_segment_key'],[]).append(c)
    output=ROOT/'q0';output.mkdir(exist_ok=True);began=time.monotonic()
    total=sum(map(len,groups.values()));status=dict(stage='loading',lane=args.lane,total=total,done=0,model_calls='local forward only')
    save(output/f'status_{args.lane}.json',status)
    spec=importlib.util.spec_from_file_location('frozen_q0',p['q0_scorer']);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    scorer=mod.Scorer();save(output/f'self_test_{args.lane}.json',scorer.self_test())
    (output/'segments').mkdir(exist_ok=True);(output/'cases').mkdir(exist_ok=True)
    try:
        for key,items in groups.items():
            segkey=hashlib.sha256(key.encode()).hexdigest()[:24];segpath=output/'segments'/(segkey+'.json')
            c=items[0];assert sha(c['audio_path'])==c['audio_sha256']
            unfinished=[r for r in items if not (output/'cases'/(r['candidate_id']+'.json')).exists()]
            if not unfinished:
                status['done']+=len(items);continue
            codes=scorer.encode(c['audio_path'])
            if segpath.exists():
                cached=read(segpath);assert cached['audio_sha256']==c['audio_sha256'] and cached['hypothesis']['text']==c['q0_hypothesis_text']
                assert cached['codes']==codes.tolist()
            else:
                hyp=scorer.score(c['q0_hypothesis_text'],codes)
                cached=dict(segment_key=key,audio_sha256=c['audio_sha256'],hypothesis=hyp,codes=codes.tolist(),
                            scorer_sha256=p['q0_scorer_sha256'],device='cpu',threads=2,calibrated=False)
                save(segpath,cached)
            for row in items:
                path=output/'cases'/(row['candidate_id']+'.json')
                if path.exists():
                    saved=read(path);assert saved['reference']['text']==row['q0_reference_text'] and saved['audio_sha256']==row['audio_sha256']
                else:
                    ref=scorer.score(row['q0_reference_text'],codes)
                    save(path,dict(candidate_id=row['candidate_id'],status='VALID',audio_sha256=row['audio_sha256'],
                                   reference=ref,hypothesis_nll=cached['hypothesis']['q0_nll_mean'],reference_nll=ref['q0_nll_mean'],
                                   delta=cached['hypothesis']['q0_nll_mean']-ref['q0_nll_mean'],segment_cache=str(segpath),
                                   scope=row['q0_scope'],scorer_sha256=p['q0_scorer_sha256'],calibrated=False,audio_support_prediction=None))
                status.update(stage='running',done=status['done']+1,elapsed_seconds=time.monotonic()-began,
                              peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,last_page=row['page_index'])
                save(output/f'status_{args.lane}.json',status)
                if status['done']%20==0:print(json.dumps(status),flush=True)
            scorer.cache.clear()
        status.update(stage='complete',elapsed_seconds=time.monotonic()-began);save(output/f'status_{args.lane}.json',status)
        print(json.dumps(status),flush=True)
    except BaseException as exc:
        status.update(stage='failed',error=type(exc).__name__+': '+str(exc),elapsed_seconds=time.monotonic()-began)
        save(output/f'status_{args.lane}.json',status);raise

if __name__=='__main__':main()
