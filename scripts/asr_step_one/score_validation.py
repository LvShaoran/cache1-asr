"""Score only frozen, new validation candidates with the original CPU q0 code."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import time

ROOT=Path('/data/lsr/dataflow/evidence/capacity/asr_step_one')
OLD=Path('/data/lsr/dataflow/evidence/capacity/asr_audio_evidence_feasibility/q0_annotation_pilot/runs/38f2197be41b3186ba02')
for k,v in {'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','CUDA_VISIBLE_DEVICES':'',
            'TMPDIR':'/data/lsr/tmp','HF_HOME':'/data/lsr/.cache/huggingface',
            'NUMBA_CACHE_DIR':'/data/lsr/.cache/numba','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}.items():
    os.environ[k]=v


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)


def main():
    out=Path(read(ROOT/'latest.json')['path'])
    cases=[c for c in read(out/'manifest.json') if c['cohort']=='VALIDATION_PENDING_BLIND_GOLD']
    assert len(cases)<=24
    path=OLD/'scorer_snapshot.py'
    assert sha(path)==read(OLD/'protocol.json')['scorer_sha256']
    spec=importlib.util.spec_from_file_location('frozen_q0',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    started=time.monotonic();scorer=mod.Scorer()
    save(out/'validation_q0_self_test.json',scorer.self_test())
    result=read(out/'validation_q0.json') if (out/'validation_q0.json').exists() else {}
    for c in cases:
        cid=c['candidate_id']
        if cid in result:continue
        assert sha(Path(c['audio_path']))==c['audio_sha256']
        assert sha(Path(c['source_record_path']))==c['source_record_sha256']
        assert read(Path(c['source_record_path']))['annotations']['sed']['status']=='valid'
        codes=scorer.encode(c['audio_path'])
        pair=mod.pairs(c)['reference_context']
        scores={s:scorer.score(t,codes) for s,t in pair.items()}
        result[cid]={'scores':{s:v['q0_nll_mean'] for s,v in scores.items()},'full_measurements':scores,
            'provenance':{'scorer_source':str(path),'scorer_sha256':sha(path),'model':mod.MODEL,
                'model_config_sha256':sha(Path(mod.MODEL)/'config.json'),
                'audio_sha256':c['audio_sha256'],'scope':'full_sentence_reference_common_context',
                'speaker':'Vivian','language':'Chinese','dtype':'float32','device':'cpu','threads':2,
                'code_history':'all_16_true_codebooks','calibrated':False},
            'codes':codes.tolist(),'audio_support_prediction':None}
        save(out/'validation_q0.json',result)
        status={'status':'running','done':len(result),'total':len(cases),'elapsed_seconds':time.monotonic()-started,
                'peak_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2}
        save(out/'validation_q0_status.json',status);print(json.dumps(status),flush=True)
    status['status']='completed';save(out/'validation_q0_status.json',status)


if __name__=='__main__':main()
