"""Content-addressed stage cache and atomic, non-overwriting sample records."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_json(path,value):
    atomic_text(path,canonical(value)+'\n')


def atomic_text(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:f.write(text);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def atomic_audio(path,data,sr):
    import soundfile as sf
    fd,tmp=tempfile.mkstemp(prefix='.audio-',suffix='.wav',dir=path.parent);os.close(fd)
    try:sf.write(tmp,data,sr,subtype='PCM_16');os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def fingerprint(*relative_paths):
    root=Path(__file__).parent
    return {p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in relative_paths}


class RunStore:
    def __init__(self,output_dir,protocol):
        self.root=Path(output_dir).expanduser().resolve()
        self.protocol=protocol;self.run_id=digest(protocol)
        self.folder=self.root/'runs'/self.run_id
        self.folder.mkdir(parents=True,exist_ok=True)
        self.cache=self.root/'cache';self.cache.mkdir(exist_ok=True)
        with self.lock():
            manifest=self.folder/'manifest.json'
            if manifest.exists() and json.loads(manifest.read_text())!=protocol:
                raise ValueError('Run manifest mismatch')
            if not manifest.exists():atomic_json(manifest,protocol)

    @contextmanager
    def lock(self):
        with (self.folder/'run.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(f,fcntl.LOCK_UN)

    def stage(self,name,request,service_identity,implementation,call,validate,max_attempts):
        envelope=json.loads(canonical(dict(stage=name,request=request,service=service_identity,implementation=implementation)))
        key=digest(envelope);path=self.cache/name/(key+'.json')
        if path.exists():
            stored=json.loads(path.read_text())
            if stored['input_digest']!=key or stored['result_digest']!=digest(stored['result']):
                raise ValueError('Corrupt stage cache')
            validate(stored['result'])
            return dict(evidence_id=key,status='SUCCESS',cached=True,attempts=[],input=envelope,result=stored['result'])
        attempts=[]
        for attempt in range(max_attempts):
            raw=None
            try:
                raw=call();validate(raw)
                # Also reject unserializable, NaN and infinity values before committing.
                result_digest=digest(raw)
                atomic_json(path,dict(input_digest=key,result_digest=result_digest,result=raw))
                return dict(evidence_id=key,status='SUCCESS',cached=False,attempts=attempts,input=envelope,result=raw)
            except (KeyboardInterrupt,SystemExit):raise
            except Exception as exc:
                entry=dict(attempt=attempt+1,error_type=type(exc).__name__)
                if getattr(exc,'raw_response',None) is not None:entry['raw_response']=exc.raw_response
                elif isinstance(raw,dict):
                    try:canonical(raw);entry['invalid_response']=raw
                    except (TypeError,ValueError):pass
                attempts.append(entry)
        return dict(evidence_id=key,status='FAILED',cached=False,attempts=attempts,input=envelope,result=None)

    def save_sample(self,sample_id,input_digest,bundle):
        path=self.folder/'records'/(digest(sample_id)+'.json')
        if path.exists():
            old=json.loads(path.read_text())
            if old['input_digest']!=input_digest:
                raise ValueError('sample_id already refers to different inputs; use a new sample_id')
        atomic_json(path,dict(input_digest=input_digest,bundle=bundle))
        return path

    def check_sample(self,sample_id,input_digest):
        path=self.folder/'records'/(digest(sample_id)+'.json')
        if path.exists() and json.loads(path.read_text())['input_digest']!=input_digest:
            raise ValueError('sample_id already refers to different inputs; use a new sample_id')

    def export(self):
        """Rebuild exports from committed per-sample records; never append duplicates."""
        names={'samples':'samples.jsonl','differences':'differences.predicted.jsonl',
               'audio_checks':'audio_checks.predicted.jsonl','normalization_log':'normalization_log.jsonl',
               'evidence_records':'evidence.jsonl','review_queue':'review_queue.jsonl'}
        from collections import Counter
        with self.lock():
            handles={};tmp_paths={}
            try:
                for key,name in names.items():
                    fd,tmp=tempfile.mkstemp(prefix='.'+name+'.',dir=self.folder)
                    handles[key]=os.fdopen(fd,'w',encoding='utf-8');tmp_paths[key]=tmp
                counts=Counter();attrs=Counter()
                for path in sorted((self.folder/'records').glob('*.json')):
                    bundle=json.loads(path.read_text())['bundle']
                    for key in names:
                        values=[bundle['sample']] if key=='samples' else bundle[key]
                        for row in values:handles[key].write(canonical(row)+'\n')
                    counts['samples']+=1;counts['sample_status/'+bundle['sample']['processing_status']]+=1
                    for row in bundle['differences']:attrs[row['evaluation']['attribution']]+=1
                    counts['differences']+=len(bundle['differences'])
                    counts['review_queue']+=len(bundle['review_queue'])
                    for check in bundle['audio_checks']:counts['audio_check/'+check['status']]+=1
                for key,f in handles.items():
                    f.flush();os.fsync(f.fileno());f.close();os.replace(tmp_paths[key],self.folder/names[key])
                atomic_json(self.folder/'summary.json',dict(run_id=self.run_id,counts=dict(counts),
                    difference_attributions=dict(attrs),false_forgiveness_rate=None,
                    gold_evaluation_status='NOT_EVALUATED',interpretation='Operational annotation counts; not calibrated accuracy or a corrected benchmark score'))
            finally:
                for f in handles.values():
                    if not f.closed:f.close()
                for p in tmp_paths.values():
                    if os.path.exists(p):os.unlink(p)
        return self.folder
