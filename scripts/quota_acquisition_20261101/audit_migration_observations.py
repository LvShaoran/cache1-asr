import datetime,hashlib,json
from pathlib import Path

def run():
    root=Path('/data/lsr/dataflow');out=root/'evidence/capacity/current'
    out.mkdir(parents=True, exist_ok=True)
    baseline=json.loads(Path('/data/lsr/tmp/context_recovery_20261101/current_code_inventory.json').read_text());changed=[];missing=[]
    for r in baseline['files']:
        p=root/'DataFlow'/r['path']
        if not p.exists():missing.append(r['path'])
        elif hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:changed.append(r['path'])
    code={'files_checked':len(baseline['files']),'changed_since_recovery':changed,'missing_since_recovery':missing,'scope':'Related DataFlow Python files only; no assertion of old-machine full code identity'}
    (out/'code_recheck.json').write_text(json.dumps(code,ensure_ascii=False,indent=2)+'\n')
    p=root/'test_artifacts/core_speech_rag/benchmark_20261024/alimeeting/input.jsonl';records=[];issues=[]
    if p.exists():
        for i,line in enumerate(p.read_text().splitlines(),1):
            if not line.strip():continue
            try:r=json.loads(line)
            except Exception as e:issues.append({'line':i,'error':type(e).__name__});continue
            refs=[]
            for key in ['audio_path','annotation_path','mono_audio_path','smoke_audio_path','reference_file']:
                val=r.get(key)
                if not isinstance(val,str) or not val:continue
                mapped=val.replace('/data/user/lsr/',str(root)+'/') if val.startswith('/data/user/lsr/') else val
                dest=Path(mapped) if mapped.startswith('/') else root/mapped
                refs.append({'field':key,'original_path':val,'mapped_path':str(dest),'exists_at_check':dest.exists()})
            records.append({'sample_id':r.get('sample_id'),'paths':refs})
    audit={'checked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_path':str(p),'source_exists':p.exists(),'source_sha256_at_check':hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None,'records':records,'parse_issues':issues,'transfer_completion_confirmed':False,'original_records_modified':False,'missing_audio_does_not_alone_prove_migration_loss':'Historical datasets/audio_rag removal was authorized; do not redownload or require full review again'}
    (out/'alimeeting_path_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    return audit

if __name__=='__main__':
    a=run();print(json.dumps({'alimeeting_records':len(a['records']),'referenced_paths':sum(len(r['paths']) for r in a['records']),'present':sum(p['exists_at_check'] for r in a['records'] for p in r['paths'])}))
