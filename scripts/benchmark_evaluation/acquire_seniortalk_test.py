"""Download all three pinned SeniorTalk dialogue test shards and verify every recording."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/data/lsr/dataflow')
OUT=ROOT/'evidence/capacity/official_benchmarks/seniortalk_test'
DATA=ROOT/'datasets/seniortalk/official_dialogue_test'
CACHE=Path('/data/lsr/.cache/dataflow_downloads/seniortalk_test')
REV='d1ddfa691c4b9f434a5e6abb5103e68e1c7280cb'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def status(stage,**kw):
    value=dict(stage=stage,updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),pid=os.getpid(),**kw)
    save(OUT/'acquisition_status.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True)


def download(item):
    import requests
    target=CACHE/Path(item['path']).name;part=target.with_suffix('.parquet.part')
    size=item['size'];digest=item['lfs']['oid']
    if target.exists():
        assert target.stat().st_size==size and sha(target)==digest
        return target
    url=f'https://hf-mirror.com/datasets/BAAI/SeniorTalk/resolve/{REV}/'+item['path']
    for attempt in range(4):
        offset=part.stat().st_size if part.exists() else 0
        assert offset<=size
        if offset==size:break
        status('downloading',file=target.name,received_bytes=offset,file_bytes=size,attempt=attempt+1)
        try:
            with requests.Session() as session:
                headers={'Range':f'bytes={offset}-{size-1}'}
                with session.get(url,headers=headers,stream=True,timeout=(20,60)) as response:
                    response.raise_for_status()
                    if response.status_code==206:
                        assert response.headers.get('Content-Range')==f'bytes {offset}-{size-1}/{size}'
                    else:assert response.status_code==200 and offset==0
                    last=time.monotonic()
                    with part.open('ab') as f:
                        for b in response.iter_content(1024*1024):
                            offset+=len(b)
                            assert offset<=size
                            f.write(b)
                            if time.monotonic()-last>10:
                                status('downloading',file=target.name,received_bytes=offset,file_bytes=size)
                                last=time.monotonic()
            if part.stat().st_size==size:break
        except requests.RequestException as exc:
            status('download_retry',file=target.name,error_type=type(exc).__name__)
    assert part.stat().st_size==size,'Incomplete download; resume retained'
    assert sha(part)==digest,'SHA256 mismatch; partial preserved'
    part.replace(target);return target


def run():
    import pyarrow.parquet as pq
    import soundfile as sf
    tree_path=ROOT/'data_registry/seniortalk/tree.json'
    tree=json.loads(tree_path.read_text())
    items=sorted([x for x in tree if x.get('path','').startswith('dialogue_data/test-')],key=lambda x:x['path'])
    assert len(items)==3
    CACHE.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    protocol=dict(repo='BAAI/SeniorTalk',revision=REV,split='test',view='dialogue_data',shards=items,
        source_tree_sha256=sha(tree_path),selection='All rows of all three official dialogue test shards; no score-based filtering.',
        expected_from_card=dict(dialogues=10,speakers=20,hours=5.70),inference=False)
    pp=OUT/'acquisition_protocol.json'
    if pp.exists():assert json.loads(pp.read_text())==protocol
    else:save(pp,protocol)
    rows=[];ids=set();downloaded=[]
    for item in items:
        shard=download(item);downloaded.append(str(shard))
        status('extracting_verifying',file=shard.name,completed_recordings=len(rows))
        parquet=pq.ParquetFile(shard)
        extracted=0
        for batch in parquet.iter_batches(batch_size=1,columns=['path','text'],use_threads=False):
            r=batch.to_pylist()[0];audio=r['path'];name=Path(audio['path']).name
            assert name.endswith('.wav') and name not in ids
            ids.add(name);blob=audio['bytes'];assert isinstance(blob,bytes) and blob
            path=DATA/name;digest=hashlib.sha256(blob).hexdigest()
            if path.exists():assert sha(path)==digest
            else:
                temp=path.with_suffix('.wav.part');temp.write_bytes(blob);temp.replace(path)
            text=r['text'];assert isinstance(text,str)
            ann=path.with_suffix('.txt')
            if ann.exists():assert ann.read_text()==text
            else:ann.write_text(text)
            del blob,audio,r
            frames=0;pcm=hashlib.sha256()
            with sf.SoundFile(path) as f:
                sr=f.samplerate;channels=f.channels;expected=f.frames
                for b in f.blocks(blocksize=65536,dtype='int16',always_2d=True):
                    frames+=len(b);pcm.update(b.astype('<i2').tobytes())
            assert frames==expected and frames>0 and sr>0
            duration=frames/sr;speakers=set();issues=[];references=0
            for line_no,line in enumerate(text.splitlines(),1):
                if not line.strip():continue
                cells=line.split('\t')
                if len(cells)<7:
                    issues.append(dict(line=line_no,reason='unexpected_annotation_columns'));continue
                try:a,b=map(float,cells[:2])
                except ValueError:
                    issues.append(dict(line=line_no,reason='invalid_annotation_time'));continue
                if not 0<=a<=b<=duration+1/sr:issues.append(dict(line=line_no,reason='annotation_bounds',start=a,end=b))
                if cells[2]!='-':speakers.add(cells[2])
                references+=1
            rows.append(dict(dataset='seniortalk',official_split='test',view='dialogue_data',recording_id=path.stem,
                audio_path=str(path),annotation_path=str(ann),audio_sha256=digest,annotation_sha256=sha(ann),
                pcm_sha256=pcm.hexdigest(),frames=frames,sample_rate=sr,channels=channels,duration_seconds=duration,
                speaker_ids=sorted(speakers),annotation_lines=references,annotation_issues=issues,
                source_shard=item['path'],source_shard_row=extracted,full_decode_verified=True))
            extracted+=1
            status('extracting_verifying',file=shard.name,completed_recordings=len(rows))
        assert extracted==parquet.metadata.num_rows
    manifest=OUT/'manifest.jsonl'
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    if manifest.exists():assert manifest.read_text()==content
    else:manifest.write_text(content)
    summary=dict(stage='complete',recordings=len(rows),hours=sum(r['duration_seconds'] for r in rows)/3600,
        speakers=len({s for r in rows for s in r['speaker_ids']}),source_bytes=sum(x['size'] for x in items),
        raw_audio_bytes=sum(Path(r['audio_path']).stat().st_size for r in rows),full_shard_coverage=True,
        upstream_sha256_verified=True,full_decode_verified=True,annotation_issues=sum(len(r['annotation_issues']) for r in rows),
        manifest_sha256=sha(manifest),asr_started=False,scope='Entire pinned dialogue test release; no sentence_data downloads or double counting.')
    save(OUT/'acquisition_summary.json',summary);status('complete',**{k:v for k,v in summary.items() if k!='stage'})


def main():
    p=argparse.ArgumentParser();p.add_argument('--background',action='store_true');p.add_argument('--lock-fd',type=int);args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (OUT/'acquisition.lock').open('a')
    with lock:
        if args.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.background:
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',ARROW_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
            with (OUT/'acquisition.log').open('a') as log:
                proc=subprocess.Popen(['/data/lsr/envs/dataflow/bin/python','-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],
                    env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(lock.fileno(),))
            save(OUT/'acquisition_launcher.json',dict(pid=proc.pid));print('Started',proc.pid)
        else:
            try:run()
            except Exception as exc:
                status('failed',error_type=type(exc).__name__,error=str(exc)[:250]);raise


if __name__=='__main__':main()
