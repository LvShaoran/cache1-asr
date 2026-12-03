"""Acquire and evaluate the complete pinned ChildMandarin test, without score selection."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import threading
import time
import wave

from run_official_aishell1 import ROOT, ENV, now, save, freeze
import run_aishell1_sed as core

OUT = ROOT / 'evidence/capacity/official_benchmarks/childmandarin_test'
DATA = ROOT / 'datasets/childmandarin/official_test'
REV = '67a5579247989e071911b2e8d72952c2afd43ca3'
SIZE = 475832832
N = 4152  # Audited complete pinned new_data/test.tar; README advertises 4198.
PYTHON = '/data/lsr/envs/dataflow/bin/python'
core.OUT = OUT
core.KEY = 'childmandarin/zh/provided_segments/test'


def state(stage, **kw):
    save(OUT/'status.json', dict(stage=stage, updated_at=now(), pid=os.getpid(), total=N, **kw))


def acquire():
    import requests
    DATA.mkdir(parents=True, exist_ok=True)
    archive = DATA/'test.tar'
    partial = DATA/'test.tar.part'
    if not archive.exists():
        url = f'https://hf-mirror.com/datasets/BAAI/ChildMandarin/resolve/{REV}/new_data/test.tar'
        for attempt in range(4):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == SIZE:
                partial.replace(archive); break
            assert offset < SIZE
            state('downloading', received_bytes=offset, expected_bytes=SIZE, attempt=attempt+1)
            try:
                with requests.Session() as session:
                    session.headers['Authorization'] = 'Bearer ' + Path('/data/lsr/.cache/huggingface/token').read_text().strip()
                    # Range with an explicit end avoids reusing cached header probes.
                    with session.get(url, headers={'Range':f'bytes={offset}-{SIZE-1}'}, stream=True, timeout=(20,60)) as response:
                        if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {offset}-{SIZE-1}/{SIZE}':
                            raise ValueError('Unexpected download status/range')
                        with partial.open('ab') as stream:
                            last = time.monotonic()
                            for chunk in response.iter_content(1024*1024):
                                offset += len(chunk)
                                if offset > SIZE: raise ValueError('Archive exceeds declared size')
                                stream.write(chunk)
                                if time.monotonic()-last > 10:
                                    state('downloading', received_bytes=offset, expected_bytes=SIZE)
                                    last=time.monotonic()
                if partial.stat().st_size == SIZE:
                    partial.replace(archive); break
            except requests.RequestException as exc:
                # Do not log URLs containing temporary signed credentials.
                state('download_retry', received_bytes=partial.stat().st_size if partial.exists() else 0,
                      error_type=type(exc).__name__)
        if not archive.exists(): raise RuntimeError('Download incomplete; partial retained for resume')
    assert archive.stat().st_size == SIZE
    state('extracting_verifying')
    extracted = DATA/'extracted'
    members=set()
    with tarfile.open(archive, 'r:') as tar:
        for member in tar:
            if member.isdir(): continue
            path=Path(member.name)
            if not member.isfile() or path.is_absolute() or '..' in path.parts or path.parts[0]!='test':
                raise ValueError('Unexpected archive member')
            if member.name in members: raise ValueError('Duplicate archive member')
            members.add(member.name)
            dest=extracted/path; dest.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as source:
                if dest.exists():
                    import hashlib
                    h=hashlib.sha256()
                    for chunk in iter(lambda:source.read(1024*1024),b''):h.update(chunk)
                    assert core.file_hash(dest)==h.hexdigest()
                else:
                    temp=dest.with_suffix(dest.suffix+'.part')
                    with temp.open('wb') as stream:shutil.copyfileobj(source,stream,1024*1024)
                    temp.replace(dest)
    speakers={r['ID']:r for r in [json.loads(s) for s in (ROOT/'data_registry/childmandarin/speaker_metadata.jsonl').read_text().splitlines()]}
    rows=[]; seen=set(); seconds=0.; conflicts=[]
    for audio in sorted(extracted.rglob('*.wav')):
        ann=json.loads(audio.with_suffix('.json').read_text())
        rid=audio.stem
        assert rid not in seen and ann['id']==rid and isinstance(ann['text'],str)
        seen.add(rid)
        sid=str(ann['speaker_id']).zfill(3)
        assert sid in speakers and speakers[sid]['Subset'].lower()=='test'
        with wave.open(str(audio),'rb') as w:
            frames=w.getnframes()
            assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2)
            assert frames>0 and len(w.readframes(frames))==2*frames
        seconds+=frames/16000
        issues=[]
        for ak,mk in [('age','Age'),('gender','Gender')]:
            if str(ann.get(ak)).lower()!=str(speakers[sid][mk]).lower():issues.append(ak)
        if issues:conflicts.append(dict(id=rid,fields=issues))
        rows.append(dict(dataset='childmandarin',recording_id=rid,speaker_id=sid,language='zh',
            split='test',official_split='test',strategy='provided_segments',audio_path=str(audio),
            text=ann['text'],source_audio_sha256=core.file_hash(audio),source_annotation=ann,
            metadata_conflicts=issues,frames=frames))
    archive_wavs={name for name in members if name.endswith('.wav')}
    archive_jsons={name for name in members if name.endswith('.json')}
    assert {str(p.relative_to(extracted)) for p in extracted.rglob('*.wav')}==archive_wavs
    assert {str(p.relative_to(extracted)) for p in extracted.rglob('*.json')}==archive_jsons
    assert len(rows)==len(archive_wavs)==len(archive_jsons)==N
    test_ids={r['speaker_id'] for r in rows}
    assert len(test_ids)==41
    prior=[json.loads(s) for s in (ROOT/'evidence/capacity/childmandarin_sed_validation/input.jsonl').read_text().splitlines()]
    assert not test_ids & {r['speaker_id'] for r in prior}
    assert not seen & {r['recording_id'] for r in prior}
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    inp=OUT/'input.jsonl'
    if inp.exists():assert inp.read_text()==content
    else:inp.write_text(content)
    save(OUT/'acquisition.json',dict(stage='complete',samples=N,speakers=41,audio_seconds=seconds,
         hours=seconds/3600,revision=REV,archive_bytes=SIZE,archive_sha256=core.file_hash(archive),
         upstream_sha256_available=False,complete_decode=True,local_development_speaker_overlap=0,
         metadata_conflicts=conflicts,input_sha256=core.file_hash(inp),
         publication_discrepancy=dict(readme_samples=4198,readme_hours=4.12,actual_archive_samples=N,
             actual_hours=seconds/3600,archive_member_coverage_verified=True),
         scope='Complete test archive at the pinned revision; not claimed to contain all 4198 README-advertised clips.'))
    return rows


def prepare(rows):
    path=OUT/'protocol.json'
    if path.exists():
        p=core.read(path)
        assert p['input_sha256']==core.file_hash(OUT/'input.jsonl')
        for file,h in p['code_sha256'].items():assert core.file_hash(file)==h,file
        return p
    previous=core.read(ROOT/'evidence/capacity/childmandarin_sed_validation/protocol.json')
    models=previous['models']
    paths=[Path(__file__),Path(core.__file__),Path(__file__).with_name('run_official_aishell1.py'),Path(__file__).with_name('run_official_librispeech.py')]
    paths+=list((ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines').glob('core_speech*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py'))
    paths+=list((ROOT/'DataFlow/dataflow/operators/core_speech').rglob('*.py'))
    paths+=[ROOT/'DataFlow/dataflow/serving'/x for x in ['qwen_asr_serving.py','api_asr_serving.py','qwen_forced_aligner_serving.py','atst_sed_serving.py']]
    for model in models.values():
        for name,h in model['model_files'].items():assert core.file_hash(Path(model['model_path'])/name)==h
    sed_files=[Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]
    sed_hashes={str(f):core.file_hash(f) for f in sed_files}
    assert core.digest(sed_hashes)==previous['sed_revision']
    active=core.read('/data/lsr/local_services/active_asr_lanes.json')['lanes']
    lanes=[next(x for x in active if x['asr_url']==f'http://127.0.0.1:{port}/v1/audio/transcriptions') for port in [8202,8402]]
    p=dict(version='childmandarin-official-test-sed-1',created_at=now(),models=models,lanes=lanes,
           input_sha256=core.file_hash(OUT/'input.jsonl'),code_sha256={str(f):core.file_hash(f) for f in paths},
           sed_revision=previous['sed_revision'],asr_revision=previous['asr_revision'],aligner_revision=previous['aligner_revision'],
           policy=core.POLICY,sed_required=True,total=N,smoothing=False,diarization=False,retry_penalty=1.1,
           full_scope='All official test references, including SED-skipped audio. No reference corrections or sample filtering.',
           tuning='Existing policy frozen, including known singing/reading limitation; no test-driven changes.',
           resource_policy='Two existing service lanes, one CPU thread per library; no new GPU models.',paid_calls=0)
    freeze(path,p);return p


def publish(results,stage,elapsed,error=None):
    metrics={};coverage=collections.Counter()
    for v in results.values():core.add(metrics,v['metrics']);coverage.update(v['coverage'])
    done=sum(v['samples'] for v in results.values())
    s=dict(stage=stage,updated_at=now(),completed=done,total=N,full_test_metrics=metrics,coverage=dict(coverage),
           retries=sum(v['retries'] for v in results.values()),error=error)
    save(OUT/'summary.json',s)
    state(stage,completed=done,elapsed_seconds=elapsed,error=error)
    text='<h1>ChildMandarin 官方完整 test · SED流程</h1>'
    text+=f'<p>{html.escape(stage)} · {done}/{N}。固定版本test包全部4152条；数据卡宣称4198条，差异已记录。原参考完整计分，SED跳过仍计删除；未完成时仅为部分成绩。</p>'
    if metrics:text+=f'<p>归一化 CER {metrics["selected/normalized/cer"]["rate"]:.4%} / WER {metrics["selected/normalized/wer"]["rate"]:.4%}</p>'
    text+='<p><a href="summary.json">统计</a> · <a href="protocol.json">协议</a></p>'
    for i in sorted(results):text+=f'<a href="batches/{i:03d}/review.html">批次{i:03d}</a>　'
    (OUT/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>ChildMandarin test</title><style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}</style>'+text)


def run():
    results={};started=time.monotonic()
    try:
        rows=acquire();protocol=prepare(rows)
        import requests
        with requests.Session() as s:
            s.trust_env=False
            s.get('http://127.0.0.1:8015/health',timeout=20).raise_for_status()
            for lane in protocol['lanes']:
                r=s.get(lane['asr_url'].replace('/audio/transcriptions','/models'),timeout=20);r.raise_for_status()
                assert protocol['models']['asr']['model_path'] in [x['id'] for x in r.json()['data']]
                r=s.get(lane['aligner_url'].replace('/v1/align','/health'),timeout=20);r.raise_for_status()
                assert r.json()['model']==protocol['models']['aligner']['model_path']
        lock=threading.Lock()
        def progress(i,v):
            with lock:results[i]=v;publish(results,'running',time.monotonic()-started)
        publish(results,'running',time.monotonic()-started)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for f in as_completed([pool.submit(core.worker,rows,protocol,i,progress) for i in range(2)]):f.result()
        assert sum(v['samples'] for v in results.values())==N
        save(OUT/'verification.json',dict(status='passed',samples=N,full_references_preserved=True,
             independent_edit_distance=True,sed_required=True,protocol_sha256=core.file_hash(OUT/'protocol.json')))
        publish(results,'complete',time.monotonic()-started)
    except Exception as exc:
        publish(results,'failed',time.monotonic()-started,type(exc).__name__+': '+str(exc)[:400])
        raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--background',action='store_true');parser.add_argument('--lock-fd',type=int)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if args.lock_fd is None:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.background:
            env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
            with (OUT/'runner.log').open('a') as log:
                process=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],
                    env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json',dict(pid=process.pid,started_at=now()));print('Started',process.pid)
        else:run()


if __name__=='__main__':main()
