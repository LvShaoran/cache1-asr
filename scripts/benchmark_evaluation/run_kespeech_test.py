"""Evaluate every pinned KeSpeech mirror test row using mandatory SED."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import html
import json
import os
from pathlib import Path
import subprocess
import threading
import time

# Set thread limits before importing numerical libraries.
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'ARROW_NUM_THREADS']:
    os.environ[key] = '1'
from run_official_aishell1 import ROOT, ENV, now, save, freeze
import run_aishell1_sed as core

SOURCE = ROOT/'evidence/capacity/kespeech_mirror_test'
OUT = SOURCE/'evaluation'
PYTHON = '/data/lsr/envs/dataflow/bin/python'
N = 19723
SIZE = 100
core.OUT = OUT
core.KEY = 'kespeech/zh/provided_segments/test'
LABELS = {'Mandarin':'普通话', 'Beijing':'北京官话', 'Northeastern':'东北官话', 'Ji-Lu':'冀鲁官话',
          'Jiao-Liao':'胶辽官话', 'Zhongyuan':'中原官话', 'Lan-Yin':'兰银官话', 'Jiang-Huai':'江淮官话', 'Southwestern':'西南官话'}


def state(stage, **kw):
    save(OUT/'status.json', dict(stage=stage, updated_at=now(), pid=os.getpid(), total=N, **kw))


def prepare():
    state('verifying_inputs')
    source_summary = core.read(SOURCE/'summary.json')
    manifest = SOURCE/'manifest.jsonl'
    assert source_summary['stage'] == 'complete' and source_summary['recordings'] == N
    assert source_summary['all_shards_lfs_sha256_verified'] and source_summary['full_decode_verified']
    assert core.file_hash(manifest) == source_summary['manifest_sha256']
    rows = []
    for line in manifest.read_text().splitlines():
        r = json.loads(line)
        assert core.file_hash(r['audio_path']) == r['audio_sha256'], 'Acquired source audio changed'
        assert r['dialect'] in LABELS and r['full_decode_verified']
        rows.append(dict(dataset='kespeech', recording_id=r['sample_id'], speaker_id=r['speaker_id'], language='zh',
            split='test', mirror_split='test', official_split_verified=False, strategy='provided_segments',
            audio_path=r['audio_path'], text=r['reference_text'], source_audio_sha256=r['audio_sha256'],
            dialect=r['dialect'], duration_seconds=r['duration_seconds'], source_shard=r['source_shard'],
            source_shard_row=r['source_shard_row'], revision=r['revision']))
    assert len(rows) == len({r['recording_id'] for r in rows}) == N
    content = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)
    inp = OUT/'input.jsonl'
    if inp.exists(): assert inp.read_text() == content, 'Frozen input changed'
    else: inp.write_text(content)
    path = OUT/'protocol.json'
    if path.exists():
        p = core.read(path)
        assert p['input_sha256'] == core.file_hash(inp)
        assert p['source_manifest_sha256'] == source_summary['manifest_sha256']
        for f, digest in p['code_sha256'].items(): assert core.file_hash(f) == digest, f
        for model in p['models'].values():
            for f, digest in model['model_files'].items(): assert core.file_hash(Path(model['model_path'])/f) == digest
        for f, digest in p['sed_hashes'].items(): assert core.file_hash(f) == digest
        return rows, p
    previous = core.read(ROOT/'evidence/capacity/official_benchmarks/childmandarin_test/protocol.json')
    models = previous['models']
    for model in models.values():
        for f, digest in model['model_files'].items(): assert core.file_hash(Path(model['model_path'])/f) == digest
    paths = [Path(__file__), Path(core.__file__), Path(__file__).with_name('run_official_aishell1.py'), Path(__file__).with_name('run_official_librispeech.py')]
    paths += sorted((ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines').glob('core_speech*.py'))
    paths += sorted((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py'))
    paths += sorted((ROOT/'DataFlow/dataflow/operators/core_speech').rglob('*.py'))
    paths += [ROOT/'DataFlow/dataflow/serving'/x for x in ['qwen_asr_serving.py','api_asr_serving.py','qwen_forced_aligner_serving.py','atst_sed_serving.py']]
    sed_hashes = {str(f): core.file_hash(f) for f in [Path('/data/lsr/atst-sed-service/server.py'), Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]}
    assert core.digest(sed_hashes) == previous['sed_revision']
    active = core.read('/data/lsr/local_services/active_asr_lanes.json')['lanes']
    lanes = [next(x for x in active if x['asr_url'] == f'http://127.0.0.1:{port}/v1/audio/transcriptions') for port in [8502, 8702]]
    p = dict(version='kespeech-mirror-test-sed-1', created_at=now(), models=models, lanes=lanes,
        input_sha256=core.file_hash(inp), source_manifest_sha256=source_summary['manifest_sha256'],
        code_sha256={str(f):core.file_hash(f) for f in paths}, sed_hashes=sed_hashes, sed_revision=core.digest(sed_hashes),
        asr_revision=core.digest(models['asr']), aligner_revision=core.digest(models['aligner']),
        source_revision=source_summary['revision'], official_split_verified=False,
        total=N, batch_size=SIZE, language='zh', strategy='provided_segments', sed_required=True, policy=core.POLICY,
        smoothing=False, diarization=False, retry_penalty=1.1, paid_calls=0,
        selection='Every row of the complete pinned mirror; no result-based filtering. Not claimed as complete official test.',
        scoring='Published mirror reference unchanged; full-reference micro CER/WER; SED skips count deletions; Chinese WER jieba HMM=False.',
        resource_policy='Two existing service lanes; fresh process per 100 samples; single CPU thread per library; each worker RSS cap 4 GiB.',
        tuning='Use existing frozen policy; no dialect/test-dependent threshold tuning.')
    freeze(path, p)
    return rows, p


def health(p):
    import requests
    with requests.Session() as s:
        s.trust_env = False
        s.get('http://127.0.0.1:8015/health', timeout=20).raise_for_status()
        for lane in p['lanes']:
            r = s.get(lane['asr_url'].replace('/audio/transcriptions','/models'), timeout=20); r.raise_for_status()
            assert p['models']['asr']['model_path'] in [x['id'] for x in r.json()['data']]
            r = s.get(lane['aligner_url'].replace('/v1/align','/health'), timeout=20); r.raise_for_status()
            assert r.json()['model'] == p['models']['aligner']['model_path']


def batch_run(index, lane_id):
    import jieba
    p = core.read(OUT/'protocol.json')
    assert core.file_hash(OUT/'input.jsonl') == p['input_sha256']
    rows = [json.loads(s) for s in (OUT/'input.jsonl').read_text().splitlines()][index*SIZE:(index+1)*SIZE]
    assert rows
    folder = OUT/'batches'/f'{index:03d}'; folder.mkdir(parents=True, exist_ok=True)
    inp = folder/'input.jsonl'
    content = ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    if inp.exists(): assert inp.read_text() == content
    else: inp.write_text(content)
    lane = p['lanes'][lane_id]
    with ExitStack() as stack:
        clients = [core.QwenASRServing(lane['asr_url'],p['models']['asr']['model_path'],language='zh',read_timeout=240),
            core.QwenASRServing(lane['asr_url'],p['models']['asr']['model_path'],language='zh',repetition_penalty=1.1,read_timeout=240),
            core.QwenForcedAlignerServing(lane['aligner_url'],read_timeout=240),
            core.ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events',read_timeout=240)]
        for c in clients: c.session.trust_env=False; stack.callback(c.cleanup)
        if not (folder/'verification.json').exists():
            pipeline = core.Speech(clients[0], clients[2], str(inp), str(folder), p['asr_revision'], p['aligner_revision'],
                retry_serving=clients[1], sed_serving=clients[3], sed_revision=p['sed_revision'])
            pipeline.forward()
        else:
            v = core.read(folder/'verification.json')
            assert v['protocol_sha256'] == core.file_hash(OUT/'protocol.json')
            assert v['summary_sha256'] == core.file_hash(folder/'summary.json')
        tokenizer=jieba.Tokenizer(); tokenizer.tmp_dir=str(folder/'tokenizer'); Path(tokenizer.tmp_dir).mkdir(exist_ok=True); tokenizer.initialize()
        v = core.verify(folder, rows, tokenizer, p)
        groups = {}
        for row in rows:
            recording = core.read(folder/'recordings'/(core.digest([row['dataset'],row['recording_id']])+'.json'))
            group = groups.setdefault(row['dialect'], dict(samples=0, hours=0., metrics={}))
            group['samples'] += 1; group['hours'] += row['duration_seconds']/3600
            block = recording['blocks'][0]
            for version, field in [('selected','scores'),('default','default_scores')]:
                for stage in ['basic','normalized']:
                    for metric in ['cer','wer']: core.add(group['metrics'], {f'{version}/{stage}/{metric}':block[field][stage][metric]})
        merged = {}
        for group in groups.values(): core.add(merged, group['metrics'])
        assert merged == v['metrics'], 'Dialect totals differ from independently verified full totals'
        save(folder/'dialect_summary.json', dict(groups=groups, verification_sha256=core.file_hash(folder/'verification.json')))


def publish(results, stage, elapsed, error=None):
    metrics = {}; coverage = collections.Counter(); groups = {}
    for v, dialect in results.values():
        core.add(metrics, v['metrics']); coverage.update(v['coverage'])
        for key, value in dialect['groups'].items():
            g = groups.setdefault(key, dict(samples=0,hours=0.,metrics={}))
            g['samples'] += value['samples']; g['hours'] += value['hours']; core.add(g['metrics'],value['metrics'])
    completed = sum(v['samples'] for v,d in results.values())
    families = {}
    for name,g in groups.items():
        family = families.setdefault('Mandarin' if name == 'Mandarin' else 'Subdialects',dict(samples=0,hours=0.,metrics={}))
        family['samples'] += g['samples']; family['hours'] += g['hours']; core.add(family['metrics'],g['metrics'])
    summary = dict(stage=stage, updated_at=now(), completed=completed,total=N, full_scope_metrics=metrics,
        dialect_groups=groups, language_variety_groups=families, coverage=dict(coverage),
        retries=sum(v['retries'] for v,d in results.values()), samples_with_sed_exclusion=sum(v['samples_with_sed_exclusion'] for v,d in results.values()),
        changed_segment_boundaries=sum(v['changed_segment_boundaries'] for v,d in results.values()),
        official_split_verified=False, error=error, protocol_sha256=core.file_hash(OUT/'protocol.json'),
        scope='Full mirror reference denominator retained; unfinished results are partial and ordered by original shard, not representative estimates.')
    save(OUT/'summary.json', summary)
    state(stage, completed=completed, completed_batches=len(results), elapsed_seconds=elapsed,
        remaining_seconds_estimate=(N-completed)*elapsed/completed if completed else None, error=error)
    page=['<!doctype html><meta charset="utf-8"><title>KeSpeech 镜像test · SED完整流程</title>',
          '<style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}td,th{padding:8px;border:1px solid #ccc}</style>',
          '<h1>KeSpeech 镜像test · SED完整流程</h1>',
          f'<p>{html.escape(stage)} · 已独立核验 {completed}/{N} 条。原参考全部保留，SED跳过计删除。未完成时仅为当前子集结果。</p>',
          '<p>尚未与官方Tasks清单逐ID核对，不称完整官方test。保留原短句边界、SED前置、中文ASR＋条件重试、双路对齐；无顺滑或说话人分离。</p>',
          '<p><a href="status.json">进度</a> · <a href="summary.json">完整统计</a> · <a href="protocol.json">固定协议</a></p>',
          '<table><tr><th>组别</th><th>已核验条数</th><th>小时</th><th>归一化 CER</th><th>归一化 WER</th></tr>']
    display = [('全部',dict(samples=completed,hours=sum(g['hours'] for g in groups.values()),metrics=metrics))]
    if 'Subdialects' in families: display.append(('官话子方言合计',families['Subdialects']))
    display += [(LABELS[k],groups[k]) for k in LABELS if k in groups]
    for label,g in display:
        rates=[f'{g["metrics"]["selected/normalized/"+m]["rate"]:.4%}' if g['metrics'] else '待完成' for m in ['cer','wer']]
        page.append(f'<tr><td>{label}</td><td>{g["samples"]}</td><td>{g["hours"]:.3f}</td><td>{rates[0]}</td><td>{rates[1]}</td></tr>')
    page.append('</table><p>逐批试听与差异复核：</p>')
    for i in sorted(results): page.append(f'<a href="batches/{i:03d}/review.html">批次{i:03d}</a>　')
    (OUT/'review.html').write_text('\n'.join(page))


def run():
    results={}; started=time.monotonic()
    try:
        rows, p = prepare(); health(p)
        mutex=threading.Lock(); stop=threading.Event(); publish(results,'running',time.monotonic()-started)
        env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',ARROW_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
        def worker(lane):
            import psutil
            for index in range(lane,(N+SIZE-1)//SIZE,2):
                if stop.is_set(): return
                folder=OUT/'batches'/f'{index:03d}'; folder.mkdir(parents=True,exist_ok=True)
                with (folder/'worker.log').open('a') as log:
                    process=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--batch',str(index),'--lane',str(lane)],env=env,
                        stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                    try:
                        while process.poll() is None:
                            try: rss=psutil.Process(process.pid).memory_info().rss
                            except psutil.NoSuchProcess: break
                            if rss > 4*1024**3:
                                process.terminate()
                                try: process.wait(timeout=10)
                                except subprocess.TimeoutExpired: process.kill();process.wait()
                                raise RuntimeError(f'Batch {index} exceeded 4 GiB RSS')
                            time.sleep(2)
                        assert process.wait()==0, f'Batch {index} failed; see {folder}/worker.log'
                    finally:
                        if process.poll() is None: process.terminate();process.wait()
                v=core.read(folder/'verification.json'); d=core.read(folder/'dialect_summary.json')
                assert d['verification_sha256']==core.file_hash(folder/'verification.json')
                with mutex:
                    results[index]=(v,d);publish(results,'running',time.monotonic()-started)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for future in as_completed([pool.submit(worker,i) for i in range(2)]):
                try: future.result()
                except Exception: stop.set(); raise
        assert sum(v['samples'] for v,d in results.values())==N
        save(OUT/'verification.json',dict(status='passed',samples=N,batches=len(results),sed_required=True,
            full_references_preserved=True,independent_edit_distance=True,source_manifest_sha256=p['source_manifest_sha256'],
            protocol_sha256=core.file_hash(OUT/'protocol.json'),official_split_verified=False))
        publish(results,'complete',time.monotonic()-started)
    except Exception as exc:
        if (OUT/'protocol.json').exists(): publish(results,'failed',time.monotonic()-started,str(exc)[:400])
        else: state('failed',error=str(exc)[:400])
        raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--background',action='store_true');parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--lock-fd',type=int);parser.add_argument('--batch',type=int);parser.add_argument('--lane',type=int)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.batch is not None: batch_run(args.batch,args.lane);return
    lock=os.fdopen(args.lock_fd,'a') if args.lock_fd is not None else (OUT/'run.lock').open('a')
    with lock:
        if args.lock_fd is None: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.prepare_only:
            rows,p=prepare();health(p);state('ready',samples=len(rows),lanes=p['lanes']);print('Ready',len(rows))
        elif args.background:
            env=dict(ENV,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',ARROW_NUM_THREADS='1',TMPDIR='/data/lsr/tmp')
            with (OUT/'runner.log').open('a') as log:
                process=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--lock-fd',str(lock.fileno())],env=env,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json',dict(pid=process.pid,started_at=now()));print('Started',process.pid)
        else:run()


if __name__=='__main__':main()
