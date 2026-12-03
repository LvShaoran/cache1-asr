"""Bounded, resumable full CoVoST2 test: SED -> ASR -> offline translation."""
import argparse
import collections
import fcntl
import html
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/translation/qwen25_local_test'
DATA = ROOT / 'evidence/translation/covost2_test'
PYTHON = '/data/lsr/envs/dataflow/bin/python'
MODEL = Path('/data/lsr/models/Qwen2.5-1.5B-Instruct')
sys.path.insert(0, '/data/lsr/local_services')
from runtime_env import environment
os.environ.update(environment())
os.environ['PATH'] = '/data/lsr/envs/dataflow/bin:' + os.environ['PATH']
sys.path.insert(0, str(ROOT / 'DataFlow'))
sys.path.append('/data/lsr/tmp/translation_test_deps')
from prepare_covost_test import sha, save
from datetime import datetime
from zoneinfo import ZoneInfo


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def status(stage, **kw):
    save(OUT / 'status.json', dict(stage=stage, updated_at=now(), **kw))


def freeze(path, obj):
    if Path(path).exists() and read(path) != obj:
        raise ValueError('Frozen protocol/config changed: ' + str(path))
    save(path, obj)


def make_protocol():
    from dataflow.utils.speech.benchmark import digest
    from dataflow.serving.local_translation_serving import LocalTranslationServing
    from dataflow.statics.pipelines.api_pipelines.speech_translation_benchmark_pipeline import SpeechTranslationBenchmarkPipeline
    import inspect
    model = read(MODEL / 'local_manifest.json')
    for f in model['files']:
        if sha(MODEL / f['path']) != f['sha256']:
            raise ValueError('Local translation model checksum mismatch')
    models = read(ROOT / 'evidence/capacity/duplexconv_bulk/services.json')['models']
    lanes = read('/data/lsr/local_services/active_asr_lanes.json')['lanes']
    lane = next(x for x in lanes if x['asr_url'] == 'http://127.0.0.1:8002/v1/audio/transcriptions')
    sed_hashes = {str(p): sha(p) for p in [Path('/data/lsr/atst-sed-service/server.py'), Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt')]}
    for model_info in models.values():
        for filename, expected in model_info['model_files'].items():
            if sha(Path(model_info['model_path']) / filename) != expected:
                raise ValueError('Speech model checksum mismatch')
    return dict(input_sha256=read(DATA/'manifest.json')['input_sha256'], total=20429,
        model_manifest=model, speech_models=models, lane=lane, sed_hashes=sed_hashes,
        asr_revision=digest(models['asr']), aligner_revision=digest(models['aligner']), sed_revision=digest(sed_hashes),
        chunk_size=200, gpu=4, paid_calls=0, reference_diagnostic=False, response_format='text',
        decoding=dict(max_new_tokens=256, max_input_tokens=2048, do_sample=False, dtype='bfloat16', allocator_limit_gib=6),
        worker_rss_limit_gib=12, chunk_timeout_seconds=7200,
        runner_sha256=sha(__file__),
        code_sha256={str(Path(inspect.getfile(c))):sha(inspect.getfile(c)) for c in [LocalTranslationServing, SpeechTranslationBenchmarkPipeline]},
        scoring='All official test audio processed; empty/SED-skipped/invalid outputs scored with available references; missing official references excluded only from translation scores and counted; corpus metrics recomputed globally',
        ordering='Fixed sorted filenames, zh-en then en-zh; no selection by output quality')


def worker(inp, folder):
    from dataflow.utils.speech.benchmark import digest
    from dataflow.statics.pipelines.api_pipelines.speech_translation_benchmark_pipeline import SpeechTranslationBenchmarkPipeline
    from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechProcessingPipeline

    from dataflow.serving.qwen_asr_serving import QwenASRServing
    from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
    from dataflow.serving.atst_sed_serving import ATSTSEDServing
    from dataflow.serving.local_translation_serving import LocalTranslationServing
    p = read(OUT / 'protocol.json')
    if sha(__file__) != p['runner_sha256']:
        raise ValueError('Runner changed during test')
    class Speech(SpeechProcessingPipeline):
        def __init__(self, *args, **kwargs):
            kwargs["enable_short_audio_transport"] = True
            super().__init__(*args, **kwargs)
        pass
    clients = []
    def factory(language, path, output):
        a = QwenASRServing(p['lane']['asr_url'], p['speech_models']['asr']['model_path'], language=language, read_timeout=240)
        retry = QwenASRServing(p['lane']['asr_url'], p['speech_models']['asr']['model_path'], language=language, repetition_penalty=1.1, read_timeout=240)
        align = QwenForcedAlignerServing(p['lane']['aligner_url'], read_timeout=240)
        sed = ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events', read_timeout=240)
        for c in [a, retry, align, sed]:
            c.session.trust_env = False
            clients.append(c)
        return Speech(a, align, str(path), str(output), p['asr_revision'], p['aligner_revision'],
                      retry_serving=retry, sed_serving=sed, sed_revision=p['sed_revision'])
    serving = LocalTranslationServing(MODEL, '/data/lsr/miniconda3/envs/qwen3-asr/bin/python', p['gpu'], folder/'translation_worker.log')
    pipeline = SpeechTranslationBenchmarkPipeline(factory, serving, inp, folder/'pipeline',
        digest({k:p[k] for k in ['asr_revision','aligner_revision','sed_revision','lane','runner_sha256']}),
        digest(p), False, translation_response_format='text', allow_missing_translation_references=True)
    try:
        summary = pipeline.run()
    finally:
        try:
            serving.cleanup()
        finally:
            save(folder/'requests.json', serving.audit)
            save(folder/'resources.json', serving.resources)
            for c in clients:
                c.cleanup()
    rows = [json.loads(line) for line in (folder/'pipeline/translations.jsonl').read_text().splitlines()]
    allowed = {(r['direction'], r['asr_transcript']) for r in rows}
    for call in serving.audit:
        payload = json.loads(call['request']['user'])
        direction = 'en-zh' if 'into Chinese' in call['request']['system'] else 'zh-en'
        if set(payload) != {'source'} or (direction, payload['source']) not in allowed:
            raise ValueError('Translation request is not isolated actual ASR text')
    for path in (folder/'pipeline/speech').glob('*/recordings/*.json'):
        if read(path)['annotations']['sed']['status'] != 'valid':
            raise ValueError('Missing SED result')
    save(folder/'verification.json', dict(status='passed', records=len(rows), sed_required=True,
         actual_asr_main_input=True, paid_calls=0, input_sha256=sha(inp), protocol_sha256=sha(OUT/'protocol.json'),
         result_sha256=sha(folder/'pipeline/translations.jsonl'), summary_sha256=sha(folder/'pipeline/summary.json')))
    print('CHUNK COMPLETE', folder.name, len(rows), summary['end_to_end']['groups'], flush=True)


def monitored_worker(inp, folder, protocol):
    import psutil
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    peak = 0
    with (folder/'run.log').open('ab') as log:
        child = subprocess.Popen([PYTHON, '-u', __file__, '--worker', str(inp), str(folder)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        try:
            while child.poll() is None:
                try:
                    proc = psutil.Process(child.pid)
                    rss = sum(p.memory_info().rss for p in [proc, *proc.children(recursive=True)] if p.is_running())
                    peak = max(peak, rss)
                except psutil.NoSuchProcess:
                    pass
                if peak > protocol['worker_rss_limit_gib'] * 1024**3:
                    raise RuntimeError('Worker process tree exceeds 12 GiB RSS limit')
                if time.monotonic()-start > protocol['chunk_timeout_seconds']:
                    raise TimeoutError('Chunk exceeded two-hour execution limit; caches retained')
                time.sleep(5)
            if child.returncode:
                raise RuntimeError(f'Chunk worker failed with exit {child.returncode}; see {folder}/run.log')
        finally:
            # This process group only contains this batch and its translation worker.
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
            save(folder/'execution.json', dict(seconds=time.monotonic()-start, sampled_peak_tree_rss_mib=peak/1024**2, exit_code=child.returncode))


def publish(chunks, completed, total, summary=None):
    page = ['<!doctype html><meta charset="utf-8"><title>CoVoST2 完整 test</title>',
        '<style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}td,th{padding:8px;border:1px solid #ccc}</style>',
        '<h1>CoVoST2 双向完整 test · 本地语音翻译</h1>',
        f'<p>已完成 {completed}/{total} 条。SED → ASR＋异常重复重试 → Qwen2.5-1.5B 翻译。每批最多200条，音频按需加载。</p>',
        '<p><a href="status.json">实时状态</a> · <a href="protocol.json">冻结协议</a> · <a href="summary.json">最终分数（完成后）</a></p>',
        '<p>测试参考不送入翻译模型；空输出和SED跳过保留计分。官方缺失译文的样本仍处理、单列且不计翻译分数。BLEU/chrF不是准确率。</p>']
    if summary:
        page.append('<table><tr><th>方向</th><th>条数</th><th>BLEU</th><th>chrF</th></tr>')
        for g in summary['end_to_end']['groups']:
            page.append(f"<tr><td>{g['direction']}</td><td>{g['total']}（计分 {g['scored_total']}）</td><td>{g['bleu']:.4f}</td><td>{g['chrf']:.4f}</td></tr>")
        page.append('</table>')
    page.append('<ul>')
    for name in chunks:
        page.append(f'<li><a href="chunks/{name}/pipeline/review.html">{html.escape(name)} 试听与对照</a></li>')
    page.append('</ul>')
    tmp = OUT/'review.html.tmp'; tmp.write_text('\n'.join(page)); tmp.replace(OUT/'review.html')


def aggregate(chunks, inputs):
    from dataflow.operators.translation import TranslationQualityEvaluator
    rows = []
    groups = {}
    coverage = collections.Counter()
    for name in chunks:
        folder = OUT/'chunks'/name
        verified = read(folder/'verification.json')
        if sha(folder/'pipeline/translations.jsonl') != verified['result_sha256']:
            raise ValueError('Chunk results changed')
        rows.extend(json.loads(line) for line in (folder/'pipeline/translations.jsonl').read_text().splitlines())
        s = read(folder/'pipeline/summary.json')
        for language, stats in s['asr'].items():
            coverage.update({language+'/'+k:v for k,v in stats['coverage'].items()})
            for key, group in stats['full_scope_groups'].items():
                acc = groups.setdefault(key, dict(blocks=0, metrics={}))
                acc['blocks'] += group['blocks']
                for metric, counts in group['metrics'].items():
                    dest = acc['metrics'].setdefault(metric, collections.Counter())
                    dest.update({k:v for k,v in counts.items() if k != 'rate'})
    by_id = {r['sample_id']:r for r in rows}
    if len(rows) != len(inputs) or len(by_id) != len(rows) or set(by_id) != {r['sample_id'] for r in inputs}:
        raise ValueError('Incomplete or duplicate test coverage')
    for original in inputs:
        r = by_id[original['sample_id']]
        if any(r[k] != v for k,v in original.items()) or sha(r['speech']['audio_path']) != original['source_audio_sha256']:
            raise ValueError('Test source/reference mismatch')
    for group in groups.values():
        for counts in group['metrics'].values():
            counts['rate'] = counts['errors']/counts['reference_units'] if counts['reference_units'] else None
    metric_rows = [dict(sample_id=r['sample_id'], dataset=r['dataset'], split=r['split'], direction=r['direction'],
        source=r['asr_transcript'], references=r['translation_references'], translation=r['translation'], translation_details=r['translation_details']) for r in rows]
    summary = dict(total=len(rows), end_to_end=TranslationQualityEvaluator().evaluate(metric_rows, allow_empty_source=True, allow_missing_references=True),
        asr_full_scope_groups=groups, sed_coverage=dict(coverage), reference_diagnostic=False,
        empty_asr_count=sum(not r['asr_transcript'].strip() for r in rows),
        invalid_translation_count=sum(r['translation_details']['status']=='invalid_response' for r in rows),
        asr_retry_count=sum(r['asr_retries'] for r in rows), paid_calls=0,
        protocol_sha256=sha(OUT/'protocol.json'), human_review='not performed')
    tmp = OUT/'translations.jsonl.tmp'
    with tmp.open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False)+'\n')
    tmp.replace(OUT/'translations.jsonl')
    save(OUT/'summary.json', summary)
    save(OUT/'verification.json', dict(status='passed', all_official_test_samples_present_once=True,
        audio_hashes_and_references_preserved=True, corpus_scores_recomputed=True, chunks=len(chunks), records=len(rows)))
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run()
        except Exception as exc:
            status('failed', error_type=type(exc).__name__, reason=str(exc), resumable=True)
            raise


def run():
    status('waiting_for_verified_download', target_records=20429)
    while True:
        s = read(DATA/'status.json') if (DATA/'status.json').exists() else {}
        if s.get('stage') == 'complete':
            break
        if s.get('stage') == 'failed':
            raise RuntimeError('Download failed; resume downloader first')
        time.sleep(10)
    manifest = read(DATA/'manifest.json')
    inp = DATA/'input.jsonl'
    if manifest['records'] != 20429 or sha(inp) != manifest['input_sha256'] or not manifest['official_test_filename_sets_equal']:
        raise ValueError('Complete verified test input required')
    inputs = [json.loads(line) for line in inp.read_text().splitlines()]
    p = make_protocol()
    freeze(OUT/'protocol.json', p)
    chunks = []
    completed = 0
    elapsed = 0
    measured = 0
    for direction in ['zh-en', 'en-zh']:
        group = [r for r in inputs if r['direction']==direction]
        for offset in range(0, len(group), p['chunk_size']):
            subset = group[offset:offset+p['chunk_size']]
            name = f'{direction}_{offset//p["chunk_size"]:04d}'
            folder = OUT/'chunks'/name
            subinput = OUT/'inputs'/(name+'.jsonl')
            subinput.parent.mkdir(parents=True, exist_ok=True)
            content = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in subset)
            if subinput.exists() and subinput.read_text()!=content:
                raise ValueError('Frozen batch changed')
            subinput.write_text(content)
            status('running', current_chunk=name, completed=completed, total=len(inputs),
                   remaining_seconds_estimate=(len(inputs)-completed)*elapsed/measured if measured else None)
            verify = folder/'verification.json'
            if not verify.exists():
                start = time.monotonic()
                monitored_worker(subinput, folder, p)
                elapsed += time.monotonic()-start
                measured += len(subset)
            v = read(verify)
            if (v['status']!='passed' or v['input_sha256']!=sha(subinput) or v['protocol_sha256']!=sha(OUT/'protocol.json')
                or v['result_sha256']!=sha(folder/'pipeline/translations.jsonl') or v['summary_sha256']!=sha(folder/'pipeline/summary.json')):
                raise ValueError('Batch verification mismatch')
            chunks.append(name)
            completed += len(subset)
            publish(chunks, completed, len(inputs))
    status('aggregating', completed=completed, total=len(inputs))
    summary = aggregate(chunks, inputs)
    publish(chunks, completed, len(inputs), summary)
    status('complete' if not summary['invalid_translation_count'] else 'completed_with_failures',
           completed=completed, total=len(inputs), groups=summary['end_to_end']['groups'], paid_calls=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', nargs=2, metavar=('INPUT', 'OUTPUT'))
    args = parser.parse_args()
    if args.worker:
        worker(Path(args.worker[0]), Path(args.worker[1]))
    else:
        main()
