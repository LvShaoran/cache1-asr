"""Run the existing full SpeechBenchmarkPipeline on all acquired B00001 clips.

Batching is for persistence and review, not score-based selection. Emilia text
is an automatic source transcript, not a human gold reference. No paid APIs.
"""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/emilia_b00001_processing'
ACQUIRED = ROOT / 'evidence/capacity/emilia_zh_acquisition'
DATA = ROOT / 'datasets/emilia/zh/audio/B00001'
FFMPEG = '/data/lsr/envs/dataflow/bin/ffmpeg'
sys.path.insert(0, '/data/lsr/local_services')
from runtime_env import environment
ENV = environment()
ENV['PATH'] = '/data/lsr/envs/dataflow/bin:' + ENV['PATH']
ENV['PYTHONPATH'] = str(ROOT / 'DataFlow')
os.environ.update(ENV)
sys.path.insert(0, str(ROOT / 'DataFlow'))


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write(path, text):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def freeze(path, obj):
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise RuntimeError('Frozen protocol/input changed: ' + path.name)
    else:
        save(path, obj)


def batches(rows):
    yield rows[:20]
    for start in range(20, len(rows), 250):
        yield rows[start:start + 250]


def prepare():
    with sqlite3.connect(f'file:{ACQUIRED}/ledger.sqlite3?mode=ro', uri=True) as db:
        payloads = [json.loads(x[0]) for x in db.execute("SELECT payload FROM clips WHERE sample_id LIKE 'ZH_B00001_%'")]
    rows = []
    for p in payloads:
        sid = p['sample_id']
        if not re.fullmatch(r'ZH_B00001_[A-Za-z0-9_]+', sid):
            raise ValueError('Unexpected sample identity')
        meta = p['source_metadata']
        if meta['language'] != 'zh' or not isinstance(meta['text'], str) or not meta['text'].strip():
            raise ValueError('Missing or invalid source transcript/language')
        path = Path(p['audio_path']).resolve()
        if path.parent != DATA or path.name != sid + '.mp3':
            raise ValueError('Unexpected local audio path')
        rows.append(dict(dataset='emilia_b00001', recording_id=sid, language='zh',
                         strategy='provided_segments', split='development',
                         usage='production_trial_source_transcript_comparison_not_gold_benchmark',
                         audio_path=str(path), text=meta['text'], speaker_id=meta['speaker'],
                         source_audio_sha256=p['audio_sha256'], source_duration_seconds=p['duration_seconds'],
                         source_repo=p['source_repo'], source_revision=p['source_revision'],
                         source_shard=p['source_shard'], source_member=p['source_member'],
                         source_metadata=meta))
    if len(rows) != 31507 or len({r['recording_id'] for r in rows}) != 31507:
        raise RuntimeError('Expected exactly 31507 acquired B00001 clips')
    if {p.stem for p in DATA.glob('*.mp3')} != {r['recording_id'] for r in rows}:
        raise RuntimeError('Local directory and acquired ledger differ')
    rows.sort(key=lambda r: hashlib.sha256(('emilia-b00001-pipeline-v1:' + r['recording_id']).encode()).hexdigest())
    plan = dict(version='emilia-full-pipeline-1', target='B00001', count=len(rows),
                hours=sum(r['source_duration_seconds'] for r in rows) / 3600,
                source_plan_sha256=file_hash(ACQUIRED / 'plan.json'),
                ordering='sha256(emilia-b00001-pipeline-v1:sample_id); first20 then250; all acquired rows',
                strict_decode='SHA256 then ffmpeg -xerror -err_detect explode to null; nonzero exit or error log quarantined',
                quarantine='Original files remain untouched; explicit failures/coverage; no CER-based filtering',
                reference_kind='Emilia source automatic transcript; disagreement scores, not gold accuracy',
                split_note='development is pipeline technical routing; not an official benchmark split',
                processing='provided_segments; normalization; silero/signal; Qwen default/conditional1.1; dual alignment; basic/normalized metrics',
                disabled=['SED', 'diarization', 'smoothing', 'translation', 'semantic_judge', 'quality_filter'],
                runner_sha256=file_hash(__file__), records=rows)
    freeze(OUT / 'plan.json', plan)
    return plan


def preflight(row):
    path = Path(row['audio_path'])
    if file_hash(path) != row['source_audio_sha256']:
        raise RuntimeError('Source hash mismatch: ' + row['recording_id'])
    cmd = [FFMPEG, '-nostdin', '-hide_banner', '-v', 'error', '-xerror', '-err_detect', 'explode',
           '-i', str(path), '-map', '0:a:0', '-f', 'null', '-']
    try:
        result = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, timeout=120, env=ENV)
        detail = result.stderr.decode('utf-8', errors='replace').strip()
        ok = result.returncode == 0 and not detail
        return dict(recording_id=row['recording_id'], status='passed' if ok else 'decode_error',
                    source_sha256=row['source_audio_sha256'], returncode=result.returncode,
                    diagnostic=detail[:6000], source_duration_seconds=row['source_duration_seconds'])
    except subprocess.TimeoutExpired:
        return dict(recording_id=row['recording_id'], status='decode_timeout',
                    source_sha256=row['source_audio_sha256'], source_duration_seconds=row['source_duration_seconds'])


def add_metrics(total, metrics):
    for name, values in metrics.items():
        acc = total.setdefault(name, dict(errors=0, reference_units=0, substitutions=0, deletions=0, insertions=0))
        for key in ('errors', 'reference_units', 'substitutions', 'deletions', 'insertions'):
            acc[key] += values[key]
        acc['rate'] = acc['errors'] / acc['reference_units'] if acc['reference_units'] else None


def verify_batch(directory, expected, summary):
    """Independently re-count edit distances and verify one-to-one source coverage."""
    from dataflow.utils.speech.error_rates import normalize_text, character_tokens
    from rapidfuzz.distance import Levenshtein
    import jieba
    tokenizer = jieba.Tokenizer()
    tokenizer.tmp_dir = '/data/lsr/.cache'
    tokenizer.initialize()
    expected = {r['recording_id']: r for r in expected}
    seen, totals, export = set(), {}, []
    for path in sorted((directory / 'recordings').glob('*.json')):
        result = json.loads(path.read_text())
        sid = result['recording_id']
        if sid not in expected or sid in seen:
            raise RuntimeError('Unexpected/duplicate result ID')
        seen.add(sid)
        row = expected[sid]
        if result['source_sha256'] != row['source_audio_sha256']:
            raise RuntimeError('Source identity changed')
        if any(len(result[key]) != 1 for key in ('segments', 'blocks', 'references')):
            raise RuntimeError('Provided clip boundaries changed')
        seg, block, ref = result['segments'][0], result['blocks'][0], result['references'][0]
        if block['text'] != row['text'] or ref['text'] != row['text']:
            raise RuntimeError('Source text changed')
        item_metrics = {}
        for version, field in [('default', 'default_transcript'), ('selected', 'transcript')]:
            for stage, rules in [('basic', False), ('normalized', True)]:
                a, b = [normalize_text(t, language='zh', normalize_numbers=rules, normalize_glyphs=rules)
                        for t in (row['text'], seg[field])]
                words = lambda t: [x for x in tokenizer.cut(''.join(t.split()), HMM=False) if x.strip()]
                for metric, x, y in [('cer', character_tokens(a), character_tokens(b)), ('wer', words(a), words(b))]:
                    stored = block['scores' if version == 'selected' else 'default_scores'][stage][metric]
                    if stored['errors'] != Levenshtein.distance(x, y) or stored['reference_units'] != len(x):
                        raise RuntimeError('Independent score count mismatch')
                    if stored['errors'] != sum(stored[k] for k in ('substitutions', 'deletions', 'insertions')):
                        raise RuntimeError('S/D/I count mismatch')
                    item_metrics[f'{version}/{stage}/{metric}'] = stored
        add_metrics(totals, item_metrics)
        export.append(dict(recording_id=sid, source_audio_path=row['audio_path'], source_text=row['text'],
                           transcript=seg['transcript'], default_transcript=seg['default_transcript'],
                           retry_transcript=seg['retry_transcript'], retry_triggered=seg['retry_triggered'],
                           source_duration_seconds=row['source_duration_seconds'],
                           normalized_audio_path=result['normalized_audio']['path'],
                           speech_ratio=result['speech_ratio'], signal_diagnostics=result['signal_diagnostics'],
                           asr_alignment=seg['asr_alignment'], source_alignment=ref['reference_alignment'],
                           scores=block['scores'], detailed_result=str(path)))
    if seen != set(expected) or summary['recordings'] != len(expected):
        raise RuntimeError('Batch coverage mismatch')
    original = summary['groups']['emilia_b00001/zh/provided_segments/development']['metrics']
    if totals != original:
        raise RuntimeError('Aggregate counts/rates mismatch')
    write(directory / 'transcripts.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in export))
    verification = dict(count=len(seen), hours=sum(r['source_duration_seconds'] for r in expected.values()) / 3600,
                        input_sha256=file_hash(directory / 'input.jsonl'), summary_sha256=file_hash(directory / 'summary.json'),
                        transcripts_sha256=file_hash(directory / 'transcripts.jsonl'),
                        independent_counts_verified=True, original_source_text_preserved=True)
    save(directory / 'verification.json', verification)
    return verification


def aggregate(plan, checks, completed, stage):
    totals, successful, hours, retries, flagged = {}, 0, 0., 0, 0
    alignment = {'asr': collections.Counter(), 'source': collections.Counter()}
    per_batch = []
    for directory, summary, verified in completed:
        successful += summary['recordings']
        hours += verified['hours']
        retries += summary['retry_count']
        flagged += summary['still_flagged']
        add_metrics(totals, summary['groups']['emilia_b00001/zh/provided_segments/development']['metrics'])
        alignment['asr'].update(summary['asr_alignment_status'])
        alignment['source'].update(summary['reference_alignment_status'])
        per_batch.append(dict(batch=directory.name, recordings=summary['recordings'], review=f'batches/{directory.name}/review.html'))
    bad = [x for x in checks.values() if x['status'] != 'passed']
    result = dict(updated_at=now(), status=stage, requested_clips=plan['count'], requested_hours=plan['hours'],
                  preflight_checked=len(checks), decode_rejected=len(bad),
                  decode_rejected_hours=sum(x['source_duration_seconds'] for x in bad) / 3600,
                  processed_clips=successful, processed_hours=hours, pending_clips=plan['count'] - successful - len(bad),
                  metrics=totals, retry_count=retries, still_flagged=flagged, alignment=alignment,
                  batches=per_batch, reference_kind=plan['reference_kind'],
                  interpretation='Differences from source automatic text; not verified transcription accuracy or 4% acceptance',
                  qualified_hours_added=0)
    if stage.startswith('complete') and result['pending_clips'] != 0:
        raise RuntimeError('Not all requested clips accounted for')
    save(OUT / 'summary.json', result)
    write(OUT / 'decode_failures.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in bad))
    temp = OUT / 'transcripts.jsonl.tmp'
    with temp.open('wb') as out:
        for directory, _, _ in completed:
            with (directory / 'transcripts.jsonl').open('rb') as source:
                for chunk in iter(lambda: source.read(1024**2), b''):
                    out.write(chunk)
    temp.replace(OUT / 'transcripts.jsonl')
    page = ['<!doctype html><meta charset="utf-8"><title>Emilia B00001 转写复核</title>',
            '<style>body{max-width:1050px;margin:30px auto;font:16px system-ui}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}</style>',
            '<h1>Emilia B00001 转写复核</h1>',
            '<p>来源文本是 Emilia 自动转写，CER/WER 表示与来源文本的差异，不是人工标准答案下的识别准确率。未启用顺滑、翻译或语义豁免。</p>',
            f'<p>全流程完成 {successful:,}/{plan["count"]:,} 条；解码异常 {len(bad)} 条；更新时间 {now()}。</p>',
            '<p><a href="summary.json">统计</a> · <a href="transcripts.jsonl">已完成转写</a> · <a href="decode_failures.jsonl">解码异常</a></p>',
            '<table><tr><th>口径</th><th>CER</th><th>WER</th></tr>']
    for rule, label in [('basic', '基础清洗'), ('normalized', '数字／字形归一化比较')]:
        vals = [totals.get(f'selected/{rule}/{m}', {}).get('rate') for m in ('cer', 'wer')]
        page.append('<tr><td>' + label + '</td>' + ''.join('<td>' + (f'{v:.4%}' if v is not None else '待处理') + '</td>' for v in vals) + '</tr>')
    page.append('</table><h2>分批试听</h2><ul>')
    page.extend(f'<li><a href="{b["review"]}">{b["batch"]}（{b["recordings"]} 条）</a></li>' for b in per_batch)
    page.append('</ul>')
    write(OUT / 'review.html', '\n'.join(page))
    return result


def document(state):
    start, end = '<!-- emilia-b00001-processing -->', '<!-- /emilia-b00001-processing -->'
    summary = json.loads((OUT / 'summary.json').read_text()) if (OUT / 'summary.json').exists() else {}
    body = f'''{start}
## Emilia B00001 完整流程转写试跑

更新：{now()}；状态 `{state['stage']}`，PID `{os.getpid()}`。范围 31,507 条、77.954993 小时，保留原有片段边界。现有 ASR 8002 和 Aligner 8010；本轮无付费 API。

处理：源文件 SHA256＋FFmpeg 严格解码预检 → 标准化 16k 单声道 → Silero VAD/信号诊断 → Qwen3-ASR-1.7B／异常长输出时 1.1 重试 → 双路强制对齐 → 基础及数字/字形 CER/WER。源文本、新转写、默认/重试结果和原音频保留；SED、说话人分离、顺滑、翻译、语义归因及质量过滤关闭。前20条、后续每250条仅为固定执行批次，全量均在计划内，非按错误率挑选。

已核验完成 {summary.get('processed_clips', 0):,}/31,507 条（{summary.get('processed_hours', 0):.6f} h）；解码异常 {summary.get('decode_rejected', 0)} 条。异常文件原件保留并单列，不计为成功，不用失败后的子集声称全量达标。服务失败则暂停并保留缓存续跑。

**来源参考是 Emilia 自动转写；这里 CER/WER 表示文本差异，不是人工金标准错误率，也不证明新数据 CER＜4%。未增加人工合格时长。** pipeline 输入 development 仅为接口路由，不声称官方评测 split。
'''
    if summary.get('metrics'):
        body += '\n| 已完成部分口径 | CER | WER |\n|---|---:|---:|\n'
        for rule, label in [('basic', '基础清洗'), ('normalized', '数字/字形归一化')]:
            values = [summary['metrics'][f'selected/{rule}/{m}'] for m in ('cer', 'wer')]
            body += '| ' + label + ' | ' + ' | '.join(f"{v['rate']:.4%}（{v['errors']}/{v['reference_units']}）" if v['rate'] is not None else '无参考分母' for v in values) + ' |\n'
        body += '\n分数随全量进度更新；汇总累加错误数/参考单位，不平均片段百分比。每批独立编辑距离复核覆盖与分母。\n'
    body += '''
[总体进度](../evidence/capacity/emilia_b00001_processing/status.json) · [统计](../evidence/capacity/emilia_b00001_processing/summary.json) · [试听入口](../evidence/capacity/emilia_b00001_processing/review.html) · [转写清单](../evidence/capacity/emilia_b00001_processing/transcripts.jsonl) · [处理日志](../evidence/capacity/emilia_b00001_processing/processing.log) · [解码异常](../evidence/capacity/emilia_b00001_processing/decode_failures.jsonl)。当前批次逐条进度路径见 status.json 的 pipeline_status。文档和汇总每批结束更新。

后台断线可继续；续跑：`/data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/emilia_acquisition/process_b00001.py --background`，锁防重入，已完成推理按冻结协议复用。
''' + end
    lockpath = ROOT / 'evidence/capacity/processing/capacity.lock'
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    with lockpath.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = ROOT / 'data_registry/CAPACITY.md'
        text = path.read_text()
        if start in text:
            a, b = text.index(start), text.index(end) + len(end)
            text = text[:a] + body + text[b:]
        else:
            a = text.index('\n') + 1
            text = text[:a] + '\n' + body + '\n' + text[a:]
        text = re.sub(r'最后修改：[^\n]+', f'最后修改：{now()}（北京时间）。', text, count=1)
        write(path, text)


def status(stage, **extra):
    value = dict(updated_at=now(), pid=os.getpid(), stage=stage, **extra)
    save(OUT / 'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)
    document(value)


def model_revision(path, service_record):
    files = sorted(p for p in Path(path).iterdir() if p.is_file() and
                   (p.suffix in {'.json', '.safetensors'} or p.name.endswith('.model')))
    return dict(model_path=path, model_files={p.name: file_hash(p) for p in files},
                service_record_sha256=file_hash(service_record))


def run():
    from dataflow.serving.qwen_asr_serving import QwenASRServing
    from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
    from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechBenchmarkPipeline
    from dataflow.utils.speech.benchmark import digest
    import requests
    status('preparing')
    plan = prepare()
    model = '/data/lsr/models/Qwen3-ASR-1.7B'
    align_model = '/data/lsr/models/Qwen3-ForcedAligner-0.6B'
    with requests.Session() as session:
        session.trust_env = False
        response = session.get('http://127.0.0.1:8002/v1/models', timeout=15)
        response.raise_for_status()
        if model not in [r['id'] for r in response.json()['data']]:
            raise RuntimeError('Unexpected ASR model')
        response = session.get('http://127.0.0.1:8010/health', timeout=15)
        response.raise_for_status()
        if response.json().get('model') != align_model:
            raise RuntimeError('Unexpected aligner model')
    revisions = dict(asr=model_revision(model, '/data/lsr/local_services/asr.json'),
                     aligner=model_revision(align_model, '/data/lsr/local_services/aligner.json'))
    freeze(OUT / 'model_revisions.json', revisions)
    checks, completed = {}, []
    aggregate(plan, checks, completed, 'running')
    with ExitStack() as resources:
        asr = QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions', model, language='zh', read_timeout=240)
        retry = QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions', model, language='zh', read_timeout=240, repetition_penalty=1.1)
        aligner = QwenForcedAlignerServing('http://127.0.0.1:8010/v1/align', read_timeout=180)
        for service in (asr, retry, aligner):
            service.session.trust_env = False
            resources.callback(service.cleanup)
        for number, batch in enumerate(batches(plan['records'])):
            directory = OUT / 'batches' / f'{number:04d}'
            directory.mkdir(parents=True, exist_ok=True)
            status('strict_decode_preflight', batch=number, requested=31507,
                   completed=sum(s['recordings'] for _, s, _ in completed))
            preflight_file = directory / 'preflight.json'
            if preflight_file.exists():
                checked = json.loads(preflight_file.read_text())
                if [(r['recording_id'], r['source_sha256']) for r in checked] != [(r['recording_id'], r['source_audio_sha256']) for r in batch]:
                    raise RuntimeError('Preflight source identity differs')
                for row in batch:
                    if file_hash(row['audio_path']) != row['source_audio_sha256']:
                        raise RuntimeError('Source file changed after preflight')
            else:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    checked = list(pool.map(preflight, batch))
                save(preflight_file, checked)
            checks.update((r['recording_id'], r) for r in checked)
            valid = [r for r in batch if checks[r['recording_id']]['status'] == 'passed']
            content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in valid)
            manifest = directory / 'input.jsonl'
            if manifest.exists() and manifest.read_text() != content:
                raise RuntimeError('Frozen batch input changed')
            if not manifest.exists():
                write(manifest, content)
            if valid:
                status('full_pipeline', batch=number, batch_valid=len(valid), requested=31507,
                       completed=sum(s['recordings'] for _, s, _ in completed),
                       decode_rejected=sum(x['status'] != 'passed' for x in checks.values()),
                       pipeline_status=str(directory / 'status.json'))
                summary = SpeechBenchmarkPipeline(asr, aligner, str(manifest), str(directory),
                    digest(revisions['asr']), digest(revisions['aligner']), retry_serving=retry,
                    vad_backend='silero', enable_smoothing=False, enable_sed=False).forward()
                verified = verify_batch(directory, valid, summary)
                completed.append((directory, summary, verified))
            result = aggregate(plan, checks, completed, 'running')
            status('batch_complete', batch=number, completed=result['processed_clips'],
                   requested=31507, decode_rejected=result['decode_rejected'])
    final_stage = 'complete_with_decode_failures' if any(x['status'] != 'passed' for x in checks.values()) else 'complete'
    result = aggregate(plan, checks, completed, final_stage)
    status(final_stage, completed=result['processed_clips'], requested=31507,
           decode_rejected=result['decode_rejected'], summary=str(OUT / 'summary.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.lock_fd is not None:
        lock = os.fdopen(args.lock_fd, 'a+')
    else:
        lock = (OUT / 'worker.lock').open('a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('B00001 task already running; no duplicate launched.')
            return
    if args.background:
        with (OUT / 'processing.log').open('ab', buffering=0) as log:
            child = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--lock-fd', str(lock.fileno())],
                cwd=ROOT / 'DataFlow', env=ENV, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True, pass_fds=(lock.fileno(),))
        save(OUT / 'worker.json', dict(pid=child.pid, launched_at=now(), script=str(Path(__file__).resolve())))
        print(json.dumps(dict(pid=child.pid, status=str(OUT / 'status.json'), log=str(OUT / 'processing.log'))))
        return
    try:
        run()
    except Exception as exc:
        status('failed', error_type=type(exc).__name__)
        # Existing model adapters redact secrets; local traceback permits diagnosis.
        raise


if __name__ == '__main__':
    main()
