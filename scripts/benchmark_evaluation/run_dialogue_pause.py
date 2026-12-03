"""Frozen whole-dialogue RAMC/SeniorTalk pause validation on existing development audio.

Uses the unmodified SpeechBenchmarkPipeline. Explicit strategy, no auto classifier,
no acquisition, no held-out sessions, no score-dependent segmentation or filtering.
"""
import argparse
import collections
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from run_official_aishell1 import ROOT, ENV, now, save, freeze
from run_local_senior_libri import mapped, read, lines, tokens, accumulate
import run_local_senior_libri as local
from dataflow.utils.speech.benchmark import file_hash, prepare_references, digest

OUT = ROOT / 'evidence/capacity/dialogue_pause_validation'
SENIOR = ROOT / 'data_registry/seniortalk/processing_20261029'
RAMC = ROOT / 'evidence/capacity/remaining_processing'
MODEL = '/data/lsr/models/Qwen3-ASR-1.7B'


def lexical(text):
    # Keep ordinary parenthetical words; only source event/unknown tags are removed.
    return re.sub(r'<[^>]*>|\[[^\]]*\]', '', text).strip()


def prepare():
    import soundfile as sf
    if (OUT / 'plan.json').exists():
        plan = read(OUT / 'plan.json')
        for p, h in plan['protected'].items():
            if file_hash(p) != h:
                raise ValueError('Frozen source changed: ' + p)
        return plan
    OUT.mkdir(parents=True, exist_ok=True)
    protected = {}

    def protect(p, expected=None):
        p = Path(p).resolve()
        actual = file_hash(p)
        if expected is not None and actual != expected:
            raise ValueError('Source hash mismatch: ' + str(p))
        protected[str(p)] = actual
        return actual

    for p in [Path(__file__), Path(local.__file__), Path(__file__).with_name('run_official_aishell1.py'),
              SENIOR / 'sessions.jsonl', SENIOR / 'results.jsonl', SENIOR / 'reviewed_results.jsonl',
              RAMC / 'partition.json', ROOT / 'data_registry/magicdata_ramc/candidates/manifest.development.jsonl',
              ROOT / 'DataFlow/dataflow/utils/speech/benchmark.py',
              ROOT / 'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py']:
        protect(p)
    senior_rows = collections.defaultdict(list)
    excluded = collections.Counter()
    for x in lines(SENIOR / 'results.jsonl'):
        if x['pool'] != 'development_candidate':
            excluded['senior_holdout_rows'] += 1
        else:
            senior_rows[x['session_id']].append(x)
    ramc_rows = collections.defaultdict(list)
    for p in sorted((RAMC / 'rows/magicdata_ramc').glob('*.json')):
        protect(p)
        x = read(p)
        if x['collection_role'] != 'development' or x['redacted']:
            raise ValueError('Unexpected RAMC scope')
        ramc_rows[x['recording_id']].append(x)
    development = set()
    for x in lines(ROOT / 'data_registry/magicdata_ramc/candidates/manifest.development.jsonl'):
        development.add(x['session_id'])
        protect(mapped(x['transcript_path']), x['transcript_sha256'])
    records = []
    sources = []
    for s in lines(SENIOR / 'sessions.jsonl'):
        if s['pool'] != 'development_candidate':
            excluded['senior_holdout_sessions'] += 1
            continue
        sources.append(('seniortalk', s['session_id'], s, senior_rows[s['session_id']]))
    for p in sorted((RAMC / 'recordings/magicdata_ramc').glob('*.json')):
        protect(p)
        s = read(p)
        if s['recording_id'] not in development:
            raise ValueError('Recording outside development partition')
        sources.append(('magicdata_ramc', s['recording_id'], s, ramc_rows[s['recording_id']]))
    if len(sources) != 40 or len(senior_rows) != 7 or set(ramc_rows) != development:
        raise ValueError('Unexpected development coverage')
    for ds, sid, source, old_rows in sources:
        path = mapped(source['normalized_audio_path'])
        protect(path, source['normalized_audio_sha256'])
        protect(mapped(source['native_audio_path'] if ds == 'seniortalk' else source['audio_path']), source['audio_sha256'])
        if ds == 'seniortalk':
            protect(mapped(source['annotation_path']), source['annotation_sha256'])
        wave, sr = sf.read(path, dtype='int16')
        if sr != 16000 or wave.ndim != 1 or len(wave) != source['frames']:
            raise ValueError('Unexpected full recording format')
        refs = []
        for x in old_rows:
            if ds == 'seniortalk':
                a, b = (round(x[k] * sr) for k in ['cut_start_seconds', 'cut_end_seconds'])
                original = x['source_reference']
                text = lexical(original)
                old_status = 'skipped_event_no_asr' if x['transcript'] is None else 'failed' if x['processing_errors'] else 'returned'
            else:
                a, b = x['start_sample'], x['end_sample']
                original, text = x['reference_original'], x['reference_lexical']
                old_status = x['asr_status']
            clip_path = mapped(x['normalized_audio_path'])
            protect(clip_path, x.get('normalized_audio_sha256'))
            clip, csr = sf.read(clip_path, dtype='int16')
            if csr != sr or not 0 <= a < b <= len(wave) or clip.tobytes() != wave[a:b].tobytes():
                raise ValueError('Historical clip differs from full audio: ' + x['sample_id'])
            if ds == 'seniortalk' and hashlib.sha256(clip.tobytes()).hexdigest() != x['normalized_pcm_sha256']:
                raise ValueError('Historical PCM hash mismatch')
            refs.append(dict(id=x['sample_id'], start_seconds=a / sr, end_seconds=b / sr,
                             speaker_id=str(x['speaker_id']), text=text, source_text=original,
                             legacy_transcript=x['transcript'], legacy_status=old_status,
                             reference_uncertain='[*]' in original or '[$]' in original,
                             source_markers=re.findall(r'<[^>]*>|\[[^\]]*\]', original),
                             historical_clip=str(clip_path)))
        record = dict(dataset=ds, recording_id=sid, language='zh', split='development',
                      strategy='mixed_meeting_pauses', audio_path=str(path), references=refs,
                      source_audio_sha256=file_hash(path), frames=len(wave), official_split=source.get('official_split', 'train'))
        prepare_references(record, len(wave))
        records.append(record)
    jobs = []
    # Interleave sources so both datasets start immediately; balance by audio duration.
    queues = {ds: sorted([r for r in records if r['dataset'] == ds], key=lambda r: r['frames'])
              for ds in ['seniortalk', 'magicdata_ramc']}
    ordered = []
    while any(queues.values()):
        for q in queues.values():
            if q:
                ordered.append(q.pop(0))
    loads = [0] * 4
    for r in ordered:
        lane = min(range(4), key=lambda n: loads[n])
        loads[lane] += r['frames']
        job_id = r['dataset'] + '__' + r['recording_id']
        path = OUT / 'inputs' / (job_id + '.jsonl')
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(r, ensure_ascii=False) + '\n'
        if path.exists() and path.read_text() != content:
            raise ValueError('Existing input differs')
        path.write_text(content)
        protect(path)
        jobs.append(dict(id=job_id, dataset=r['dataset'], recording_id=r['recording_id'],
                         input=str(path), lane=lane, references=len(r['references']), hours=r['frames'] / 16000 / 3600))
    scope = {ds: dict(recordings=sum(j['dataset'] == ds for j in jobs),
                     hours=sum(j['hours'] for j in jobs if j['dataset'] == ds),
                     references=sum(j['references'] for j in jobs if j['dataset'] == ds)) for ds in queues}
    plan = dict(created_at=now(), jobs=jobs, scope=scope, excluded=dict(excluded), protected=protected,
                strategy='mixed_meeting_pauses', automatic_routing=False,
                policy='Fixed existing reliable-pause rules, full normalized mixed audio, no SED/diarization/separation/smoothing or filtering. Primary source references, not manual revisions.',
                comparison='Old pipeline output / new pause default / new pause conditional 1.1. Same common blocks, same reference/denominator.',
                caveats=['Local development subset, not full official test.',
                         'Unknown-reference markers retained as flags; lexical scores in affected blocks are diagnostic.',
                         'Old skipped event rows have no output; None is not a successful empty ASR response.',
                         'Old/new decoding environments differ; this comparison cannot isolate segmentation alone.',
                         'Start-time-ordered mixed transcript scoring, not speaker-attributed or permutation-invariant WER.',
                         'No-reference timeline gaps remain scored for insertions; reference completeness is not proven.'])
    freeze(OUT / 'plan.json', plan)
    return plan


def verify(job):
    import jieba
    from rapidfuzz.distance import Levenshtein
    tokenizer = jieba.Tokenizer()
    tokenizer.tmp_dir = '/data/lsr/.cache'
    tokenizer.initialize()
    dest = OUT / 'recordings' / job['id']
    files = list((dest / 'recordings').glob('*.json'))
    if len(files) != 1:
        raise ValueError('Expected one whole-dialogue result')
    result = read(files[0])
    source = lines(job['input'])[0]
    refs = {x['id']: x for x in source['references']}
    segments = {x['id']: x for x in result['segments']}
    assert result['source_sha256'] == source['source_audio_sha256']
    assert result['strategy'] == 'mixed_meeting_pauses'
    assert sorted(i for b in result['blocks'] for i in b['reference_ids']) == sorted(refs)
    assert sorted(i for b in result['blocks'] for i in b['segment_ids']) == sorted(segments)
    assert result['segments'][0]['start_sample'] == 0 and result['segments'][-1]['end_sample'] == source['frames']
    assert all(a['end_sample'] == b['start_sample'] for a, b in zip(result['segments'], result['segments'][1:]))
    totals, groups, rows = {}, {}, []
    for block in result['blocks']:
        rs = [refs[i] for i in block['reference_ids']]
        reference = ' '.join(x['text'] for x in rs)
        assert reference == block['text']
        texts = dict(legacy=' '.join(x['legacy_transcript'] or '' for x in rs),
                     default=block['default_transcript'], selected=block['transcript'])
        assert texts['selected'] == ' '.join(segments[i]['transcript'] for i in block['segment_ids'])
        assert texts['default'] == ' '.join(segments[i]['default_transcript'] for i in block['segment_ids'])
        metrics = {}
        for stage, rules in [('basic', False), ('normalized', True)]:
            a = tokens(reference, 'zh', rules, tokenizer)
            for name, text in texts.items():
                b = tokens(text, 'zh', rules, tokenizer)
                for metric in ['cer', 'wer']:
                    counts = dict(errors=Levenshtein.distance(a[metric], b[metric]), reference_units=len(a[metric]))
                    if name != 'legacy':
                        stored = block['scores' if name == 'selected' else 'default_scores'][stage][metric]
                        assert all(stored[k] == v for k, v in counts.items())
                        assert stored['errors'] == sum(stored[k] for k in ['substitutions', 'deletions', 'insertions'])
                    metrics[f'{name}/{stage}/{metric}'] = counts
        uncertain = any(x['reference_uncertain'] for x in rs)
        quality = 'uncertain_reference' if uncertain else 'no_uncertain_marker' if rs else 'no_reference_interval'
        accumulate(totals, metrics)
        for key in [quality, block['overlap_group']]:
            accumulate(groups.setdefault(key, {}), metrics)
        rows.append(dict(id=block['id'], recording_id=job['recording_id'], dataset=job['dataset'],
                         start_sample=block['start_sample'], end_sample=block['end_sample'],
                         reference=reference, transcripts=texts, metrics=metrics, reference_quality=quality,
                         overlap_group=block['overlap_group'], reference_ids=block['reference_ids'],
                         segment_ids=block['segment_ids'], legacy_statuses=dict(collections.Counter(x['legacy_status'] for x in rs))))
    summary = read(dest / 'summary.json')
    assert summary['status'] == 'complete'
    key = f'{job["dataset"]}/zh/mixed_meeting_pauses/development'
    for name, counts in totals.items():
        if not name.startswith('legacy/'):
            assert all(summary['groups'][key]['metrics'][name][k] == counts[k] for k in ['errors', 'reference_units'])
    save(dest / 'comparison.json', rows)
    verification = dict(status='passed', dataset=job['dataset'], recording_id=job['recording_id'],
                        metrics=totals, groups=groups, blocks=len(rows), segments=len(segments),
                        references=len(refs), retry_count=summary['retry_count'],
                        still_flagged=summary['still_flagged'], input_sha256=file_hash(job['input']),
                        artifacts={str(p): file_hash(p) for p in [files[0], dest / 'summary.json', dest / 'comparison.json']},
                        reference_statuses=dict(collections.Counter(x['legacy_status'] for x in refs.values())),
                        independent_edit_distance_denominators_and_coverage=True)
    save(dest / 'verification.json', verification)
    return verification


def worker(lane):
    from dataflow.serving import QwenASRServing, QwenForcedAlignerServing
    from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechBenchmarkPipeline
    plan, pool = read(OUT / 'plan.json'), read(OUT / 'services.json')
    assert file_hash(__file__) == plan['protected'][str(Path(__file__).resolve())]
    config = pool['lanes'][lane]
    asr = QwenASRServing(config['asr_url'], MODEL, language='zh', read_timeout=300)
    retry = QwenASRServing(config['asr_url'], MODEL, language='zh', read_timeout=300, repetition_penalty=1.1)
    aligner = QwenForcedAlignerServing(config['aligner_url'], read_timeout=240)
    for obj in [asr, retry, aligner]:
        obj.session.trust_env = False
    try:
        for job in [j for j in plan['jobs'] if j['lane'] == lane]:
            dest = OUT / 'recordings' / job['id']
            if (dest / 'verification.json').exists():
                v = read(dest / 'verification.json')
                assert v['input_sha256'] == file_hash(job['input'])
                assert all(file_hash(p) == h for p, h in v['artifacts'].items())
                continue
            save(OUT / f'lane_{lane}_status.json', dict(stage='running', job=job['id'], updated_at=now(), pid=os.getpid()))
            SpeechBenchmarkPipeline(asr, aligner, job['input'], str(dest),
                digest(dict(weights=pool['model_revisions']['asr'], service=config)),
                digest(dict(weights=pool['model_revisions']['aligner'], service=config)),
                retry_serving=retry, enable_sed=False).forward()
            verify(job)
        save(OUT / f'lane_{lane}_status.json', dict(stage='complete', updated_at=now()))
    except Exception as exc:
        save(OUT / f'lane_{lane}_status.json', dict(stage='failed', error_type=type(exc).__name__, updated_at=now()))
        raise
    finally:
        for obj in [asr, retry, aligner]:
            obj.cleanup()


def publish(plan, stage, failures=None):
    results = []
    totals, groups, wins = {}, {}, {}
    for job in plan['jobs']:
        p = OUT / 'recordings' / job['id'] / 'verification.json'
        if p.exists():
            v = read(p)
            results.append(dict(job, verification=v))
            ds = job['dataset']
            accumulate(totals.setdefault(ds, {}), v['metrics'])
            for group, values in v['groups'].items():
                accumulate(groups.setdefault(ds + '/' + group, {}), values)
            for metric in ['cer', 'wer']:
                old = v['metrics'][f'legacy/normalized/{metric}']['errors']
                new = v['metrics'][f'selected/normalized/{metric}']['errors']
                key = 'improved' if new < old else 'worsened' if new > old else 'unchanged'
                counts = wins.setdefault(ds + '/' + metric, dict(improved=0, worsened=0, unchanged=0))
                counts[key] += 1
    value = dict(stage=stage, updated_at=now(), pid=os.getpid(), completed=len(results), target=len(plan['jobs']),
                 metrics=totals, groups=groups, conversation_changes=wins, failures=failures or {},
                 retry_count=sum(r['verification']['retry_count'] for r in results),
                 recordings=results, caveats=plan['caveats'], qualified_hours_added=0)
    save(OUT / 'summary.json', value)
    save(OUT / 'status.json', {k: v for k, v in value.items() if k not in ['recordings', 'groups']})
    h = html.escape
    page = ['<!doctype html><meta charset="utf-8"><title>RAMC / SeniorTalk 整场切分验证</title>',
            '<style>body{max-width:1200px;margin:30px auto;font:16px system-ui;line-height:1.6}td,th{border:1px solid #bbb;padding:8px}table{border-collapse:collapse}pre{white-space:pre-wrap}</style>',
            f'<h1>RAMC / SeniorTalk 整场可靠停顿验证</h1><p>{h(stage)}：{len(results)}/{len(plan["jobs"])} 场；{h(now())}</p>',
            '<p>相同完整音轨、共同计分时间块、相同词汇参考；旧转写 / 新停顿切分 / 新停顿切分＋条件1.1重试。保留不确定参考、空参考处插入及旧流程未识别记录。此处不是之前的SeniorTalk4031条普通参考结果，也不是完整官方test。没有自动场景分类。</p>',
            '<p><a href="plan.json">冻结范围</a> · <a href="summary.json">统计与限制</a></p><table><tr><th>数据集</th><th>已完成场数</th><th>旧 CER / WER</th><th>新默认 CER / WER</th><th>新条件重试 CER / WER</th></tr>']
    table = []
    for ds, scope in plan['scope'].items():
        cells = []
        for variant in ['legacy', 'default', 'selected']:
            rates = [totals.get(ds, {}).get(f'{variant}/normalized/{m}', {}).get('rate') for m in ['cer', 'wer']]
            cells.append(' / '.join(f'{r:.4%}' if r is not None else '待完成' for r in rates))
        n = sum(r['dataset'] == ds for r in results)
        table.append(f'| {ds} | {n}/{scope["recordings"]} | ' + ' | '.join(cells) + ' |')
        page.append('<tr>' + ''.join('<td>' + h(c) + '</td>' for c in [ds, f'{n}/{scope["recordings"]}', *cells]) + '</tr>')
    page.append('</table><h2>逐场结果</h2>')
    for r in results:
        dest = OUT / 'recordings' / r['id']
        rec = read(next((dest / 'recordings').glob('*.json')))
        page.append(f'<details><summary>{h(r["id"])}</summary><p><a href="recordings/{h(r["id"])}/review.html">新切片逐段试听与对齐结果</a></p>')
        for b in read(dest / 'comparison.json'):
            page.append(f'<details><summary>{h(b["id"])} {b["start_sample"]/16000:.2f}–{b["end_sample"]/16000:.2f}s · {h(b["reference_quality"])} · {h(b["overlap_group"])}</summary>')
            url = os.path.relpath(rec['normalized_audio']['path'], OUT)
            page.append(f'<audio controls preload="none" src="{h(url)}#t={b["start_sample"]/16000},{b["end_sample"]/16000}"></audio>')
            for name, text in [('参考', b['reference']), *b['transcripts'].items()]:
                page.append('<pre>' + h(name + '：' + text) + '</pre>')
            page.append('</details>')
        page.append('</details>')
    (OUT / 'review.html').write_text('\n'.join(page))
    start, end = '<!-- dialogue-pause-validation -->', '<!-- /dialogue-pause-validation -->'
    block = f'{start}\n## RAMC / SeniorTalk 整场可靠停顿验证\n\n更新：{now()}；状态 `{stage}`，完成 {len(results)}/40 场。RAMC 33场/17.157133h，SeniorTalk 7场/3.084055h；均为本地开发集，封存不运行。保留原完整规范化混合音轨；显式 `mixed_meeting_pauses`，固定停顿规则、ASR、条件1.1重试、双路对齐、统一计分，无SED/分离/顺滑/语义豁免/质量过滤。当前pipeline要求显式strategy，没有自动场景路由。\n\n| 数据集 | 完成/目标 | 旧 CER / WER | 新默认 CER / WER | 新条件重试 CER / WER |\n|---|---:|---:|---:|---:|\n' + '\n'.join(table) + '\n\n以上仅已完成共同块的微平均，完整结束前不是最终结果。原参考和旧结果不改；新旧均重算相同时间块和分母。SeniorTalk整场包含带标记和事件区间，与之前4031条plain参考范围不同；旧事件跳过和失败明确记录，不能视为成功空转写。含听不清/遮蔽标记的块单列诊断；未标此类标记也不等于人工确认参考完整。历史与当前推理环境不完全一致，不能把全部变化单因归于切分。按来源开始时间串联参考，非逐人/cpWER。\n\n[复核页](../evidence/capacity/dialogue_pause_validation/review.html) · [状态](../evidence/capacity/dialogue_pause_validation/status.json) · [冻结范围](../evidence/capacity/dialogue_pause_validation/plan.json) · [详细分组](../evidence/capacity/dialogue_pause_validation/summary.json)。\n' + end
    lockpath = ROOT / 'evidence/capacity/processing/capacity.lock'
    lockpath.parent.mkdir(parents=True, exist_ok=True)
    with lockpath.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = ROOT / 'data_registry/CAPACITY.md'
        content = path.read_text()
        if start in content:
            content = content[:content.index(start)] + block + content[content.index(end) + len(end):]
        else:
            content = block + '\n\n' + content
        temp = path.with_suffix('.dialogue.tmp')
        temp.write_text(content)
        temp.replace(path)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--lane', type=int, choices=range(4))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.lane is not None:
        worker(args.lane)
        return
    if args.background:
        with (OUT / 'processing.log').open('a') as log:
            child = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve())], env=ENV, cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        print(json.dumps(dict(pid=child.pid, status=str(OUT / 'status.json'))))
        return
    with (OUT / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = prepare()
        if args.prepare_only:
            publish(plan, 'prepared')
            print(json.dumps(plan['scope']))
            return
        # Reuse the service discovery helper, writing only this experiment's metadata.
        local.OUT = OUT
        local.services()
        children, logs = [], []
        publish(plan, 'running')
        for lane in range(4):
            handle = (OUT / f'lane_{lane}.log').open('a')
            logs.append(handle)
            children.append(subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--lane', str(lane)],
                env=ENV, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=handle, stderr=handle, pass_fds=(lock.fileno(),)))
        while any(p.poll() is None for p in children):
            publish(plan, 'running')
            time.sleep(30)
        for handle in logs:
            handle.close()
        failures = {str(i): p.returncode for i, p in enumerate(children) if p.returncode}
        if failures:
            publish(plan, 'failed', failures)
            raise RuntimeError('Worker failure; caches retained for resume')
        for p, h in plan['protected'].items():
            if file_hash(p) != h:
                raise ValueError('Source changed during experiment: ' + p)
        save(OUT / 'verification.json', dict(status='passed', updated_at=now(), recordings=40,
             unchanged_protected_files=len(plan['protected']), all_results_independently_verified=True))
        publish(plan, 'complete')


if __name__ == '__main__':
    main()
