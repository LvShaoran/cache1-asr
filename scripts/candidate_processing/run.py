"""Resumable development-only normalization, VAD, ASR, dual alignment and diagnostics.

Updated 2026-11-01. Current progress is published into CAPACITY.md, never a new REPORT.
Run through launch.py so DataFlow's relative lazy-import paths and caches are correct.
"""
import argparse
import collections
import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import os
import resource
import shutil
import signal
import sys
import time
import traceback

import pandas as pd
import requests
import soundfile as sf
import torch

from dataflow.operators.core_speech.generate.audio_format_normalizer import AudioFormatNormalizer
from dataflow.operators.core_speech.generate.asr_generator import ASRGenerator
from dataflow.operators.core_speech.generate.speech_forced_alignment_generator import SpeechForcedAlignmentGenerator
from dataflow.operators.core_speech.eval.voice_activity_evaluator import VoiceActivityEvaluator
from dataflow.operators.core_speech.eval.audio_metadata_evaluator import AudioMetadataEvaluator
from dataflow.operators.core_speech.eval.audio_interference_evidence_evaluator import AudioInterferenceEvidenceEvaluator
from dataflow.operators.core_speech.eval.asr_quality_evaluator import ASRQualityEvaluator
from dataflow.serving.qwen_asr_serving import QwenASRServing
from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
from dataflow.utils.speech.error_rates import normalize_text, character_tokens, edit_distance
from dataflow.utils.speech.glyphs import glyph_normalization_protocol
from dataflow.utils.speech.error_rates import scoring_normalization_protocol

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/processing'
SOURCES = ('aishell1', 'librispeech')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def rows(path):
    # Any malformed line raises with its physical line number; evidence stays unchanged.
    result = []
    with path.open() as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{number}: {exc}') from exc
    return result


class Memory:
    def __init__(self, records):
        self.df = pd.DataFrame(records)

    def read(self, kind):
        assert kind == 'dataframe'
        return self.df.copy()

    def write(self, dataframe):
        self.df = dataframe.copy()
        return 'memory'


def scores(reference, transcript, normalize_numbers=True, normalize_glyphs=True,
           language=None, chinese_script="none"):
    options = dict(normalize_numbers=normalize_numbers, normalize_glyphs=normalize_glyphs,
                   language=language, chinese_script=chinese_script)
    ref = normalize_text(reference, **options)
    hyp = normalize_text(transcript, **options)
    result = {}
    for name, a, b in [('word', ref.split(), hyp.split()),
                       ('character', character_tokens(ref), character_tokens(hyp))]:
        errors = edit_distance(a, b)
        result[name + '_errors'] = errors
        result['reference_' + name + 's'] = len(a)
        result['wer' if name == 'word' else 'cer'] = errors / len(a) if a else None
    return result


def ordered(records):
    # Timing subset uses metadata only: corrected pilot, duration extrema, both source genders.
    first = [r for r in records if r.get('transcript_review_status') == 'user_corrected'][:1]
    first += [min(records, key=lambda r: (r['duration_seconds'], r['sample_id'])),
              max(records, key=lambda r: (r['duration_seconds'], r['sample_id']))]
    for gender in ('F', 'M'):
        group = [r for r in records if r['source_gender'] == gender]
        if group:
            first.append(min(group, key=lambda r: r['sample_id']))
    result = []
    seen = set()
    for row in first + sorted(records, key=lambda r: (r['speaker_id'], r['sample_id'])):
        if row['sample_id'] not in seen:
            seen.add(row['sample_id'])
            result.append(row)
    return result


def publish_capacity(summary):
    path = ROOT / 'data_registry/CAPACITY.md'
    lock = (OUT / 'capacity.lock').open('a')
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        text = path.read_text()
        begin, end = '<!-- candidate-processing -->', '<!-- /candidate-processing -->'
        lines = [begin, '', '## 开发候选机器处理进度', '',
                 f'更新时间：{summary["updated_at_beijing"]}。状态：`{summary["status"]}`。', '',
                 '| 来源 | 已处理 / 开发候选 | 已处理音频（h） | ASR 非空 | 来源 / ASR 对齐有效 | 主诊断 |',
                 '|---|---:|---:|---:|---:|---|']
        for ds, name in [('aishell1', 'AISHELL-1'), ('librispeech', 'LibriSpeech')]:
            s = summary['sources'][ds]
            metric = 'cer' if ds == 'aishell1' else 'wer'
            value = s['micro_' + metric]
            metric_text = f'{metric.upper()} {value:.2%}' if value is not None else '待处理'
            lines.append(f'| {name} | {s["completed"]:,} / {s["total"]:,} | {s["processed_audio_hours"]:.6f} | '
                         f'{s["asr_nonempty"]:,} | {s["reference_alignment_valid"]:,} / {s["asr_alignment_valid"]:,} | {metric_text} |')
        lines += ['', '流程：原生哈希核对 → AudioFormatNormalizer → Silero VAD/信号诊断 → Qwen ASR → 来源与 ASR 文本分别强制对齐 → 质量诊断。',
                  '保留既有人工修正；修正文本另做诊断，不覆盖来源。已有配对短句不重新切片。主诊断按来源参考统计；中文以 CER 为主，分词不同造成的 WER 只作附属指标。',
                  '716 条封存核验候选未送入流程；机器标记仅用于定向复核，不自动删样本或增加合格小时。来源候选获取章节和旧报告中的“未运行”描述代表扩采完成当时，当前进度以本节为准。', '',
                  '[实时状态](../evidence/capacity/processing/status.json) · [统计](../evidence/capacity/processing/summary.json) · '
                  '[固定协议](../evidence/capacity/processing/protocol.json) · [结果](../evidence/capacity/processing/results.jsonl) · '
                  '[处理日志](../evidence/capacity/processing/processing.log)', '']
        if summary.get('error'):
            lines += [f'停止原因：`{summary["error"]}`；保留断点，未把服务故障判成数据质量失败。', '']
        lines.append(end)
        block = '\n'.join(lines)
        if begin in text:
            text = text[:text.index(begin)] + block + text[text.index(end) + len(end):]
        else:
            position = text.index('## 目标与记账口径')
            text = text[:position] + block + '\n\n' + text[position:]
        line = next(s for s in text.splitlines() if s.startswith('最后修改：'))
        text = text.replace(line, f'最后修改：{summary["updated_at_beijing"]}。', 1)
        temp = path.with_suffix('.md.tmp')
        temp.write_text(text)
        temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit-per-source', type=int, default=0)
    args = parser.parse_args()
    assert args.limit_per_source >= 0
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    manifests = {}
    identities = {}
    input_hashes = {}
    holdout_count = 0
    for ds in SOURCES:
        reg = ROOT / 'data_registry' / ds / 'candidates_20261101'
        dev = rows(reg / 'manifest.development.jsonl')
        held = rows(reg / 'manifest.sealed_holdout.jsonl')
        assert len({r['sample_id'] for r in dev}) == len(dev)
        assert all(r['collection_role'] == 'development' and r['dataset'] == ds for r in dev)
        for field in ['speaker_id'] + (['book_id', 'group_id'] if ds == 'librispeech' else []):
            assert not {r[field] for r in dev} & {r[field] for r in held}
        manifests[ds] = ordered(dev)
        identities[ds] = {r['sample_id']: r for r in dev}
        holdout_count += len(held)
        input_hashes[ds] = {name: sha(reg / name) for name in
                            ['manifest.development.jsonl', 'manifest.sealed_holdout.jsonl',
                             'selection.frozen.jsonl', 'sampling_plan.frozen.json']}
    code_root = ROOT / 'DataFlow/dataflow'
    code_paths = ['operators/core_speech/generate/audio_format_normalizer.py',
                  'operators/core_speech/generate/asr_generator.py',
                  'operators/core_speech/generate/speech_forced_alignment_generator.py',
                  'operators/core_speech/eval/voice_activity_evaluator.py',
                  'operators/core_speech/eval/audio_metadata_evaluator.py',
                  'operators/core_speech/eval/audio_interference_evidence_evaluator.py',
                  'operators/core_speech/eval/asr_quality_evaluator.py',
                  'serving/api_asr_serving.py', 'serving/qwen_asr_serving.py',
                  'serving/qwen_forced_aligner_serving.py', 'utils/speech/vad.py', 'utils/speech/error_rates.py', 'utils/speech/glyphs.py']
    protocol = dict(schema_version=1, input_sha256=input_hashes,
                    code_sha256={p: sha(code_root / p) for p in code_paths},
                    runner_sha256=sha(__file__), launcher_sha256=sha(Path(__file__).with_name('launch.py')),
                    runtime_env_sha256=sha('/data/lsr/local_services/runtime_env.py'),
                    python=sys.executable, versions={p: importlib.metadata.version(p) for p in
                        ['torch', 'silero-vad', 'numpy', 'pandas', 'soundfile', 'requests']},
                    ffmpeg=shutil.which('ffmpeg'), source_manifests='data_registry/<dataset>/candidates_20261101/manifest.development.jsonl',
                    total=sum(len(v) for v in manifests.values()), holdout_count=holdout_count,
                    holdout_processed=0, workers=1, math_threads=1, minimum_free_disk_bytes=5 * 1024**3,
                    normalization='AudioFormatNormalizer: 16 kHz mono PCM16 WAV; original preserved',
                    vad='Silero CPU, default detector, zero padding, diagnostics only; no recutting',
                    asr=dict(url='http://127.0.0.1:8002/v1/audio/transcriptions',
                             model='/data/lsr/models/Qwen3-ASR-1.7B', prompt='', languages={'aishell1': 'zh', 'librispeech': 'en'}),
                    alignment=dict(url='http://127.0.0.1:8010/v1/align', end_tolerance_seconds=.08,
                                   texts='source and ASR separately; corrected human text additionally if distinct', reuse='exact text equality only'),
                    scoring='source micro CER for zh, micro WER for en; lowercase/punctuation removal; normalize_numbers=True (Chinese explicit numeric contexts and English number words, digits, money/percent; ambiguous Chinese forms and other language number words unsupported); normalize_glyphs=True, explicit language, chinese_script=none (see glyph_normalization); human-corrected scores separate',
                    text_scoring=scoring_normalization_protocol(),
                    glyph_normalization={lang: glyph_normalization_protocol(lang) for lang in ('zh','en')},
                    review='flags only, no automatic rejection/acceptance or qualified-hour credit',
                    timing='metadata-only ordering: corrected pilot, shortest, longest, both genders; not a quality-rate estimate')
    pp = OUT / 'protocol.json'
    if pp.exists():
        assert json.loads(pp.read_text()) == protocol, 'Protocol/code/environment changed; inspect before mixing runs'
    else:
        save(pp, protocol)
    protocol_hash = sha(pp)
    done = {ds: {} for ds in SOURCES}
    for ds in SOURCES:
        for path in (OUT / 'rows' / ds).glob('*.json'):
            row = json.loads(path.read_text())
            src = identities[ds][row['sample_id']]
            assert row['protocol_sha256'] == protocol_hash and row['audio_sha256'] == src['audio_sha256']
            assert sha(row['normalized_audio_path']) == row['normalized_audio_sha256']
            done[ds][row['sample_id']] = row
    started = time.monotonic()
    timings = []
    state = dict(status='starting', pid=os.getpid(), started_at=now(), total=protocol['total'],
                 limit_per_source=args.limit_per_source, protocol_sha256=protocol_hash)

    def publish(status):
        state.update(status=status, updated_at=now(), completed=sum(len(v) for v in done.values()),
                     elapsed_seconds=round(time.monotonic() - started, 2),
                     peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
        state['remaining'] = protocol['total'] - state['completed']
        if timings:
            state['seconds_per_new_sample'] = sum(timings) / len(timings)
            state['estimated_remaining_seconds'] = state['remaining'] * state['seconds_per_new_sample']
        save(OUT / 'status.json', state)
        summary = dict(status=status, updated_at=state['updated_at'],
                       updated_at_beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S 北京时间'),
                       sources={}, holdout_processed=0, existing_human_reviews_preserved=True,
                       new_qualified_hours_credited=0)
        if state.get('error'):
            summary['error'] = state['error']
        with (OUT / 'results.jsonl.tmp').open('w') as target:
            for ds in SOURCES:
                completed = [done[ds][r['sample_id']] for r in manifests[ds] if r['sample_id'] in done[ds]]
                for row in completed:
                    target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                s = dict(total=len(manifests[ds]), completed=len(completed),
                         development_audio_hours=sum(r['duration_seconds'] for r in manifests[ds]) / 3600,
                         processed_audio_hours=sum(r['duration_seconds'] for r in completed) / 3600,
                         asr_nonempty=sum(bool(r['transcript']) for r in completed),
                         asr_alignment_valid=sum(r['asr_alignment'] is not None for r in completed),
                         reference_alignment_valid=sum(r['reference_alignment'] is not None for r in completed),
                         review_flagged_rows=sum(bool(r['review_reasons']) for r in completed),
                         review_flags=dict(collections.Counter(f for r in completed for f in r['review_reasons'])),
                         new_qualified_hours_credited=0)
                for unit, metric in [('word', 'wer'), ('character', 'cer')]:
                    errors = sum(r['source_scores'][unit + '_errors'] for r in completed)
                    units = sum(r['source_scores']['reference_' + unit + 's'] for r in completed)
                    s.update({unit + '_errors': errors, 'reference_' + unit + 's': units,
                              'micro_' + metric: errors / units if units else None})
                summary['sources'][ds] = s
        (OUT / 'results.jsonl.tmp').replace(OUT / 'results.jsonl')
        save(OUT / 'summary.json', summary)
        publish_capacity(summary)
        print(json.dumps(state, ensure_ascii=False), flush=True)

    try:
        publish('starting')
        for label, url in [('asr_models', 'http://127.0.0.1:8002/v1/models'),
                           ('aligner', 'http://127.0.0.1:8010/health')]:
            resp = requests.get(url, timeout=(5, 15))
            resp.raise_for_status()
            save(OUT / (label + '_health.json'), resp.json())
            if label == 'asr_models':
                assert protocol['asr']['model'] in [v['id'] for v in resp.json()['data']]
        asrs = {ds: QwenASRServing(api_url=protocol['asr']['url'], model_name=protocol['asr']['model'],
                                  language=protocol['asr']['languages'][ds], connect_timeout=8, read_timeout=180) for ds in SOURCES}
        align = QwenForcedAlignerServing(api_url=protocol['alignment']['url'], connect_timeout=8, read_timeout=180)
        asrops = {ds: ASRGenerator(asrs[ds], system_prompt='') for ds in SOURCES}
        alignops = {ds: SpeechForcedAlignmentGenerator(align, language='Chinese' if ds == 'aishell1' else 'English', batch_size=1, end_tolerance_seconds=.08) for ds in SOURCES}
        norms = {ds: AudioFormatNormalizer(output_dir=str(ROOT / 'datasets' / ds / 'processing/normalized')) for ds in SOURCES}
        vad = VoiceActivityEvaluator(backend='silero')
        vad.detector.prepare()
        meta = AudioMetadataEvaluator()
        interference = AudioInterferenceEvidenceEvaluator()
        quality = ASRQualityEvaluator(require_alignment=True)
        logging.disable(logging.INFO)
        publish('running')
        # Interleave the first metadata-selected records, then process the rest of each source.
        schedule = [(ds, r) for i in range(5) for ds in SOURCES for r in manifests[ds][i:i + 1]]
        schedule += [(ds, r) for ds in SOURCES for r in manifests[ds][5:]]
        counts = collections.Counter()
        for ds, row in schedule:
            if args.limit_per_source and counts[ds] >= args.limit_per_source:
                continue
            counts[ds] += 1
            sid = row['sample_id']
            if sid in done[ds]:
                continue
            assert shutil.disk_usage(ROOT).free > protocol['minimum_free_disk_bytes'], 'Disk space below 5 GiB'
            t0 = time.monotonic()
            state['current_sample'] = f'{ds}/{sid}'
            state['updated_at'] = now()
            save(OUT / 'status.json', state)
            source_path = Path(row['audio_path']).resolve()
            assert source_path.is_relative_to(ROOT / 'datasets') and sha(source_path) == row['audio_sha256'], 'Source hash/path mismatch'
            cp = OUT / 'checkpoints' / ds / (sid + '.json')
            out = json.loads(cp.read_text()) if cp.exists() else dict(row, protocol_sha256=protocol_hash)
            assert out['protocol_sha256'] == protocol_hash and out['audio_sha256'] == row['audio_sha256']
            normalized = ROOT / 'datasets' / ds / 'processing/normalized' / (sid + '.wav')
            if not normalized.exists():
                st = Memory([row])
                norms[ds].run(st)
                assert len(st.df) == 1, 'Normalization failed'
                Path(st.df.iloc[0]['normalized_audio_path']).replace(normalized)
            info = sf.info(normalized)
            assert info.samplerate == 16000 and info.channels == 1 and info.subtype == 'PCM_16'
            assert info.frames == row['frames'], 'Normalization changed duration'
            pcm, _ = sf.read(normalized, dtype='int16')
            assert hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest() == row['decoded_pcm16le_sha256'], 'Normalized PCM mismatch'
            out.update(normalized_audio_path=str(normalized), normalized_audio_sha256=sha(normalized))
            if 'signal_evidence' not in out:
                st = Memory([{'audio': str(normalized)}])
                meta.run(st, input_key='audio')
                out['audio_metadata'] = st.df.iloc[0]['audio_metadata']
                sr, raw_pcm = vad.detector.read_wav(str(normalized))
                intervals = vad.detector.detect(str(normalized), raw_pcm, sr)
                out['vad_intervals_seconds'] = [[a / sr, b / sr] for a, b in intervals]
                out['speech_ratio'] = sum(b - a for a, b in intervals) / info.frames
                out['signal_evidence'] = interference.evaluate_path(str(normalized))
                save(cp, out)
            response_path = OUT / 'responses' / ds / (sid + '.json')
            response_data = json.loads(response_path.read_text()) if response_path.exists() else {}
            active = ['']

            def capture(response, *unused_args, **unused_kwargs):
                try:
                    body = response.json()
                except ValueError:
                    body = {'invalid_json': True}
                response_data[active[0]] = {'http_status': response.status_code, 'body': body}
                save(response_path, response_data)

            asrs[ds].session.hooks['response'] = [capture]
            align.session.hooks['response'] = [capture]
            if 'transcript' not in out:
                active[0] = 'asr'
                st = Memory([{'audio': str(normalized)}])
                asrops[ds].run(st, input_key='audio')
                out['transcript'] = st.df.iloc[0]['transcript'] if len(st.df) else ''
                out['asr_status'] = 'success' if out['transcript'] else 'empty'
                save(cp, out)
            pairs = [('asr_alignment', out['transcript']), ('reference_alignment', row['reference_original'])]
            reviewed = row.get('reviewed_text')
            if reviewed is not None:
                pairs.append(('reviewed_alignment', reviewed))
            texts_aligned = {}
            for key, text in pairs:
                if key not in out:
                    if not text.strip():
                        out[key] = None
                    elif text in texts_aligned:
                        out[key] = out[texts_aligned[text]]
                        out[key + '_reused_from'] = texts_aligned[text]
                    else:
                        active[0] = key
                        st = Memory([{'audio': str(normalized), 'text': text}])
                        alignops[ds].run(st, audio_key='audio', text_key='text')
                        out[key] = st.df.iloc[0]['alignment']
                    save(cp, out)
                if out[key] is not None:
                    texts_aligned[text] = key
            out['source_scores'] = scores(row['reference_original'], out['transcript'], language=row['language'])
            out['reviewed_scores'] = scores(reviewed, out['transcript'], language=row['language']) if reviewed is not None else None
            out['asr_quality'] = quality.evaluate_row(out['transcript'], info.duration, out['asr_alignment'])
            flags = out['signal_evidence']['flags'] + out['asr_quality']['flags']
            if out['reference_alignment'] is None:
                flags += ['reference_alignment_missing']
            metric = 'cer' if ds == 'aishell1' else 'wer'
            if out['source_scores'][metric] is not None and out['source_scores'][metric] > .2:
                flags += [metric + '_gt_0_20']
            if out['speech_ratio'] < .6:
                flags += ['speech_ratio_lt_0_60']
            intervals = out['vad_intervals_seconds']
            if intervals and (intervals[0][0] < .03 or info.duration - intervals[-1][1] < .03):
                flags += ['speech_near_clip_boundary']
            out.update(review_reasons=sorted(set(flags)), processing_seconds=time.monotonic() - t0,
                       processed_at=now(), machine_processing_status='completed',
                       alignment_status='completed_with_diagnostics',
                       manual_review_status='existing_review_preserved' if row['reused_pilot'] else 'pending')
            save(OUT / 'rows' / ds / (sid + '.json'), out)
            cp.unlink(missing_ok=True)
            done[ds][sid] = out
            timings.append(out['processing_seconds'])
            state.update(completed=sum(len(v) for v in done.values()), updated_at=now())
            save(OUT / 'status.json', state)
            if len(timings) <= 10 or len(timings) % 20 == 0:
                publish('running')
        complete = all(len(done[ds]) == len(manifests[ds]) for ds in SOURCES)
        publish('completed_pending_targeted_review' if complete else 'timing_sample_complete')
        if args.limit_per_source:
            save(OUT / 'timing_sample.json', dict(state, new_samples=len(timings), measured_seconds=sum(timings)))
    except BaseException as exc:
        state['error'] = f'{type(exc).__name__}: {exc}'
        publish('stopped_on_error')
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
