"""Resumable AliMeeting / SUMM-RE processing; preserve raw evidence and sealed candidates.

Updated 2026-11-01. CAPACITY.md is the only progress report.
"""
import argparse
import collections
import datetime
import fcntl
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import traceback

import numpy as np
import requests
import soundfile as sf
import torch

from meeting_inputs import (ROOT, OUT, SOURCES, NAMES, IDS, LANGUAGES, LONG,
                              prepare, read_rows, sha, freeze_json, lexical)
from run import Memory, scores, save, now
from dataflow.utils.speech.glyphs import glyph_normalization_protocol
from dataflow.utils.speech.error_rates import scoring_normalization_protocol
from dataflow.operators.core_speech.generate.audio_format_normalizer import AudioFormatNormalizer
from dataflow.operators.core_speech.generate.asr_generator import ASRGenerator
from dataflow.operators.core_speech.generate.speech_forced_alignment_generator import SpeechForcedAlignmentGenerator
from dataflow.operators.core_speech.eval.voice_activity_evaluator import VoiceActivityEvaluator
from dataflow.operators.core_speech.eval.audio_metadata_evaluator import AudioMetadataEvaluator
from dataflow.operators.core_speech.eval.audio_interference_evidence_evaluator import AudioInterferenceEvidenceEvaluator
from dataflow.operators.core_speech.eval.asr_quality_evaluator import ASRQualityEvaluator
from dataflow.serving.qwen_asr_serving import QwenASRServing
from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing


def beijing():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S 北京时间')


def metric(ds):
    return 'wer' if ds == 'summ_re' else 'cer'


def publish_capacity(summary):
    path = ROOT / 'data_registry/CAPACITY.md'
    with (ROOT / 'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        text = path.read_text()
        for ds in SOURCES:
            s = summary['sources'][ds]
            complete = s['completed'] == s['total'] and s['recordings_diagnosed'] == s['recordings_total']
            status = summary['status']
            stage = '质量统计完成' if complete else ('候选收集完成' if status in ('preflight_complete', 'queued_after_remaining') else s['stage'])
            if status == 'stopped_on_error': stage = '处理暂停'
            primary = metric(ds)
            value = s['micro_' + primary]
            diagnostic = f'{primary.upper()} {value:.2%}' if value is not None else '词汇指标待统计'
            note = (f"候选 {s['candidate_meetings']} 场 / {s['candidate_hours']:.6f} h；开发 {s['development_meetings']} 场 / "
                    f"{s['development_session_hours']:.6f} h，开发处理 {s['completed']:,}/{s['total']:,} 段，"
                    f"整轨诊断 {s['recordings_diagnosed']}/{s['recordings_total']}。{diagnostic}，"
                    f"来源/ASR 有效对齐 {s['reference_alignment_valid']:,}/{s['asr_alignment_valid']:,}。"
                    '[实时状态](../evidence/capacity/meeting_processing/status.json) · '
                    '[统计](../evidence/capacity/meeting_processing/summary.json) · '
                    '[待核队列](../evidence/capacity/meeting_processing/review_queue.jsonl)。')
            if ds == 'alimeeting':
                note += ' 近场与远场第 0 通道分别运行，指标按 near/far 分组；同场不重复计时，物理同步未证实。1 段来源超尾 75 ms，原值与派生裁剪留痕；旧 Eval 复核沿用。'
            else:
                note += ' 各说话人原轨独立处理；Whisper 来源参考未人工核验。sil / w_N 占位符不作词汇参考，仍运行 ASR/ASR 对齐并单列；长段保留父标注和来源词边界。旧 example 音质结论沿用。'
            if status == 'queued_after_remaining':
                note += ' 每来源 6 条验证已完成；全量已后台排队，上一批释放后自动接续，远程断开不影响。'
            if summary.get('error'):
                note += f" 停止原因：`{summary['error']}`；断点保留。"
            note += ' 封存各 1 场未处理；机器结果不计新增合格小时。'
            lines = text.splitlines()
            pos = next(i for i, line in enumerate(lines) if line.startswith(f'| {IDS[ds]} |'))
            lines[pos] = f'| {IDS[ds]} | {NAMES[ds]}／' + ('中文会议' if ds == 'alimeeting' else '法语会议') + f' | {stage} | {note} |'
            text = '\n'.join(lines) + '\n'
        old = next(line for line in text.splitlines() if line.startswith('最后修改：'))
        text = text.replace(old, f"最后修改：{summary['updated_at_beijing']}。", 1)
        begin, end = '<!-- meeting-processing -->', '<!-- /meeting-processing -->'
        block = '\n'.join([begin, '', '## AliMeeting / SUMM-RE 后台机器处理', '',
            f"更新时间：{summary['updated_at_beijing']}；状态：`{summary['status']}`。", '',
            'Normalization → 整轨连续 Silero VAD / 分窗信号诊断 → 来源时间切片 → Qwen ASR → 适用词汇参考及 ASR 双路对齐 → 质量统计。'
            '原始多轨、标注、speaker、时间偏移及事件保留；近远场、重叠片段不重复计容量。'
            'SUMM-RE 占位符参考无来源路对齐或 WER；ASR 路照常运行。质量标记仅用于定向核查，不自动验收或删除。', '',
            '[状态](../evidence/capacity/meeting_processing/status.json) · '
            '[固定协议](../evidence/capacity/meeting_processing/protocol.json) · '
            '[统计](../evidence/capacity/meeting_processing/summary.json) · '
            '[日志](../evidence/capacity/meeting_processing/processing.log) · '
            '[队列](../evidence/capacity/meeting_processing/queue_status.json)', '', end])
        if begin in text:
            text = text[:text.index(begin)] + block + text[text.index(end) + len(end):]
        else:
            pos = text.index('## 目标与记账口径')
            text = text[:pos] + block + '\n\n' + text[pos:]
        tmp = path.with_suffix('.md.tmp')
        tmp.write_text(text)
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit-per-source', type=int, default=0)
    parser.add_argument('--queue-only', action='store_true')
    args = parser.parse_args()
    assert args.limit_per_source >= 0
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    recordings, segments, inventory = prepare()
    recs = {(r['dataset'], r['recording_id']): r for r in recordings}
    identities = {(r['dataset'], r['sample_id']): r for r in segments}
    code = ROOT / 'DataFlow/dataflow'
    paths = [Path(__file__), Path(__file__).with_name('meeting_inputs.py'), Path(__file__).with_name('remaining_inputs.py'),
             Path(__file__).with_name('audit_meetings.py'),
             Path(__file__).with_name('launch_meetings.py'), Path(__file__).with_name('run.py'),
             Path('/data/lsr/local_services/runtime_env.py')]
    paths += [code / p for p in ['operators/core_speech/generate/audio_format_normalizer.py',
              'operators/core_speech/generate/asr_generator.py',
              'operators/core_speech/generate/speech_forced_alignment_generator.py',
              'operators/core_speech/eval/voice_activity_evaluator.py',
              'operators/core_speech/eval/audio_metadata_evaluator.py',
              'operators/core_speech/eval/audio_interference_evidence_evaluator.py',
              'operators/core_speech/eval/asr_quality_evaluator.py', 'serving/qwen_asr_serving.py',
              'serving/api_asr_serving.py', 'serving/qwen_forced_aligner_serving.py',
              'utils/speech/vad.py', 'utils/speech/error_rates.py', 'utils/speech/glyphs.py']]
    protocol = dict(schema_version=1, code_sha256={str(p): sha(p) for p in paths},
                    input_sha256={name: sha(OUT / name) for name in
                                  ['recordings.jsonl', 'segments.jsonl', 'partition.json', 'input_baseline.json', 'inventory.json']},
                    extra_review_input_sha256={},
                    versions={p: importlib.metadata.version(p) for p in ['torch', 'silero-vad', 'numpy', 'pandas', 'soundfile', 'requests']},
                    python=sys.executable, ffmpeg=shutil.which('ffmpeg'), workers=1, math_threads=1,
                    normalization='AudioFormatNormalizer 16 kHz mono PCM16; Ali far explicit ch0, other mono native inputs; originals unchanged; native rates retained in manifest',
                    source_views='Ali near/far processed independently, capacity once per meeting; SUMM source speaker tracks; synchronization unverified',
                    vad='Silero CPU default detector zero padding; continuous full recording and each source annotation; no VAD recutting',
                    signal='30-second consecutive full-recording windows plus every annotation clip, bounded memory; time offsets retained',
                    segmentation='source segments <=30s kept; long lexical SUMM split at word boundaries <=30s; long placeholder segments use <=25s diagnostic windows; parent offsets/text kept',
                    reference='original preserved; remove square/angle markers only in derived lexical view; events and overlap stratified; no automatic text repair',
                    asr=dict(url='http://127.0.0.1:8002/v1/audio/transcriptions', model='/data/lsr/models/Qwen3-ASR-1.7B', languages=LANGUAGES, prompt=''),
                    alignment=dict(url='http://127.0.0.1:8010/v1/align', end_tolerance_seconds=.08,
                                   texts='source lexical / ASR separately; human text additionally when available; exact equality reuse only'),
                    pii='retain annotation and audio provenance, do not transcribe PII-redacted regions',
                    scoring='normalize_numbers=True (Chinese explicit numeric contexts and English number words, digits, money/percent; ambiguous Chinese forms and other language number words unsupported); normalize_glyphs=True, explicit language, chinese_script=none (see glyph_normalization); Ali CER per near/far view, SUMM WER against automatic source; placeholder sil/w_N excluded; no automatic reference repair',
                    text_scoring=scoring_normalization_protocol(),
                    glyph_normalization={lang: glyph_normalization_protocol(lang) for lang in sorted(set(LANGUAGES.values()))},
                    manual='preserve prior reviews, no automatic deletion/acceptance or qualified-hour credit',
                    total=len(segments), recordings=len(recordings), holdout_processed=0)
    pp = OUT / 'protocol.json'
    if pp.exists():
        assert json.loads(pp.read_text()) == protocol, 'Protocol/code/environment changed; inspect before mixing'
    else:
        save(pp, protocol)
    protocol_hash = sha(pp)
    done, diagnosed = {ds: {} for ds in SOURCES}, {}
    for ds in SOURCES:
        for path in (OUT / 'rows' / ds).glob('*.json'):
            r = json.loads(path.read_text())
            assert r['protocol_sha256'] == protocol_hash
            src = identities[(ds, r['sample_id'])]
            assert r['start_sample'] == src['start_sample'] and r['end_sample'] == src['end_sample']
            done[ds][r['sample_id']] = r
        for path in (OUT / 'recordings' / ds).glob('*.json'):
            r = json.loads(path.read_text())
            assert r['protocol_sha256'] == protocol_hash
            diagnosed[(ds, r['recording_id'])] = r
    started = time.monotonic()
    state = dict(status='starting', pid=os.getpid(), started_at=now(), protocol_sha256=protocol_hash,
                 total=len(segments), limit_per_source=args.limit_per_source)
    stages = {ds: '候选收集完成' for ds in SOURCES}
    timings = []

    def publish(status):
        state.update(status=status, updated_at=now(), completed=sum(map(len, done.values())),
                     elapsed_seconds=round(time.monotonic() - started, 2),
                     peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
        if timings:
            state['seconds_per_new_sample'] = sum(timings) / len(timings)
            state['estimated_remaining_seconds'] = (len(segments) - state['completed']) * state['seconds_per_new_sample']
        summary = dict(status=status, updated_at=now(), updated_at_beijing=beijing(), sources={},
                       holdout_processed=0, new_qualified_hours_credited=0,
                       note='Diagnostic agreement with source, not independent human accuracy or accepted capacity')
        if state.get('error'):
            summary['error'] = state['error']
        with (OUT / 'results.jsonl.tmp').open('w') as result, (OUT / 'review_queue.jsonl.tmp').open('w') as queue:
            for ds in SOURCES:
                values = list(done[ds].values())
                lexical_values = [r for r in values if r['source_scores'] is not None]
                s = dict(inventory[ds], completed=len(values), total=inventory[ds]['segments'],
                         recordings_diagnosed=sum(k[0] == ds for k in diagnosed), recordings_total=inventory[ds]['recordings'],
                         stage=stages[ds], asr_nonempty=sum(bool(r.get('transcript')) for r in values),
                         reference_alignment_attempted=sum(bool(r['reference_lexical']) and not r['redacted'] for r in values),
                         reference_alignment_valid=sum(r.get('reference_alignment') is not None for r in values),
                         asr_alignment_valid=sum(r.get('asr_alignment') is not None for r in values),
                         reference_placeholder_rows=sum(r['reference_applicability'] == 'placeholder_only' for r in values),
                         review_flagged_rows=sum(bool(r['review_reasons']) for r in values),
                         review_flags=dict(collections.Counter(f for r in values for f in r['review_reasons'])),
                         strata={}, new_qualified_hours_credited=0)
                for label, subset in [('all_lexical', lexical_values),
                                      ('unmarked_without_other_speaker_overlap', [r for r in lexical_values if not r['markers'] and not r['other_speaker_overlap_seconds']]),
                                      ('marked_lexical', [r for r in lexical_values if r['markers']]),
                                      ('other_speaker_overlap', [r for r in lexical_values if r['other_speaker_overlap_seconds']]),
                                      ('near', [r for r in lexical_values if r['view'] == 'near']),
                                      ('far', [r for r in lexical_values if r['view'] == 'far'])]:
                    stat = {'rows': len(subset)}
                    for unit, m in [('word', 'wer'), ('character', 'cer')]:
                        errors = sum(r['source_scores'][unit + '_errors'] for r in subset)
                        count = sum(r['source_scores']['reference_' + unit + 's'] for r in subset)
                        stat.update({unit + '_errors': errors, 'reference_' + unit + 's': count,
                                     'micro_' + m: errors / count if count else None})
                    s['strata'][label] = stat
                s.update({k: v for k, v in s['strata']['all_lexical'].items() if k != 'rows'})
                summary['sources'][ds] = s
                for r in values:
                    result.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
                    if r['review_reasons']:
                        queue.write(json.dumps({k: r.get(k) for k in
                            ['dataset', 'sample_id', 'session_id', 'recording_id', 'speaker_id', 'start_seconds',
                             'end_seconds', 'normalized_audio_path', 'reference_original', 'reference_lexical',
                             'transcript', 'source_scores', 'review_reasons', 'prior_pilot_evidence']}, ensure_ascii=False) + '\n')
        for name in ['results.jsonl', 'review_queue.jsonl']:
            (OUT / (name + '.tmp')).replace(OUT / name)
        save(OUT / 'summary.json', summary)
        save(OUT / 'status.json', state)
        publish_capacity(summary)
        print(json.dumps(state, ensure_ascii=False), flush=True)

    def stage(ds, label, sample):
        stages[ds] = label
        state.update(current_source=ds, current_sample=sample, current_stage=label, updated_at=now())
        save(OUT / 'status.json', state)

    if args.queue_only:
        state['queue_supervisor_pid'] = os.getppid()
        publish('queued_after_remaining')
        return
    try:
        publish('starting')
        for name, url in [('asr', 'http://127.0.0.1:8002/v1/models'), ('aligner', 'http://127.0.0.1:8010/health')]:
            response = requests.get(url, timeout=(5, 15))
            response.raise_for_status()
            health = response.json()
            if name == 'asr':
                assert protocol['asr']['model'] in [r['id'] for r in health['data']]
            save(OUT / (name + '_health.json'), health)
        asrs = {ds: QwenASRServing(api_url=protocol['asr']['url'], model_name=protocol['asr']['model'],
                                  language=LANGUAGES[ds], connect_timeout=8, read_timeout=180) for ds in SOURCES}
        asrops = {ds: ASRGenerator(asrs[ds], system_prompt='') for ds in SOURCES}
        align = QwenForcedAlignerServing(protocol['alignment']['url'], connect_timeout=8, read_timeout=180)
        alignops = {ds: SpeechForcedAlignmentGenerator(align, language=LANGUAGES[ds], batch_size=1,
                                                       end_tolerance_seconds=.08) for ds in SOURCES}
        norms = {ds: AudioFormatNormalizer(output_dir=str(ROOT / 'datasets' / ds / 'meeting_processing/normalized')) for ds in SOURCES}
        vad = VoiceActivityEvaluator(backend='silero')
        vad.detector.prepare()
        meta, signal_eval, quality = AudioMetadataEvaluator(), AudioInterferenceEvidenceEvaluator(), ASRQualityEvaluator(require_alignment=True)
        logging.disable(logging.INFO)

        def diagnostics(path):
            info = sf.info(path)
            storage = Memory([{'audio': str(path)}])
            meta.run(storage, input_key='audio')
            assert storage.df.iloc[0]['audio_metadata'] is not None
            sr, pcm = vad.detector.read_wav(str(path))
            intervals = vad.detector.detect(str(path), pcm, sr)
            evidence = signal_eval.evaluate_path(str(path))
            assert evidence['status'] != 'invalid', f'Signal diagnostics failed: {path}'
            return dict(audio_metadata=storage.df.iloc[0]['audio_metadata'],
                        vad_intervals_seconds=[[a / sr, b / sr] for a, b in intervals],
                        speech_ratio=sum(b - a for a, b in intervals) / info.frames, signal_evidence=evidence)

        def ensure_recording(ds, rid):
            key = (ds, rid)
            if key in diagnosed:
                return diagnosed[key]
            rec = recs[key]
            stage(ds, 'Normalization 处理中', rid)
            assert shutil.disk_usage(ROOT).free > 5 * 1024**3, 'Free disk below 5 GiB'
            assert sha(rec['audio_path']) == rec['audio_sha256'], f'Source hash mismatch: {rid}'
            source_info = sf.info(rec['audio_path'])
            assert (source_info.frames, source_info.samplerate, source_info.channels) == (rec['frames'], rec['sample_rate'], rec['channels'])
            normal = ROOT / 'datasets' / ds / 'meeting_processing/recordings' / (rid + '.wav')
            normal.parent.mkdir(parents=True, exist_ok=True)
            # Decode Opus through the same library as acquisition, and make
            # the explicit ch0 view; generic FFmpeg downmix is not ch0.
            source = Path(rec['audio_path'])
            adapter = None
            if ds == 'alimeeting' and rec['channels'] > 1:
                adapter = ROOT / 'datasets' / ds / 'meeting_processing/adapters' / (rid + '.wav')
                adapter.parent.mkdir(parents=True, exist_ok=True)
                if not adapter.exists():
                    temporary = adapter.with_suffix('.tmp.wav')
                    with sf.SoundFile(source) as src, sf.SoundFile(temporary, mode='w', samplerate=16000, channels=1, subtype='PCM_16') as dst:
                        for block in src.blocks(blocksize=65536, dtype='int16', always_2d=True):
                            dst.write(block[:, 0])
                    temporary.replace(adapter)
                source = adapter
            if not normal.exists():
                storage = Memory([{'audio_path': str(source)}])
                norms[ds].run(storage)
                assert len(storage.df) == 1, f'Normalization returned no row: {rid}'
                Path(storage.df.iloc[0]['normalized_audio_path']).replace(normal)
            info = sf.info(normal)
            assert (info.samplerate, info.channels, info.subtype) == (16000, 1, 'PCM_16')
            assert abs(info.duration - rec['duration_seconds']) <= 2/16000, f'Resampling duration mismatch: {rid}'
            import hashlib
            source_hash, normal_hash = hashlib.sha256(), hashlib.sha256()
            with sf.SoundFile(rec['audio_path']) as src:
                for block in src.blocks(blocksize=65536, dtype='int16', always_2d=True):
                    source_hash.update(block[:, 0].astype('<i2').tobytes())
            with sf.SoundFile(normal) as src:
                for block in src.blocks(blocksize=65536, dtype='int16'):
                    normal_hash.update(block.astype('<i2').tobytes())
            if rec['sample_rate'] == 16000:
                assert source_hash.hexdigest() == normal_hash.hexdigest(), f'Normalized PCM mismatch: {rid}'
                expected = rec['source_record'].get('decoded_pcm16le_sha256')
                if expected and rec['channels'] == 1:
                    assert source_hash.hexdigest() == expected, f'Acquisition PCM mismatch: {rid}'
            value = dict(dataset=ds, recording_id=rid, session_id=rec['session_id'], audio_path=rec['audio_path'],
                         audio_sha256=rec['audio_sha256'], protocol_sha256=protocol_hash,
                         normalized_audio_path=str(normal), normalized_audio_sha256=sha(normal),
                         normalized_pcm16le_sha256=normal_hash.hexdigest(), frames=info.frames,
                         duration_seconds=info.duration, original_channels=rec['channels'], original_sample_rate=rec['sample_rate'], processing_channel=0,
                         source_manifest_path=rec['source_manifest_path'], source_manifest_line=rec['source_manifest_line'])
            stage(ds, 'VAD/信号诊断处理中', rid)
            if ds in LONG:
                # Bounded windows avoid allocating an entire meeting's STFT.
                sr, pcm = vad.detector.read_wav(str(normal))
                full_intervals = vad.detector.detect(str(normal), pcm, sr)
                value['vad_intervals_seconds'] = [[a / sr, b / sr] for a, b in full_intervals]
                value['speech_ratio'] = sum(b - a for a, b in full_intervals) / info.frames
                del pcm
                windows = []
                tmp = Path('/data/lsr/tmp/meeting_processing')
                tmp.mkdir(parents=True, exist_ok=True)
                for start_frame in range(0, info.frames, 30 * 16000):
                    end_frame = min(info.frames, start_frame + 30 * 16000)
                    clip = tmp / f'{ds}_{rid}_diagnostic.wav'
                    samples, _ = sf.read(normal, start=start_frame, stop=end_frame, dtype='int16')
                    sf.write(clip, samples, 16000, subtype='PCM_16')
                    evidence = signal_eval.evaluate_path(str(clip))
                    assert evidence['status'] != 'invalid'
                    diag = dict(signal_evidence=evidence)
                    windows.append(dict(start_sample=start_frame, end_sample=end_frame,
                                        start_seconds=start_frame / 16000, end_seconds=end_frame / 16000, **diag))
                    clip.unlink()
                value.update(windows=windows, vad_speech_seconds=sum(b - a for a, b in full_intervals) / sr,
                             signal_flags=sorted({f for w in windows for f in w['signal_evidence']['flags']}),
                             diagnostic_note='Continuous full-recording Silero VAD; consecutive 30s signal windows retain offsets; not final accepted speech hours')
            else:
                value.update(diagnostics(normal))
            value['diagnosed_at'] = now()
            save(OUT / 'recordings' / ds / (rid + '.json'), value)
            diagnosed[key] = value
            if adapter is not None:
                adapter.unlink(missing_ok=True)
            return value

        # First five per source cover shortest/longest, event/marker, overlap
        # and normal speech using metadata only. Then process all unchanged IDs.
        ordered = {}
        for ds in SOURCES:
            group = [r for r in segments if r['dataset'] == ds]
            first = [min(group, key=lambda r: (r['duration_seconds'], r['sample_id'])),
                     max(group, key=lambda r: (r['duration_seconds'], r['sample_id']))]
            for predicate in [lambda r: r['reference_applicability'] == 'placeholder_only',
                              lambda r: r.get('view') == 'near',
                              lambda r: r.get('view') == 'far',
                              lambda r: r.get('segmentation_policy') == 'source word boundaries <=30s',
                              lambda r: r['reference_applicability'] == 'event_only',
                              lambda r: bool(r['markers']) and bool(r['reference_lexical']),
                              lambda r: r['other_speaker_overlap_seconds'] > 0,
                              lambda r: not r['markers'] and not r['other_speaker_overlap_seconds']]:
                selected = next((r for r in group if predicate(r)), None)
                if selected:
                    first.append(selected)
            seen = set()
            ordered[ds] = []
            for r in first + group:
                if r['sample_id'] not in seen:
                    seen.add(r['sample_id'])
                    ordered[ds].append(r)
        schedule = [(ds, r) for i in range(6) for ds in SOURCES for r in ordered[ds][i:i + 1]]
        schedule += [(ds, r) for ds in SOURCES for r in ordered[ds][6:]]
        counts = collections.Counter()
        publish('running')
        for ds, row in schedule:
            if args.limit_per_source and counts[ds] >= args.limit_per_source:
                continue
            counts[ds] += 1
            sid = row['sample_id']
            if sid in done[ds]:
                continue
            t0 = time.monotonic()
            rec = ensure_recording(ds, row['recording_id'])
            cp = OUT / 'checkpoints' / ds / (sid + '.json')
            out = json.loads(cp.read_text()) if cp.exists() else dict(row, protocol_sha256=protocol_hash,
                  original_recording_path=rec['audio_path'], original_recording_sha256=rec['audio_sha256'])
            assert out['protocol_sha256'] == protocol_hash
            if ds in LONG:
                normalized = ROOT / 'datasets' / ds / 'meeting_processing/segments' / (sid + '.wav')
                normalized.parent.mkdir(parents=True, exist_ok=True)
                if not normalized.exists():
                    samples, _ = sf.read(rec['normalized_audio_path'], start=row['start_sample'], stop=row['end_sample'], dtype='int16')
                    temp = normalized.with_suffix('.tmp.wav')
                    sf.write(temp, samples, 16000, subtype='PCM_16')
                    temp.replace(normalized)
            else:
                normalized = Path(rec['normalized_audio_path'])
            info = sf.info(normalized)
            assert info.frames == row['end_sample'] - row['start_sample']
            out.update(normalized_audio_path=str(normalized), normalized_audio_sha256=sha(normalized),
                       normalized_recording_evidence=str(OUT / 'recordings' / ds / (row['recording_id'] + '.json')),
                       alignment_time_basis='seconds relative to this clip; add start_sample/16000 for session time')
            if 'signal_evidence' not in out:
                stage(ds, 'VAD/信号诊断处理中', sid)
                out.update(diagnostics(normalized) if ds in LONG else
                           {k: rec[k] for k in ['audio_metadata', 'vad_intervals_seconds', 'speech_ratio', 'signal_evidence']})
                save(cp, out)
            response_path = OUT / 'responses' / ds / (sid + '.json')
            responses = json.loads(response_path.read_text()) if response_path.exists() else {}
            active = ['']

            def capture(response, *args, **kwargs):
                try:
                    body = response.json()
                except ValueError:
                    body = {'invalid_json': True}
                responses[active[0]] = dict(http_status=response.status_code, body=body)
                save(response_path, responses)

            asrs[ds].session.hooks['response'] = [capture]
            align.session.hooks['response'] = [capture]
            if 'transcript' not in out:
                stage(ds, 'ASR 处理中', sid)
                if row['redacted']:
                    out.update(transcript='', asr_status='not_applicable_pii_redacted')
                else:
                    active[0] = 'asr'
                    storage = Memory([{'audio': str(normalized)}])
                    asrops[ds].run(storage, input_key='audio')
                    out['transcript'] = storage.df.iloc[0]['transcript'] if len(storage.df) else ''
                    out['asr_status'] = 'success' if out['transcript'] else 'empty'
                save(cp, out)
            stage(ds, '双路对齐处理中', sid)
            pairs = [('asr_alignment', out['transcript']), ('reference_alignment', row['reference_lexical'])]
            if row.get('reviewed_text') is not None:
                pairs.append(('reviewed_alignment', row['reviewed_text']))
            aligned = {}
            for key, text in pairs:
                if key not in out:
                    if not text.strip() or row['redacted']:
                        out[key] = None
                        out[key + '_status'] = 'not_applicable'
                    elif text in aligned:
                        out[key] = out[aligned[text]]
                        out[key + '_reused_from'] = aligned[text]
                    else:
                        active[0] = key
                        storage = Memory([{'audio': str(normalized), 'text': text}])
                        alignops[ds].run(storage, audio_key='audio', text_key='text')
                        out[key] = storage.df.iloc[0]['alignment']
                        out[key + '_status'] = 'valid' if out[key] is not None else 'invalid_model_output'
                    save(cp, out)
                if out[key] is not None:
                    aligned[text] = key
            stage(ds, '质量统计处理中', sid)
            out['source_scores'] = scores(row['reference_lexical'], out['transcript'], language=LANGUAGES[ds]) if row['reference_lexical'] and not row['redacted'] else None
            out['reviewed_scores'] = scores(row['reviewed_text'], out['transcript'], language=LANGUAGES[ds]) if row.get('reviewed_text') is not None else None
            out['asr_quality'] = quality.evaluate_row(out['transcript'], info.duration, out['asr_alignment'])
            flags = list(out['signal_evidence']['flags'])
            if row['reference_lexical'] and not row['redacted']:
                flags += out['asr_quality']['flags']
                if out['reference_alignment'] is None:
                    flags += ['reference_alignment_missing']
                if out['source_scores'][metric(ds)] is not None and out['source_scores'][metric(ds)] > .2:
                    flags += [metric(ds) + '_gt_0_20']
                if out['speech_ratio'] < .6:
                    flags += ['speech_ratio_lt_0_60']
            else:
                flags += ['placeholder_reference_unscorable' if row['reference_applicability'] == 'placeholder_only' else 'event_or_redaction_not_lexical_reference']
            if row.get('source_boundary_clipped_seconds'):
                flags += ['source_annotation_boundary_clipped_in_derived_view']
            if row['markers']:
                flags += ['source_markers_preserved']
            if row['other_speaker_overlap_seconds']:
                flags += ['source_other_speaker_overlap']
            if row.get('metadata_conflicts'):
                flags += ['source_metadata_conflict']
            intervals = out['vad_intervals_seconds']
            if intervals and (intervals[0][0] < .03 or info.duration - intervals[-1][1] < .03):
                flags += ['speech_near_clip_boundary']
            out.update(review_reasons=sorted(set(flags)), processing_seconds=time.monotonic() - t0,
                       processed_at=now(), machine_processing_status='completed', new_qualified_hours_credited=0,
                       manual_review_status='prior_evidence_preserved_no_new_acceptance')
            save(OUT / 'rows' / ds / (sid + '.json'), out)
            cp.unlink(missing_ok=True)
            done[ds][sid] = out
            timings.append(out['processing_seconds'])
            state.update(completed=sum(map(len, done.values())), updated_at=now())
            save(OUT / 'status.json', state)
            if len(timings) <= 12 or len(timings) % 100 == 0:
                publish('running')
        complete = sum(map(len, done.values())) == len(segments) and len(diagnosed) == len(recordings)
        if complete:
            baseline = json.loads((OUT / 'input_baseline.json').read_text())
            baseline.update(protocol['extra_review_input_sha256'])
            assert all(sha(p) == digest for p, digest in baseline.items()), 'Source evidence changed during processing'
            for values in done.values():
                for r in values.values():
                    assert sha(r['normalized_audio_path']) == r['normalized_audio_sha256']
            assert not list((OUT / 'checkpoints').rglob('*.json'))
            save(OUT / 'validation.json', dict(completed_at=now(), development_rows=len(segments),
                  result_rows=sum(map(len, done.values())), recordings_diagnosed=len(diagnosed),
                  source_evidence_unchanged=True, normalized_audio_hashes_verified=True,
                  incomplete_checkpoints=0, sealed_processed=0, new_qualified_hours_credited=0))
        publish('completed_pending_targeted_review' if complete else 'preflight_complete')
        if complete:
            import subprocess
            subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('audit_meetings.py')), '--final'], check=True, cwd=ROOT)
            save(OUT / 'completion_status.json', dict(status='completed_and_independently_audited', updated_at=now(), total=len(segments), new_qualified_hours_credited=0))
    except BaseException as exc:
        state['error'] = f'{type(exc).__name__}: {exc}'
        publish('stopped_on_error')
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
