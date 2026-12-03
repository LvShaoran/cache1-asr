"""Channel-preserving DuplexConv adapter for the existing full ASR pipeline."""
import argparse
import collections
from contextlib import ExitStack
import fcntl
import html
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import soundfile as sf

ROOT = Path('/data/lsr/dataflow')
ACQUIRED = ROOT / 'evidence/capacity/duplexconv_pilot'
OUT = ROOT / 'evidence/capacity/duplexconv_processing'
sys.path.insert(0, str(ROOT / 'scripts/emilia_acquisition'))
from process_b00001 import ENV, now, file_hash, save, write, freeze, model_revision, add_metrics


def source_text(sentence):
    # Explicit empty primary text must not be silently replaced by a different text.
    if isinstance(sentence.get('txt'), str):
        return sentence['txt'], 'txt'
    if isinstance(sentence.get('labels'), dict) and isinstance(sentence['labels'].get('txt'), str):
        return sentence['labels']['txt'], 'labels.txt'
    raise ValueError('Missing source text; not equivalent to an explicit empty reference')


def save_pcm(path, pcm, sr):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        actual, actual_sr = sf.read(path, dtype='int16', always_2d=True)
        if actual_sr != sr or not np.array_equal(actual[:, 0], pcm) or actual.shape[1] != 1:
            raise RuntimeError('Existing channel/clip PCM differs')
    else:
        temp = path.with_suffix('.wav.tmp')
        sf.write(temp, pcm, sr, subtype='PCM_16', format='WAV')
        temp.replace(path)
    actual, actual_sr = sf.read(path, dtype='int16', always_2d=True)
    if actual_sr != sr or actual.shape != (len(pcm), 1) or not np.array_equal(actual[:, 0], pcm):
        raise RuntimeError('Channel extraction changed source samples')


def adapt_record(original, output):
    """Keep all channel timelines and all source utterances, including empty text."""
    audio = Path(original['audio_path'])
    annotation = Path(original['annotation_path'])
    if file_hash(audio) != original['audio_sha256'] or file_hash(annotation) != original['annotation_sha256']:
        raise RuntimeError('Acquired source bytes changed')
    pcm, sr = sf.read(audio, dtype='int16', always_2d=True)
    raw = json.loads(annotation.read_text())
    info = raw.get('wavInfo', raw)
    if len(pcm) != original['decoded_frames'] or sr != info['fs'] or pcm.shape[1] != info['nTrack'] or len(info['asr']) != pcm.shape[1]:
        raise RuntimeError('Channel layout differs from annotation/acquisition')
    rows = []
    for channel, sentences in enumerate(info['asr']):
        full = output / 'channels' / f"{original['sample_id']}_ch{channel:02d}.wav"
        save_pcm(full, pcm[:, channel], sr)
        for index, sentence in enumerate(sentences):
            text, field = source_text(sentence)
            a = round(sentence['startInMs'] * sr / 1000)
            b = round(sentence['endInMs'] * sr / 1000)
            if not 0 <= a < b <= len(pcm):
                raise ValueError('Source utterance outside WAV; no silent trimming')
            sid = f"{original['sample_id']}_ch{channel:02d}_u{index:04d}"
            clip = output / 'source_clips' / (sid + '.wav')
            save_pcm(clip, pcm[a:b, channel], sr)
            rows.append(dict(dataset='duplexconv', recording_id=sid, language='zh',
                strategy='provided_segments', split='development', usage='source_transcript_comparison_not_gold_test',
                audio_path=str(clip), text=text, source_text_field=field,
                sample_id=original['sample_id'], domain=original['domain'], channel_index=channel,
                channel_audio_path=str(full), original_audio_path=str(audio), original_annotation_path=str(annotation),
                original_audio_sha256=original['audio_sha256'], original_annotation_sha256=original['annotation_sha256'],
                source_audio_sha256=file_hash(clip), source_sample_rate=sr,
                source_start_sample=a, source_end_sample=b, start_seconds=a/sr, end_seconds=b/sr,
                source_duration_seconds=(b-a)/sr, source_utterance_index=index, source_annotation=sentence))
    return rows


def prepare():
    original = json.loads((ACQUIRED / 'summary.json').read_text())
    rows = []
    for record in original['records']:
        rows.extend(adapt_record(record, OUT))
    if len(rows) != 269 or len({r['recording_id'] for r in rows}) != len(rows):
        raise RuntimeError('Expected exactly269 source utterances')
    plan = dict(version='duplexconv-channels-1', source_revision='0bb99da7ab7a2f6f86d6b23df92c9383e711d09a',
        acquisition_manifest_sha256=file_hash(ACQUIRED / 'manifest.jsonl'), runner_sha256=file_hash(__file__),
        common_helpers_sha256=file_hash(ROOT / 'scripts/emilia_acquisition/process_b00001.py'),
        sample_count=10, channels=22, utterances=len(rows), empty_source_text=sum(not r['text'].strip() for r in rows),
        sample_timeline_seconds=original['timeline_seconds'],
        extraction='Read original PCM16 at native48k; select one channel column; sample-exact source sentence boundaries; never downmix',
        normalization='Existing pipeline normalizes each selected mono clip to16k; ASR and source are separately aligned',
        reference_policy='txt string if present (including empty); otherwise labels.txt string; missing is an error; preserve all original metadata',
        speaker_policy='Channel index is not a global speaker ID; cross-channel overlapping intervals preserved independently',
        language_policy='Use zh like the validated Chinese pipeline; preserve cn/en/unknown source LID; mixed English is not translated',
        scope='Only annotated sentence ranges; unannotated channel gaps are outside this trial',
        scoring='Source machine-assisted transcript disagreement, not gold recognition error or official benchmark acceptance',
        filters='none, including empty references, high errors and alignment failures',
        disabled=['SED', 'diarization', 'smoothing', 'semantic_judge', 'translation'], records=rows)
    freeze(OUT / 'plan.json', plan)
    content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    path = OUT / 'input.jsonl'
    if path.exists() and path.read_text() != content:
        raise RuntimeError('Frozen input differs')
    if not path.exists():
        write(path, content)
    save(OUT / 'channel_verification.json', dict(channels=22, clips=len(rows),
        source_pcm_channel_selection_equal=True, every_clip_equal_to_original_channel_slice=True,
        native_sample_rate_retained=True, no_downmix=True, empty_references=plan['empty_source_text']))
    return plan


def verify_and_export(plan, pipeline_summary):
    from dataflow.utils.speech.error_rates import normalize_text, character_tokens
    from rapidfuzz.distance import Levenshtein
    import jieba
    tokenizer = jieba.Tokenizer()
    tokenizer.tmp_dir = '/data/lsr/.cache'
    tokenizer.initialize()
    expected = {r['recording_id']: r for r in plan['records']}
    seen, exports, grouped = set(), [], {}
    for path in sorted((OUT / 'evaluation/recordings').glob('*.json')):
        result = json.loads(path.read_text())
        sid = result['recording_id']
        if sid not in expected or sid in seen:
            raise RuntimeError('Unexpected/duplicate evaluated clip')
        seen.add(sid)
        source = expected[sid]
        if any(len(result[k]) != 1 for k in ('segments', 'references', 'blocks')):
            raise RuntimeError('Source utterance boundaries changed')
        seg, ref, block = result['segments'][0], result['references'][0], result['blocks'][0]
        if block['text'] != source['text'] or ref['text'] != source['text'] or result['source_sha256'] != source['source_audio_sha256']:
            raise RuntimeError('Wrong audio/reference association')
        metrics = {}
        for version, field in [('default', 'default_transcript'), ('selected', 'transcript')]:
            for rule, enabled in [('basic', False), ('normalized', True)]:
                a, b = [normalize_text(t, language='zh', normalize_numbers=enabled, normalize_glyphs=enabled)
                        for t in (source['text'], seg[field])]
                words = lambda t: [x for x in tokenizer.cut(''.join(t.split()), HMM=False) if x.strip()]
                for metric, x, y in [('cer', character_tokens(a), character_tokens(b)), ('wer', words(a), words(b))]:
                    stored = block['scores' if version == 'selected' else 'default_scores'][rule][metric]
                    if stored['errors'] != Levenshtein.distance(x, y) or stored['reference_units'] != len(x):
                        raise RuntimeError('Independent error count mismatch')
                    if stored['errors'] != sum(stored[k] for k in ('substitutions', 'deletions', 'insertions')):
                        raise RuntimeError('S/D/I mismatch')
                    metrics[f'{version}/{rule}/{metric}'] = stored
        keys = ['ALL', 'domain/' + source['domain'], 'sample/' + source['sample_id'],
                f"channel/{source['sample_id']}/{source['channel_index']}",
                'reference/' + ('nonempty' if source['text'].strip() else 'empty')]
        for key in keys:
            group = grouped.setdefault(key, dict(clips=0, metrics={}))
            group['clips'] += 1
            add_metrics(group['metrics'], metrics)
        exports.append(dict(recording_id=sid, sample_id=source['sample_id'], domain=source['domain'],
            channel_index=source['channel_index'], source_utterance_index=source['source_utterance_index'],
            start_seconds=source['start_seconds'], end_seconds=source['end_seconds'],
            channel_audio_path=source['channel_audio_path'], source_clip_path=source['audio_path'],
            normalized_audio_path=result['normalized_audio']['path'],
            source_text=source['text'], source_text_field=source['source_text_field'],
            transcript=seg['transcript'], candidate_reference_text=seg['transcript'],
            reference_status='machine_generated_unreviewed',
            default_transcript=seg['default_transcript'], retry_transcript=seg['retry_transcript'],
            retry_triggered=seg['retry_triggered'], scores=block['scores'],
            asr_alignment=seg['asr_alignment'], source_alignment=ref['reference_alignment'],
            alignment_time_basis='clip-relative seconds; add start_seconds for sample timeline',
            signal_diagnostics=result['signal_diagnostics'], speech_ratio=result['speech_ratio'],
            source_annotation=source['source_annotation'], detailed_result=str(path)))
    if seen != set(expected) or pipeline_summary['recordings'] != len(expected):
        raise RuntimeError('Incomplete source coverage')
    primary = pipeline_summary['groups']['duplexconv/zh/provided_segments/development']['metrics']
    if grouped['ALL']['metrics'] != primary:
        raise RuntimeError('Corpus aggregate mismatch')
    exports.sort(key=lambda r: (r['sample_id'], r['channel_index'], r['start_seconds'], r['source_utterance_index']))
    write(OUT / 'transcripts.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in exports))
    summary = dict(status='complete', updated_at=now(), samples=10, channels=22, clips=len(exports),
        source_empty_reference_clips=plan['empty_source_text'], sample_timeline_seconds=plan['sample_timeline_seconds'],
        annotated_clip_seconds_summed_across_channels=sum(r['source_duration_seconds'] for r in plan['records']),
        groups=grouped, retry_count=pipeline_summary['retry_count'], still_flagged=pipeline_summary['still_flagged'],
        asr_alignment_status=pipeline_summary['asr_alignment_status'], source_alignment_status=pipeline_summary['reference_alignment_status'],
        comparison='Existing machine-assisted source transcript, not human gold; no accuracy/4% acceptance claim',
        qualified_hours_added=0)
    save(OUT / 'summary.json', summary)
    save(OUT / 'verification.json', dict(verified_clips=len(seen), channel_count=22,
        original_reference_and_audio_association_preserved=True, empty_references_retained=plan['empty_source_text'],
        independent_edit_distances_and_denominators_verified=True, all_summary_counts_match=True,
        transcript_sha256=file_hash(OUT / 'transcripts.jsonl'), input_sha256=file_hash(OUT / 'input.jsonl')))
    review(exports, summary)
    return summary


def review(rows, summary):
    h = html.escape
    page = ['<!doctype html><meta charset="utf-8"><title>DuplexConv 多声道转写复核</title>',
        '<style>body{max-width:1100px;margin:30px auto;font:16px system-ui}pre{white-space:pre-wrap}details{border:1px solid #ddd;padding:12px;margin:10px 0}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}</style>',
        '<h1>DuplexConv 多声道转写复核</h1><p>按来源句子范围识别；每个声道单独提取，未混音。来源文字为机器辅助标注，差异分数不代表人工金标准下的识别错误率。空参考段保留计入插入错误。</p>',
        '<p><a href="summary.json">统计</a> · <a href="transcripts.jsonl">新转写及时间戳</a> · <a href="verification.json">核验</a></p>',
        '<table><tr><th>范围</th><th>句子区间</th><th>规则CER</th><th>规则WER</th></tr>']
    for key, title in [('ALL', '全部'), ('domain/Edu', '教学'), ('domain/none_Edu', '闲聊'), ('reference/empty', '空来源参考')]:
        group = summary['groups'][key]
        values = [group['metrics']['selected/normalized/' + m] for m in ('cer', 'wer')]
        page.append('<tr><td>' + title + f'</td><td>{group["clips"]}</td>' + ''.join('<td>' +
            (f"{v['rate']:.4%} ({v['errors']}/{v['reference_units']})" if v['rate'] is not None else f"无参考分母；插入{v['insertions']}") + '</td>' for v in values) + '</tr>')
    page.append('</table>')
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row['sample_id'], row['channel_index'])].append(row)
    for (sample, channel), group in groups.items():
        page.append(f'<h2>{h(sample)} / 声道 {channel}</h2><p>整条声道试听（保留原时间轴）：</p>')
        url = h(os.path.relpath(group[0]['channel_audio_path'], OUT), quote=True)
        page.append(f'<audio controls preload="none" src="{url}"></audio>')
        for row in group:
            cer = row['scores']['normalized']['cer']
            rate = f"CER {cer['rate']:.2%}" if cer['rate'] is not None else f"空参考：插入 {cer['insertions']} 字"
            page.append(f'<details><summary>{row["start_seconds"]:.3f}–{row["end_seconds"]:.3f}s · {rate}</summary>')
            url = h(os.path.relpath(row['normalized_audio_path'], OUT), quote=True)
            page.append(f'<audio controls preload="none" src="{url}"></audio>')
            page.append('<p>来源文字：</p><pre>' + h(row['source_text']) + '</pre><p>新转写：</p><pre>' + h(row['transcript']) + '</pre>')
            if row['retry_triggered']:
                page.append('<p>重试前：</p><pre>' + h(row['default_transcript']) + '</pre>')
            page.append('</details>')
    write(OUT / 'review.html', '\n'.join(page))


def document(state):
    start, end = '<!-- duplexconv-processing -->', '<!-- /duplexconv-processing -->'
    body = f'''{start}
## DuplexConv 小样本按声道完整转写

更新：{now()}；状态 `{state['stage']}`，PID `{os.getpid()}`。授权范围10个样本/22声道/269个来源句子区间，包括10个空参考区间，均保留；样本时间轴18.554667分钟，不按声道相加。

原48k PCM16按声道列提取，再按来源毫秒边界转采样点切片；全部22轨/269片段与原始声道PCM逐样本比对。单声道片段进入既有完整SpeechBenchmarkPipeline：16k标准化 → Silero VAD/信号 → Qwen ASR及异常长输出1.1重试 → 双路对齐 → 基础/数字字形CER-WER。保留跨声道重叠、原来源文本、空参考及全部高差异记录；不把局部speaker标签当全局身份。SED/diarization/顺滑/翻译/语义归因/质量过滤关闭。

字段优先来源txt字符串（空串也保留），否则labels.txt；中文路由保留其中英文，不翻译。所有原cn/en/unknown标签保留。范围限来源句子区间，不识别标注之外的整轨空隙。**CER/WER为相对机器辅助来源文本的差异，不是人工金标准错误率；人工合格时长不增加。**本试跑串行请求现有8002/8010，可与Emilia共享服务队列，不暂停/重启已有任务。
'''
    if state['stage'] == 'complete':
        s = json.loads((OUT / 'summary.json').read_text())
        body += '\n| 范围 | 区间数 | 基础CER | 基础WER | 规则CER | 规则WER |\n|---|---:|---:|---:|---:|---:|\n'
        for key, title in [('ALL', '全部'), ('domain/Edu', '教学'), ('domain/none_Edu', '闲聊')]:
            group = s['groups'][key]
            values = [group['metrics'][f'selected/{rule}/{m}']['rate'] for rule in ('basic', 'normalized') for m in ('cer', 'wer')]
            body += '| ' + title + f" | {group['clips']} | " + ' | '.join(f'{v:.4%}' for v in values) + ' |\n'
        body += f"\n异常重试{s['retry_count']}条，重试后仍异常{s['still_flagged']}条。ASR对齐状态{s['asr_alignment_status']}，来源对齐状态{s['source_alignment_status']}。独立编辑距离与分母核验269/269通过；空参考计入插入数，无自动删样本。\n"
    body += '''
[进度](../evidence/capacity/duplexconv_processing/status.json) · [pipeline进度](../evidence/capacity/duplexconv_processing/evaluation/status.json) · [试听复核](../evidence/capacity/duplexconv_processing/review.html) · [统计](../evidence/capacity/duplexconv_processing/summary.json) · [转写](../evidence/capacity/duplexconv_processing/transcripts.jsonl) · [日志](../evidence/capacity/duplexconv_processing/processing.log)。尚未生成的链接代表相应阶段尚未结束。

断点续跑：`/data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/duplexconv_acquisition/process.py --background`。文件锁防重复、缓存核对原音频/模型/代码协议；保留原WAV/JSON。处理证据固定在evidence/capacity/duplexconv_processing。
''' + end
    lockpath = ROOT / 'evidence/capacity/processing/capacity.lock'
    with lockpath.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = ROOT / 'data_registry/CAPACITY.md'
        text = path.read_text()
        if start in text:
            text = text[:text.index(start)] + body + text[text.index(end) + len(end):]
        else:
            a = text.index('\n') + 1
            text = text[:a] + '\n' + body + '\n' + text[a:]
        text = re.sub(r'最后修改：[^\n]+', f'最后修改：{now()}（北京时间）。', text, count=1)
        write(path, text)


def status(stage, **extra):
    state = dict(stage=stage, updated_at=now(), pid=os.getpid(), **extra)
    save(OUT / 'status.json', state)
    print(json.dumps(state, ensure_ascii=False), flush=True)
    document(state)


def run():
    from dataflow.serving.qwen_asr_serving import QwenASRServing
    from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
    from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechBenchmarkPipeline
    from dataflow.utils.speech.benchmark import digest
    import requests
    status('preparing_channels_and_clips')
    plan = prepare()
    asr_model = '/data/lsr/models/Qwen3-ASR-1.7B'
    align_model = '/data/lsr/models/Qwen3-ForcedAligner-0.6B'
    with requests.Session() as session:
        session.trust_env = False
        response = session.get('http://127.0.0.1:8002/v1/models', timeout=15)
        response.raise_for_status()
        if asr_model not in [r['id'] for r in response.json()['data']]:
            raise RuntimeError('Unexpected ASR model')
        response = session.get('http://127.0.0.1:8010/health', timeout=15)
        response.raise_for_status()
        if response.json().get('model') != align_model:
            raise RuntimeError('Unexpected aligner model')
    revisions = dict(asr=model_revision(asr_model, '/data/lsr/local_services/asr.json'),
                     aligner=model_revision(align_model, '/data/lsr/local_services/aligner.json'))
    freeze(OUT / 'model_revisions.json', revisions)
    with ExitStack() as resources:
        asr = QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions', asr_model, language='zh', read_timeout=240)
        retry = QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions', asr_model, language='zh', repetition_penalty=1.1, read_timeout=240)
        aligner = QwenForcedAlignerServing('http://127.0.0.1:8010/v1/align', read_timeout=180)
        for service in (asr, retry, aligner):
            service.session.trust_env = False
            resources.callback(service.cleanup)
        status('full_pipeline', total=269, pipeline_status=str(OUT / 'evaluation/status.json'))
        summary = SpeechBenchmarkPipeline(asr, aligner, str(OUT / 'input.jsonl'), str(OUT / 'evaluation'),
            digest(revisions['asr']), digest(revisions['aligner']), retry_serving=retry,
            vad_backend='silero', enable_smoothing=False, enable_sed=False).forward()
    status('verifying_and_exporting', total=269)
    verify_and_export(plan, summary)
    status('complete', completed=269, samples=10, channels=22)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--lock-fd', type=int)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.lock_fd is not None:
        lock = os.fdopen(args.lock_fd, 'a+')
    else:
        lock = (OUT / 'worker.lock').open('a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('DuplexConv worker already running; no duplicate launched.')
            return
    if args.prepare_only:
        prepare()
        print('Prepared and PCM-verified22 channels /269 clips.')
        return
    if args.background:
        with (OUT / 'processing.log').open('ab', buffering=0) as log:
            child = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--lock-fd', str(lock.fileno())],
                cwd=ROOT / 'DataFlow', env=ENV, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True, pass_fds=(lock.fileno(),))
        save(OUT / 'worker.json', dict(pid=child.pid, launched_at=now()))
        print(json.dumps(dict(pid=child.pid, status=str(OUT / 'status.json'))))
        return
    try:
        run()
    except Exception as exc:
        status('failed', error_type=type(exc).__name__)
        raise


if __name__ == '__main__':
    main()
