"""AISHELL-4: annotate existing development audio, never call ASR or alter sources."""
import argparse
import collections
import datetime
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import traceback

import requests
import soundfile as sf
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path('/data/lsr/dataflow')
BASE = ROOT / 'evidence/capacity/remaining_processing'
OUT = ROOT / 'evidence/capacity/aishell4_diagnostics'
TZ = datetime.timezone(datetime.timedelta(hours=8))


def now():
    return datetime.datetime.now(TZ).isoformat(timespec='seconds')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Frozen input/protocol changed: {path}')
    else:
        save(path, value)


def union(intervals):
    result = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def intersect_duration(intervals, a, b):
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in intervals)


def overlap_intervals(segments):
    """Two or more distinct speakers, not overlapping turns of the same speaker."""
    by_speaker = collections.defaultdict(list)
    for s in segments:
        by_speaker[s['speaker']].append((s['start'], s['end']))
    edges = collections.defaultdict(int)
    for spans in by_speaker.values():
        for a, b in union(spans):
            edges[a] += 1
            edges[b] -= 1
    result, active, previous = [], 0, None
    for t, change in sorted(edges.items()):
        if previous is not None and active >= 2 and t > previous:
            result.append((previous, t))
        active += change
        previous = t
    return union(result)


def validate_segments(items, duration, sed=False):
    for s in items:
        a, b = (s['start_seconds'], s['end_seconds']) if sed else (s['start'], s['end'])
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (a, b)):
            raise ValueError('Non-finite interval')
        if not 0 <= a < b <= duration + 0.05:
            raise ValueError(f'Invalid interval {a}, {b} for {duration}')
        if not isinstance(s['label' if sed else 'speaker'], str):
            raise ValueError('Invalid label')
        if sed and not 0 <= s['confidence'] <= 1:
            raise ValueError('Invalid confidence')


def speaker_mapping(predicted, rows):
    """Diagnostic one-to-one maximum temporal agreement; NOT identity or DER."""
    pred, ref = collections.defaultdict(list), collections.defaultdict(list)
    for s in predicted:
        pred[s['speaker']].append((s['start'], s['end']))
    for r in rows:
        if r['reference_applicability'] == 'lexical':
            ref[r['speaker_id']].append((r['start_sample']/16000, r['end_sample']/16000))
    pred = {k: union(v) for k, v in pred.items()}
    ref = {k: union(v) for k, v in ref.items()}
    pk, rk = sorted(pred), sorted(ref)
    weights = np.zeros((len(pk), len(rk)))
    for i, p in enumerate(pk):
        for j, r in enumerate(rk):
            weights[i, j] = sum(intersect_duration(pred[p], a, b) for a, b in ref[r])
    ii, jj = linear_sum_assignment(-weights)
    mapping = {pk[i]: rk[j] for i, j in zip(ii, jj) if weights[i, j] > 0}
    return {'mapping': mapping, 'predicted_speakers': pk, 'reference_speakers': rk,
            'intersection_seconds_matrix': weights.tolist(),
            'method': 'Hungarian maximum lexical annotation time intersection; diagnostic only, not DER or identity truth'}


def request(session, url, path=None, payload=None, data=None):
    if path is None and payload is None:
        response = session.get(url, timeout=(10, 60))
    else:
        with (Path(path).open('rb') if path else io.BytesIO(payload)) as f:
            response = session.post(url, files={'file': ('audio.wav', f, 'audio/wav')},
                                    data=data or {}, timeout=(10, 3600))
    response.raise_for_status()
    return response.json()


def annotate(rec, session):
    rid = rec['recording_id']
    dest = OUT / 'recordings' / rid
    path = Path(rec['normalized_audio_path'])
    info = sf.info(path)
    assert info.samplerate == 16000 and info.channels == 1 and info.frames == rec['frames']
    assert sha(path) == rec['normalized_audio_sha256']
    duration = info.frames / 16000
    dpath = dest / 'diarization.json'
    if not dpath.exists():
        publish('running', rid, 'diarization')
        body = request(session, 'http://127.0.0.1:8030/v1/audio/diarize', path=path)
        validate_segments(body['segments'], duration)
        assert abs(body['duration_seconds'] - duration) < .05
        save(dpath, body)
    diar = json.loads(dpath.read_text())
    validate_segments(diar['segments'], duration)
    events = []
    # 100 s cores plus up to 10 s context on either side; service limit 120 s.
    # Crop outputs to core partitions: every instant counted once, context retained.
    with sf.SoundFile(path) as audio:
        for start in range(0, info.frames, 100 * 16000):
            end = min(info.frames, start + 100 * 16000)
            lo, hi = max(0, start - 10 * 16000), min(info.frames, end + 10 * 16000)
            cpath = dest / 'sed_chunks' / f'{start:010d}.json'
            if not cpath.exists():
                publish('running', rid, f'sed {start/16000:.0f}/{duration:.0f}s')
                audio.seek(lo)
                buffer = io.BytesIO()
                sf.write(buffer, audio.read(hi-lo, dtype='int16'), 16000, format='WAV', subtype='PCM_16')
                body = request(session, 'http://127.0.0.1:8015/v1/audio/events', payload=buffer.getvalue(),
                               data={'threshold': .5, 'min_duration_seconds': 0, 'merge_gap_seconds': 0})
                validate_segments(body['events'], (hi-lo)/16000, sed=True)
                assert abs(body['duration_seconds'] - (hi-lo)/16000) < .05
                save(cpath, {'start_sample': start, 'end_sample': end, 'input_start_sample': lo,
                             'input_end_sample': hi, 'response': body})
            chunk = json.loads(cpath.read_text())
            assert (chunk['start_sample'], chunk['end_sample'], chunk['input_start_sample'], chunk['input_end_sample']) == (start, end, lo, hi)
            validate_segments(chunk['response']['events'], (hi-lo)/16000, sed=True)
            for e in chunk['response']['events']:
                a = max(start/16000, lo/16000 + e['start_seconds'])
                b = min(end/16000, lo/16000 + e['end_seconds'])
                if b > a:
                    events.append(dict(e, start_seconds=a, end_seconds=b, chunk_path=str(cpath),
                                       confidence_scope='original context-window event, not cropped interval'))
    result = {'recording_id': rid, 'normalized_audio_path': str(path),
              'normalized_audio_sha256': rec['normalized_audio_sha256'], 'duration_seconds': duration,
              'diarization': diar, 'predicted_overlap_intervals': overlap_intervals(diar['segments']),
              'sed_events': events, 'time_basis': 'seconds relative to whole recording', 'channel': 0}
    save(dest / 'annotations.json', result)
    return result


def add_score(group, row):
    group['rows'] += 1
    s = row.get('source_scores')
    if s:
        group['scored_rows'] += 1
        for name in ('character_errors', 'reference_characters', 'word_errors', 'reference_words'):
            group[name] += s[name]
    else:
        group['unscored_event_only_rows'] += 1


def finish(group):
    result = dict(group)
    for metric, errors, denom in [('cer','character_errors','reference_characters'), ('legacy_whitespace_wer','word_errors','reference_words')]:
        result[metric] = group[errors]/group[denom] if group[denom] else None
    return result


def aggregate(rows_by_rec, completed):
    groups = collections.defaultdict(collections.Counter)
    derived, meetings = [], []
    for rid in completed:
        ann = json.loads((OUT/'recordings'/rid/'annotations.json').read_text())
        diar, events = ann['diarization']['segments'], ann['sed_events']
        mapping = speaker_mapping(diar, rows_by_rec[rid])
        overlap = ann['predicted_overlap_intervals']
        by_label = collections.defaultdict(list)
        for e in events:
            by_label[e['label']].append((e['start_seconds'], e['end_seconds']))
        by_label = {k: union(v) for k,v in by_label.items()}
        source_turns = [{'start': r['start_sample']/16000, 'end': r['end_sample']/16000, 'speaker': r['speaker_id']}
                        for r in rows_by_rec[rid] if r['reference_applicability']=='lexical']
        source_overlap = overlap_intervals(source_turns)
        pred_seconds = sum(b-a for a,b in overlap)
        ref_seconds = sum(b-a for a,b in source_overlap)
        both_seconds = sum(intersect_duration(overlap,a,b) for a,b in source_overlap)
        meetings.append({'recording_id':rid, 'speaker_mapping':mapping,
                         'predicted_overlap_seconds':pred_seconds, 'source_lexical_overlap_seconds':ref_seconds,
                         'both_overlap_seconds':both_seconds,
                         'overlap_precision_against_lexical_annotation':both_seconds/pred_seconds if pred_seconds else None,
                         'overlap_recall_against_lexical_annotation':both_seconds/ref_seconds if ref_seconds else None,
                         'caution':'Source intervals are lexical annotations, not an independently audited acoustic overlap reference.'})
        for r in rows_by_rec[rid]:
            a,b = r['start_sample']/16000,r['end_sample']/16000
            seconds = intersect_duration(overlap,a,b)
            pred_overlap = seconds > 1e-6
            src_overlap = r['other_speaker_overlap_seconds'] > 0
            labels = {label: intersect_duration(spans,a,b) for label,spans in by_label.items()}
            labels = {k:v for k,v in labels.items() if v>1e-6}
            speaker_spans = collections.defaultdict(list)
            for s in diar:
                x,y = max(a,s['start']),min(b,s['end'])
                if y>x:
                    speaker_spans[s['speaker']].append((x,y))
            speakers = [{'speaker':k,'seconds':sum(y-x for x,y in union(v)),
                         'diagnostic_source_speaker':mapping['mapping'].get(k)} for k,v in sorted(speaker_spans.items())]
            out = {'sample_id':r['sample_id'], 'recording_id':rid, 'source_result_path':str(BASE/'rows/aishell4'/f'{r["sample_id"]}.json'),
                   'start_seconds':a,'end_seconds':b,'reference_speaker':r['speaker_id'],
                   'reference_original':r['reference_original'],'transcript':r['transcript'],
                   'source_scores_unchanged':r.get('source_scores'),
                   'source_other_speaker_overlap_seconds':r['other_speaker_overlap_seconds'],
                   'predicted_overlap_seconds':seconds, 'predicted_overlap_ratio':seconds/(b-a),
                   'predicted_speakers':speakers, 'sed_label_seconds':labels,
                   'review_reasons':(['source_prediction_overlap_disagreement'] if pred_overlap!=src_overlap else [])}
            derived.append(out)
            for key in ('all', f'source_overlap/{src_overlap}', f'predicted_overlap/{pred_overlap}',
                        f'source_predicted_overlap/{src_overlap}/{pred_overlap}', f'any_sed_event/{bool(labels)}'):
                add_score(groups[key],r)
            for label in labels:
                add_score(groups['sed_label/'+label],r)
    tmp = OUT/'rows.jsonl.tmp'
    with tmp.open('w') as f:
        for r in derived:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(OUT/'rows.jsonl')
    result = {'updated_at':now(),'completed_recordings':len(completed),'total_recordings':len(rows_by_rec),
              'groups':{k:finish(v) for k,v in sorted(groups.items())},'meetings':meetings,
              'primary_metric':'existing frozen CER; no rescoring, no ASR calls',
              'wer_caution':'Existing whitespace WER retained for audit only; unsuitable as Chinese word accuracy.',
              'group_caution':'SED label groups can overlap and include speech; not all SED events are interference. Association is not causation.',
              'manual_review':'existing reviews preserved; no new acceptance or mandatory review', 'new_qualified_hours_credited':0}
    save(OUT/'summary.json',result)
    return result


def publish(status, current=None, stage=None, error=None):
    completed = sorted(p.parent.name for p in (OUT/'recordings').glob('*/annotations.json'))
    state = {'status':status,'updated_at':now(),'pid':os.getpid(),'completed_recordings':len(completed),
             'total_recordings':11,'current_recording':current,'stage':stage,'error':error,
             'asr_calls':0,'aligner_calls':0,'llm_calls':0,'resume':'python3 -B scripts/meeting_diagnostics/launch.py'}
    save(OUT/'status.json',state)
    path = ROOT/'data_registry/CAPACITY.md'
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        text = path.read_text()
        start,end='<!-- aishell4-diagnostics -->','<!-- /aishell4-diagnostics -->'
        block = f'''{start}
## AISHELL-4 SED 与说话人/重叠诊断

更新时间：{state['updated_at']}；状态：`{status}`；整场标注 {len(completed)}/11。
当前：`{current or '—'}` / `{stage or '—'}`。{('错误：'+error) if error else ''}

仅处理已有开发集 11 场（6.252556 h）、5,437 条结果；复用原第 0 通道 normalization 音频、VAD、ASR 和双路对齐。
ATST-F SED 使用 100 秒核心块＋两侧最多 10 秒上下文，阈值 0.5；pyannote 对整场做说话人日志，保留重叠，不强制来源人数。
匿名说话人与来源按整场时间交集作诊断映射，不当作真实身份或正式 DER；SED 标签包含语音，不能一概视为噪声。
仅按新标注分组累加旧错误数/分母，不改文本、不做语音分离、不调用 ASR/Aligner/LLM；中文主指标为原 CER，旧空格 WER 仅留审计，不作为有效中文词级指标。
封存 1 场未处理，人审证据保留，不新增合格小时。部分进度的汇总仅覆盖已完成会话，不能与全量分数直接比较。

[进度](../evidence/capacity/aishell4_diagnostics/status.json) · [分组统计](../evidence/capacity/aishell4_diagnostics/summary.json) · [逐条关联/待核](../evidence/capacity/aishell4_diagnostics/rows.jsonl) · [协议](../evidence/capacity/aishell4_diagnostics/protocol.json) · [日志](../evidence/capacity/aishell4_diagnostics/processing.log)
{end}'''
        if start in text:
            text=text[:text.index(start)]+block+text[text.index(end)+len(end):]
        else:
            pos=text.index('<!-- normalization-patches -->')
            text=text[:pos]+block+'\n\n'+text[pos:]
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if line.startswith('最后修改：'):
                lines[i]=f'最后修改：{now()}（北京时间）。'
                break
        for i,line in enumerate(lines):
            if line.startswith('| zh07 |'):
                # Keep the existing 4-column table and only append a note to its remarks.
                cols=line.split('|')
                cols[4]=cols[4].split(' SED/说话人诊断：')[0].rstrip()+f' SED/说话人诊断：{len(completed)}/11，{status}；见上方诊断章节。 '
                lines[i]='|'.join(cols)
                break
        tmp=path.with_suffix('.md.tmp')
        tmp.write_text('\n'.join(lines)+'\n')
        tmp.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit-recordings',type=int,default=0)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        publish('preflight')
        recs=[json.loads(p.read_text()) for p in sorted((BASE/'recordings/aishell4').glob('*.json'))]
        rows_by_rec=collections.defaultdict(list)
        paths=list((BASE/'rows/aishell4').glob('*.json'))
        assert len(recs)==11 and len(paths)==5437
        for p in sorted(paths):
            r=json.loads(p.read_text())
            assert r['collection_role']=='development' and r['dataset']=='aishell4'
            rows_by_rec[r['recording_id']].append(r)
        assert set(rows_by_rec)=={r['recording_id'] for r in recs}
        paths+=list((BASE/'recordings/aishell4').glob('*.json'))
        paths+=[BASE/'protocol.json',BASE/'partition.json',BASE/'segments.jsonl',BASE/'recordings.jsonl',
                ROOT/'data_registry/ASR_REVIEW.html']
        paths+=list((ROOT/'data_registry/aishell4/pilot_20261030').glob('*review*.json*'))
        paths+=[Path(r['normalized_audio_path']) for r in recs]
        baseline={str(p):sha(p) for p in paths}
        freeze(OUT/'input_hashes.json',baseline)
        session=requests.Session()
        session.trust_env=False
        sed_health=request(session,'http://127.0.0.1:8015/health')
        diar_health=request(session,'http://127.0.0.1:8030/health')
        labels=request(session,'http://127.0.0.1:8015/v1/labels')
        protocol={'version':1,'scope':'aishell4 development only','input_manifest_sha256':sha(OUT/'input_hashes.json'),
                  'code_sha256':sha(__file__),'sed_health':sed_health,'diarization_health':diar_health,'sed_labels':labels,
                  'sed_threshold':.5,'sed_core_seconds':100,'sed_context_seconds':10,
                  'sed_min_duration_seconds':0,'sed_merge_gap_seconds':0,
                  'diarization':'whole meeting; regular speaker_diarization; unspecified speaker count; channel 0',
                  'score':'sum frozen per-row source_scores; CER primary; whitespace WER audit only',
                  'overlap':'duration of union with >=2 distinct predicted speakers; source flag preserved separately',
                  'model_files':{str(p):sha(p) for p in [Path('/data/lsr/models/atst-f/ATST-F_strong_1.pt'),
                      Path('/data/lsr/models/speaker-diarization-community-1/config.yaml')]},
                  'service_code':{str(p):sha(p) for p in [Path('/data/lsr/atst-sed-service/server.py'),Path('/data/lsr/pyannote-service/server.py')]}}
        freeze(OUT/'protocol.json',protocol)
        for i,rec in enumerate(recs):
            if args.limit_recordings and i>=args.limit_recordings:
                break
            print(now(),rec['recording_id'],'start',flush=True)
            annotate(rec,session)
            completed=sorted(p.parent.name for p in (OUT/'recordings').glob('*/annotations.json'))
            aggregate(rows_by_rec,completed)
            publish('running',rec['recording_id'],'recording_complete')
            print(now(),rec['recording_id'],'complete',flush=True)
        changed=[p for p,h in baseline.items() if sha(p)!=h]
        assert not changed, f'Protected evidence changed: {changed}'
        completed=sorted(p.parent.name for p in (OUT/'recordings').glob('*/annotations.json'))
        summary=aggregate(rows_by_rec,completed)
        if len(completed)==len(recs):
            expected=json.loads((BASE/'summary.json').read_text())['sources']['aishell4']
            for k in ('character_errors','reference_characters','word_errors','reference_words'):
                assert summary['groups']['all'][k]==expected[k]
        save(OUT/'validation.json',{'updated_at':now(),'protected_files_unchanged':len(baseline),
             'completed_recordings':len(completed),'full_coverage':len(completed)==len(recs),
             'original_score_totals_verified':len(completed)==len(recs),'asr_calls':0,'new_qualified_hours':0})
        publish('completed' if len(completed)==len(recs) else 'pilot_complete')
    except Exception as exc:
        publish('failed',error=f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
        raise


if __name__=='__main__':
    main()
