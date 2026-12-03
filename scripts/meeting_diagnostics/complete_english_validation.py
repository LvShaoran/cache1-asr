"""Finish ICSI audit and AMI oracle-scope experiment without resuming whole-headset ASR.

All historical results and shared runtime helpers remain immutable. Only changed
AMI audio and flagged cached outputs require inference. This is a segmentation
experiment, not source separation or a new full alignment pipeline run.
"""
import argparse
import collections
import fcntl
import hashlib
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from english_pause import OUT as LEGACY, SOURCE, RULES, MODEL, metric, norm, trigger
from english_pause import pause_candidates, select_cuts, request, r
from rapidfuzz.distance import Levenshtein

OUT = LEGACY / 'completion'
NAMES = ['official', 'pause', 'conditional', 'official_lexical_outputs_only']
LABELS = dict(official='原来源切分（全部输出）', pause='可靠停顿（默认解码）',
              conditional='可靠停顿＋异常时1.1重试',
              official_lexical_outputs_only='旧词汇片段输出（辅助对照）')


def read(p):
    return json.loads(Path(p).read_text())


def intervals(rows):
    result = []
    for x in sorted(rows, key=lambda x: (x['start_sample'], x['end_sample'])):
        a, b = x['start_sample'], x['end_sample']
        assert a < b
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def counts():
    return {n: {m: {'errors': 0, 'reference_units': 0} for m in ['wer', 'cer']} for n in NAMES}


def add(a, b):
    for n in NAMES:
        for m in ['wer', 'cer']:
            for f in ['errors', 'reference_units']:
                a[n][m][f] += b[n][m][f]


def rates(a):
    for v in a.values():
        for s in v.values():
            s['rate'] = s['errors'] / s['reference_units'] if s['reference_units'] else None
    return a


def status(stage, **kw):
    r.save(OUT / 'status.json', dict(updated_at=r.now(), stage=stage, pid=os.getpid(), **kw))
    print(r.now(), stage, kw, flush=True)


def prepare():
    if (OUT / 'manifest.json').exists():
        manifest = read(OUT / 'manifest.json')
        for p, h in manifest['protected_hashes'].items():
            assert r.sha(p) == h, p
        return manifest
    old = read(LEGACY / 'manifest.json')
    protected = {}
    historical_code_changes = []
    # Verify historical source evidence against its original frozen hashes.
    for p, h in old['protected_hashes'].items():
        actual = r.sha(p)
        if p.endswith('.py'):
            if actual != h:
                historical_code_changes.append({'path': p, 'old': h, 'current': actual})
        else:
            assert actual == h, p
        protected[p] = actual
    for p in [Path(__file__), Path(__file__).with_name('english_pause.py'),
              Path(__file__).with_name('pause_segmentation.py'), Path(r.__file__),
              r.ROOT / 'DataFlow/dataflow/utils/speech/error_rates.py', LEGACY / 'manifest.json']:
        protected[str(p)] = r.sha(p)
    tracks = []
    partition = read(SOURCE / 'partition.json')
    for t in old['tracks']:
        ds, rid = t['dataset'], t['recording_id']
        assert t['session_id'] in partition[ds]['development_sessions']
        assert t['session_id'] not in partition[ds]['sealed_sessions']
        source = LEGACY / 'tracks' / ds / rid
        rows = read(source / 'old_rows.json')
        assert all(x['collection_role'] == 'development' and not x['redacted'] for x in rows)
        assert all(x == read(SOURCE / 'rows' / ds / (x['sample_id'] + '.json')) for x in rows)
        dest = OUT / 'tracks' / ds / rid
        if ds == 'icsi':
            assert read(source / 'summary.json')['status'] == 'complete'
            # Freeze all previously completed inference evidence, including raw requests.
            for p in sorted(source.rglob('*.json')):
                protected[str(p)] = r.sha(p)
            protected[str(source / 'comparison.jsonl')] = r.sha(source / 'comparison.jsonl')
            segs = read(source / 'segments.json')
            regions = [[0, t['frames']]]
        else:
            assert len({x['speaker_id'] for x in rows}) == 1
            rec = read(SOURCE / 'recordings' / ds / (rid + '.json'))
            wave, sr = r.sf.read(t['normalized_audio_path'], dtype='float32')
            assert sr == 16000 and len(wave) == t['frames'] and wave.ndim == 1
            regions = intervals(rows)
            originals = collections.defaultdict(list)
            for x in rows:
                originals[(x['start_sample'], x['end_sample'])].append(x)
            segs = []
            for region, (a, b) in enumerate(regions):
                vad = [[max(v[0], a/16000)-a/16000, min(v[1], b/16000)-a/16000]
                       for v in rec['vad_intervals_seconds'] if v[0] < b/16000 and v[1] > a/16000]
                cuts, why = select_cuts(wave[a:b], pause_candidates(wave[a:b], vad))
                for c, d in zip(cuts, cuts[1:]):
                    match = originals[(a+c, a+d)]
                    segs.append(dict(segment_id=f'{rid}_scope_{len(segs):05d}', region=region,
                        start_sample=a+c, end_sample=a+d, start_seconds=(a+c)/16000,
                        end_seconds=(a+d)/16000, duration_seconds=(d-c)/16000,
                        start_reasons=why[c], cached_sample_id=match[0]['sample_id'] if len(match)==1 else None))
            assert intervals(segs) == regions
            assert sum(s['end_sample']-s['start_sample'] for s in segs) == sum(b-a for a,b in regions)
        r.freeze(dest / 'segments.json', segs)
        cuts = sorted({0, t['frames'], *(x['start_sample'] for x in segs), *(x['end_sample'] for x in segs)})
        blocks = []
        for i, (a, b) in enumerate(r.common_blocks(cuts, rows)):
            members = [x for x in rows if a <= x['start_sample'] and x['end_sample'] <= b]
            new = [x for x in segs if a <= x['start_sample'] and x['end_sample'] <= b]
            blocks.append(dict(block_id=i, start_sample=a, end_sample=b,
                old_ids=[x['sample_id'] for x in members], new_ids=[x['segment_id'] for x in new],
                reference=' '.join(x['reference_lexical'] for x in members)))
        assert collections.Counter(s for b in blocks for s in b['old_ids']) == collections.Counter(x['sample_id'] for x in rows)
        assert collections.Counter(s for b in blocks for s in b['new_ids']) == collections.Counter(x['segment_id'] for x in segs)
        if ds == 'icsi':
            previous = read(source / 'blocks.json')
            assert [[b['old_ids'], b['new_ids'], b['reference']] for b in blocks] == [[b['old_ids'], b['new_ids'], b['reference']] for b in previous]
        r.freeze(dest / 'blocks.json', blocks)
        for p in [dest / 'segments.json', dest / 'blocks.json']:
            protected[str(p)] = r.sha(p)
        tracks.append(dict(t, target_regions=regions, new_segments=len(segs),
            cache_candidates=sum(bool(x.get('cached_sample_id')) for x in segs) if ds=='ami' else len(segs)))
        status('preparing', recording=rid, segments=len(segs))
    manifest = dict(created_at=r.now(), tracks=tracks, protected_hashes=protected,
        historical_code_changes=historical_code_changes, rules=RULES,
        scope='Existing development subset only: AMI 10 meetings/39 headsets, ICSI 6 mixed meetings. Sealed excluded.',
        ami='Union of all official target intervals including events, no padding/gap bridging; fixed reliable pauses inside union. Oracle time input.',
        scoring='All source references and all outputs retained, common blocks never split a text. Symmetric numeric/glyph normalization. No reference-based hypothesis selection.',
        cache='Reuse source ASR only after source hash, exact boundaries and int16 PCM equality. No inference stochasticity claim; different clips use current same named model.',
        runtime='No new SED, diarization, separation, forced alignment, semantic exemption, translation or smoothing. Shared production jobs and helpers unchanged.')
    r.freeze(OUT / 'manifest.json', manifest)
    return manifest


def verify_response(response, pcm, penalty=None):
    expected = dict(model=MODEL, language='en', response_format='json')
    if penalty is not None:
        expected['repetition_penalty'] = penalty
    assert response['request'] == expected
    assert response['pcm16le_sha256'] == hashlib.sha256(pcm.tobytes()).hexdigest()


def run_track(t, session):
    ds, rid = t['dataset'], t['recording_id']
    dest = OUT / 'tracks' / ds / rid
    source = LEGACY / 'tracks' / ds / rid
    old = {x['sample_id']: x for x in read(source / 'old_rows.json')}
    segs = read(dest / 'segments.json')
    outputs = {}
    with r.sf.SoundFile(t['normalized_audio_path']) as audio:
        for i, seg in enumerate(segs):
            sid = seg['segment_id']
            audio.seek(seg['start_sample'])
            pcm = audio.read(seg['end_sample']-seg['start_sample'], dtype='int16')
            assert len(pcm) == seg['end_sample']-seg['start_sample']
            if ds == 'icsi':
                out = read(source / 'rows' / (sid+'.json'))
                for name in ['default', 'retry'] if out['retry_triggered'] else ['default']:
                    resp = read(source / 'responses' / sid / (name+'.json'))
                    verify_response(resp, pcm, 1.1 if name=='retry' else None)
                    assert resp['text'] == out[name+'_text']
            else:
                reused = seg['cached_sample_id']
                if reused:
                    x = old[reused]
                    assert (seg['start_sample'],seg['end_sample']) == (x['start_sample'],x['end_sample'])
                    assert r.sha(x['normalized_audio_path']) == x['normalized_audio_sha256']
                    original, sr = r.sf.read(x['normalized_audio_path'], dtype='int16')
                    assert sr==16000 and r.np.array_equal(pcm, original)
                    default = x['transcript']
                else:
                    resp = request(session, pcm, dest/'responses'/sid/'default.json')
                    verify_response(resp, pcm)
                    default = resp['text']
                flagged = trigger(default, seg['duration_seconds'])
                retry = request(session, pcm, dest/'responses'/sid/'retry.json', 1.1) if flagged else None
                if retry:
                    verify_response(retry, pcm, 1.1)
                out = dict(seg, default_text=default, retry_triggered=flagged,
                    retry_text=retry['text'] if retry else None, selected_text=retry['text'] if retry else default,
                    cache_pcm_verified=bool(reused), pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest())
            assert out['retry_triggered'] == trigger(out['default_text'], seg['duration_seconds'])
            assert out['selected_text'] == (out['retry_text'] if out['retry_triggered'] else out['default_text'])
            out = dict(out, selected_flag=trigger(out['selected_text'], seg['duration_seconds']))
            r.save(dest/'rows'/(sid+'.json'), out)
            outputs[sid] = out
            if i % 100 == 0:
                status('verifying' if ds=='icsi' else 'ami_scope_asr', recording=rid, completed=i, total=len(segs))
    total = counts()
    comparisons = []
    ops = {n:{m:collections.Counter() for m in ['wer','cer']} for n in NAMES}
    for b in read(dest/'blocks.json'):
        members = [old[s] for s in b['old_ids']]
        hyps = dict(official=' '.join(x['transcript'] for x in members),
            official_lexical_outputs_only=' '.join(x['transcript'] for x in members if x['reference_applicability']=='lexical'),
            pause=' '.join(outputs[s]['default_text'] for s in b['new_ids']),
            conditional=' '.join(outputs[s]['selected_text'] for s in b['new_ids']))
        scores = {n:metric(b['reference'],h) for n,h in hyps.items()}
        ref = norm(b['reference'])
        for n,h in hyps.items():
            hyp=norm(h)
            for m,a,z in [('wer',ref.split(),hyp.split()),('cer',r.character_tokens(ref),r.character_tokens(hyp))]:
                operations=collections.Counter(x.tag for x in Levenshtein.editops(a,z))
                assert sum(operations.values())==scores[n][m]['errors']
                assert len(a)==scores[n][m]['reference_units']
                ops[n][m].update(operations)
        for m in ['wer','cer']:
            assert len({scores[n][m]['reference_units'] for n in NAMES})==1
        add(total,scores)
        comparisons.append(dict(b,hypotheses=hyps,scores=scores))
    if ds=='icsi':
        previous=[json.loads(s) for s in (source/'comparison.jsonl').read_text().splitlines()]
        for a,b in zip(comparisons,previous):
            for n in ['official','pause','conditional']:
                assert a['hypotheses'][n]==b['hypotheses'][n] and a['scores'][n]==b['scores'][n]
        assert len(previous)==len(comparisons)
    (dest/'comparison.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in comparisons))
    summary=dict(dataset=ds,recording_id=rid,session_id=t['session_id'],status='complete',
        original_rows=len(old),new_segments=len(segs),common_blocks=len(comparisons),
        scope_seconds=sum(b-a for a,b in t['target_regions'])/16000,
        metrics=rates(total),edit_operations=ops,retry_count=sum(x['retry_triggered'] for x in outputs.values()),
        still_flagged=sum(x['selected_flag'] for x in outputs.values()),
        new_default_calls=sum(not x.get('cached_sample_id') for x in segs) if ds=='ami' else 0,
        new_retry_calls=sum(x['retry_triggered'] for x in outputs.values()) if ds=='ami' else 0,
        verified_cached_segments=t['cache_candidates'])
    r.save(dest/'summary.json',summary)
    review_track(t, comparisons, summary)
    return summary


def table(metrics):
    return '<table><tr><th>方案</th><th>WER</th><th>CER</th></tr>'+''.join(
        '<tr><td>'+LABELS[n]+'</td>'+''.join('<td>'+fmt(metrics[n][m])+'</td>' for m in ['wer','cer'])+'</tr>' for n in NAMES)+'</table>'


def fmt(s):
    return f'{s["rate"]:.4%}（{s["errors"]}/{s["reference_units"]}）' if s['rate'] is not None else f'无分母；错误{s["errors"]}'


HEADER='<!doctype html><html lang="zh"><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1200px;margin:30px auto;line-height:1.7}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px}details{border:1px solid #ddd;margin:12px;padding:12px}pre{white-space:pre-wrap}</style>'


def review_track(t, blocks, summary):
    dest=OUT/'tracks'/t['dataset']/t['recording_id']
    page=[HEADER,'<h1>'+html.escape(t['recording_id'])+'</h1>',table(summary['metrics']),
          '<p>共同时间块计分；播放器为原始耳麦/混合音轨，可包含范围外声音。AMI实际送入ASR的区间见下方，不跨官方范围空隙。</p>']
    segs={s['segment_id']:s for s in read(dest/'segments.json')}
    for b in sorted(blocks,key=lambda x:x['scores']['conditional']['wer']['errors']-x['scores']['official']['wer']['errors'],reverse=True):
        if not b['old_ids'] and not b['new_ids']:continue
        a,z=b['start_sample']/16000,b['end_sample']/16000
        url=os.path.relpath(t['normalized_audio_path'],dest)+f'#t={a:.4f},{z:.4f}'
        spans=', '.join(f'{segs[s]["start_seconds"]:.3f}–{segs[s]["end_seconds"]:.3f}' for s in b['new_ids'])
        page.append(f'<details><summary>块{b["block_id"]} {a:.3f}–{z:.3f}s</summary><audio controls preload="none" src="{html.escape(url)}"></audio><p>ASR范围：{spans}</p><p>参考：{html.escape(b["reference"])}</p>')
        for n in ['official','pause','conditional']:
            page.append('<p>'+LABELS[n]+'：'+html.escape(b['hypotheses'][n])+'</p>')
        page.append('</details>')
    (dest/'review.html').write_text('\n'.join(page)+'</html>')


def publish(manifest, summaries, complete=False):
    datasets={}
    for ds in ['ami','icsi']:
        tracks=[s for s in summaries if s['dataset']==ds]
        total=counts();sessions={}
        for s in tracks:
            add(total,s['metrics'])
            add(sessions.setdefault(s['session_id'],counts()),s['metrics'])
        datasets[ds]=dict(tracks=len(tracks),metrics=rates(total),sessions={k:rates(v) for k,v in sessions.items()},
            original_rows=sum(s['original_rows'] for s in tracks),new_segments=sum(s['new_segments'] for s in tracks),
            new_default_calls=sum(s['new_default_calls'] for s in tracks),new_retry_calls=sum(s['new_retry_calls'] for s in tracks),
            retry_count=sum(s['retry_count'] for s in tracks),verified_cached_segments=sum(s['verified_cached_segments'] for s in tracks))
    summary=dict(updated_at=r.now(),status='complete' if complete else 'running',datasets=datasets,
        completed_tracks=len(summaries),total_tracks=len(manifest['tracks']),new_qualified_hours=0,
        limitations=['Existing development subset, not full official benchmarks or holdout.',
            'AMI uses official target times; not automatic diarization or separation.',
            'ICSI chronological single-stream reference; not speaker-attributed scoring.',
            'Old event-only and lexical repetitions inflate baseline; lexical-only column is sensitivity, not replacement.',
            'No new SED/diarization/forced alignment. Frozen prior experimental segmentation, not a complete new production pipeline run.',
            'Cached unchanged clips and current changed-clip inference use the same named Qwen model; no guarantee of identical historical serving configuration.'])
    r.save(OUT/'summary.json',summary)
    page=[HEADER,'<h1>AMI目标人范围＋ICSI可靠停顿：验证收尾</h1>',
          '<p>状态：'+summary['status']+'。AMI保留官方目标人范围；ICSI复核此前完成的混合轨结果。全部参考、纯事件与插入保留，辅助词汇输出列仅用于检查旧异常的影响。现有开发子集，不是完整benchmark；未做语音分离、新SED或强制对齐。</p>']
    for ds,stats in datasets.items():
        page+=['<h2>'+ds.upper()+f'（{stats["tracks"]}轨）</h2>',table(stats['metrics'])]
        for s in [x for x in summaries if x['dataset']==ds]:
            rel=f'tracks/{ds}/{s["recording_id"]}/review.html'
            page.append(f'<p><a href="{rel}">{s["recording_id"]}</a></p>')
    page.append('<p><a href="summary.json">完整统计</a> · <a href="manifest.json">范围及固定规则</a></p>')
    (OUT/'review.html').write_text('\n'.join(page)+'</html>')
    begin,end='<!-- english-scope-completion -->','<!-- /english-scope-completion -->'
    lines=[begin,'## AMI / ICSI 验证收尾：AMI限定目标范围',
        f'更新：{r.now()}；状态 `{summary["status"]}`；完成 {len(summaries)}/45 音轨。',
        '本轮用户重新授权收尾现有开发子集：AMI 10场39耳麦，ICSI 6场6混合轨，封存不处理。AMI在官方目标时间并集内使用固定可靠停顿规则，不跨空隙；同边界同PCM才复用ASR，变更切片重新识别，异常长输出固定1.1重试。ICSI仅核验已有结果。旧错误整轨AMI实验保持暂停与原样保存。',
        '| 数据 | 已完成轨 | 方案（同块同分母） | WER | CER |','|---|---:|---|---:|---:|']
    for ds,stats in datasets.items():
        for n in NAMES:
            lines.append(f'| {ds.upper()} | {stats["tracks"]} | {LABELS[n]} | {fmt(stats["metrics"][n]["wer"])} | {fmt(stats["metrics"][n]["cer"])} |')
    lines+=['AMI依赖官方时间，不能据此宣称自动目标人定位/语音分离有效；ICSI按时间串行参考，不是多人归属指标。旧纯事件和词汇循环都可能放大改善，逐会议与辅助基线同时保留。未新增SED、说话人模型或强制对齐，未改正式pipeline/在线任务依赖，未增加合格时长。',
        '[复核页](../evidence/capacity/english_pause_validation/completion/review.html) · [统计](../evidence/capacity/english_pause_validation/completion/summary.json) · [状态](../evidence/capacity/english_pause_validation/completion/status.json)',end]
    block='\n\n'.join(lines[:4])+'\n\n'+'\n'.join(lines[4:])
    with (r.ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=r.ROOT/'data_registry/CAPACITY.md';text=p.read_text()
        if begin in text:text=text[:text.index(begin)]+block+text[text.index(end)+len(end):]
        else:text=block+'\n\n'+text
        tmp=p.with_suffix('.md.scope.tmp');tmp.write_text(text);tmp.replace(p)
        p=r.ROOT/'RECOVERED_CONTEXT.md';text=p.read_text()
        cb,ce='<!-- english-scope-completion-current -->','<!-- /english-scope-completion-current -->'
        note=f'{cb}\n更新：{r.now()}。用户重新授权AMI/ICSI验证收尾；新任务scripts/meeting_diagnostics/complete_english_validation.py，证据english_pause_validation/completion/。现有开发AMI39耳麦限定官方目标范围，ICSI6混合轨独立核验；旧错误整轨实验不恢复。状态{summary["status"]}，{len(summaries)}/45轨；不做语音分离/新对齐，DuplexConv后台不受修改。以新status/summary为准。\n{ce}'
        if cb in text:text=text[:text.index(cb)]+note+text[text.index(ce)+len(ce):]
        else:text=note+'\n\n'+text
        p.write_text(text)
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--background',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.background:
        with (OUT/'processing.log').open('a') as log:
            p=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve())],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,cwd=r.ROOT)
        print(json.dumps(dict(pid=p.pid,status=str(OUT/'status.json'))));return
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=prepare()
        if args.prepare:
            status('prepared',tracks=len(manifest['tracks']));return
        session=r.requests.Session();session.trust_env=False
        # Health evidence only; never restart shared serving or change its settings.
        response=session.get('http://127.0.0.1:8002/v1/models',timeout=15);response.raise_for_status()
        r.save(OUT/'service_models.json',response.json())
        assert MODEL in [x['id'] for x in response.json()['data']]
        summaries=[]
        publish(manifest,summaries)
        for t in manifest['tracks']:
            summaries.append(run_track(t,session));publish(manifest,summaries)
        for p,h in manifest['protected_hashes'].items():
            assert r.sha(p)==h,p
        class Links(HTMLParser):
            def handle_starttag(self,tag,attrs):
                for k,v in attrs:
                    if k in {'src','href'}:assert (self.base/v.split('#')[0]).resolve().is_file(),v
        for p in OUT.rglob('review.html'):
            parser=Links();parser.base=p.parent;parser.feed(p.read_text())
        assert len(summaries)==45
        assert sum(x['original_rows'] for x in summaries)==12398
        r.save(OUT/'validation.json',dict(updated_at=r.now(),status='passed',all_source_rows_once=True,
            all_new_segments_once=True,all_uploaded_pcm_verified=True,ami_cached_pcm_verified=True,
            all_metrics_editops_verified=True,denominators_equal=True,icsi_historical_counts_exact=True,
            immutable_hashes_checked=len(manifest['protected_hashes']),all_review_links_valid=True,
            sealed_sessions_excluded=True,ami_scope_exact_union=True))
        summary=publish(manifest,summaries,True)
        status('complete',completed_tracks=45,summary=str(OUT/'summary.json'))
        print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('failed',error=str(exc));traceback.print_exc();raise
