"""Build a separate 446-case offline meeting review, using the original v2 layout."""
import base64
import hashlib
import json
import math
import re
import unicodedata
import wave
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MEETING = ROOT / 'evidence/capacity/asr_meeting_screening'
ATTR = ROOT / 'evidence/capacity/asr_content_attributes'
ORIGINAL = ROOT / 'scripts/asr_attribution_annotation'
OUT = MEETING / 'reannotation_v2'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c').replace('&', '\\u0026')


def norm(text):
    return ''.join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith('P'))


def timed_chars(record, block, side):
    collection, ids, key, text_key = (('references', 'reference_ids', 'reference_alignment', 'text') if side == 'reference'
                                     else ('segments', 'segment_ids', 'asr_alignment', 'transcript'))
    units = {u['id']: u for u in record[collection]}
    text, times = '', []
    for uid in block[ids]:
        u = units[uid]
        chars = norm(u[text_key]); text += chars
        alignment = u.get(key, {})
        if alignment.get('status') != 'valid' or norm(''.join(i['text'] for i in alignment.get('items', []))) != chars:
            times.extend([None] * len(chars)); continue
        origin = u['start_sample'] / 16000
        duration = (u['end_sample'] - u['start_sample']) / 16000
        entries = []
        for item in alignment['items']:
            fragment = norm(item['text'])
            if not fragment:
                continue
            a, b = item['start_seconds'], item['end_seconds']
            valid = (len(fragment) == 1 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in (a, b))
                     and 0 <= a <= b <= duration + .02)
            entries.extend([(origin + a, min(origin + b, u['end_sample'] / 16000))] if valid else [None] * len(fragment))
        assert len(entries) == len(chars)
        times.extend(entries)
    assert len(text) == len(times)
    return text, times


def locate(times, bounds):
    a, b = bounds
    if a < b:
        hits = times[a:b]
        if len(hits) != b-a or any(t is None for t in hits):
            return None, '目标中有无效或非逐字对齐'
        lo, hi = min(t[0] for t in hits), max(t[1] for t in hits)
        return ((lo, hi), None) if hi > lo else (None, '目标对齐时长为零')
    left = times[a-1] if a else None
    right = times[a] if a < len(times) else None
    if left and right and abs(right[0] - left[1]) <= 1.5:
        return (min(left[1], right[0]), max(left[1], right[0])), None
    if a == 0 and right:
        return (right[0], right[0]), None
    if a == len(times) and left:
        return (left[1], left[1]), None
    return None, '空候选邻字不能可靠限定插入位置'


def local_window(case, record, block, cache):
    provenance = {}
    for side in ('reference', 'hypothesis'):
        key = (case['recording_id'], block['id'], side)
        if key not in cache:
            cache[key] = timed_chars(record, block, side)
        text, times = cache[key]
        assert text == norm(case[side + '_full'])
        bounds = case[side + '_normalized_range']
        assert text[slice(*bounds)] == norm(case[side])
        found, reason = locate(times, bounds)
        provenance[side] = {'normalized_range': bounds, 'seconds': found, 'reason': reason}
    if any(v['seconds'] is None for v in provenance.values()):
        return dict(available=False, reason='；'.join(sorted({v['reason'] for v in provenance.values() if v['reason']})), provenance=provenance)
    lo = min(v['seconds'][0] for v in provenance.values())
    hi = max(v['seconds'][1] for v in provenance.values())
    if hi-lo > 12:
        return dict(available=False, reason='两侧对齐范围跨度超过12秒，不能作为可靠局部定位', provenance=provenance)
    middle = (lo+hi)/2
    lo, hi = max(case['block_start'], min(lo-.4, middle-.6)), min(case['block_end'], max(hi+.4, middle+.6))
    lo, hi = math.floor(lo*16000), math.ceil(hi*16000)
    assert hi > lo
    return dict(available=True, seconds=[lo/16000, hi/16000], source_sample_range=[lo, hi], sample_rate=16000,
                caution='INSERTION_OR_DELETION_ESTIMATED' if not case['reference'] or not case['hypothesis'] else 'FORCED_ALIGNMENT_ESTIMATE',
                provenance=provenance, padding_seconds=.4, minimum_window_seconds=1.2)


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / 'audio_assets').mkdir(exist_ok=True)
    protected = {}
    for folder in (ATTR, ATTR / 'prediction_comparison'):
        manifest = folder / 'verification.json'
        for name, value in read(manifest)['output_sha256'].items():
            assert sha(folder / name) == value
            protected[str((folder / name).relative_to(ROOT))] = value
    for path in (MEETING/'cases.json', MEETING/'review_audio.json', MEETING/'review.html', MEETING/'results.html',
                 ROOT/'evidence/capacity/asr_audio_evidence_feasibility/reannotation_v2/human_annotation_v2.html',
                 ROOT/'evidence/capacity/asr_audio_evidence_feasibility/reannotation_v2/idea1_reannotation_v2_1-120.json',
                 *[ORIGINAL/'v2'/name for name in ('app.js', 'core.js', 'page.html')], ORIGINAL/'core.js'):
        protected[str(path.relative_to(ROOT))] = sha(path)
    selected = {r['case_key'].split(':',1)[1]: {**r,'candidate_id':r['case_key'].split(':',1)[1]}
                for r in read(ATTR/'prediction_comparison/per_case.json') if r['source'] != 'original120'}
    assert len(selected) == 446 and Counter(r['prediction'] for r in selected.values()) == {'CORRECT': 251, 'ERROR': 195}
    original = {c['candidate_id']: c for c in read(MEETING/'cases.json')}
    source_audio = read(MEETING/'review_audio.json')
    tracks, records, blocks, audio_ranges, timing_cache = {}, {}, {}, {}, {}
    for asset in source_audio:
        path = MEETING/asset['path']
        assert sha(path) == asset['sha256']
        protected[str(path.relative_to(ROOT))] = asset['sha256']
        with wave.open(str(path), 'rb') as wf:
            assert (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) == (16000, 1, 2)
            frames = wf.getnframes()
        label = 'AISHELL混合轨' if asset['speaker'] == 'MULTIPLE' else 'AliMeeting '+asset['speaker']+'近讲轨'
        tracks[asset['recording_id']] = dict(recording_id=asset['recording_id'], meeting_id=asset['meeting_id'], label=label,
            sha256=asset['sha256'], sample_rate=16000, frames=frames, duration_sec=frames/16000, chunks=[])
        audio_ranges[asset['recording_id']] = []
    cases, review_manifest = [], []
    for row in sorted(selected.values(), key=lambda r: r['page_index']):
        c = original[row['candidate_id']]
        for key in ('reference', 'hypothesis', 'page_index'):
            assert c[key] == row[key]
        for side in ('reference', 'hypothesis'):
            assert c[side+'_full'][slice(*c[side+'_range'])] == c[side]
        assert c['mapping']['A'] in ('reference', 'hypothesis') and c['mapping']['B'] != c['mapping']['A']
        rid = c['recording_id']
        if rid not in records:
            assert sha(c['source_record_path']) == c['source_record_sha256']
            protected[str(Path(c['source_record_path']).relative_to(ROOT))] = c['source_record_sha256']
            records[rid] = read(c['source_record_path'])
            assert records[rid]['annotations']['sed']['status'] == 'valid'
            blocks[rid] = {b['id']: b for b in records[rid]['blocks']}
        block = blocks[rid][c['block_id']]
        local = local_window(c, records[rid], block, timing_cache)
        full = [c['block_start'], c['block_end']]
        audio_ranges[rid].append(full)
        payload_path = MEETING/'inputs/meeting'/(c['candidate_id']+'.json')
        protected[str(payload_path.relative_to(ROOT))] = sha(payload_path)
        payload = read(payload_path)
        assert payload['candidates'] == {'A': c[c['mapping']['A']], 'B': c[c['mapping']['B']]}
        views = []
        for v in payload['context_views'][2:]:
            provenance = c['meeting_context_provenance'][v['turn_id']]
            vrid = provenance['recording_id']
            assert tracks[vrid]['meeting_id'] == c['meeting_id']
            assert 0 <= v['start_sec'] < v['end_sec'] <= tracks[vrid]['duration_sec']+.01
            views.append(dict(turn_id=v['turn_id'], text=v['text'], speaker=v['speaker'], start_sec=v['start_sec'],
                end_sec=min(v['end_sec'], tracks[vrid]['duration_sec']), recording_id=vrid, asr_visibility='UNKNOWN',
                source_trust='UNVERIFIED_TRANSCRIPTION'))
            audio_ranges[vrid].append([views[-1]['start_sec'], views[-1]['end_sec']])
        track_info = [{k:t[k] for k in ('recording_id','label','duration_sec')} for t in tracks.values() if t['meeting_id'] == c['meeting_id']]
        page_case = dict(candidate_id=c['candidate_id'], difference_id=c['candidate_id'], page_index=len(cases)+1,
            original_page_index=c['page_index'], dataset=c['dataset'], meeting_id=c['meeting_id'],
            meeting_label='AISHELL' if c['dataset']=='aishell4' else 'AliMeeting', recording_id=rid, block_id=c['block_id'],
            a_side=c['mapping']['A'], reference=c['reference_full'], hypothesis=c['hypothesis_full'],
            span={**{s+'_char_range':c[s+'_range'] for s in ('reference','hypothesis')},
                  **{s+'_span':c[s] for s in ('reference','hypothesis')}},
            duration_sec=tracks[rid]['duration_sec'], audio_sha256=tracks[rid]['sha256'], full_audio={'seconds':full},
            local_audio=local, context_views=views, context_contract_sha256=digest(views), audio_tracks=track_info,
            context_metadata=dict(scope='MEETING_TARGET_BLOCK_AND_NEIGHBORS', turns_available=bool(views), asr_visibility='UNKNOWN',
                                  clock_note='same session nominal clock; cross-track physical sync not newly verified'))
        cases.append(page_case)
        review_manifest.append(dict(review_index=page_case['page_index'], original_page_index=c['page_index'],
            candidate_id=c['candidate_id'], dataset=c['dataset'], recording_id=rid, block_id=c['block_id'], mapping=c['mapping'],
            prediction=row['prediction'], decision_origin=row['decision_origin'], text_direction=row['text_direction'],
            q0_direction=row['q0_direction'], text_delta=row['text_delta'], q0_delta=row['q0_delta']))
    asset_hashes = {}
    for asset in source_audio:
        rid = asset['recording_id']; track = tracks[rid]
        with wave.open(str(MEETING/asset['path']), 'rb') as wf:
            for start in range(0, track['frames'], 30*16000):
                end = min(start+30*16000, track['frames'])
                if not any(a*16000 < end and b*16000 > start for a,b in audio_ranges[rid]):
                    continue
                wf.setpos(start); pcm = wf.readframes(end-start)
                assert len(pcm) == (end-start)*2
                cid = digest([rid, start, end, track['sha256']])[:24]
                target = OUT/'audio_assets'/(cid+'.js')
                text = 'MeetingAudio.register('+json.dumps(cid)+','+json.dumps(base64.b64encode(pcm).decode())+');\n'
                if not target.exists() or target.read_text() != text:
                    target.write_text(text)
                asset_hashes[str(target.relative_to(OUT))] = sha(target)
                track['chunks'].append(dict(id=cid, start_sample=start, end_sample=end,
                    path=str(target.relative_to(OUT)), pcm_sha256=hashlib.sha256(pcm).hexdigest()))
    contract = [{k:c[k] for k in ('candidate_id','original_page_index','a_side','reference','hypothesis','span','audio_sha256','context_contract_sha256','local_audio')} for c in cases]
    selection_contract = dict(method='equal', text_threshold=1, q0_threshold=.03, cases=contract)
    source_hash = digest(selection_contract)
    data = dict(schema_version='meeting-review-2.0.0', dataset_id=digest(['meeting-review-v2', source_hash]),
                source_sha256=source_hash, cases=cases, audio_tracks=list(tracks.values()))
    template = (HERE/'page.html').read_text()
    replacements = {'__DATA__':encoded(data), '__OLD_CORE__':(ORIGINAL/'core.js').read_text(),
                    '__CORE__':(HERE/'core.js').read_text(), '__AUDIO__':(HERE/'audio.js').read_text(), '__APP__':(HERE/'app.js').read_text()}
    html = re.sub('|'.join(map(re.escape,replacements)), lambda m:replacements[m[0]], template)
    assert not re.search(r'__[A-Z_]+__',html)
    (OUT/'human_annotation_v2.html').write_text(html)
    save('dataset.metadata.json',data)
    save('review_manifest.json',review_manifest)
    save('selection_protocol.json',dict(version='meeting-equal-two-stage-review-v2', built_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        method='equal', text_threshold=1, q0_threshold=.03, selected=446, predicted_correct=251, predicted_error=195,
        sources={'aishell4': {'correct':91,'error':95}, 'alimeeting': {'correct':160,'error':100}},
        rule='paired valid scores; R/R,R/NONE,NONE/R=ERROR; H/H,H/NONE,NONE/H=CORRECT; conflicts and both NONE excluded',
        prediction_visibility='Not embedded in review page; stored in separate review_manifest.json',
        local_window='Reuse character alignments on both candidate views; union with 0.4s padding, minimum 1.2s; invalid/multi-character mapping or >12s union unavailable',
        empty_candidate='Existing neighboring aligned character boundaries only; no timestamps guessed',
        audio='Original 16k mono PCM16; byte-exact chunks in local JS; create bounded WAV blobs in browser; no remote audio URLs',
        source_sha256=protected, script_sha256={n:sha(HERE/n) for n in ('build_page.py','core.js','app.js','page.html','audio.js')},
        original_short_audio_page_unchanged=True, new_model_calls=0, browser_test='PAUSED_BY_USER'))
    usable = sum(c['local_audio']['available'] for c in cases)
    readme = f'''# 两场会议 · 方法一明确判断的446处复核

打开 **human_annotation_v2.html**。保持旁边的 **audio_assets/** 文件夹原样，不需启动服务，支持离线。压缩包需先完整解压再打开页面。

沿用原120条两阶段复标布局和直接勾选选项。只纳入方法一(文本1、q0 0.03)明确给出方向的会议差异：AISHELL 186处、AliMeeting 260处，共446处。方法判正确251处、错误195处；页面不显示它们各自是哪类，也不显示候选来源、分数或模型理由。

1. 从第1条或“下一条未完成”开始，听局部音频，勾选A/B发音、定位质量和置信度，点“保存第一阶段”。
2. 查看本段完整转录，需要时展开相邻会议上下文。点起始字和结束字添加引文；每段可独立播放。完成上下文结论、依据来源、置信度与综合判断后保存第二阶段。
3. 未填全也会自动保存草稿，按钮旁会明确提示缺项。刷新恢复当前浏览器进度。任何时候都可导出部分完成JSON，文件名以idea1_meeting_equal_review_v2_446_开头。
4. **页面不会自动上传**。完成后导出JSON，再将文件路径交给助手。跨设备先导出，另一设备通过“导入本页进度JSON”恢复。原120条JSON和旧会议页JSON属于其他样本集，不在本页导入。

本页独立自动保存键idea1-meeting-equal-review-v2加dataset_id，不覆盖旧页面。首次答案、修改、实际播放区间、上下文展开、先前查看同会议内容和已看模型结果的声明会记录。多处来自同段语音，不能把后续条目当作完全未接触过上下文的独立盲测。

局部定位可用{usable}/446处，其余{446-usable}处明确提示不可用，可选择局部不可判断并播放本段完整音频辅助。定位来自既有强制对齐，是估计位置，需标注者核对是否覆盖目标。所有显示和导出位置均使用会议录音秒数；播放器进度条相对于当前播放片段。AliMeeting保留原近讲轨；相邻发言可来自另一轨，听音证据请选对应轨道。跨轨物理同步未重新测量。

音频按需从本地JS文件载入，用WAV Blob播放；不会向服务器发送答案或调用模型。完整会议音频没有作为播放器直接下载链接。浏览器测试仍按此前要求暂停；交付核验记录实际完成的静态、PCM核对和脚本逻辑测试范围。
'''
    (OUT/'README.md').write_text(readme)
    zip_path = OUT/'meeting_equal_review_v2.zip'
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in ('human_annotation_v2.html','README.md',*asset_hashes):
            z.write(OUT/name,arcname=name)
    assert all(sha(ROOT/name)==value for name,value in protected.items())
    save('build_verification.json',dict(built_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        count=len(cases), prediction_counts=dict(Counter(r['prediction'] for r in review_manifest)),
        source_counts=dict(Counter(c['dataset'] for c in cases)), local_windows_available=usable,
        unavailable_original_pages=[c['original_page_index'] for c in cases if not c['local_audio']['available']],
        no_seeded_human_answers=True, no_prediction_scores_in_page=True, original_sources_unchanged=len(protected),
        audio_chunk_count=len(asset_hashes), html_bytes=(OUT/'human_annotation_v2.html').stat().st_size,
        zip_bytes=zip_path.stat().st_size, asset_sha256=asset_hashes,
        output_sha256={n:sha(OUT/n) for n in ('human_annotation_v2.html','dataset.metadata.json','review_manifest.json',
            'selection_protocol.json','README.md','meeting_equal_review_v2.zip')},
        browser_interaction_test='PAUSED_BY_USER', new_model_calls=0, new_cost_cny=0))
    print(json.dumps(dict(cases=len(cases),local_available=usable,audio_chunks=len(asset_hashes),
        html_mb=(OUT/'human_annotation_v2.html').stat().st_size/1024**2,zip_mb=zip_path.stat().st_size/1024**2),ensure_ascii=False))


if __name__=='__main__':
    main()
