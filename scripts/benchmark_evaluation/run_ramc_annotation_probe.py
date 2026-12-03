"""Run the existing pipeline with SED and diarization on a frozen RAMC clip."""
from pathlib import Path
import argparse
import re
import collections
import html
import json
import os

from run_official_aishell1 import ROOT, now, save, freeze
from dataflow.utils.speech.benchmark import file_hash, digest
from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechBenchmarkPipeline
from dataflow.serving.qwen_asr_serving import QwenASRServing
from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
from dataflow.serving.atst_sed_serving import ATSTSEDServing
from dataflow.serving.pyannote_diarization_serving import PyannoteDiarizationServing

BASE = ROOT / 'evidence/capacity/dialogue_pause_validation'


def run(sample_id):
    import requests
    import soundfile as sf
    match = re.fullmatch(r'(CTS-CN-F2F-2019-11-15-(\d+))_line(\d+)', sample_id)
    if not match:
        raise ValueError('Expected a RAMC sample ID')
    session_id, number, line = match.groups()
    OUT = BASE / f'cases/ramc_{number}_line{line}_sed_diarization'
    old_path = ROOT / 'evidence/capacity/remaining_processing/rows/magicdata_ramc' / (sample_id + '.json')
    old = json.loads(old_path.read_text())
    source_dir = BASE / 'recordings' / ('magicdata_ramc__' + session_id)
    source_path = next((source_dir / 'recordings').glob('*.json'))
    source = json.loads(source_path.read_text())
    covering = [x for x in source['segments'] if x['start_sample'] < old['end_sample'] and x['end_sample'] > old['start_sample']]
    if len(covering) != 1 or covering[0]['start_sample'] > old['start_sample'] or covering[0]['end_sample'] < old['end_sample']:
        raise ValueError('This probe requires one new segment containing the entire old interval')
    segment = covering[0]
    block = next(x for x in source['blocks'] if x['segment_ids'] == [segment['id']])
    source_manifest = json.loads((source_dir / 'manifest.json').read_text())
    audio = Path(segment['audio_path'])
    offset = segment['start_sample'] / 16000
    focus = [old['start_sample']/16000-offset, old['end_sample']/16000-offset]
    OUT.mkdir(parents=True, exist_ok=True)
    protected = {str(p): file_hash(p) for p in [source_path, source_dir / 'manifest.json', old_path, audio, Path(__file__)]}
    model_files = {}
    for root in [Path('/data/lsr/models/atst-f'), Path('/data/lsr/models/speaker-diarization-community-1')]:
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.suffix in {'.pt', '.bin', '.safetensors', '.yaml', '.json'}:
                model_files[str(p)] = file_hash(p)
    for p in [Path('/data/lsr/atst-sed-service/server.py'), Path('/data/lsr/pyannote-service/server.py'),
              Path('/data/lsr/local_services/sed.json'), Path('/data/lsr/local_services/diarization.json')]:
        model_files[str(p)] = file_hash(p)
    plan = dict(source=str(source_path), source_segment=segment['id'], protected=protected, model_files=model_files,
                audio=str(audio), original_offset_seconds=offset, focus_relative_seconds=focus,
                scope='Fixed previously generated clip. No extra segmentation; provided_segments retains its boundary.',
                settings=dict(sed_threshold=.5,sed_min_duration_seconds=0,sed_merge_gap_seconds=0,
                              diarization_speaker_count='automatic; no reference speaker count supplied'),
                annotation_use='diagnostics only; no source separation or forced speaker boundary cuts')
    freeze(OUT / 'plan.json', plan)
    row = dict(dataset='magicdata_ramc_overlap_probe', recording_id=number + '_' + segment['id'], language='zh',
               split='development', strategy='provided_segments', audio_path=str(audio), text=block['text'])
    content = json.dumps(row, ensure_ascii=False) + '\n'
    inp = OUT / 'input.jsonl'
    if inp.exists() and inp.read_text() != content:
        raise ValueError('Frozen input changed')
    inp.write_text(content)
    with requests.Session() as session:
        session.trust_env = False
        health = {}
        for name, port in [('sed',8015),('diarization',8030),('asr',8002),('aligner',8010)]:
            endpoint = '/v1/models' if name == 'asr' else '/health'
            response = session.get(f'http://127.0.0.1:{port}{endpoint}', timeout=15)
            response.raise_for_status()
            health[name] = response.json()
        save(OUT / 'health.json', health)
    model = '/data/lsr/models/Qwen3-ASR-1.7B'
    asr = QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions', model, language='zh')
    retry = QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions', model, language='zh', repetition_penalty=1.1)
    aligner = QwenForcedAlignerServing('http://127.0.0.1:8010/v1/align')
    sed = ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events')
    diar = PyannoteDiarizationServing('http://127.0.0.1:8030/v1/audio/diarize')
    for obj in [asr,retry,aligner,sed,diar]:
        obj.session.trust_env = False
    # Preserve raw service output as well as the operators' validated annotations.
    def capture(name):
        def hook(response, *args, **kwargs):
            if response.ok:
                save(OUT / 'raw' / (name + ('_labels' if response.request.method == 'GET' else '') + '.json'), response.json())
            return response
        return hook
    sed.session.hooks['response'] = [capture('sed')]
    diar.session.hooks['response'] = [capture('diarization')]
    try:
        SpeechBenchmarkPipeline(asr, aligner, str(inp), str(OUT / 'pipeline'),
            source_manifest['config']['asr']['revision'], source_manifest['config']['aligner']['revision'],
            retry_serving=retry, sed_serving=sed, sed_revision=digest(model_files),
            diarization_serving=diar, diarization_revision=digest(model_files), enable_sed=False).forward()
    finally:
        for obj in [asr,retry,aligner,sed,diar]:
            obj.cleanup()
    result_path = next((OUT / 'pipeline/recordings').glob('*.json'))
    result = json.loads(result_path.read_text())
    assert len(result['segments']) == 1
    assert result['segments'][0]['end_sample'] == segment['end_sample'] - segment['start_sample']
    old_pcm,sr = sf.read(audio,dtype='int16')
    new_pcm,sr2 = sf.read(result['normalized_audio']['path'],dtype='int16')
    assert sr == sr2 == 16000 and old_pcm.tobytes() == new_pcm.tobytes()
    assert all(file_hash(p) == value for p,value in protected.items())
    annotations = result['annotations']
    assert all(annotations[k]['status']=='valid' for k in ['sed','diarization'])
    speakers = annotations['diarization']['items']
    events = annotations['sed']['items']
    cuts = sorted({t for x in speakers for t in [x['start_seconds'],x['end_seconds']]})
    overlaps = []
    for a,b in zip(cuts,cuts[1:]):
        active = sorted({x['speaker_id'] for x in speakers if x['start_seconds'] < b and x['end_seconds'] > a})
        if len(active)>1:
            if overlaps and overlaps[-1]['end_seconds']==a and overlaps[-1]['speakers']==active:
                overlaps[-1]['end_seconds']=b
            else:
                overlaps.append(dict(start_seconds=a,end_seconds=b,speakers=active))
    def global_times(items):
        return [dict(x,original_start_seconds=offset+x['start_seconds'],
                     original_end_seconds=offset+x['end_seconds']) for x in items]
    focus_overlap = sum(max(0,min(x['end_seconds'],focus[1])-max(x['start_seconds'],focus[0])) for x in overlaps)
    report = dict(status='complete',updated_at=now(),sample_id=sample_id,source_reference=old['reference_original'],legacy_short_transcript=old['transcript'],source_offset_seconds=offset,duration_seconds=len(old_pcm)/sr,
                  focus_relative_seconds=focus,sed_events=global_times(events),speaker_segments=global_times(speakers),
                  predicted_overlap_intervals=global_times(overlaps),focus_overlap_seconds=focus_overlap,
                  sed_label_counts=dict(collections.Counter(x['label'] for x in events)),
                  predicted_speakers=sorted({x['speaker_id'] for x in speakers}),
                  transcript=result['segments'][0]['transcript'],old_transcript=segment['transcript'],
                  asr_same_as_previous=result['segments'][0]['transcript']==segment['transcript'],
                  retry_triggered=result['segments'][0]['retry_triggered'],same_audio_pcm_verified=True,
                  note='Anonymous IDs are local to this clip; SED scores are not calibrated accuracy probabilities. Speaker interval intersection is a model prediction, not human ground truth.')
    save(OUT / 'result.json', report)
    h=html.escape
    url=os.path.relpath(audio,OUT)
    page=['<!doctype html><meta charset="utf-8"><title>RAMC SED与说话人标注</title>',
          '<style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}audio{width:100%}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:7px}pre{white-space:pre-wrap}</style>',
          '<h1>'+h(sample_id)+'：SED与说话人标注</h1>',
          f'<p>整场{offset:.3f}–{segment["end_sample"]/16000:.3f}秒，固定{len(old_pcm)/sr:.3f}秒切片；重点位置{old["start_seconds"]:.3f}–{old["end_seconds"]:.3f}秒，即片段内{focus[0]:.3f}–{focus[1]:.3f}秒。使用现有pipeline全部步骤，新增ATST-F SED与pyannote community-1标注。SED阈值0.5、检测全部类别；说话人数自动估计。匿名编号不与官方ID直接等同。</p>',
          '<p>原短句参考：'+h(old['reference_original'])+'；旧短句转写：'+h(old['transcript'])+'</p>',
          f'<audio controls preload="none" src="{h(url)}"></audio>',
          '<p><a href="result.json">结果JSON</a> · <a href="raw/sed.json">SED原始输出</a> · <a href="raw/diarization.json">说话人原始输出</a> · <a href="pipeline/review.html">pipeline转写与计分</a></p>']
    for title,items,key in [('SED事件',report['sed_events'],'label'),('说话人区间',report['speaker_segments'],'speaker_id'),('预测重叠区间',report['predicted_overlap_intervals'],'speakers')]:
        page.append('<h2>'+title+'</h2><table><tr><th>类别/说话人</th><th>片段内时间</th><th>整场时间</th><th>SED分数</th><th>试听</th></tr>')
        for x in items:
            a,b=x['start_seconds'],x['end_seconds']
            score=f"{x['confidence']:.4f}" if 'confidence' in x else '—'
            page.append(f'<tr><td>{h(str(x[key]))}</td><td>{a:.3f}–{b:.3f}</td><td>{x["original_start_seconds"]:.3f}–{x["original_end_seconds"]:.3f}</td><td>{score}</td><td><audio controls preload="none" src="{h(url)}#t={a},{b}"></audio></td></tr>')
        page.append('</table>' if items else '</table><p>没有检出区间；不能据此确认实际不存在。</p>')
    page.extend([f'<p>预测重叠与原短片段相交：{focus_overlap:.3f}秒。</p>',
                 '<h2>本次转写</h2><pre>'+h(report['transcript'])+'</pre>',
                 '<p>SED和说话人标注用于诊断，不改变此处切分，也不提取单个人声。不能仅凭新增标注期待漏句自动恢复。</p>'])
    (OUT/'review.html').write_text('\n'.join(page))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-id',required=True)
    run(parser.parse_args().sample_id)
