"""SED diagnostic on the exact high-CER DuplexConv clip; no ASR rerun."""
import sys
from pathlib import Path
import json
import html
import os
import collections

ROOT = Path('/data/lsr/dataflow')
sys.path.insert(0, str(ROOT / 'scripts/benchmark_evaluation'))
from run_official_aishell1 import now, save, freeze
from dataflow.utils.speech.benchmark import file_hash
from dataflow.utils.speech.stage_support import FrameStorage
from dataflow.operators.core_speech import SoundEventDetectionGenerator
from dataflow.serving.atst_sed_serving import ATSTSEDServing

BASE = ROOT / 'evidence/capacity/duplexconv_bulk'
SID = 'none_Edu--002835_ch02_u0004'
OUT = BASE / 'sed_probes' / SID


def main():
    import soundfile as sf
    selection = json.loads((BASE / 'high_cer_review/selection.json').read_text())
    row = next(x for x in selection['top_clips'] if x['recording_id'] == SID)
    audio = Path(row['normalized_audio_path'])
    info = sf.info(audio)
    assert info.channels == 1 and info.samplerate == 16000
    duration = info.frames / info.samplerate
    assert abs(duration - row['source_duration_seconds']) < 1e-6
    protected = {str(p): file_hash(p) for p in [audio, Path(row['detailed_result']), BASE/'summary.json', Path(__file__)]}
    freeze(OUT/'plan.json', dict(recording_id=SID, audio=str(audio), protected=protected,
          source_offset_seconds=row['start_seconds'], duration_seconds=duration,
          settings=dict(threshold=.5, labels=None, min_duration_seconds=0, merge_gap_seconds=0),
          user_observation='用户试听反馈：音乐，人声断断续续跟着哼唱。用户反馈单列，不作为模型检测结果。',
          asr_rerun=False))
    client = ATSTSEDServing('http://127.0.0.1:8015/v1/audio/events')
    client.session.trust_env = False
    def capture(response, *args, **kwargs):
        if response.ok:
            save(OUT/('labels.json' if response.request.method=='GET' else 'raw_sed.json'),response.json())
        return response
    try:
        health = client.session.get('http://127.0.0.1:8015/health', timeout=15)
        health.raise_for_status()
        save(OUT/'health.json', health.json())
        client.session.hooks['response'] = [capture]
        if (OUT/'result.json').exists():
            result = json.loads((OUT/'result.json').read_text())
        else:
            storage = FrameStorage([dict(audio_path=str(audio))])
            SoundEventDetectionGenerator(client).run(storage,audio_key='audio_path',output_key='events')
            events = storage.frame.iloc[0]['events']
            assert events is not None
            raw=json.loads((OUT/'raw_sed.json').read_text())
            assert events==raw['events'] and abs(raw['duration_seconds']-duration)<.05
            labels=client.get_labels()
            spans=collections.defaultdict(list)
            for e in events:spans[e['label']].append((e['start_seconds'],e['end_seconds']))
            stats={}
            for label, ranges in spans.items():
                merged=[]
                for a,b in sorted(ranges):
                    if merged and a<=merged[-1][1]:merged[-1][1]=max(b,merged[-1][1])
                    else:merged.append([a,b])
                seconds=sum(b-a for a,b in merged)
                stats[label]=dict(events=len(ranges),seconds=seconds,coverage=seconds/duration)
            result=dict(status='complete',updated_at=now(),recording_id=SID,audio_sha256=file_hash(audio),
                        duration_seconds=duration,source_offset_seconds=row['start_seconds'],threshold=.5,
                        events=[dict(e,original_start_seconds=row['start_seconds']+e['start_seconds'],
                                     original_end_seconds=row['start_seconds']+e['end_seconds']) for e in events],
                        label_summary=stats,
                        available_related_labels=[x for x in labels if any(k in x.lower() for k in ['music','sing','hum','speech'])],
                        asr_rerun=False)
            save(OUT/'result.json',result)
    finally:
        client.cleanup()
    assert all(file_hash(p)==v for p,v in protected.items())
    h=html.escape
    url=os.path.relpath(audio,OUT)
    page=['<!doctype html><meta charset="utf-8"><title>DuplexConv 音乐片段SED</title>',
          '<style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}audio{width:100%}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px}pre{white-space:pre-wrap}</style>',
          '<h1>'+SID+'：SED声音事件检测</h1>',
          '<p>用户试听反馈：音乐，人声断断续续跟着哼唱。以下另列模型结果。原ASR输入27.904秒，声道索引2，整条样本时间42.384–70.288秒；未混音、未重切、未重跑ASR。ATST-F默认阈值0.5，全部类别，未过滤短事件、未合并间隙。</p>',
          f'<audio controls preload="none" src="{h(url)}"></audio>',
          '<p>原参考：嗯；原最终转写为长重复的Money…，原分数与输出保留。</p>',
          '<p><a href="result.json">处理结果</a> · <a href="raw_sed.json">原始SED输出</a> · <a href="labels.json">模型类别</a></p>',
          '<h2>检测类别汇总</h2><table><tr><th>模型类别</th><th>段数</th><th>时间并集</th><th>占片段时长</th></tr>']
    for label, v in result['label_summary'].items():
        page.append(f'<tr><td>{h(label)}</td><td>{v["events"]}</td><td>{v["seconds"]:.3f}秒</td><td>{v["coverage"]:.2%}</td></tr>')
    page.append('</table><p>不同类别可同时发生，覆盖率不可相加。分数是模型事件区间平均帧分数，不是正确概率；未检出不证明不存在。Speech不等于清晰可转写的语言，也不能确定人声属于现场说话者还是音乐录音。</p><h2>逐事件时间与试听</h2><table><tr><th>类别</th><th>片段内秒</th><th>原样本秒</th><th>分数</th><th>试听</th></tr>')
    for e in result['events']:
        a,b=e['start_seconds'],e['end_seconds']
        page.append(f'<tr><td>{h(e["label"])}</td><td>{a:.3f}–{b:.3f}</td><td>{e["original_start_seconds"]:.3f}–{e["original_end_seconds"]:.3f}</td><td>{e["confidence"]:.4f}</td><td><audio controls preload="none" src="{h(url)}#t={a},{b}"></audio></td></tr>')
    page.append('</table>')
    (OUT/'review.html').write_text('\n'.join(page))
    save(OUT/'verification.json',dict(status='passed',audio_and_existing_results_unchanged=True,
         raw_and_operator_events_match=True,duration_verified=True))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
