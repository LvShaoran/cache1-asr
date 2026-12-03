"""SED-only diagnostic for the exact user-selected laughter clip."""
import hashlib
import html
import json
import os
from pathlib import Path
import requests
import wave

ROOT = Path('/data/lsr/dataflow')
BASE = ROOT/'evidence/capacity/duplexconv_bulk'
SID = 'Edu--000173_ch00_u0004'
OUT = BASE/'sed_probes'/SID
LAUGHTER = {'Laughter','Baby laughter','Belly laugh','Chuckle, chortle','Giggle','Snicker'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    source=BASE/'samples/Edu--000173/transcripts.jsonl'
    row=next(r for r in map(json.loads,source.read_text().splitlines()) if r['recording_id']==SID)
    assert row['channel_index']==0 and row['start_seconds']==44.768 and row['end_seconds']==50.336
    audio=Path(row['normalized_audio_path'])
    with wave.open(str(audio)) as w:
        duration=w.getnframes()/w.getframerate()
        assert w.getnchannels()==1 and w.getframerate()==16000 and abs(duration-5.568)<1e-6
    OUT.mkdir(parents=True,exist_ok=True)
    plan=dict(recording_id=SID,audio_path=str(audio),source_start_seconds=row['start_seconds'],
              duration_seconds=duration,thresholds=[.3,.1,.05],min_duration_seconds=0,merge_gap_seconds=0,
              protected={str(p):sha(p) for p in [audio,source,Path(__file__),Path('/data/lsr/atst-sed-service/server.py')]},
              asr_rerun=False,reference_used_for_detection=False)
    if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())==plan
    else:save(OUT/'plan.json',plan)
    session=requests.Session();session.trust_env=False
    results=[]
    try:
        for threshold in plan['thresholds']:
            dest=OUT/f'raw_{threshold}.json'
            if dest.exists():raw=json.loads(dest.read_text())
            else:
                with audio.open('rb') as stream:
                    response=session.post('http://127.0.0.1:8015/v1/audio/events',
                        files={'file':(audio.name,stream,'audio/wav')},
                        data=dict(threshold=threshold,min_duration_seconds=0,merge_gap_seconds=0),timeout=120)
                response.raise_for_status();raw=response.json();save(dest,raw)
            assert abs(raw['duration_seconds']-duration)<1e-6
            results.append(dict(threshold=threshold,events=raw['events'],
                                laughter_events=[e for e in raw['events'] if e['label'] in LAUGHTER]))
    finally:session.close()
    assert all(sha(Path(p))==s for p,s in plan['protected'].items())
    save(OUT/'result.json',dict(**plan,results=results,original_results_unchanged=True))
    h=html.escape;url=h(os.path.relpath(audio,OUT))
    page=['<!doctype html><meta charset="utf-8"><title>笑声SED诊断</title>',
          '<style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}td,th{padding:8px;border:1px solid #ccc}audio{width:100%}pre{white-space:pre-wrap}</style>',
          f'<h1>{SID}：笑声检测</h1>',
          '<p>声道0，原录音44.768–50.336秒；复用原ASR输入5.568秒，未混音、未重切、未重跑ASR或评分。</p>',
          f'<audio controls preload="none" src="{url}"></audio>',
          '<p>0.3为当前SED输出阈值；0.1/0.05仅诊断，不修改生产阈值。所有类别均检测；标签可重叠，事件平均分不是正确概率。</p>',
          '<p><a href="result.json">全部结果</a> · <a href="plan.json">输入与参数</a></p>']
    for r in results:
        page.append(f'<h2>阈值{r["threshold"]}：笑声事件{len(r["laughter_events"])}个</h2><table><tr><th>标签</th><th>片段内秒</th><th>原录音秒</th><th>平均分</th></tr>')
        for e in r['laughter_events']:
            a,b=e['start_seconds'],e['end_seconds']
            page.append(f'<tr><td>{h(e["label"])}</td><td>{a:.3f}–{b:.3f}</td><td>{44.768+a:.3f}–{44.768+b:.3f}</td><td>{e["confidence"]:.4f}</td></tr>')
        page.append('</table><details><summary>所有声音事件</summary><pre>'+h(json.dumps(r['events'],ensure_ascii=False,indent=2))+'</pre></details>')
    (OUT/'review.html').write_text('\n'.join(page))
    for r in results:print(json.dumps(r,ensure_ascii=False))


if __name__=='__main__':main()
