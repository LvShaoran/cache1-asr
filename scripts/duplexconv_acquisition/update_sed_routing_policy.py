"""Reapply current routing to frozen SED events without repeating inference."""
import collections
import html
import json
import os
from pathlib import Path
import sys

ROOT=Path('/data/lsr/dataflow')
sys.path.insert(0,str(ROOT/'scripts/benchmark_evaluation'))
from run_official_aishell1 import now, save
from dataflow.utils.speech.sed_routing import POLICY, route_events
from dataflow.utils.speech.benchmark import file_hash

BASE=ROOT/'evidence/capacity/duplexconv_bulk/sed_routing_validation'


def main():
    out=BASE/'policy_v2';out.mkdir(exist_ok=True)
    plan=json.loads((BASE/'plan.json').read_text())
    old=json.loads((BASE/'summary.json').read_text())
    records={r['recording_id']:r for r in plan['records']}
    rows=[]
    for r in old['results']:
        routing=route_events(r['events'],round(r['duration_seconds']*16000))
        seconds=collections.Counter()
        for t in routing['timeline']:seconds[t['route']]+=(t['end_sample']-t['start_sample'])/16000
        # Only disposition changes, never the audio sent to ASR.
        assert abs(seconds['asr']-r['route_seconds'].get('asr',0))<1e-6
        rows.append(dict(recording_id=r['recording_id'],events=r['events'],routing=routing,
                         route_seconds=dict(seconds)))
    save(out/'result.json',dict(updated_at=now(),policy=POLICY,source_summary_sha256=file_hash(BASE/'summary.json'),
        routing_code_sha256=file_hash(ROOT/'DataFlow/dataflow/utils/speech/sed_routing.py'),
        results=rows,inference_rerun=False,asr_scopes_unchanged=True))
    probe=json.loads((BASE/'short_speech_probe/result.json').read_text())
    h=html.escape
    page=['<!doctype html><meta charset="utf-8"><title>SED路由v2与短讲话诊断</title>',
          '<style>body{max-width:1100px;margin:30px auto;font:16px/1.7 system-ui}pre{white-space:pre-wrap}audio{width:100%}</style>',
          '<h1>SED路由v2：歌唱/哼唱直接跳过</h1>',
          '<p>非讲话及歌唱候选统一跳过ASR和语音子集评分，保留事件标签。讲话保护优先，未知仍保留ASR。复用原20条SED证据，未重跑ASR，保留范围不变。原版结果仍保留。</p>',
          '<p><a href="result.json">v2路由结果</a> · <a href="../review.html">原版检测记录</a></p>',
          '<h2>“好”的短讲话漏检</h2><p>Edu--000002_ch01_u0002：用户清晰听到“好”。原阈值0.3只有背景噪声，但路由保留了整段2.112秒。诊断阈值0.1检出0.68–1.44秒女性讲话（区间平均分0.213864）、人声（0.192958）。这是阈值下的讲话证据，不是完全没有响应。分数不是正确概率；尚未改全局阈值，也未验证短时长是否为低分的具体成因。</p>',
          '<p><a href="../short_speech_probe/result.json">三档阈值原始输出</a></p>']
    for r in rows:
        sid=r['recording_id'];audio=records[sid]['normalized_audio_path']
        page.extend([f'<details id="{h(sid)}"><summary>{h(sid)}：保留{r["route_seconds"].get("asr",0):.3f}秒，跳过{r["route_seconds"].get("skip_non_speech",0):.3f}秒</summary>',
            f'<audio controls preload="none" src="{h(os.path.relpath(audio,out))}"></audio>',
            '<pre>'+h(json.dumps(r,ensure_ascii=False,indent=2))+'</pre></details>'])
    (out/'review.html').write_text('\n'.join(page))
    original=BASE/'review.html';text=original.read_text();start='<!-- current-routing-policy -->';end='<!-- /current-routing-policy -->'
    note=start+'<p style="background:#fff1c7;padding:16px"><b>当前规则已更新：</b>歌唱/哼唱不再待核，直接跳过ASR与对应评分；下面保留v1原始记录。<a href="policy_v2/review.html">查看v2路由及“好”的阈值诊断</a>。</p>'+end
    if start in text:text=text[:text.index(start)]+note+text[text.index(end)+len(end):]
    else:text=text.replace('</h1>','</h1>'+note,1)
    original.write_text(text)
    print('20 cached event sets rerouted; ASR scopes unchanged; review updated')


if __name__=='__main__':main()
