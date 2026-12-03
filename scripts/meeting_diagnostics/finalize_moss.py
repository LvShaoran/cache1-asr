"""Validate and publish the completed three-way first-meeting comparison."""
import collections
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import sys

from moss_experiment import ROOT,OUT
from resegment import RID,BASE,sf,np,sha,save,now


def main():
    summary=json.loads((OUT/'three_way_summary.json').read_text())
    blocks=[json.loads(x) for x in (OUT/'three_way_comparison.jsonl').read_text().splitlines()]
    pair=json.loads((OUT/'summary.json').read_text())
    rows=[json.loads(p.read_text()) for p in (OUT/'rows').glob('*.json')]
    ann=json.loads((OUT/'annotations.json').read_text())
    for stage in ['baseline','rules']:
        for name in ['official','pyannote','moss']:
            for metric in ['cer','wer']:
                for field in ['errors','reference_units']:
                    assert sum(b['scores'][stage][name][metric][field] for b in blocks)==summary['metrics'][stage][name][metric][field]
        for metric in ['cer','wer']:
            assert len({summary['metrics'][stage][name][metric]['reference_units'] for name in ['official','pyannote','moss']})==1
    with sf.SoundFile(ann['normalized_audio_path']) as source:
        for r in rows:
            source.seek(r['start_sample']);expected=source.read(r['end_sample']-r['start_sample'],dtype='int16')
            actual,sr=sf.read(r['audio_path'],dtype='int16');assert sr==16000 and np.array_equal(expected,actual)
    for speaker in {r['predicted_speaker'] for r in rows}:
        track=sorted([r for r in rows if r['predicted_speaker']==speaker],key=lambda r:r['start_sample'])
        assert all(a['end_sample']<=b['start_sample'] for a,b in zip(track,track[1:]))
    oldhashes=json.loads((OUT/'previous_experiment_hashes.json').read_text())
    assert all(sha(p)==h for p,h in oldhashes.items())
    sys.path.insert(0,str(ROOT/'scripts/candidate_processing'))
    from remaining_inputs import textgrid
    parsed=list(textgrid(OUT/'predicted_asr.TextGrid'))
    assert sum(bool(r['reference_original']) for r in parsed)==sum(bool(r['transcript']) for r in rows)
    H=html.escape
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>AISHELL-4 MOSS 三方对照</title>',
          '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;line-height:1.6}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}details{border:1px solid #ccc;padding:12px;margin:12px 0}</style>',
          '<h1>AISHELL-4 第一场 MOSS 三方对照</h1><p>三种方案均按同一说话人共同时间块与完整参考计分，同一 Qwen ASR。MOSS 自带文字仅保留证据，不用于替代评分转写。身份映射仅用时间交集；不同系统的未映射说话人另轨计入插入错误。</p>',
          '<p><a href="review.html">MOSS 新片段试听与双边对照（不同分块口径）</a> · <a href="predicted_asr.TextGrid">预测 TextGrid</a> · <a href="moss_raw.txt">MOSS 原生输出</a></p>',
          '<table><tr><th>当前规则</th><th>CER</th><th>WER</th></tr>']
    table='| 三方共同时间块、当前规则 | CER（错误/参考字符） | WER（错误/参考词） |\n|---|---:|---:|\n'
    for name,label in [('official','官方 TextGrid 切片＋Qwen ASR'),('pyannote','pyannote＋按人切片＋Qwen ASR'),('moss','MOSS＋按人切片＋Qwen ASR')]:
        v=summary['metrics']['rules'][name]
        cells=[f"{v[m]['rate']:.4%}（{v[m]['errors']}/{v[m]['reference_units']}）" for m in ['cer','wer']]
        table+='| '+label+' | '+' | '.join(cells)+' |\n'
        page.append('<tr><td>'+label+'</td>'+''.join('<td>'+x+'</td>' for x in cells)+'</tr>')
    page.append('</table><p>下列按 MOSS 相对 pyannote 增加的字符错误数降序排列。</p>')
    for b in sorted(blocks,key=lambda b:b['scores']['rules']['moss']['cer']['errors']-b['scores']['rules']['pyannote']['cer']['errors'],reverse=True):
        delta=b['scores']['rules']['moss']['cer']['errors']-b['scores']['rules']['pyannote']['cer']['errors']
        url=os.path.relpath(ann['normalized_audio_path'],OUT)+f"#t={b['start_seconds']},{b['end_seconds']}"
        page.append(f"<details><summary>块 {b['block_id']} / {H(b['speaker'])} / {b['start_seconds']:.2f}–{b['end_seconds']:.2f}s / 字符错误变化 {delta:+d}</summary><audio controls preload='none' src='{H(url,quote=True)}'></audio><table><tr><th>完整参考</th><td>{H(b['reference'])}</td></tr>")
        for name,label in [('official','官方切片转写'),('pyannote','pyannote 切片转写'),('moss','MOSS 切片转写')]:
            page.append(f"<tr><th>{label}</th><td>{H(b['hypotheses'][name])}</td></tr>")
        page.append('</table></details>')
    page.append('</html>');(OUT/'three_way_review.html').write_text('\n'.join(page))
    class Check(HTMLParser):
        def handle_starttag(self,tag,attrs):
            if tag=='audio':assert (OUT/dict(attrs)['src'].split('#')[0]).resolve().is_file()
    for name in ['review.html','three_way_review.html']:Check().feed((OUT/name).read_text())
    native=json.loads((OUT/'moss_raw.json').read_text());segs=json.loads((OUT/'moss_parsed.json').read_text())
    v=json.loads((OUT/'validation.json').read_text());v.update(unit_tests_moss=4,all_new_pcm_rechecked=True,
        independent_three_way_sums_verified=True,previous_experiment_files_unchanged=len(oldhashes),
        textgrid_and_audio_links_valid=True,moss_generated_tokens=native['generated_tokens'],
        moss_native_speaker_count=len({s['speaker'] for s in segs}),moss_native_segments=len(segs),
        moss_max_end_seconds=max(s['end'] for s in segs))
    save(OUT/'validation.json',v)
    example=[{k:r[k] for k in ['start_seconds','end_seconds','transcript','predicted_speaker']} for r in rows
             if r['diagnostic_source_speaker']=='002-F' and r['start_seconds']<966<r['end_seconds']]
    save(OUT/'focus_example.json',example)
    detail=f'''\n本次完成：MOSS 整场原生输出 {len(segs)} 段、{v['moss_native_speaker_count']} 个预测说话人；依同一规则生成 {len(rows)} 个切片，均使用原 Qwen ASR，三方共同时间块 {len(blocks)} 个。\n\n'''+table+f'''
本表为三方同参考同分母计分，不能直接与上一轮双边分块数字混比。官方 355 条参考均保留一次，pyannote 361 条及 MOSS {len(rows)} 条新输出均纳入各自轨；没有按文本优化身份映射。MOSS 模型自身联合生成转写和时间轴，并非纯声学 diarization 对照。

MOSS 切片参考对齐状态：`{json.dumps(pair['alignment_reference_status'],ensure_ascii=False)}`；ASR 对齐状态：`{json.dumps(pair['alignment_asr_status'],ensure_ascii=False)}`；空 ASR {pair['empty_asr']} 条。短于1秒 {pair['short_segments_under_1s']} 条。原生 token 数 {native['generated_tokens']}，未达到32768上限；严格解析覆盖全部原生输出，异常不静默跳过。既有人审、原记录与 pyannote 试验 {len(oldhashes)} 份文件哈希未变，PCM、三方统计、TextGrid/试听链接已独立核验；4项接入测试通过。

[三方同口径试听对照](../evidence/capacity/aishell4_moss/three_way_review.html) · [MOSS 切片试听](../evidence/capacity/aishell4_moss/review.html) · [预测 TextGrid](../evidence/capacity/aishell4_moss/predicted_asr.TextGrid) · [MOSS 原始输出](../evidence/capacity/aishell4_moss/moss_raw.txt) · [验证](../evidence/capacity/aishell4_moss/validation.json)。仅第一场，未处理其他会议或修改阈值，不新增合格小时。
'''
    path=ROOT/'data_registry/CAPACITY.md';text=path.read_text();marker='<!-- /aishell4-moss -->';text=text.replace(marker,detail+'\n'+marker,1);path.write_text(text)
    context=ROOT/'RECOVERED_CONTEXT.md';text=context.read_text();first,rest=text.split('\n',1)
    block=f'''\n<!-- aishell4-moss-current -->
**AISHELL-4 首场 MOSS 试验完成（{now()}）**：用户授权用 MOSS 按上一轮每人连续发言逻辑试同一会话。原生模型 `/data/lsr/models/MOSS-Transcribe-Diarize` 用现有 moss 环境、GPU1、整场单请求、greedy、32768 token上限推理，随后进程退出释放显存；没有重启既有服务。MOSS 的文字只留证据，时间轴送入同一个 speaker_turns 切分函数，Qwen ASR/Aligner 与规则不变。0.3s合并/0.15s上下文/25s上限，允许跨人重叠，不因别人插话截断当前人。共{len(rows)}新片段；pyannote361片段与全部355原参考在{len(blocks)}个三方共同块重新计分。最新权威比较在 `evidence/capacity/aishell4_moss/three_way_summary.json`，不同历史分块分数不混比。

{table}
固定输出 `evidence/capacity/aishell4_moss/`，包含 three_way_review.html、review.html、predicted_asr.TextGrid、moss_raw.json/txt、模型权重/协议哈希和完整验证。接入脚本 moss_infer.py/moss_experiment.py/launch_moss.py；原 speaker_turns.py 未改。CAPACITY 已更新；测试、全部 PCM、三方分母和累计数、旧试验哈希、TextGrid/音频链接通过。仅第一场，其他会议未运行；语义差异归因仍暂缓。
<!-- /aishell4-moss-current -->\n'''
    context.write_text(first+'\n'+block+'\n'+rest)
    print(json.dumps({'metrics':summary['metrics']['rules'],'native_segments':len(segs),'speakers':v['moss_native_speaker_count'],'new_segments':len(rows),'focus_example':example},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
