"""Audit and export the single-stream reliable-pause experiment."""
import collections
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import sys

from pause_segmentation import OUT,ROOT,LEGACY,r


def main():
    summary=json.loads((OUT/'summary.json').read_text());assert summary['status']=='complete'
    blocks=[json.loads(x) for x in (OUT/'comparison.jsonl').read_text().splitlines()]
    new=sorted([json.loads(p.read_text()) for p in (OUT/'rows').glob('*.json')],key=lambda x:x['start_sample'])
    old=[json.loads(p.read_text()) for p in (r.BASE/'rows/aishell4').glob(r.RID+'*.json')]
    legacy=[json.loads(p.read_text()) for p in (LEGACY/'rows').glob('*.json')]
    for name,xs in [('official',old),('legacy348',legacy),('pause',new)]:
        assert collections.Counter(i for b in blocks for i in b['member_ids'][name])==collections.Counter(x['sample_id'] if name=='official' else x['segment_id'] for x in xs)
    for stage in ['baseline','rules']:
        for name in ['official','legacy348','pause']:
            for metric in ['cer','wer']:
                for field in ['errors','reference_units']:
                    assert sum(b['scores'][stage][name][metric][field] for b in blocks)==summary['metrics']['all'][stage][name][metric][field]
        for metric in ['cer','wer']:assert len({v[metric]['reference_units'] for v in summary['metrics']['all'][stage].values()})==1
    rec=json.loads((r.BASE/'recordings/aishell4'/f'{r.RID}.json').read_text())
    assert new[0]['start_sample']==0 and new[-1]['end_sample']==rec['frames']
    assert all(a['end_sample']==b['start_sample'] for a,b in zip(new,new[1:]))
    with r.sf.SoundFile(rec['normalized_audio_path']) as source:
        for x in new:
            source.seek(x['start_sample']);expected=source.read(x['end_sample']-x['start_sample'],dtype='int16')
            actual,sr=r.sf.read(x['audio_path'],dtype='int16');assert sr==16000 and r.np.array_equal(expected,actual)
    hashes=json.loads((OUT/'legacy_hashes.json').read_text());assert all(r.sha(p)==h for p,h in hashes.items())
    focus=[x for x in new if x['start_seconds']<965.972875<x['end_seconds']]
    assert len(focus)==1
    r.save(OUT/'focus_example.json',{k:focus[0][k] for k in ['segment_id','start_seconds','end_seconds','transcript','start_reasons']})
    H=html.escape
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>AISHELL-4 可靠停顿切分对照</title>',
          '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;line-height:1.6}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}details{border:1px solid #ccc;padding:12px;margin:12px 0}</style>',
          '<h1>AISHELL-4 可靠停顿切分对照</h1>',
          f"<p>355条官方参考全部保留，旧348段与新{len(new)}段用{len(blocks)}个共同时间块比较，三列分母相同。仅比较本表，不与历史71块或按说话人评测混比。</p>",
          '<p>单流混合音频计分，不考核说话人归属；共同块可能较长，无法据此判断每个非重叠短句的变化。说话人、重叠、SED只标记，不触发切分。</p>',
          '<table><tr><th>当前规则</th><th>CER</th><th>WER</th></tr>']
    for name,label in [('official','官方切片'),('legacy348','此前348段方案'),('pause','可靠停顿新方案')]:
        v=summary['metrics']['all']['rules'][name]
        page.append(f"<tr><td>{label}</td><td>{v['cer']['rate']:.4%}（{v['cer']['errors']}/{v['cer']['reference_units']}）</td><td>{v['wer']['rate']:.4%}（{v['wer']['errors']}/{v['wer']['reference_units']}）</td></tr>")
    page.append('</table><h2>此前“请点儿外教”所在新片段</h2>')
    focus_audio=os.path.relpath(focus[0]['audio_path'],OUT)
    page.append(f"<audio controls preload='none' src='{H(focus_audio,quote=True)}'></audio><p>{H(focus[0]['transcript'])}</p>")
    by_id={x['segment_id']:x for x in new}
    for b in sorted(blocks,key=lambda b:b['scores']['rules']['pause']['cer']['errors']-b['scores']['rules']['legacy348']['cer']['errors'],reverse=True):
        source=os.path.relpath(rec['normalized_audio_path'],OUT)+f"#t={b['start_seconds']},{b['end_seconds']}"
        page.append(f"<details><summary>块{b['block_id']} {b['start_seconds']:.2f}–{b['end_seconds']:.2f}s</summary><audio controls preload='none' src='{H(source,quote=True)}'></audio><table><tr><th>参考</th><td>{H(b['reference'])}</td></tr>")
        for name,label in [('official','官方切片转写'),('legacy348','此前348段转写'),('pause','新方案转写')]:
            page.append(f"<tr><th>{label}</th><td>{H(b['hypotheses'][name])}</td></tr>")
        page.append('</table>')
        for sid in b['member_ids']['pause']:
            x=by_id[sid];url=os.path.relpath(x['audio_path'],OUT)
            page.append(f"<details><summary>新片段 {x['start_seconds']:.2f}–{x['end_seconds']:.2f}s</summary><audio controls preload='none' src='{H(url,quote=True)}'></audio><p>{H(x['transcript'])}</p><p>{H(', '.join(x['start_reasons']))}</p></details>")
        page.append('</details>')
    page.append('</html>');(OUT/'review.html').write_text('\n'.join(page))
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            if tag=='audio':assert (OUT/dict(attrs)['src'].split('#')[0]).resolve().is_file()
    Links().feed((OUT/'review.html').read_text())
    v=json.loads((OUT/'validation.json').read_text());v.update(unit_tests_passed=5,legacy_files_unchanged=len(hashes),
        all_new_pcm_independently_verified=True,all_355_references_and_348_legacy_and_new_rows_counted_once=True,
        all_three_denominators_equal=True,independent_block_sums_verified=True,review_audio_links_valid=True)
    r.save(OUT/'validation.json',v)
    current=summary['metrics']['all']['rules'];previous=current['legacy348'];latest=current['pause']
    change={m:{'old_errors':previous[m]['errors'],'new_errors':latest[m]['errors'],'reference_units':latest[m]['reference_units'],
               'percentage_point_delta':100*(latest[m]['rate']-previous[m]['rate'])} for m in ['cer','wer']}
    r.save(OUT/'effect.json',{'updated_at':r.now(),'change_vs_348_on_same_blocks':change,'focus':json.loads((OUT/'focus_example.json').read_text())})
    notes=f'''
验证与解释：新片段全部PCM与原录音逐帧一致，整场每帧仅计入一次；355条参考、348条旧输出和{len(new)}条新输出均在共同块中唯一覆盖，三列分母一致。5项规则测试、独立累计计数、旧试验{len(hashes)}份文件哈希和试听链接检查通过。参考对齐状态 `{json.dumps(summary['reference_alignment_status'])}`；ASR对齐状态 `{json.dumps(summary['asr_alignment_status'])}`。空ASR {summary['empty_asr_segments']}条，过长重复输出筛查命中{len(summary['asr_repetition_screen'])}条（筛查不是完整幻觉检测）。

与本表重新计分的348段方案相比，CER错误 {previous['cer']['errors']}→{latest['cer']['errors']}，同分母{latest['cer']['reference_units']}；WER错误 {previous['wer']['errors']}→{latest['wer']['errors']}，同分母{latest['wer']['reference_units']}。因共同边界需兼容所有旧新片段，块数减少到{len(blocks)}，其中可能混合重叠和非重叠语音；不据此单独声称此前无重叠短句全部改善。全量计入，无异常块剔除、重试挑选或文本修复。

[试听对照页](../evidence/capacity/aishell4_pause_segmentation/review.html) · [“请点儿外教”新片段](../evidence/capacity/aishell4_pause_segmentation/focus_example.json) · [效果与错误数](../evidence/capacity/aishell4_pause_segmentation/effect.json) · [验证](../evidence/capacity/aishell4_pause_segmentation/validation.json)。本次仍为第一场实验脚本，未改通用operator/pipeline，未处理其他会议。
'''
    p=ROOT/'data_registry/CAPACITY.md';text=p.read_text().replace('<!-- /aishell4-pause-segmentation -->',notes+'\n<!-- /aishell4-pause-segmentation -->',1);p.write_text(text)
    context=ROOT/'RECOVERED_CONTEXT.md';text=context.read_text();first,rest=text.split('\n',1)
    block=f'''<!-- aishell4-pause-current -->
**第一场可靠停顿单流切分试验完成（{r.now()}）**：用户要求试“说话人/重叠/SED只标记、可靠停顿优先、保留15–25秒上下文”，不再强制每人参考对照。固定VAD间隔≥0.4s且中心能量比邻近语音低≥6dB；1.5s长停顿可提前切，长度25s兜底。生成{len(new)}片段，复用原音频/VAD/SED，重新Qwen ASR和双路对齐。第一场同一RID，未扩展其余会议、未更改通用operator/pipeline。规则和runner在scripts/meeting_diagnostics/pause_segmentation.py，冻结基础resegment.py未改。

355完整原参考、旧348片段、新{len(new)}片段在{len(blocks)}共同全局时间块重新计分：当前规则CER旧348 **{previous['cer']['rate']:.4%}→{latest['cer']['rate']:.4%}**（{previous['cer']['errors']}→{latest['cer']['errors']}/{latest['cer']['reference_units']}），WER **{previous['wer']['rate']:.4%}→{latest['wer']['rate']:.4%}**（{previous['wer']['errors']}→{latest['wer']['errors']}/{latest['wer']['reference_units']}）。官方切片同口径CER {current['official']['cer']['rate']:.4%}，WER {current['official']['wer']['rate']:.4%}。本轮共同块不等于历史71块，不能与20.12%或MOSS按人20.50%直接混比。

固定证据evidence/capacity/aishell4_pause_segmentation/，含summary/comparison/status/protocol/pause_protocol/pause_candidates/review.html/focus_example/effect/validation。全音频一次覆盖、不删参考/旧结果、不做语义豁免。5项测试、全部PCM、参考/新旧输出唯一计入、分母、历史哈希和试听链接验证通过。对齐异常与可能截词兜底点保留。CAPACITY已更新。
<!-- /aishell4-pause-current -->'''
    context.write_text(first+'\n\n'+block+'\n\n'+rest)
    print(json.dumps({'metrics':current,'boundary_reasons':summary['boundary_reasons'],'focus':json.loads((OUT/'focus_example.json').read_text()),'repetition_screen':summary['asr_repetition_screen']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
