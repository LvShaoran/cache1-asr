"""Export the fixed speaker-turn experiment's comparison page and predicted TextGrid."""
import html
import json
import os
from pathlib import Path

ROOT=Path('/data/lsr/dataflow')
OUT=ROOT/'evidence/capacity/aishell4_speaker_turns'
RID='20200616_M_R001S01C01'


def export():
    summary=json.loads((OUT/'summary.json').read_text())
    assert summary['status']=='complete'
    rows={p.stem:json.loads(p.read_text()) for p in (OUT/'rows').glob('*.json')}
    blocks=[json.loads(line) for line in (OUT/'comparison.jsonl').read_text().splitlines()]
    rec=json.loads((ROOT/'evidence/capacity/remaining_processing/recordings/aishell4'/f'{RID}.json').read_text())
    duration=rec['frames']/16000
    speakers=sorted({r['predicted_speaker'] for r in rows.values()})
    lines=['File type = "ooTextFile"','Object class = "TextGrid"','', 'xmin = 0',f'xmax = {duration}',
           'tiers? <exists>',f'size = {len(speakers)}','item []:']
    for index,speaker in enumerate(speakers,1):
        intervals=[];end=0.0
        for r in sorted((r for r in rows.values() if r['predicted_speaker']==speaker),key=lambda r:r['start_sample']):
            assert r['start_seconds']>=end
            if r['start_seconds']>end:intervals.append((end,r['start_seconds'],''))
            intervals.append((r['start_seconds'],r['end_seconds'],r['transcript']))
            end=r['end_seconds']
        if end<duration:intervals.append((end,duration,''))
        lines += [f'    item [{index}]:','        class = "IntervalTier"',f'        name = "{speaker}"',
                  '        xmin = 0',f'        xmax = {duration}',f'        intervals: size = {len(intervals)}']
        for n,(a,b,text) in enumerate(intervals,1):
            quoted=text.replace('"','""').replace('\n',' ')
            lines += [f'        intervals [{n}]:',f'            xmin = {a}',f'            xmax = {b}',f'            text = "{quoted}"']
    (OUT/'predicted_asr.TextGrid').write_text('\n'.join(lines)+'\n')
    H=html.escape
    body=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>AISHELL-4 按人连续切分对照</title>',
          '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;line-height:1.6}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px;text-align:left}details{border:1px solid #ddd;margin:12px 0;padding:12px}audio{max-width:100%}</style>',
          '<h1>AISHELL-4 第一场按人连续切分</h1>',
          '<p>仅比较相同说话人、共同时间块和完整参考。预测说话人按事先固定的时间交集映射；未根据识别文本选最优对应。其他人加入/退出不切断当前人的连续发言。重叠片段在各自说话人轨上计分，不拼成跨人的重复文本。</p>',
          '<p><a href="predicted_asr.TextGrid">预测转写 TextGrid</a> · <a href="speaker_mapping.json">匿名说话人映射</a> · <a href="summary.json">完整统计</a></p>',
          '<table><tr><th>当前规则</th><th>旧 CER</th><th>新 CER</th><th>旧 WER</th><th>新 WER</th></tr>']
    for key in ['all']+['speaker/'+summary['speaker_mapping'].get(sp,'unmapped:'+sp) for sp in speakers]:
        v=summary['paired_metrics'][key]['rules']
        cells=[f"{v[version][metric]['rate']:.4%}" if v[version][metric]['rate'] is not None else f"无参考，错误数 {v[version][metric]['errors']}" for metric in ['cer','wer'] for version in ['old','new']]
        body.append(f"<tr><td>{H(key)}</td>"+''.join('<td>'+x+'</td>' for x in cells)+'</tr>')
    body.append('</table><p>下列按 CER 错误增加数排序。TextGrid 为预测切片及 ASR，不是人工真值；需要与录音一起查看。</p>')
    for b in sorted(blocks,key=lambda b:b['scores']['rules']['new']['cer']['errors']-b['scores']['rules']['old']['cer']['errors'],reverse=True):
        v=b['scores']['rules'];delta=v['new']['cer']['errors']-v['old']['cer']['errors']
        source=os.path.relpath(rec['normalized_audio_path'],OUT)+f"#t={b['start_seconds']},{b['end_seconds']}"
        body.append(f"<details><summary>块 {b['block_id']} / {H(b['speaker'])} / {b['start_seconds']:.2f}–{b['end_seconds']:.2f}s / CER 错误 {v['old']['cer']['errors']} → {v['new']['cer']['errors']}（{delta:+d}）</summary><audio controls preload='none' src='{H(source,quote=True)}'></audio><table>")
        for label,key in [('参考','reference_lexical'),('旧转写','old_transcript'),('新转写','new_transcript')]:
            body.append(f'<tr><th>{label}</th><td>{H(b[key])}</td></tr>')
        body.append('</table>')
        for sid in b['new_segment_ids']:
            r=rows[sid];url=os.path.relpath(r['audio_path'],OUT)
            body.append(f"<details><summary>{H(r['predicted_speaker'])} {r['start_seconds']:.2f}–{r['end_seconds']:.2f}s</summary><audio controls preload='none' src='{H(url,quote=True)}'></audio><p>{H(r['transcript'])}</p><p>{H(r['boundary_reason'])}；参考对齐 {H(r['reference_alignment']['status'])}；ASR 对齐 {H(r['asr_alignment']['status'])}</p></details>")
        body.append('</details>')
    body.append('</html>');(OUT/'review.html').write_text('\n'.join(body))
    print('Exported review.html and predicted_asr.TextGrid')


if __name__=='__main__':export()
