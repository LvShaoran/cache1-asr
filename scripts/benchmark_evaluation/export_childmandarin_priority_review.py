"""Add listening shortcuts to the completed ChildMandarin review, without inference."""
import html
import json
from pathlib import Path
from urllib.parse import quote

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/childmandarin_sed_validation'
START = '<!-- childmandarin-priority-review -->'
END = '<!-- /childmandarin-priority-review -->'


def main():
    manual_path = OUT / 'manual_review.json'
    manual = {r['recording_id']: r for r in json.loads(manual_path.read_text())['samples']} if manual_path.exists() else {}
    rows = []
    for path in sorted(OUT.glob('batches/*/recordings/*.json')):
        row = json.loads(path.read_text())
        assert len(row['blocks']) == 1
        rows.append((path, row))
    assert len(rows) == 2712
    skipped = [(p, r) for p, r in rows if r['skipped_intervals']]
    assert len(skipped) == 3
    ranked = sorted(rows, key=lambda pair: (
        -pair[1]['blocks'][0]['scores']['normalized']['cer']['rate'],
        -pair[1]['blocks'][0]['scores']['normalized']['cer']['errors'],
        pair[1]['recording_id']))[:10]
    esc = lambda value: html.escape(str(value), quote=True)
    content = [START, '<nav><a href="#sed-skipped">SED跳过样本（3条）</a> · '
               '<a href="#highest-cer">归一化CER最高10条</a></nav>',
               '<style>.priority-card{border:1px solid #bbb;padding:16px;margin:16px 0;overflow-wrap:anywhere}'
               '.priority-card audio{width:100%}.priority-card td,.priority-card th{padding:6px;border:1px solid #ccc}'
               '.priority-card table{border-collapse:collapse}</style>']
    for section, title, items in [('sed-skipped', 'SED跳过样本（3条）', skipped),
                                  ('highest-cer', '归一化CER最高10条', ranked)]:
        content.append(f'<section id="{section}"><h2>{title}</h2>')
        content.append('<p>播放器播放完整原片段，preload=none，点击后才加载。'
                       'SED标签为模型判断，尚非人工确认；所有参考仍计入完整benchmark分数。时间单位为秒，区间为半开区间。</p>')
        for index, (path, row) in enumerate(items, 1):
            block = row['blocks'][0]
            score = block['scores']['normalized']['cer']
            audio = Path(row['normalized_audio']['path'])
            assert audio.is_file()
            audio_url = quote(audio.relative_to(OUT).as_posix())
            evidence_url = quote(path.relative_to(OUT).as_posix())
            anchor = f'{section}-{index}'
            content.extend([
                f'<article class="priority-card" id="{anchor}"><h3>{index}. {esc(row["recording_id"])}</h3>',
                f'<p>CER {score["rate"]:.2%} · {score["errors"]}/{score["reference_units"]} '
                f'（替换 {score["substitutions"]} / 删除 {score["deletions"]} / 插入 {score["insertions"]}）</p>',
                f'<audio controls preload="none" src="{audio_url}"></audio>',
                f'<p>原参考：</p><pre>{esc(block["text"])}</pre>',
                f'<p>当前ASR输出：</p><pre>{esc(block["transcript"].strip()) or "（空输出）"}</pre>',
                '<table><tr><th>区间 [开始, 结束)</th><th>处理</th><th>路由原因</th></tr>'])
            for interval in row['routing']['timeline']:
                label = '跳过ASR' if interval['route'] == 'skip_non_speech' else '保留给ASR'
                content.append(f'<tr><td>[{interval["start_sample"]/16000:.6f}, '
                               f'{interval["end_sample"]/16000:.6f})</td><td>{label}</td>'
                               f'<td>{esc(interval["reason"])}</td></tr>')
            content.append('</table>')
            if row['recording_id'] in manual:
                feedback = manual[row['recording_id']]
                content.append('<p><strong>人工试听反馈：</strong>' + esc(feedback['comment']) +
                               '（仅记录人工反馈，冻结结果和分数未修改。）</p>')
            content.extend(['<details><summary>SED事件及分数（模型输出）</summary><pre>',
                            esc(json.dumps(row['annotations']['sed']['items'], ensure_ascii=False, indent=2)),
                            f'</pre></details><p><a href="{evidence_url}">原始结果JSON</a></p></article>'])
        content.append('</section>')
    content.append(END)
    page = OUT / 'review.html'
    old = page.read_text()
    if START in old:
        old = old[:old.index(START)] + old[old.index(END) + len(END):]
    marker = '<a href="batches/'
    position = old.index(marker)
    page.write_text(old[:position] + '\n'.join(content) + '\n' + old[position:])
    for _, row in skipped:
        print(row['recording_id'], row['blocks'][0]['scores']['normalized']['cer'])


if __name__ == '__main__':
    main()
