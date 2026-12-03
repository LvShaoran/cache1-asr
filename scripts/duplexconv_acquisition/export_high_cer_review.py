"""Add deterministic high-CER cases to the existing completed DuplexConv review."""
import collections
from datetime import datetime
import hashlib
import heapq
import html
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/duplexconv_bulk'
START = '<!-- high-cer-cases -->'
END = '<!-- /high-cer-cases -->'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def main():
    summary = json.loads((OUT / 'summary.json').read_text())
    verification = json.loads((OUT / 'verification.json').read_text())
    assert summary['stage'] == 'complete'
    totals = collections.Counter()
    samples = {}
    digest = hashlib.sha256()

    def eligible():
        with (OUT / 'transcripts.jsonl').open('rb') as stream:
            for line_number, line in enumerate(stream, 1):
                digest.update(line)
                row = json.loads(line)
                cer = row['scores']['normalized']['cer']
                n, e = cer['reference_units'], cer['errors']
                assert e == sum(cer[k] for k in ['substitutions', 'deletions', 'insertions'])
                totals['clips'] += 1
                totals['reference_units'] += n
                totals['errors'] += e
                sample = samples.setdefault(row['sample_id'], dict(sample_id=row['sample_id'], clips=0,
                    errors=0, reference_units=0, domain=row['domain']))
                sample['clips'] += 1
                sample['errors'] += e
                sample['reference_units'] += n
                if not n:
                    totals['zero_reference_clips'] += 1
                    totals['zero_reference_insertions'] += e
                    continue
                assert isinstance(cer['rate'], (int, float)) and math.isclose(cer['rate'], e/n, rel_tol=1e-12)
                totals['rankable_clips'] += 1
                keys = ['recording_id', 'sample_id', 'domain', 'channel_index', 'start_seconds', 'end_seconds',
                        'source_duration_seconds', 'source_text', 'transcript', 'normalized_audio_path',
                        'channel_audio_path', 'retry_triggered', 'review_flags', 'detailed_result']
                yield dict({k: row[k] for k in keys}, cer=cer, source_line=line_number)

    selected = heapq.nsmallest(10, eligible(), key=lambda x: (-x['cer']['rate'], -x['cer']['errors'], x['recording_id']))
    assert digest.hexdigest() == verification['transcripts_sha256']
    metric = summary['metrics']['selected/normalized/cer']
    assert totals['clips'] == summary['processed_clips']
    assert len(samples) == summary['processed_samples']
    assert all(totals[k] == metric[k] for k in ['errors', 'reference_units'])
    for sample in samples.values():
        sample['rate'] = sample['errors']/sample['reference_units'] if sample['reference_units'] else None
    top_samples = sorted((s for s in samples.values() if s['rate'] is not None),
                         key=lambda s: (-s['rate'], -s['errors'], s['sample_id']))[:10]
    selection = dict(updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                     metric='selected/normalized/cer', ranking='CER descending, then errors descending, then ID ascending; no minimum reference length',
                     source_sha256=digest.hexdigest(), totals=dict(totals), top_clips=selected, top_samples=top_samples,
                     note='Source references are machine-assisted; high CER is a review priority, not automatic rejection. Zero-reference clips excluded only from numeric ranking; corpus errors unchanged.')
    save(OUT / 'high_cer_review/selection.json', selection)
    h = html.escape

    def relative(path):
        return h(os.path.relpath(path, OUT), quote=True)

    parts = [START, '<section id="high-cer-cases">',
        '<style>#high-cer-cases{border:3px solid #b87917;padding:16px;margin:24px 0}#high-cer-cases details{border:1px solid #ccc;padding:12px;margin:12px 0}#high-cer-cases pre{white-space:pre-wrap;overflow-wrap:anywhere}#high-cer-cases audio{width:100%;max-width:700px}#high-cer-cases>details:target{border:3px solid #b87917;background:#fffaf0}#high-cer-cases summary{cursor:pointer;font-weight:600}#high-cer-cases:target{scroll-margin-top:15px}</style>',
        '<h2>CER 最高的 10 条片段（点击排名进入试听）</h2>',
        '<p>按条件重试后的数字／字形归一化 CER 降序排列；同分按错误数、ID排序。覆盖全部111,280条处理片段，保留短参考，不按语言或错误类型筛选。CER可超过100%；大量插入或很短的参考都会推高比率。来源参考为机器辅助文字，高CER不等于音频不可用。</p>',
        f'<p>参考字符数为0的片段共{totals["zero_reference_clips"]}条，不能按CER比率排名，未放入本榜；其{totals["zero_reference_insertions"]}个插入错误仍保留在整体统计。<a href="high_cer_review/selection.json">排名清单与计数核验</a></p>',
        '<table aria-label="CER最高的10条片段排名"><tr><th>排名 / 试听入口</th><th>片段</th><th>CER</th><th>错误数 / 参考字符数</th></tr>']
    routing_page = OUT / 'sed_routing_validation/review.html'
    if routing_page.exists():
        parts.insert(-1, '<p style="background:#eaf4ff;padding:12px"><b>新增：SED 前置过滤验证。</b>'
                     '<a href="sed_routing_validation/review.html">查看这10条及10条对照的声音标签、保留/跳过范围</a>。'
                     '这是独立验证，下面仍展示原始转写和CER，尚未重跑全部130小时。</p>')
    for rank, row in enumerate(selected, 1):
        c = row['cer']
        parts.append(f'<tr><td><a href="#high-cer-clip-{rank}">第 {rank} 名 · 点击试听</a></td><td>{h(row["recording_id"])}</td><td>{c["rate"]:.2%}</td><td>{c["errors"]}/{c["reference_units"]}</td></tr>')
    parts.append('</table>')
    for rank, row in enumerate(selected, 1):
        c = row['cer']
        sid = row['sample_id']
        label = f'CER 第 {rank} 名｜{row["recording_id"]} · CER {c["rate"]:.2%} · {c["errors"]}/{c["reference_units"]}'
        parts.extend([f'<details id="high-cer-clip-{rank}"{" open" if rank == 1 else ""}><summary>{h(label)}</summary>',
            f'<p>声道索引 {row["channel_index"]}（从0开始） · 原音频 {row["start_seconds"]:.3f}–{row["end_seconds"]:.3f} 秒 · {row["source_duration_seconds"]:.3f} 秒<br>替换 {c["substitutions"]} / 删除 {c["deletions"]} / 插入 {c["insertions"]}；条件重试：{"是" if row["retry_triggered"] else "否"}</p>',
            f'<audio controls preload="none" src="{relative(row["normalized_audio_path"])}"></audio>',
            '<p><b>来源参考：</b></p><pre>'+h(row['source_text'])+'</pre>',
            '<p><b>最终转写：</b></p>'])
        sed_dir = OUT / 'sed_probes' / row['recording_id']
        if routing_page.exists():
            parts.append(f'<p><a href="sed_routing_validation/review.html#{h(row["recording_id"])}">查看本片段的 SED 前置路由结果</a></p>')
        if (sed_dir / 'result.json').exists() and (sed_dir / 'review.html').exists():
            sed_result = json.loads((sed_dir / 'result.json').read_text())
            music = sed_result.get('label_summary', {}).get('Music')
            note = (f'音乐事件共 {music["seconds"]:.2f} 秒，覆盖 {music["coverage"]:.2%}。' if music else '')
            parts.append('<p style="background:#eaf4ff;padding:12px"><b>已补充 SED 检测：</b>'+h(note)+
                         f'<a href="{relative(sed_dir / "review.html")}">查看声音事件与逐段试听</a>（原转写和CER未改动）</p>')
        text = row['transcript']
        if len(text)>600:
            parts.extend(['<pre>'+h(text[:600])+'…</pre>',f'<details><summary>展开完整转写（{len(text):,}字符，未截断计分）</summary><pre>'+h(text)+'</pre></details>'])
        else:
            parts.append('<pre>'+h(text)+'</pre>')
        if row['review_flags']:
            parts.append('<p>文字体系待核：'+h(', '.join(row['review_flags']))+'</p>')
        parts.extend([f'<p><a href="samples/{h(sid)}/review.html">查看该完整样本的所有声道与句子</a> · <a href="{relative(row["detailed_result"])}">原始计分结果</a></p>',
                      '<details><summary>同声道上下文试听（从前5秒开始）</summary>',
                      f'<audio controls preload="none" src="{relative(row["channel_audio_path"])}#t={max(0,row["start_seconds"]-5):.3f}"></audio></details></details>'])
    parts.extend(['<h2 id="high-cer-samples">完整多声道样本 CER Top 10</h2>',
        '<p>下面按每个完整样本所有声道、所有已处理句子的错误数／参考字符总数排序，与上面的单片段排名不同。</p>',
        '<table><tr><th>排名</th><th>完整样本</th><th>句子数</th><th>CER</th><th>错误数 / 参考字符数</th></tr>'])
    for rank, s in enumerate(top_samples, 1):
        parts.append(f'<tr><td>{rank}</td><td><a href="samples/{h(s["sample_id"])}/review.html">{h(s["sample_id"])}</a></td><td>{s["clips"]}</td><td>{s["rate"]:.2%}</td><td>{s["errors"]}/{s["reference_units"]}</td></tr>')
    parts.extend(['</table><p><a href="#all-samples">返回完整样本列表</a></p></section>',
        '<script>(()=>{function openRank(){const id=location.hash.slice(1);if(!/^high-cer-clip-\\d+$/.test(id))return;const item=document.getElementById(id);if(item){item.open=true;item.scrollIntoView();}}window.addEventListener("hashchange",openRank);openRank();})();</script>',END])
    section = '\n'.join(parts)
    page = OUT / 'review.html'
    original = page.read_text()
    backup = OUT / 'review_before_high_cer.html'
    if not backup.exists():
        backup.write_text(original)
    if START in original:
        updated = original[:original.index(START)] + section + original[original.index(END)+len(END):]
    else:
        target = '<table><tr><th>样本</th>'
        assert original.count(target) == 1
        updated = original.replace(target, section + '\n<h2 id="all-samples">完整样本列表</h2>\n' + target, 1)
    nav_start, nav_end = '<!-- high-cer-navigation -->', '<!-- /high-cer-navigation -->'
    navigation = nav_start + '<nav style="padding:18px;background:#fff1c7;border:3px solid #b87917;margin:16px 0;font-size:20px"><strong>已新增：CER 最高的 10 条片段</strong><p><a href="#high-cer-cases">① 查看片段 Top 10 排名与试听</a>　<a href="#high-cer-samples">② 查看完整样本 Top 10</a>　<a href="#all-samples">③ 全部样本</a></p><small>页面标识：DuplexConv 130小时 · 高CER复核 v2</small></nav>' + nav_end
    if nav_start in updated:
        updated = updated[:updated.index(nav_start)] + navigation + updated[updated.index(nav_end)+len(nav_end):]
    else:
        position = updated.index('</h1>') + len('</h1>')
        updated = updated[:position] + navigation + updated[position:]
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for k,v in attrs:
                if k in ['src','href'] and not v.startswith('#'):
                    assert (OUT / unquote(urlsplit(v).path)).resolve().is_file(), v
    Links().feed(updated)
    assert updated.count(START)==updated.count(END)==1
    temp = page.with_suffix('.high_cer.tmp')
    temp.write_text(updated)
    temp.replace(page)
    save(OUT / 'high_cer_review/verification.json', dict(status='passed', source_transcript_hash_verified=True,
         aggregate_counts_match_existing_summary=True, all_review_links_valid=True,
         selected_clips=len(selected),selected_samples=len(top_samples), source_results_modified=False,
         review_sha256=hashlib.sha256(page.read_bytes()).hexdigest()))
    print(json.dumps(dict(top_clip=[dict(id=x['recording_id'],cer=x['cer']['rate'],errors=x['cer']['errors'],reference_units=x['cer']['reference_units']) for x in selected],
                         zero_reference=dict(clips=totals['zero_reference_clips'],insertions=totals['zero_reference_insertions']),page=str(page)),ensure_ascii=False))


if __name__=='__main__':
    main()
