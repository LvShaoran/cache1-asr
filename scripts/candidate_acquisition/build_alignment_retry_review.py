"""Build a local, self-contained listening page from the finished pilot; no inference."""
import base64
import hashlib
import html
import json
from pathlib import Path

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/production_1000h/composition/coverage_delivery/alignment_retry'


def main():
    rows = [json.loads(line) for line in (OUT / 'results.jsonl').open()]
    cards = []
    identities = []
    for index, row in enumerate(rows, 1):
        audio = Path(row['audio_path']).read_bytes()
        assert hashlib.sha256(audio).hexdigest() == row['audio_sha256']
        identities.append({k: row[k] for k in ['dataset', 'unit', 'side', 'item_id', 'record_sha256', 'audio_sha256']})
        items = row.get('raw_response', {}).get('items', [])
        last = json.dumps(items[-3:], ensure_ascii=False, indent=2)
        h = html.escape
        label = '正常对照' if row['role'] == 'known_valid_control' else '失败项'
        cards.append(f'''<article><h2>{index}. {h(row['dataset'])} / {h(row['side'])} · {label}</h2>
<p>{h(row['unit'])} / {h(row['item_id'])}；时长 {row['duration_seconds']:.6f} 秒；语种参数 {h(row['language'])}</p>
<audio controls preload="none" src="data:audio/wav;base64,{base64.b64encode(audio).decode()}"></audio>
<details open><summary>实际送入对齐器的文本（ASR/参考各自独立，不是人工金标）</summary><pre>{h(row['text'])}</pre></details>
<details><summary>模型返回 {len(items)} 个时间项；末尾三项（原始片段相对秒）</summary><pre>{h(last)}</pre></details>
<label>听音判断 <select data-i="{index-1}" data-key="judgment"><option value="unreviewed">未复核</option><option>文本与音频基本一致</option><option>文本明显不匹配或有重复幻觉</option><option>音频边界截断了文字</option><option>只有标点或非词汇内容</option><option>听不清／无法判断</option></select></label>
<p><label><input type="checkbox" data-i="{index-1}" data-key="listened">已听音</label></p>
<textarea data-i="{index-1}" data-key="notes" placeholder="复核备注；不要仅依据模型时间戳判断文本正误"></textarea></article>''')
    data = json.dumps(identities, ensure_ascii=False).replace('<', '\\u003c')
    doc = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>对齐失败小批听音复核</title>
<style>body{max-width:960px;margin:30px auto;font:16px/1.6 sans-serif;padding:16px}article{border:1px solid #ccc;border-radius:8px;padding:18px;margin:20px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:280px;overflow:auto}textarea{width:95%;height:70px}audio{width:100%}button,select{padding:8px}header{position:sticky;top:0;background:#fff;padding:8px;border-bottom:1px solid #ccc;z-index:1}</style>
<header><strong>对齐失败小批复核：23条失败项＋2条正常对照</strong> <button id="export">导出复核 JSON</button><span id="count"></span></header>
<p>共约125秒音频。复核重点：文本是否确实说出、是否重复幻觉、开头或结尾是否被截断。正常对照仅表示时间校验通过，不代表人工确认正确。此页嵌入原有片段，无模型调用；不修改原标注或选集。判断不了可以保留。文字标点是否可对齐与转写正确性分别判断。</p>
<p>填写后请导出保存；页面关闭后未导出的内容可能丢失。复核导出不自动成为金标，也不自动替换文本。</p>'''
    doc += ''.join(cards)
    doc += '<script>const identities=' + data + ''';
const results=identities.map(x=>({...x,judgment:'unreviewed',listened:false,notes:''}));
document.addEventListener('input',e=>{let el=e.target;if(!el.dataset.key)return;results[+el.dataset.i][el.dataset.key]=el.type==='checkbox'?el.checked:el.value;document.getElementById('count').textContent=' 已听 '+results.filter(x=>x.listened).length+'/25';});
document.getElementById('export').onclick=()=>{const blob=new Blob([JSON.stringify({schema:'alignment-retry-human-review-v1',created_at:new Date().toISOString(),results},null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='alignment_retry_human_review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
</script></html>'''
    target = OUT / 'human_review.html'
    target.write_text(doc)
    assert doc.count('<audio ') == len(rows) == 25
    print(json.dumps({'path': str(target), 'rows': len(rows), 'bytes': target.stat().st_size, 'audio_seconds': sum(r['duration_seconds'] for r in rows)}))


if __name__ == '__main__':
    main()
