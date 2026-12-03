"""Paginated static audio review; manual notes never overwrite automatic evidence."""
import html
import json
import os
from pathlib import Path
from urllib.parse import quote
from .persistence import atomic_text


def export_review(folder,page_size=40):
    folder=Path(folder);pages=[];cards=[];number=0
    esc=lambda x:html.escape(str(x),quote=True)
    def flush():
        nonlocal number,cards
        if not cards:return
        name=f'review_{number:04d}.html';pages.append(name);number+=1
        head='<!doctype html><meta charset="utf-8"><title>ASR差异归因复核</title><style>body{max-width:1100px;margin:30px auto;font:16px/1.6 system-ui}article{border:1px solid #bbb;padding:14px;margin:16px 0;overflow-wrap:anywhere}audio,textarea{width:100%}pre{white-space:pre-wrap}</style>'
        controls='<p><a href="review.html">返回总页</a> · 人工记录保存在当前浏览器；跨浏览器或换端口请导出备份。自动结果不被修改，人工记录不会自动成为金标。</p><button id="export">导出人工记录</button><input id="import" type="file" accept="application/json"><p id="feedback"></p>'
        script=(Path(__file__).parent/'resources/review.js').read_text()
        atomic_text(folder/name,head+controls+'\n'.join(cards)+'<script>'+script+'</script>');cards=[]
    for path in sorted((folder/'records').glob('*.json')):
        bundle=json.loads(path.read_text())['bundle'];sample=bundle['sample']
        cases=bundle['differences']+[c['finding'] for c in bundle['audio_checks'] if c.get('finding')]
        if not cases:
            cases=[dict(case_id=sample['sample_id']+'_overview',span=dict(reference_span=sample['raw_input']['reference'],hypothesis_span=sample['raw_input']['hypothesis']),
                        status=sample['processing_status'],audio_checks=bundle['audio_checks'])]
        for case in cases:
            audio=sample.get('audio');player=''
            if audio:
                url=quote(os.path.relpath(audio['path'],folder),safe='/')
                interval=case['span'].get('audio_time_range_sec')
                if interval:url+=f'#t={interval[0]},{interval[1]}'
                player=f'<audio controls preload="none" src="{esc(url)}"></audio>'
            key=folder.name+':'+case['case_id']
            def highlighted(side):
                text=sample['raw_input'][side]
                interval=case['span'].get(side+'_char_range')
                if interval is None:return esc(text)
                start,end=interval
                focus=esc(text[start:end]) if start<end else '∅（此处无字符）'
                return esc(text[:start])+'<mark>'+focus+'</mark>'+esc(text[end:])
            operation=case['span'].get('edit_operation')
            explanation={'INSERTION':'插入：ASR 相对参考多出字符。',
                         'DELETION':'删除：ASR 相对参考缺少字符。',
                         'SUBSTITUTION':'替换：两侧字符不同。'}.get(operation,'')
            cards.append(f'<article data-key="{esc(key)}" data-case="{esc(case["case_id"])}" data-sample="{esc(sample["sample_id"])}"><h2>{esc(case["case_id"])}</h2>'+player+
                '<p>'+esc(explanation)+'</p><p>完整参考（高亮差异位置）</p><pre>'+highlighted('reference')+'</pre>'+
                '<p>完整ASR（高亮差异位置）</p><pre>'+highlighted('hypothesis')+'</pre>'+
                '<p>参考差异片段</p><pre>'+esc(case['span']['reference_span'] or '∅（无字符）')+'</pre><p>ASR差异片段</p><pre>'+esc(case['span']['hypothesis_span'] or '∅（无字符）')+'</pre>'+
                '<details><summary>自动标注／状态／来源</summary><pre>'+esc(json.dumps(case,ensure_ascii=False,indent=2))+'</pre></details>'+
                '<label>人工复核：<select><option value="">未复核</option><option>同意自动判断</option><option>不同意自动判断</option><option>仍无法确定</option></select></label><textarea placeholder="人工结论、证据和备注；此处不改参考和自动结果"></textarea></article>')
            if len(cards)>=page_size:flush()
    flush()
    atomic_text(folder/'review.html','<!doctype html><meta charset="utf-8"><h1>ASR 差异归因复核</h1><p>逐页播放，不预加载音频。通过现有静态服务访问；音频须在服务根目录内。</p><p><a href="summary.json">运行汇总</a> · <a href="manifest.json">版本与配置</a></p>'+''.join(f'<p><a href="{p}">第{i+1}页</a></p>' for i,p in enumerate(pages)))
