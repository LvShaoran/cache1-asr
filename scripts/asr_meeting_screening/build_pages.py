import json
from pathlib import Path
from prepare import ROOT,read,sha,digest

STYLE='''body{font:16px/1.6 system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 18px;background:#fafbfc;color:#182230}button{padding:9px 14px;margin:4px;border:1px solid #bcc8d8;border-radius:6px;background:white;cursor:pointer}button:hover{background:#edf3fb}.choices{display:flex;flex-wrap:wrap;gap:18px;margin:12px 0}.choices label{padding:8px;border:1px solid #ccd6e3;border-radius:6px;background:#fff}input[type=radio],input[type=checkbox]{width:18px;height:18px;vertical-align:middle;margin-right:7px}textarea{width:95%;min-height:62px;font:inherit}article,section{padding:16px;margin:12px 0;background:#fff;border:1px solid #dae1ea;border-radius:8px}.muted{color:#5d697a;font-size:14px}mark{background:#ffe5a3}#message{position:sticky;top:0;background:#e7f4ea;border:1px solid #91b79b;padding:12px;z-index:9}#evidence{white-space:pre-wrap}.candidate{font-size:20px;font-weight:600}audio{width:100%}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #d9e0e9;padding:8px;text-align:left}summary{cursor:pointer}a{color:#255db4}'''

def embed(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('&','\\u0026')

def build_review():
    cases=read(ROOT/'cases.json');audio=read(ROOT/'review_audio.json');data=[]
    for c in cases:
        payload=read(ROOT/'inputs/meeting'/(c['candidate_id']+'.json'));views=[]
        for v in payload['context_views']:
            source=c['meeting_context_provenance'][v['turn_id']]
            views.append({**v,'audio_recording':source.get('recording_id',c['recording_id'])})
        asset=next(a for a in audio if a['recording_id']==c['recording_id'])
        data.append(dict(id=c['candidate_id'],page=c['page_index'],meeting=c['meeting_id'],recording=c['recording_id'],
                         A=payload['candidates']['A'],B=payload['candidates']['B'],views=views,speakers=c['speakers'],
                         start=c.get('audio_start',c['block_start']),end=c.get('audio_end',c['block_end']),audio_duration=asset['duration_seconds'],
                         review_order=digest(['blind-review',c['candidate_id']])))
    dataset=dict(dataset_id=sha(ROOT/'cases.json'),cases=data,audio=audio)
    body='''<h1>中文会议：发音与上下文审核</h1><p>页面只在本机自动保存，不会自动上传。审核后请点击“导出JSON”。离线使用请保留旁边的audio目录。候选A/B隐藏来源，首次作答不显示模型结果。</p>
<div id="message">就绪。</div><p id="progress"></p><button id="save">保存当前进度</button><button id="export">导出JSON</button><label>导入进度JSON <input type="file" id="import" accept=".json"></label>
<p><label><input type="checkbox" id="revealed">我已看过本条模型结果（请如实记录，不影响继续审核）</label></p>
<button id="prev">上一条</button><button id="next">下一条</button><label>原序号 <input type="number" id="page" min="1" style="width:90px"></label><button id="jump">跳转</button><h2 id="position"></h2>
<section><h2>第一阶段：发音</h2><p>请结合实际听感、口音和连读，分别判断两个候选能否解释这段发音。即使某个词放在句子里不通顺，也先按听到的声音作答。若声音不清、定位不准或你不熟悉这种读法，可以选“无法确定”。</p>
<p id="range" class="muted"></p><button id="playlocal">播放局部录音</button><button id="playcontext">播放前后连续音频（会记录）</button><audio id="audio" controls preload="none"></audio>
<p class="candidate">A：<span id="candidateA"></span></p><div id="audioA"></div><p class="candidate">B：<span id="candidateB"></span></p><div id="audioB"></div>
<div id="heard_tags"></div><label>补充听感备注（可选）<textarea id="heard" placeholder="方言、重复/磕绊、重叠、背景声、模糊或定位问题"></textarea></label><p>本阶段置信度（可选）</p><div id="confidence1"></div><button id="save1">保存发音，查看上下文</button><p id="stage1_status"></p></section>
<section id="context_section" hidden><h2>第二阶段：上下文</h2><p>结合现在可见的语境，有没有具体线索能够支持或排除某个候选？请区分“读起来更自然”和“语境足以区分”。如果只能看出这里是人名，却无法确定名字用哪个字，请选“线索不足”。多份转录视图来自同一录音，可能都有错。</p>
<div id="context_options"></div><details open><summary>查看当前片段及相邻完整语境（可选原文引文）</summary><div id="views"></div></details>
<button id="cite">记录选中的原文</button><button id="clearcite">清空引文</button><div id="evidence"></div>
<label>简短理由<textarea id="reason" placeholder="具体线索如何区分A/B；仅自然度不足以确认用字"></textarea></label><label>如果依据来自听音，记录时间或听感<textarea id="audio_note"></textarea></label><p>上下文判断置信度（可选）</p><div id="confidence2"></div>
<h3>综合判断</h3><p>综合目前可用信息分别判断，不覆盖第一阶段原始听感。</p><button id="same">综合判断同发音阶段</button><p>A：</p><div id="finalA"></div><p>B：</p><div id="finalB"></div><button id="save2">保存并标记本条完成</button></section><p id="summary"></p>'''
    js=Path(__file__).with_name('review_app.js').read_text()
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>两场会议人工审核</title><style>'+STYLE+'</style>'+body+'<script id="data" type="application/json">'+embed(dataset)+'</script><script>'+js+'</script></html>'
    (ROOT/'review.html').write_text(html)
    return len(data)

def build_results():
    rows=read(ROOT/'per_difference.json');data=[]
    for r in rows:
        data.append(dict(page=r['page_index'],id=r['candidate_id'],meeting=r['meeting_id'],reference=r['reference'],hypothesis=r['hypothesis'],
                         reference_full=r['reference_full'],hypothesis_full=r['hypothesis_full'],text=r['text_meeting'],
                         q0={k:r['q0'].get(k) for k in ['status','delta','reference_nll','hypothesis_nll']},
                         audio_recording=r['recording_id'],start=r.get('audio_start',r['block_start']),end=r.get('audio_end',r['block_end'])))
    js=Path(__file__).with_name('results_app.js').read_text()
    # Model viewer controls are selectors; human annotation choices on review.html are always visible.
    body='''<h1>两场会议模型筛错结果</h1><p>此页展示模型结果。若希望盲核，请先使用<a href="review.html">人工审核页</a>；看过模型结果后请在审核页如实勾选。</p><p><a href="report.md">报告</a> · <a href="differences.csv">完整CSV</a> · <a href="semantic_cases.md">上下文变化案例</a></p>
<label>方法 <select id="method"><option value="equal">方法一：冲突留空</option><option value="q0_first">方法二：q0优先</option></select></label>
<label>文本分差阈值 <select id="tt"><option>1</option><option>2</option><option>3</option><option>4</option></select></label><label>q0分差阈值 <select id="qt"><option>0</option><option>0.01</option><option>0.02</option><option selected>0.03</option><option>0.05</option><option>0.08</option><option>0.1</option><option>0.15</option><option>0.2</option></select></label>
<label>会议 <select id="meeting"><option value="">全部</option><option>20200616_M_R001S02C01</option><option>R0015_M0135</option></select></label><label><input type="checkbox" id="only" checked>只看疑似错误</label><p><label>定位原序号 <input type="number" id="lookup" min="1" max="1167" style="width:90px"></label><button id="locate">查看这一条</button><button id="clear_lookup">返回筛选列表</button></p><p id="count"></p><audio id="audio" controls preload="none"></audio><button id="prev">上一页</button><button id="next">下一页</button><span id="pagination"></span><div id="rows"></div>'''
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>会议模型结果</title><style>'+STYLE+'</style>'+body+'<script id="data" type="application/json">'+embed(data)+'</script><script id="assets" type="application/json">'+embed(read(ROOT/'review_audio.json'))+'</script><script>'+js+'</script></html>'
    (ROOT/'results.html').write_text(html)

if __name__=='__main__':
    print('review_cases',build_review())
    if (ROOT/'per_difference.json').exists():build_results()
