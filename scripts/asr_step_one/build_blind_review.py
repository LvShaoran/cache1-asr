"""Portable blind review: no model predictions, scores, or semantic tags embedded."""
import base64
import hashlib
import json
from pathlib import Path

ROOT=Path('/data/lsr/dataflow/evidence/capacity/asr_step_one')


def main():
    out=Path(json.loads((ROOT/'latest.json').read_text())['path'])
    cases=json.loads((out/'manifest.json').read_text())
    cases=[c for c in cases if c['cohort']=='VALIDATION_PENDING_BLIND_GOLD']
    public=[];mapping={};audio={}
    for c in sorted(cases,key=lambda c:hashlib.sha256(('blind-v1:'+c['candidate_id']).encode()).hexdigest()):
        a=('reference','hypothesis')[int(hashlib.sha256(('ab-v1:'+c['candidate_id']).encode()).hexdigest()[-1],16)%2]
        b='hypothesis' if a=='reference' else 'reference'
        key=c['audio_sha256']
        audio.setdefault(key,'data:audio/wav;base64,'+base64.b64encode(Path(c['audio_path']).read_bytes()).decode())
        public.append({'id':c['candidate_id'],'audio_id':key,'A':c[a],'B':c[b],
                       'A_range':c['span'][a+'_char_range'],'B_range':c['span'][b+'_char_range'],
                       'speaker':c['speaker_id'],'duration':c['duration_sec']})
        mapping[c['candidate_id']]={'A':a,'B':b}
    dataset_id=hashlib.sha256(json.dumps(public,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    data={'dataset_id':dataset_id,'cases':public,'audio':audio}
    (out/'blind_mapping.private.json').write_text(json.dumps({'dataset_id':dataset_id,'mapping':mapping},ensure_ascii=False,indent=2)+'\n')
    page=TEMPLATE.replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('<','\\u003c'))
    (out/'blind_review.html').write_text(page)
    (out/'blind_review_script.js').write_text(page.split('</script><script>',1)[1].rsplit('</script>',1)[0])
    (ROOT/'blind_review.html').write_text(page)
    (out/'blind_review_manifest.json').write_text(json.dumps({'dataset_id':dataset_id,'count':len(public),
        'audio_files':len(audio),'no_scores_or_predictions':True,'mapping_embedded':False,
        'sha256':hashlib.sha256(page.encode()).hexdigest()},indent=2)+'\n')
    print('blind_review',len(public),'differences',len(audio),'recordings',len(page.encode()),'bytes')


TEMPLATE='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第一步：独立盲核</title>
<style>body{font:17px system-ui;max-width:1080px;margin:24px auto;padding:16px;color:#183044;background:#f5f7fb}section{background:white;border:1px solid #d8e1ed;border-radius:14px;padding:20px;margin:16px 0}button,select,input,textarea{font:inherit;padding:8px;margin:4px}textarea{display:block;width:90%;min-height:60px}audio{width:100%}.row{display:flex;gap:16px}.col{flex:1;min-width:0}mark{background:#ffe293}label{display:block;margin:12px 0}.hint{color:#526479}#status{font-weight:bold}button{cursor:pointer}@media(max-width:700px){.row{display:block}}</style>
<h1>第一步：独立听音与上下文盲核</h1><p>候选来源隐藏，A/B固定随机。先独立听音，再判断上下文；不显示模型分数、预测或筛选分组。只评价高亮处，完整句子供理解姓名、金额等表达。完整重复按逐字转写保留；不完整起音、方言不熟悉时可以无法确定。</p>
<section><label>标注人 <input id="annotator"></label><button id="prev">上一条</button><span id="progress"></span><button id="next">下一条</button><button id="save">下载标注 JSON</button><label>恢复此前进度 <input id="import" type="file" accept=".json"></label><div id="status"></div><p class="hint">页面在当前浏览器自动暂存；跨设备请下载 JSON。不会自动改写服务器文件。</p></section>
<section><h2>1. 听原音频</h2><audio id="audio" controls preload="metadata"></audio><label><input id="heard" type="checkbox">我已听过目标位置</label><label>听清程度 <select id="audibility"><option value="">未填写</option><option value="CLEAR">清楚</option><option value="PARTIAL">部分清楚</option><option value="UNINTELLIGIBLE">听不清／无法理解</option></select></label><label>实际听到的内容或读音<textarea id="heard_text"></textarea></label></section>
<section><h2>2. 两侧独立判断</h2><div class="row"><div class="col"><h3>候选 A</h3><p id="Atext"></p><label>录音是否支持 A？<select id="audio_A"></select></label><label>上下文是否允许 A 的选词／字形？<select id="context_A"></select></label><label>结合录音与有效上下文，A 是否允许这样转写？<select id="final_A"></select></label></div><div class="col"><h3>候选 B</h3><p id="Btext"></p><label>录音是否支持 B？<select id="audio_B"></select></label><label>上下文是否允许 B 的选词／字形？<select id="context_B"></select></label><label>结合录音与有效上下文，B 是否允许这样转写？<select id="final_B"></select></label></div></div><p class="hint">上下文只能判断这里是人名、却无法区分用字时，选“无法确定”。争议位置的文字不能证明自身正确；相同读音也不能仅凭文本频率强行选边。</p></section>
<section><h2>3. 核验上下文依据</h2><label>依据来自哪份原句？<select id="evidence_source"><option value="">没有明确线索</option><option value="A">候选A所在原句</option><option value="B">候选B所在原句</option></select></label><label>可区分候选的原文引句（争议区间之外）<textarea id="quote"></textarea></label><label>该线索在识别输出时是否对 ASR 可见？<select id="asr_visible"></select></label><p class="hint">不掌握识别时序或输入范围时选“无法确定”；不能默认把人工参考、会后资料当作 ASR 已知线索。</p><label>理由／指代关系／方言／磕绊说明<textarea id="reason"></textarea></label><label>是否需要第二人复核？<select id="second_review"></select></label><button id="confirm">确认本条</button><div id="error" role="alert"></div></section>
<script id="dataset" type="application/json">__DATA__</script><script>
'use strict';const D=JSON.parse(document.getElementById('dataset').textContent);const key='step-one-blind:'+D.dataset_id;
const $=id=>document.getElementById(id);const choices=['audio_A','audio_B','context_A','context_B','final_A','final_B','asr_visible','second_review'];
for(const id of choices){for(const [value,text] of [['','未填写'],['YES','是'],['NO','否'],['UNCERTAIN','无法确定']]){const o=document.createElement('option');o.value=value;o.textContent=text;$(id).append(o)}}
const fields=[...choices,'audibility','heard_text','evidence_source','quote','reason'];
let state={schema_version:'step-one-blind-v1',dataset_id:D.dataset_id,annotator:'',index:0,annotations:{}};
function validate(s){if(!s||s.schema_version!==state.schema_version||s.dataset_id!==D.dataset_id||typeof s.annotator!=='string'||!Number.isInteger(s.index)||s.index<0||s.index>=D.cases.length||!s.annotations||Array.isArray(s.annotations))throw Error('标注文件版本或样本集不匹配');for(const [id,a] of Object.entries(s.annotations)){const c=D.cases.find(c=>c.id===id);if(!c||!a||typeof a!=='object'||!['draft','confirmed'].includes(a.status))throw Error('条目无效');for(const f of fields)if(typeof a[f]!=='string'||a[f].length>20000)throw Error('字段无效');for(const f of choices)if(!['','YES','NO','UNCERTAIN'].includes(a[f]))throw Error('选项无效');if(!['','CLEAR','PARTIAL','UNINTELLIGIBLE'].includes(a.audibility)||!['','A','B'].includes(a.evidence_source)||typeof a.heard!=='boolean')throw Error('听音/来源字段无效');if(a.status==='confirmed'){if(!a.heard||!a.audibility||choices.some(f=>!a[f]))throw Error('已确认条目缺必选项');citation(c,a)}}return s}
try{const cached=localStorage.getItem(key);if(cached)state=validate(JSON.parse(cached))}catch(e){$('error').textContent='暂存无法恢复：'+e.message}
function blank(){return Object.assign(Object.fromEntries(fields.map(f=>[f,''])),{heard:false,status:'draft',updated_at:null})}
function save(){try{localStorage.setItem(key,JSON.stringify(state));$('status').textContent='已暂存 · 已确认 '+Object.values(state.annotations).filter(a=>a.status==='confirmed').length+'/'+D.cases.length}catch(e){$('status').textContent='浏览器暂存失败，请下载 JSON'}}
function highlight(id,text,range){const p=$(id);p.replaceChildren(document.createTextNode(text.slice(0,range[0])));const m=document.createElement('mark');m.textContent=text.slice(...range)||'∅';p.append(m,document.createTextNode(text.slice(range[1])))}
function render(){const c=D.cases[state.index],a=state.annotations[c.id]||blank();$('progress').textContent=(state.index+1)+' / '+D.cases.length+' · '+a.status;$('audio').src=D.audio[c.audio_id];highlight('Atext',c.A,c.A_range);highlight('Btext',c.B,c.B_range);for(const f of fields)$(f).value=a[f];$('heard').checked=a.heard;$('annotator').value=state.annotator;$('error').textContent='';save()}
function record(){const id=D.cases[state.index].id,a=blank();for(const f of fields)a[f]=$(f).value;a.heard=$('heard').checked;a.updated_at=new Date().toISOString();state.annotations[id]=a;state.annotator=$('annotator').value;save()}
function citation(c,a){if(!a.quote.trim())return null;if(!['A','B'].includes(a.evidence_source))throw Error('请指定引文来源');const t=c[a.evidence_source],q=a.quote,start=t.indexOf(q),end=start+q.length;if(start<0||t.indexOf(q,start+1)>=0)throw Error('引文须为原句中能唯一定位的连续子串');const [lo,hi]=c[a.evidence_source+'_range'];if((start<hi&&end>lo)||(lo===hi&&start<lo&&lo<end))throw Error('引文不能与争议位置重叠或跨越空差异');return {source:a.evidence_source,range:[start,end],quote:q}}
for(const f of [...fields,'heard'])$(f).addEventListener('input',record);
$('annotator').addEventListener('input',()=>{state.annotator=$('annotator').value;save()});
$('prev').onclick=()=>{state.index=Math.max(0,state.index-1);render()};$('next').onclick=()=>{state.index=Math.min(D.cases.length-1,state.index+1);render()};
$('confirm').onclick=()=>{record();const c=D.cases[state.index],a=state.annotations[c.id];try{if(!state.annotator.trim())throw Error('请先填写标注人');if(!a.heard||!a.audibility||choices.some(f=>!a[f]))throw Error('请听音并填写全部选择项；不确定可以明确选择无法确定');a.citation=citation(c,a);a.status='confirmed';save();$('progress').textContent=(state.index+1)+' / '+D.cases.length+' · confirmed';$('error').textContent='本条已确认'}catch(e){$('error').textContent=e.message}};
$('save').onclick=()=>{state.annotator=$('annotator').value;const blob=new Blob([JSON.stringify(state,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='step_one_blind_annotations.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
$('import').onchange=async e=>{try{const f=e.target.files[0];if(!f)return;const incoming=validate(JSON.parse(await f.text()));if(Object.keys(state.annotations).length&&!confirm('导入将替换本页暂存进度，是否继续？'))return;state=incoming;render()}catch(e){$('error').textContent=e.message}};
render();
</script></html>'''


if __name__=='__main__':main()
