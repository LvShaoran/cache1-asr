'use strict';
const D=JSON.parse(document.getElementById('data').textContent);
const A=JSON.parse(document.getElementById('assets').textContent);
const $=id=>document.getElementById(id);
let page=0,selectedPage=null;
function side(delta,threshold,strict){
  if(strict?Math.abs(delta)<=threshold:Math.abs(delta)<threshold)return 'NONE';
  return delta>0?'R':'H';
}
function directions(r){return [
  r.text.status==='VALID'?side(r.text.delta,Number($('tt').value),false):'MISSING',
  r.q0.status==='VALID'?side(r.q0.delta,Number($('qt').value),true):'MISSING'
];}
function predict(r){
  const [t,q]=directions(r);
  if(t==='MISSING'||q==='MISSING')return '证据缺失/待处理';
  if(t==='NONE'&&q==='NONE')return '空';
  if($('method').value==='equal'&&t!=='NONE'&&q!=='NONE'&&t!==q)return '空（两路冲突）';
  const d=$('method').value==='q0_first'&&q!=='NONE'?q:t!=='NONE'?t:q;
  return d==='R'?'疑似错误':'预测正确';
}
function textElement(tag,text){const el=document.createElement(tag);el.textContent=text;return el;}
function render(){
  const rows=D.filter(r=>selectedPage!==null?r.page===selectedPage:
    (!$('only').checked||predict(r)==='疑似错误')&&(!$('meeting').value||r.meeting===$('meeting').value));
  const pages=Math.max(1,Math.ceil(rows.length/40));page=Math.max(0,Math.min(page,pages-1));
  $('count').textContent='符合条件 '+rows.length+' 条；这些是模型预测，等待人工核验。'+(selectedPage!==null?' 当前只显示原序号 '+selectedPage+'。':'');
  const view=$('rows');view.replaceChildren();
  for(const r of rows.slice(page*40,(page+1)*40)){
    const c=document.createElement('article');
    c.append(textElement('h3','#'+r.page+' '+predict(r)+' · '+r.meeting));
    c.append(textElement('p','reference：'+(r.reference||'∅')+' ／ hypothesis：'+(r.hypothesis||'∅')));
    const [td,qd]=directions(r);
    c.append(textElement('p','文本 R/H分：'+(r.text.score_reference??'不可用')+'/'+(r.text.score_hypothesis??'不可用')+
      '；分差：'+(r.text.delta??'不可用')+'，方向 '+td+'；q0 delta：'+(r.q0.delta??'不可用')+'，方向 '+qd));
    c.append(textElement('p',r.text.reason||r.text.error||r.text.status));
    const details=document.createElement('details');details.append(textElement('summary','原句与上下文证据'));
    const full=textElement('p','reference：'+r.reference_full+'\nhypothesis：'+r.hypothesis_full);full.style.whiteSpace='pre-wrap';details.append(full);
    for(const e of r.text.evidence||[])details.append(textElement('p',e.quote+' ｜ '+e.source.kind+' ｜ '+(e.source.speaker||[])+
      ' ｜ '+(e.source.start_sec??r.start)+'–'+(e.source.end_sec??r.end)+'s ｜ ASR可见性 '+e.asr_visible));
    c.append(details);
    const b=textElement('button','听原ASR片段');
    b.onclick=()=>{const a=$('audio');a.pause();a.src=A.find(x=>x.recording_id===r.audio_recording).path;
      a.onloadedmetadata=()=>{a.currentTime=r.start;a.play().catch(()=>{$('count').textContent='请点击播放器播放，并确认audio目录与页面放在一起。';});};
      a.ontimeupdate=()=>{if(a.currentTime>=r.end)a.pause();};};
    c.append(b);view.append(c);
  }
  $('pagination').textContent=(page+1)+' / '+pages;$('prev').disabled=page===0;$('next').disabled=page===pages-1;
}
for(const id of ['tt','qt','method','only','meeting'])$(id).onchange=()=>{page=0;selectedPage=null;render();};
$('prev').onclick=()=>{page--;render();};$('next').onclick=()=>{page++;render();};
function locate(n){
  if(!D.some(r=>r.page===n)){$('count').textContent='请输入1–'+D.length+'之间的原序号。';return;}
  selectedPage=n;page=0;$('lookup').value=n;render();
}
$('locate').onclick=()=>locate(Number($('lookup').value));
$('clear_lookup').onclick=()=>{selectedPage=null;page=0;render();};
function loadHash(){const match=location.hash.match(/^#case=(\d+)$/);if(match)locate(Number(match[1]));else render();}
window.addEventListener('hashchange',loadHash);loadHash();
