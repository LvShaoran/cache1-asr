(function(){
'use strict';
const C=window.ReannotationV2,$=id=>document.getElementById(id);
const data=JSON.parse($('dataset').textContent),seed=JSON.parse($('history-seed').textContent);
const key='idea1-two-stage-reannotation-v2:'+data.dataset_id;
let state=C.fresh(data,seed),index=0,knownStored=null,blocked=false,active=null,mode=null,audioCase=null,quoteView='A',speed=1;
let selections={A:null,B:null};
function notify(t,error=false){$('notice').textContent=t;$('notice').hidden=false;$('notice').classList.toggle('error',error)}
function stageNotice(phase,t,error=false){
 const el=$('stage'+phase+'Notice');el.textContent=t;el.hidden=false;el.classList.toggle('error',error);
 el.setAttribute('role',error?'alert':'status');
 el.scrollIntoView({block:'nearest'});
}
try{knownStored=localStorage.getItem(key);if(knownStored){state=C.validate(JSON.parse(knownStored),data);index=data.cases.findIndex(c=>c.candidate_id===state.last_candidate_id);}}
catch(e){blocked=true;notify('本机v2进度无法恢复，已停止自动覆盖。请导入保存的v2 JSON。'+e.message,true);}
const current=()=>data.cases[index],annotation=()=>C.get(state,current());
function persist(){
 state.last_candidate_id=current().candidate_id;state.updated_at=C.time();
 try{if(blocked)throw Error('自动保存不可用');if(localStorage.getItem(key)!==knownStored){blocked=true;throw Error('另一页面已修改v2进度，当前页停止覆盖，请导出当前JSON')}
  const text=JSON.stringify(state);localStorage.setItem(key,text);knownStored=text;$('storageStatus').textContent='v2进度已自动保存到本机';
 }catch(e){$('storageStatus').textContent='请导出JSON保存：'+e.message}
}
function touched(phase,field,value,change){
 $('stage'+phase+'Notice').hidden=true;
 const a=annotation();C.edit(a,phase,field,value);change();a.status=C.status(a);persist();progress();summaries();
}
function options(id,name,items,value,handler){
 $(id).replaceChildren();for(const [v,label] of items){const line=document.createElement('label'),input=document.createElement('input');
 line.className='option';input.type='radio';input.name=name;input.value=v;input.checked=value===v;
 input.addEventListener('click',()=>handler(v));line.append(input,document.createTextNode(label));$(id).append(line);}
}
const support=[['YES','发音相容'],['NO','发音不符'],['UNCERTAIN','无法确定']];
const confidence=[['HIGH','高'],['MEDIUM','中'],['LOW','低']];
const yn=[['YES','是'],['NO','否'],['UNCERTAIN','无法确定']];
const contextItems=[['SUPPORT_A','仅支持 A'],['SUPPORT_B','仅支持 B'],['BOTH_EXPLAINABLE','两者各有合理解释'],['BOTH_CONFLICT','上下文与两者均冲突'],['INSUFFICIENT','线索不足']];
const contextName=v=>Object.fromEntries(contextItems)[v]||'尚未填写';
function sentence(id,text,bounds){
 const view=id.slice(-1),chars=Array.from(text);selections[view]=null;$(id).replaceChildren();
 chars.forEach((ch,i)=>{
  if(i===bounds[0]&&bounds[0]===bounds[1]){const m=document.createElement('mark');m.textContent='∅';$(id).append(m);}
  if(i>=bounds[0]&&i<bounds[1]){const m=document.createElement('mark');m.textContent=ch;$(id).append(m);return;}
  const b=document.createElement('button');b.type='button';b.className='evidenceChar';b.textContent=ch;b.dataset.offset=i;b.setAttribute('aria-label','第'+(i+1)+'字：'+ch);b.setAttribute('aria-pressed','false');
  b.onclick=()=>{const s=selections[view];selections[view]=!s||s.complete?{start:i,end:i,complete:false}:{start:Math.min(s.start,i),end:Math.max(s.start,i),complete:true};updateSelection(view);};$(id).append(b);
 });
 if(bounds[0]===chars.length&&bounds[0]===bounds[1]){const m=document.createElement('mark');m.textContent='∅';$(id).append(m);}
 updateSelection(view);
}
function updateSelection(view){
 const s=selections[view],c=current(),text=Array.from(c[C.side(c,view)]);
 $('full'+view).querySelectorAll('button').forEach(b=>{const i=Number(b.dataset.offset),on=!!s&&s.start<=i&&i<=s.end;b.classList.toggle('selected',on);b.setAttribute('aria-pressed',String(on));});
 $('selection'+view).textContent=s?'已选：“'+text.slice(s.start,s.end+1).join('')+'”。'+(s.complete?'可点击“添加这段证据”。':'再点结束字选一段，或直接添加这一个字。'):'点一下线索的第一个字，再点最后一个字；黄色争议字不能选。';
 $('capture'+view).disabled=!s;
}
function mergedRange(list,lo,hi){
 if(hi<=lo)return;const last=list.at(-1);if(last&&lo>=last[0]&&lo<=last[1]+.03)last[1]=Math.max(hi,last[1]);else list.push([lo,hi]);
}
function samplePlayback(){
 if(!active)return;
 const audio=$('audio'),pos=audio.currentTime;
 if(!audio.seeking&&pos>=active.last&&pos-active.last<=2.5){
  const c=data.cases.find(x=>x.candidate_id===active.id),lo=Math.max(0,active.offset+active.last),hi=Math.min(c.duration_sec,active.offset+pos);
  mergedRange(active.event.actual_ranges,lo,hi);
 }
 active.last=pos;active.event.last_observed_at=C.time();
}
function closePlayback(reason='pause'){
 if(!active)return;samplePlayback();active.event.ended_at=C.time();active.event.end_reason=reason;active=null;persist();
}
function loadAudio(nextMode){
 const c=current(),audio=$('audio');
 if(nextMode==='LOCAL'&&!c.local_audio.available){notify('本条没有可用局部定位。可标“局部不可判断”，或听完整音频辅助。',true);return false;}
 audio.pause();closePlayback('source_change');mode=nextMode;audioCase=c.candidate_id;
 audio.src=nextMode==='LOCAL'?c.local_audio.audio_data:c.audio_data;audio.load();audio.playbackRate=speed;
 $('playMode').textContent=nextMode==='LOCAL'?'当前：局部片段 '+c.local_audio.seconds.map(x=>x.toFixed(3)).join('–')+' 秒（原音频坐标）':'当前：完整原音频 0–'+c.duration_sec.toFixed(3)+' 秒；辅助听音会记录';
 return true;
}
async function play(nextMode){try{
 if(mode!==nextMode||audioCase!==current().candidate_id){if(!loadAudio(nextMode))return;}
 else{$('audio').pause();closePlayback('replay');$('audio').currentTime=0;}
 await $('audio').play();
}catch(e){notify('播放失败，请在本机浏览器打开完整HTML：'+e.message,true)}}
$('audio').addEventListener('play',()=>{
 closePlayback('new_play');const c=current(),a=annotation(),offset=mode==='LOCAL'?c.local_audio.seconds[0]:0;
 const ev={at:C.time(),mode,phase:a.stage1.first?'AFTER_STAGE1':'BEFORE_STAGE1',context_viewed:a.context_views.length>0,
  requested_range:mode==='LOCAL'?C.clone(c.local_audio.seconds):[0,c.duration_sec],actual_ranges:[],speed:$('audio').playbackRate,
  history_viewed:a.history_views.length>0,ended_at:null};
 a.playback.push(ev);active={id:c.candidate_id,event:ev,offset,last:$('audio').currentTime};persist();
});
$('audio').addEventListener('timeupdate',()=>{samplePlayback();if(active)persist()});
$('audio').addEventListener('seeking',()=>{if(active){active.event.seeks=active.event.seeks||[];active.event.seeks.push({at:C.time(),from:active.offset+active.last,to:active.offset+$('audio').currentTime});active.last=$('audio').currentTime}});
$('audio').addEventListener('seeked',()=>{if(active)active.last=$('audio').currentTime});
$('audio').addEventListener('pause',()=>closePlayback('pause'));
$('audio').addEventListener('ended',()=>closePlayback('ended'));
$('audio').addEventListener('error',()=>notify('音频播放失败，可选择“局部不可判断”并记录原因。',true));
$('playLocal').onclick=()=>play('LOCAL');$('playFull').onclick=()=>play('FULL');$('pause').onclick=()=>$('audio').pause();
options('speedOptions','speed',[['0.8','0.8×'],['1','1×'],['1.2','1.2×']],'1',v=>{samplePlayback();if(active)active.event.speed_changes=(active.event.speed_changes||[]).concat({at:C.time(),speed:Number(v),audio_time:active.offset+$('audio').currentTime});speed=Number(v);$('audio').playbackRate=speed;persist()});

function progress(){
 const all=data.cases.map(c=>C.get(state,c)),n1=all.filter(a=>a.stage1.submitted).length,n2=all.filter(a=>a.stage2.submitted).length,n=all.filter(a=>a.status==='COMPLETE').length;
 $('progressText').textContent='第一阶段 '+n1+'/120 · 第二阶段 '+n2+'/120 · 整条完成 '+n+'/120';$('progress').value=n;
 const old=Object.values(state.history.annotations);$('historyCounts').textContent='历史：'+old.filter(a=>a.status==='confirmed').length+'条已确认 / '+old.filter(a=>a.status==='draft').length+'条草稿；不计入v2进度';
 $('recordStatus').textContent={NOT_REANNOTATED:'尚未复标',IN_PROGRESS:'复标草稿',STAGE1_COMPLETE:'第一阶段完成',COMPLETE:'两阶段完成'}[annotation().status];
 $('list').replaceChildren();data.cases.forEach((c,i)=>{const b=document.createElement('button'),a=C.get(state,c);b.textContent=i+1;b.setAttribute('aria-label','打开第'+(i+1)+'条');
 b.classList.toggle('active',i===index);b.classList.toggle('complete',a.status==='COMPLETE');b.classList.toggle('partial',a.status==='STAGE1_COMPLETE'||a.status==='IN_PROGRESS');b.onclick=()=>go(i);$('list').append(b)});
}
function recordHistory(kind){
 const a=annotation();a.history_views.push({at:C.time(),kind,before_stage1_first:!a.stage1.first,before_stage2_first:!a.stage2.first,stage1_submitted:a.stage1.submitted,stage2_submitted:a.stage2.submitted});persist();
}
function oldAB(){const c=current(),a=state.history.annotations[c.candidate_id];return {A:a[C.side(c,'A')+'_supported'],B:a[C.side(c,'B')+'_supported']};}
function neutral(s){const c=current();return String(s).replace(/reference/gi,'候选 '+(c.a_side==='reference'?'A':'B')).replace(/hypothesis/gi,'候选 '+(c.a_side==='hypothesis'?'A':'B'));}
const labels={notes:'旧备注',heard_content:'旧实际听到的内容',heard_pronunciation:'旧听感拼音',accent_description:'旧口音说明',second_review_reason:'旧第二人复核原因',
 accent_present:'口音／方言',needs_context:'需要上下文',needs_external_identity:'需要外部身份信息',name_homophone_ambiguity:'人名同音字形风险',second_review_required:'需要第二人复核',
 audibility:'旧听清程度',annotator_confidence:'旧版整段判断置信度',tags:'旧现象标签',reviewed_audio:'旧版已听音',status:'历史状态',updated_at:'旧版保存时间'};
const translated={YES:'是',NO:'否',UNCERTAIN:'无法确定',HIGH:'高',MEDIUM:'中',LOW:'低',CLEAR:'清楚',PARTIAL:'部分不清楚',UNINTELLIGIBLE:'难以辨认',confirmed:'已确认',draft:'草稿'};
function historyContent(){
 const a=state.history.annotations[current().candidate_id];$('historyContent').replaceChildren();const p=document.createElement('p');p.textContent='旧版两侧判断：'+C.display(oldAB());$('historyContent').append(p);
 for(const [key,value] of Object.entries(a)){
  if(['reference_supported','hypothesis_supported','audio_support'].includes(key))continue;
  const line=document.createElement('p');line.textContent=(labels[key]||key)+'：'+neutral(value===null?'未填写':Array.isArray(value)?value.join('、'):translated[value]||value);$('historyContent').append(line);
 }
}
function descriptions(){
 const d=annotation().descriptions;$('inheritLegacy').checked=d.inherit_legacy;$('notesAppend').value=d.notes_append;$('descriptionFields').replaceChildren();
 const enumFields={audibility:[[null,'未补充'],['CLEAR','清楚'],['PARTIAL','部分不清楚'],['UNINTELLIGIBLE','难以辨认']]};
 for(const key of Object.keys(C.Old.detailChoices)){if(key!=='annotator_confidence')enumFields[key]=[[null,'未补充'],...yn];}
 for(const [key,items] of Object.entries(enumFields)){
  const wrap=document.createElement('div'),title=document.createElement('b'),opts=document.createElement('div');title.textContent=(labels[key]||key)+'（补充）';opts.className='options';
  for(const [v,label]of items){const l=document.createElement('label'),r=document.createElement('input');l.className='option';r.type='radio';r.name='description_'+key;r.value=v===null?'':v;r.checked=(d.fields[key]??null)===v;r.onchange=()=>{if(v===null)delete d.fields[key];else d.fields[key]=v;persist()};l.append(r,document.createTextNode(label));opts.append(l);}
  wrap.append(title,opts);$('descriptionFields').append(wrap);
 }
 for(const key of [...C.Old.detailText,'notes']){const l=document.createElement('label'),t=document.createElement('textarea');l.className='block';l.textContent=(labels[key]||key)+'（补充／更正）';t.value=d.fields[key]||'';t.oninput=()=>{d.fields[key]=t.value;persist()};l.append(t);$('descriptionFields').append(l);}
 $('tags').replaceChildren();for(const tag of C.Old.tags){const l=document.createElement('label'),box=document.createElement('input');l.className='option';box.type='checkbox';box.checked=d.tags.includes(tag);box.onchange=()=>{d.tags=Array.from($('tags').querySelectorAll('input:checked')).map(x=>x.value);persist()};box.value=tag;l.append(box,document.createTextNode(tag));$('tags').append(l);}
}
function summaries(){
 const a=annotation();$('s1Summary').textContent=C.display(a.stage1.draft)+(a.stage1.first?' · 首次答案已保留，修订 '+a.stage1.revisions.length+' 次':'');
 $('comparison').hidden=a.status!=='COMPLETE';$('descriptionEditor').hidden=!(a.status==='COMPLETE'||!$('historyContent').hidden);
 if(a.status==='COMPLETE'){
  if(!a.history_views.some(x=>x.kind==='AUTO_COMPARISON_AFTER_COMPLETE'))recordHistory('AUTO_COMPARISON_AFTER_COMPLETE');
  const first=a.stage1.first.answer,s2=a.stage2.draft;
  $('comparisonText').textContent='首次局部发音：'+C.display(first)+'；当前发音：'+C.display(a.stage1.draft)+'；上下文：'+contextName(s2.judgment)+'；综合：'+C.display(s2.integrated)+'。依据：'+(s2.reason||'线索不足')+'。旧版整段判断：'+C.display(oldAB())+'。';
 }
}
function renderEvidence(){
 const a=annotation(),d=a.stage2.draft;$('evidenceList').replaceChildren();d.text_evidence.forEach((e,i)=>{const el=document.createElement('article'),p=document.createElement('p'),b=document.createElement('button');p.textContent='候选'+e.view+'原句 ['+e.range.join(',')+')：“'+e.quote+'”';b.textContent='移除此引文';b.onclick=()=>touched(2,'remove_evidence',i,()=>{d.text_evidence.splice(i,1);renderEvidence()});el.append(p,b);$('evidenceList').append(el)});
}
function renderStage2(){
 const c=current(),a=annotation(),d=a.stage2.draft;
 const visible=!!a.stage1.first;$('stage2').hidden=!visible;
 if(!visible){$('fullA').replaceChildren();$('fullB').replaceChildren();return;}
 a.context_views.push({at:C.time(),scope:'FULL_SINGLE_SENTENCE_BOTH_VIEWS',ranges:{A:[0,Array.from(c[C.side(c,'A')]).length],B:[0,Array.from(c[C.side(c,'B')]).length]},stage1_revision:a.stage1.revisions.length,asr_visibility:c.context_metadata.asr_visibility});persist();
 $('contextScope').textContent='仅有本句；没有可用的额外多轮上下文。';$('asrVisibility').textContent='ASR当时是否能获得本页文字线索：'+({VISIBLE:'可见',INVISIBLE:'不可见',UNKNOWN:'未知'}[c.context_metadata.asr_visibility])+'（按已有元数据记录，不由标注者猜测）';
 for(const l of ['A','B'])sentence('full'+l,c[C.side(c,l)],c.span[C.side(c,l)+'_char_range']);
 options('contextJudgment','contextJudgment',contextItems,d.judgment,v=>touched(2,'judgment',v,()=>d.judgment=v));
 options('evidenceSource','evidenceSource',[['TEXT','文字线索'],['AUDIO','整段听音'],['BOTH','文字与听音'],['NONE','没有可区分线索']],d.evidence_source,v=>touched(2,'evidence_source',v,()=>d.evidence_source=v));
 options('quoteView','quoteView',[['A','引自 A 句'],['B','引自 B 句']],quoteView,v=>quoteView=v);
 options('s2Confidence','s2Confidence',confidence,d.confidence,v=>touched(2,'confidence',v,()=>d.confidence=v));
 options('integratedMode','integratedMode',[['SAME_STAGE1','同第一阶段（明确沿用本轮两侧答案）'],['INDEPENDENT','根据完整信息分别判断']],d.integrated.mode,v=>touched(2,'integrated_mode',v,()=>{
  d.integrated.mode=v;if(v==='SAME_STAGE1'){d.integrated.A=a.stage1.draft.A;d.integrated.B=a.stage1.draft.B;d.integrated.copied_stage1_revision=a.stage1.revisions.length;}renderIntegrated();
 }));
 renderIntegrated();for(const [id,value] of Object.entries({contextReason:d.reason,audioStart:d.audio_evidence.start,audioEnd:d.audio_evidence.end,audioHeard:d.audio_evidence.heard,integratedNotes:d.integrated.notes}))$(id).value=value;
 $('hearingTags').replaceChildren();for(const tag of C.hearingTags){const label=document.createElement('label'),box=document.createElement('input');label.className='option';box.type='checkbox';box.value=tag;box.checked=(d.audio_evidence.tags||[]).includes(tag);
  box.onchange=()=>{const tags=Array.from($('hearingTags').querySelectorAll('input:checked')).map(x=>x.value);touched(2,'audio_hearing_tags',tags,()=>d.audio_evidence.tags=tags);};label.append(box,document.createTextNode(tag));$('hearingTags').append(label);}
 renderEvidence();
}
function renderIntegrated(){
 const d=annotation().stage2.draft;for(const l of ['A','B'])options('integrated'+l,'integrated'+l,[['YES','完整信息下允许'],['NO','完整信息下不允许'],['UNCERTAIN','无法确定']],d.integrated[l],v=>touched(2,'integrated_'+l,v,()=>{
  d.integrated[l]=v;d.integrated.mode='INDEPENDENT';d.integrated.copied_stage1_revision=null;
  document.querySelector('input[name="integratedMode"][value="INDEPENDENT"]').checked=true;
 }));
}
function render(){
 $('stage1Notice').hidden=true;$('stage2Notice').hidden=true;$('quoteNotice').hidden=true;
 const c=current(),a=annotation(),d=a.stage1.draft;$('position').textContent='第 '+(index+1)+' / 120 条';$('annotator').value=state.annotator;
 $('historyContent').hidden=true;$('historyContent').replaceChildren();$('toggleHistory').textContent='查看历史资料（记录查看时点）';
 $('localInfo').textContent=c.local_audio.available?'已有定位：'+c.local_audio.seconds.map(v=>v.toFixed(3)).join('–')+'秒，保留相邻声音。'+(c.local_audio.caution==='INSERTION_OR_DELETION_ESTIMATED'?'插入／删除定位由邻字估计，若目标截断或定位不准请标局部不可判断。':'强制对齐仅供定位，请核对目标是否完整。'):'本条局部定位不可用：'+c.local_audio.reason+'。可标“局部不可判断”，或明确播放整段辅助。';
 $('playLocal').disabled=!c.local_audio.available;
 if(audioCase!==c.candidate_id){if(c.local_audio.available)loadAudio('LOCAL');else{mode=null;audioCase=c.candidate_id;$('audio').removeAttribute('src');$('audio').load();$('playMode').textContent='无可靠局部音频，未自动改播整段。';}}
 for(const l of ['A','B']){
  const text=c.span[C.side(c,l)+'_span'];$('local'+l).textContent=text||'∅ 此位置没有说出这个词／没有这一次重复';
  options('s1'+l,'s1'+l,support,d[l],v=>touched(1,l,v,()=>d[l]=v));
 }
 options('localQuality','localQuality',[['VALID','定位有效，目标完整'],['UNUSABLE','局部不可判断'],['UNSURE','定位／目标完整性无法确定']],d.local_quality,v=>touched(1,'local_quality',v,()=>d.local_quality=v));
 options('s1Confidence','s1Confidence',confidence,d.confidence,v=>touched(1,'confidence',v,()=>d.confidence=v));
 $('localIssue').value=d.local_issue;$('heardNote').value=d.heard_note;
 $('previous').disabled=index===0;$('next').disabled=index===119;
 renderStage2();descriptions();summaries();progress();
}
function go(i){if(!Number.isInteger(i)||i<0||i>=120)return;$('audio').pause();closePlayback('navigation');index=i;persist();render();}
for(const [id,phase,field]of [['localIssue',1,'local_issue'],['heardNote',1,'heard_note'],['contextReason',2,'reason']]){
 $(id).oninput=()=>{const value=$(id).value;touched(phase,field,value,()=>annotation()[phase===1?'stage1':'stage2'].draft[field]=value)};
}
for(const [id,field]of [['audioStart','start'],['audioEnd','end'],['audioHeard','heard']])$(id).oninput=()=>{const v=$(id).value;touched(2,'audio_evidence_'+field,v,()=>annotation().stage2.draft.audio_evidence[field]=v)};
$('integratedNotes').oninput=()=>{const v=$('integratedNotes').value;touched(2,'integrated_notes',v,()=>annotation().stage2.draft.integrated.notes=v)};
$('submitStage1').onclick=()=>{try{$('audio').pause();closePlayback('stage1_submission');C.submit1(annotation(),current());persist();renderStage2();summaries();progress();stageNotice(1,'第一阶段已完成，首次答案已保留。现在可以查看下方完整单句。'+$('storageStatus').textContent)}catch(e){stageNotice(1,'尚未完成第一阶段：'+e.message+'。当前填写保留为草稿；'+$('storageStatus').textContent,true)}};
$('submitStage2').onclick=()=>{try{$('audio').pause();closePlayback('stage2_submission');C.submit2(annotation(),current());persist();descriptions();summaries();progress();stageNotice(2,'本条两阶段已完成，可继续下一条。'+$('storageStatus').textContent)}catch(e){stageNotice(2,'尚未完成第二阶段：'+e.message+'。当前填写保留为草稿；'+$('storageStatus').textContent,true)}};
function quoteNotice(t,error=false){const el=$('quoteNotice');el.textContent=t;el.hidden=false;el.classList.toggle('error',error);el.scrollIntoView({block:'nearest'});}
function addEvidence(e){C.validateEvidence(e,current());touched(2,'add_evidence',e,()=>{annotation().stage2.draft.text_evidence.push(e);renderEvidence()});$('quoteInput').value='';quoteNotice('原句证据已添加。');}
$('addQuote').onclick=()=>{try{addEvidence(C.locateQuote(current(),quoteView,$('quoteInput').value))}catch(e){quoteNotice(e.message,true)}};
for(const l of ['A','B'])$('capture'+l).onclick=()=>{try{
 const s=selections[l];C.need(s,'请先点击原句中的线索文字');const range=[s.start,s.end+1],quote=Array.from(current()[C.side(current(),l)]).slice(...range).join('');
 addEvidence({view:l,quote,range,source:'TRANSCRIPT_VIEW'});selections[l]=null;updateSelection(l);$('selection'+l).textContent='已添加：“'+quote+'”。可继续选取另一处线索。';
}catch(e){$('selection'+l).textContent=e.message;quoteNotice(e.message,true)}};
$('toggleHistory').onclick=()=>{const opening=$('historyContent').hidden;if(opening){recordHistory('MANUAL_OPEN');historyContent();descriptions();}$('historyContent').hidden=!opening;$('toggleHistory').textContent=opening?'收起历史资料':'查看历史资料（记录查看时点）';summaries()};
$('inheritLegacy').onchange=()=>{annotation().descriptions.inherit_legacy=$('inheritLegacy').checked;persist()};
$('notesAppend').oninput=()=>{annotation().descriptions.notes_append=$('notesAppend').value;persist()};
$('annotator').oninput=()=>{state.annotator=$('annotator').value;persist()};
$('previous').onclick=()=>go(index-1);$('next').onclick=()=>go(index+1);$('jumpButton').onclick=()=>go(Number($('jump').value)-1);
$('nextPending').onclick=()=>{const order=Array.from({length:120},(_,n)=>(index+1+n)%120),i=order.find(i=>C.get(state,data.cases[i]).status!=='COMPLETE');if(i!==undefined)go(i);else notify('120条均已完成，请导出v2 JSON。')};
function download(obj){const url=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)+'\n'],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='idea1_reannotation_v2_1-120_'+C.time().replace(/[:.]/g,'-')+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('exportJson').onclick=()=>{try{$('audio').pause();closePlayback('export');persist();download(C.exportState(state,data));notify('已导出独立v2 JSON；未完成第二阶段的条目也已保留。')}catch(e){notify('导出失败：'+e.message,true)}};
$('importJson').onclick=()=>$('importFile').click();
$('importFile').onchange=async()=>{
 try{const f=$('importFile').files[0];if(!f)return;C.need(f.size<50*1024*1024,'JSON过大，请选择标注导出文件');const incoming=JSON.parse(await f.text());
  $('audio').pause();closePlayback('import');const next=C.importState(incoming,state,data);
  if(incoming.schema_version==='2.0.0'&&Object.values(state.reannotations).some(a=>a.stage1.first||a.stage2.first)&&!confirm('导入v2会替换当前新版进度。请先导出备份，是否继续？'))return;
  state=next;index=data.cases.findIndex(c=>c.candidate_id===state.last_candidate_id);knownStored=localStorage.getItem(key);blocked=false;audioCase=null;persist();render();
  notify(incoming.schema_version==='2.0.0'?'已恢复v2进度、首次答案和修订记录。':'旧120条历史已通过样本、差异、音频与A/B映射校验；本轮答案未预填、原复标进度保留。');
 }catch(e){notify('导入失败，现有进度保持不变：'+e.message,true)}finally{$('importFile').value='';}
};
window.addEventListener('pagehide',()=>{samplePlayback();closePlayback('pagehide');persist()});
render();
})();
