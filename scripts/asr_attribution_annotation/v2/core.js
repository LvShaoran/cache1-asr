(function(root){
'use strict';
const Old=typeof module!=='undefined'&&module.exports?require('../core.js'):root.AnnotationCore;
const choices=[null,'YES','NO','UNCERTAIN'],conf=[null,'HIGH','MEDIUM','LOW'];
const ctxChoices=[null,'SUPPORT_A','SUPPORT_B','BOTH_EXPLAINABLE','BOTH_CONFLICT','INSUFFICIENT'];
const hearingTags=['方言／口音','多人重叠说话','模糊不清','背景噪声','语速快／连读','口吃／重复','声音截断','发音清楚','其他'];
const clone=x=>JSON.parse(JSON.stringify(x));
const canonical=x=>JSON.stringify(x,(_,v)=>v&&typeof v==='object'&&!Array.isArray(v)?Object.fromEntries(Object.keys(v).sort().map(k=>[k,v[k]])):v);
const need=(x,msg)=>{if(!x)throw Error(msg)};
const time=()=>new Date().toISOString();
const side=(c,l)=>Old.sideFor(c.a_side,l);
const meta=c=>({...Object.fromEntries(Object.entries(c).filter(([k])=>!['audio_data','local_audio'].includes(k))),local_audio:Object.fromEntries(Object.entries(c.local_audio).filter(([k])=>k!=='audio_data'))});
function stage1(){return {A:null,B:null,local_quality:null,local_issue:'',heard_note:'',confidence:null};}
function stage2(){return {judgment:null,evidence_source:null,text_evidence:[],audio_evidence:{start:'',end:'',heard:'',tags:[]},reason:'',confidence:null,
 integrated:{mode:null,A:null,B:null,notes:'',copied_stage1_revision:null}};}
function blank(){return {status:'NOT_REANNOTATED',stage1:{draft:stage1(),submitted:false,first:null,revisions:[]},
 stage2:{draft:stage2(),submitted:false,first:null,revisions:[]},history_views:[],context_views:[],playback:[],
 descriptions:{inherit_legacy:true,tags:[],fields:{},notes_append:''},edits:[],updated_at:null};}
function checkIdentity(input,data,legacy){
 need(input&&typeof input==='object','标注文件格式错误');
 need(input.dataset_id===(legacy?data.legacy_dataset_id:data.dataset_id),'样本集不匹配');
 need(input.source_sha256===data.source_sha256,'候选清单哈希不匹配');
 need(Array.isArray(input.cases)&&input.cases.length===120,'必须包含原120条样本及映射');
 const by=new Map(input.cases.map(c=>[c.candidate_id,c]));need(by.size===120,'样本ID重复');
 for(const c of data.cases){const x=by.get(c.candidate_id);need(x,'缺少样本 '+c.candidate_id);
  for(const k of ['candidate_id','recording_id','audio_sha256','a_side','reference','hypothesis','span'])
   need(canonical(x[k])===canonical(c[k]),'音频、A/B映射或差异范围不匹配：'+c.page_index+' / '+k);
  if(!legacy)need(x.difference_id===c.difference_id,'差异ID不匹配');
 }
}
function checkLegacy(input,data){
 checkIdentity(input,data,true);
 Old.validate(input,{dataset_id:data.legacy_dataset_id,cases:data.cases});
 need(Object.keys(input.annotations).length===120,'旧文件须包含120条历史标注');
 return clone(input);
}
function fresh(data,history){checkLegacy(history,data);return {schema_version:'2.0.0',dataset_id:data.dataset_id,source_sha256:data.source_sha256,
 annotation_scope:'two_stage_local_pronunciation_then_context',annotator:'',updated_at:null,last_candidate_id:data.cases[0].candidate_id,
 cases:data.cases.map(meta),history:clone(history),history_imports:[],history_archive:[],reannotations:Object.fromEntries(data.cases.map(c=>[c.candidate_id,blank()]))};}
function get(state,c){return state.reannotations[c.candidate_id];}
function derive(c,a){return Old.derive(a[c.a_side==='reference'?'A':'B'],a[c.a_side==='hypothesis'?'A':'B']);}
function display(a){if(a.A===null||a.B===null)return '尚未完成两侧判断';if(a.A==='UNCERTAIN'||a.B==='UNCERTAIN')return '存在无法确定的一侧';
 return a.A==='YES'?(a.B==='YES'?'A、B 均相容':'仅 A 相容'):(a.B==='YES'?'仅 B 相容':'A、B 均不相容');}
function exposure(a,c){
 const ranges=a.playback.flatMap(e=>e.actual_ranges).map(r=>[...r]).sort((x,y)=>x[0]-y[0]),union=[];
 for(const r of ranges){const last=union.at(-1);if(last&&r[0]<=last[1]+.02)last[1]=Math.max(last[1],r[1]);else union.push(r);}
 const covered=union.reduce((n,r)=>n+r[1]-r[0],0);
 return {history_viewed:a.history_views.length>0,context_viewed:a.context_views.length>0,
 full_audio_accessed:a.playback.some(e=>e.mode==='FULL'&&e.actual_ranges.some(x=>x[1]>x[0])),
 full_audio_completed:!!c&&covered>=c.duration_sec*.98,coverage_seconds:covered,actual_playback:clone(a.playback)};
}
function hasPlayed(a){return a.playback.some(e=>e.actual_ranges.some(x=>x[1]>x[0]));}
function validateStage1(d,c,a,requirePlayed=true){
 need(['A','B'].every(k=>choices.includes(d[k])&&d[k]!==null),'请分别勾选A、B的发音判断');
 need(['VALID','UNUSABLE','UNSURE'].includes(d.local_quality),'请填写局部定位是否可判断');
 need(conf.includes(d.confidence)&&d.confidence,'请填写第一阶段置信度');
 for(const k of ['local_issue','heard_note'])need(typeof d[k]==='string'&&d[k].length<=20000,'听感说明无效');
 if(!c.local_audio.available)need(d.local_quality!=='VALID','本条无有效局部定位，请标局部不可判断或无法确定，可听整段辅助');
 if(requirePlayed)need(hasPlayed(a)||d.local_quality==='UNUSABLE','请先播放音频；无法播放/定位时可明确标局部不可判断');
}
function validateEvidence(e,c){
 need(['A','B'].includes(e.view)&&typeof e.quote==='string'&&e.quote.trim(),'请选择证据视图并填写原句片段');
 const s=side(c,e.view),text=Array.from(c[s]),bounds=c.span[s+'_char_range'];
 need(Array.isArray(e.range)&&e.range.length===2&&e.range.every(Number.isInteger),'引文坐标无效');
 const [lo,hi]=e.range;need(0<=lo&&lo<hi&&hi<=text.length&&text.slice(lo,hi).join('')===e.quote,'引文与原句位置不匹配');
 need(!((lo<bounds[1]&&hi>bounds[0])||(bounds[0]===bounds[1]&&lo<bounds[0]&&bounds[0]<hi)),'争议文字自身不能作为区分依据，请选择争议外的线索');
 return true;
}
function locateQuote(c,view,quote){
 const text=c[side(c,view)],at=text.indexOf(quote);need(quote.trim()&&at>=0&&text.indexOf(quote,at+1)<0,'请选取可定位的原句片段；重复引文请在原句中直接选取');
 const lo=Array.from(text.slice(0,at)).length,e={view,quote,range:[lo,lo+Array.from(quote).length],source:'TRANSCRIPT_VIEW'};
 validateEvidence(e,c);return e;
}
function validateStage2(d,c){
 need(ctxChoices.includes(d.judgment)&&d.judgment,'请勾选上下文结论');
 need(['TEXT','AUDIO','BOTH','NONE'].includes(d.evidence_source),'请勾选依据来源');
 need(conf.includes(d.confidence)&&d.confidence,'请填写上下文阶段置信度');
 need(typeof d.reason==='string'&&d.reason.length<=20000,'上下文理由无效');
 need(Array.isArray(d.text_evidence),'引文格式错误');d.text_evidence.forEach(e=>validateEvidence(e,c));
 if(['SUPPORT_A','SUPPORT_B','BOTH_CONFLICT'].includes(d.judgment)){
  need(d.reason.trim(),'上下文可区分时请填写简短理由');
  need(d.evidence_source!=='NONE','请记录文字或听音依据');
 }
 if(['TEXT','BOTH'].includes(d.evidence_source))need(d.text_evidence.length>0,'请选取至少一处原句证据');
 if(['AUDIO','BOTH'].includes(d.evidence_source)){
  const e=d.audio_evidence,hasStart=e.start!==''&&e.end!=='';
  need(typeof e.heard==='string','听感格式错误');
  const describingOnly=['INSUFFICIENT','BOTH_EXPLAINABLE'].includes(d.judgment);
  need(e.heard.trim()||hasStart||(describingOnly&&e.tags?.length),'请补充具体听音线索或音频位置；方言、重叠等听感标签不能说明哪一侧正确');
  if(e.start!==''||e.end!==''){const lo=Number(e.start),hi=Number(e.end);need(hasStart&&Number.isFinite(lo+hi)&&0<=lo&&lo<hi&&hi<=c.duration_sec,'音频证据范围无效');}
 }
 validateHearingTags(d.audio_evidence);
 const x=d.integrated;need(x&&['SAME_STAGE1','INDEPENDENT'].includes(x.mode),'请选择综合判断：同第一阶段或分别作答');
 need(['A','B'].every(k=>choices.includes(x[k])&&x[k]!==null),'请完成综合判断的A、B两侧');
 need(typeof x.notes==='string'&&x.notes.length<=20000,'综合说明无效');
}
function validateHearingTags(e){if(e.tags!==undefined)need(Array.isArray(e.tags)&&e.tags.every(t=>hearingTags.includes(t))&&new Set(e.tags).size===e.tags.length,'听感标签无效');}
function status(a){return a.stage1.submitted&&a.stage2.submitted?'COMPLETE':a.stage1.submitted?'STAGE1_COMPLETE':a.stage1.first||a.stage2.first||canonical(a.stage1.draft)!==canonical(stage1())?'IN_PROGRESS':'NOT_REANNOTATED';}
function edit(a,phase,field,value){
 const target=phase===1?a.stage1:a.stage2;
 if(target.first)a.edits.push({at:time(),phase,field,before:clone(target.draft),after_value:clone(value),context_already_viewed:a.context_views.length>0});
 target.submitted=false;
 if(phase===1&&a.stage2.submitted){a.stage2.submitted=false;a.edits.push({at:time(),phase:2,field:'invalidated_after_stage1_edit'});}
 a.updated_at=time();a.status=status(a);
}
function submit1(a,c){
 validateStage1(a.stage1.draft,c,a);const entry={at:time(),answer:clone(a.stage1.draft),exposure:exposure(a,c),revision:a.stage1.revisions.length+1};
 a.stage1.revisions.push(entry);if(!a.stage1.first)a.stage1.first=clone(entry);a.stage1.submitted=true;
 a.updated_at=entry.at;a.status=status(a);return entry;
}
function submit2(a,c){
 need(a.stage1.submitted,'请先保存有效的第一阶段答案');validateStage2(a.stage2.draft,c);
 const x=a.stage2.draft.integrated;
 if(x.mode==='SAME_STAGE1')need(x.A===a.stage1.draft.A&&x.B===a.stage1.draft.B&&x.copied_stage1_revision===a.stage1.revisions.length,'第一阶段已变更，请重新勾选“同第一阶段”或独立填写综合判断');
 const entry={at:time(),answer:clone(a.stage2.draft),stage1_revision:a.stage1.revisions.length,exposure:exposure(a,c)};
 a.stage2.revisions.push(entry);if(!a.stage2.first)a.stage2.first=clone(entry);a.stage2.submitted=true;a.updated_at=entry.at;a.status=status(a);
}
function analyze(a,c){
 const first=a.stage1.first,second=a.stage2.first;
 if(!first)return {classification:'NOT_REANNOTATED',local_only:false,stage1_audio_support:null,integrated_support:null};
 const d=first.answer,e=first.exposure;
 const localOnly=d.local_quality==='VALID'&&!e.history_viewed&&!e.context_viewed&&!e.full_audio_accessed&&!e.full_audio_completed&&e.actual_playback.some(x=>x.mode==='LOCAL'&&x.actual_ranges.some(r=>r[1]>r[0]));
 const resolved=d.A!=='UNCERTAIN'&&d.B!=='UNCERTAIN';
 const integrated=second?second.answer.integrated:null,afterResolved=integrated&&integrated.A!=='UNCERTAIN'&&integrated.B!=='UNCERTAIN';
 let classification=localOnly&&resolved?'LOCAL_PRONUNCIATION_RESOLVED':localOnly&&!resolved&&afterResolved?'RESOLVED_AFTER_CONTEXT':!localOnly?'STAGE1_EXPOSURE_OR_LOCALIZATION_LIMIT':'STILL_UNCERTAIN_OR_PARTIAL';
 return {classification,local_only:localOnly,stage1_audio_support:derive(c,d),integrated_support:integrated?derive(c,integrated):null,
  stage1_first_AB:{A:d.A,B:d.B},integrated_first_AB:integrated?{A:integrated.A,B:integrated.B}:null,
  context_first:second?second.answer.judgment:null,answers_changed_after_context:!!integrated&&(d.A!==integrated.A||d.B!==integrated.B),
  resolved_after_more_information:!resolved&&!!afterResolved,
  candidate_disambiguated_after_context:!!integrated&&d.A==='YES'&&d.B==='YES'&&((integrated.A==='YES'&&integrated.B==='NO')||(integrated.A==='NO'&&integrated.B==='YES')),
  history_before_stage1:e.history_viewed,full_audio_before_stage1:e.full_audio_accessed,full_audio_completed_before_stage1:e.full_audio_completed,context_before_stage1:e.context_viewed,
  context_visible_metadata:c.context_metadata,final_verdict_not_inferred:true};
}
function validate(state,data){
 checkIdentity(state,data,false);need(state.schema_version==='2.0.0'&&state.annotation_scope==='two_stage_local_pronunciation_then_context','不支持的v2版本或范围');
 need(typeof state.annotator==='string'&&state.annotator.length<=300,'标注人无效');checkLegacy(state.history,data);
 need(Array.isArray(state.history_archive)&&Array.isArray(state.history_imports),'历史导入记录无效');
 state.history_archive.forEach(x=>checkLegacy(x.history,data));
 need(state.reannotations&&Object.keys(state.reannotations).length===120,'复标记录必须覆盖120条');
 need(data.cases.some(c=>c.candidate_id===state.last_candidate_id),'续标位置无效');
 for(const c of data.cases){
  const a=get(state,c);need(a&&a.stage1&&a.stage2,'缺少复标条目');
  for(const k of ['history_views','context_views','playback','edits'])need(Array.isArray(a[k]),'轨迹字段缺失：'+k);
  need(a.descriptions&&typeof a.descriptions.inherit_legacy==='boolean'&&Array.isArray(a.descriptions.tags)&&a.descriptions.tags.every(t=>Old.tags.includes(t)),'描述标签无效');
  need(typeof a.descriptions.notes_append==='string'&&a.descriptions.notes_append.length<=20000,'追加说明无效');
  for(const [key,value] of Object.entries(a.descriptions.fields)){
   if(Object.hasOwn(Old.detailChoices,key))need(Old.detailChoices[key].includes(value),'描述选项无效');
   else if(key==='audibility')need([null,'CLEAR','PARTIAL','UNINTELLIGIBLE'].includes(value),'听清程度无效');
   else need([...Old.detailText,'notes'].includes(key)&&typeof value==='string'&&value.length<=20000,'描述字段无效');
  }
  for(const ev of a.playback){need(['LOCAL','FULL'].includes(ev.mode)&&Array.isArray(ev.actual_ranges),'播放记录无效');for(const r of ev.actual_ranges)need(r.length===2&&r.every(Number.isFinite)&&r[0]>=0&&r[1]>=r[0]&&r[1]<=c.duration_sec+.01,'播放范围无效');}
  need(['A','B'].every(k=>choices.includes(a.stage1.draft[k]))&&conf.includes(a.stage1.draft.confidence),'第一阶段草稿无效');
  need(ctxChoices.includes(a.stage2.draft.judgment)&&conf.includes(a.stage2.draft.confidence),'第二阶段草稿无效');
  validateHearingTags(a.stage2.draft.audio_evidence);
  for(const [number,s] of [[1,a.stage1],[2,a.stage2]]){
   need(typeof s.submitted==='boolean'&&Array.isArray(s.revisions),'阶段状态无效');
   need(!!s.first===(s.revisions.length>0),'首次答案与修订记录不一致');
   if(s.first)need(canonical(s.first)===canonical(s.revisions[0]),'首次答案已被覆盖');
   for(const rev of s.revisions){need(typeof rev.at==='string'&&Number.isFinite(Date.parse(rev.at))&&rev.exposure,'修订时间或暴露快照缺失');if(number===1)validateStage1(rev.answer,c,a,false);else validateStage2(rev.answer,c);}
   if(s.submitted){need(s.first,'没有已保存答案');need(canonical(s.draft)===canonical(s.revisions.at(-1).answer),'已提交答案与草稿不一致');}
  }
  if(a.stage1.submitted)validateStage1(a.stage1.draft,c,a);
  if(a.stage2.submitted){need(a.stage1.submitted,'第二阶段不能先于第一阶段完成');validateStage2(a.stage2.draft,c);}
  need(a.status===status(a),'复标完成状态不匹配');
 }
 return clone(state);
}
function exportState(state,data){
 const x=validate(state,data);x.exported_at=time();x.analysis=Object.fromEntries(data.cases.map(c=>[c.candidate_id,analyze(get(x,c),c)]));
 x.descriptive_metadata=Object.fromEntries(data.cases.map(c=>{
  const a=get(x,c),old=x.history.annotations[c.candidate_id],d=a.descriptions;
  const keys=['audibility','tags','notes',...Object.keys(Old.detailChoices).filter(k=>k!=='annotator_confidence'),...Old.detailText];
  const effective=d.inherit_legacy?Object.fromEntries(keys.filter(k=>Object.hasOwn(old,k)).map(k=>[k,clone(old[k])])):{};
  Object.assign(effective,clone(d.fields));effective.tags=[...new Set([...(effective.tags||[]),...d.tags])];
  return [c.candidate_id,{effective,notes_append:d.notes_append,inherited:d.inherit_legacy,legacy_whole_segment_confidence:old.annotator_confidence??null,
   current_pronunciation_confidence:a.stage1.draft.confidence,current_context_confidence:a.stage2.draft.confidence}];
 }));
 x.progress={stage1:data.cases.filter(c=>get(x,c).stage1.submitted).length,stage2:data.cases.filter(c=>get(x,c).stage2.submitted).length,complete:data.cases.filter(c=>get(x,c).status==='COMPLETE').length,total:120};
 return x;
}
function importState(input,state,data){
 if(input.schema_version==='2.0.0')return validate(input,data);
 const history=checkLegacy(input,data),next=clone(state);
 next.history_archive.push({at:time(),history:clone(next.history)});
 next.history=history;next.history_imports.push({at:time(),version:input.schema_version,annotator:input.annotator,history_states:Object.fromEntries(['confirmed','draft','needs_supplement'].map(s=>[s,Object.values(input.annotations).filter(a=>a.status===s).length]))});
 next.updated_at=time();return validate(next,data);
}
const api={clone,canonical,side,meta,time,need,fresh,get,derive,display,edit,submit1,submit2,analyze,validate,exportState,importState,locateQuote,validateEvidence,status,hearingTags,Old};
if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.ReannotationV2=api;
})(typeof globalThis==='undefined'?this:globalThis);
