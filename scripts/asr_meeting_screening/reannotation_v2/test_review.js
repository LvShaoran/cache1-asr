'use strict';
const fs=require('fs'),path=require('path'),assert=require('assert'),vm=require('vm');
const HERE=__dirname,OUT=path.resolve(HERE,'../../../evidence/capacity/asr_meeting_screening/reannotation_v2');
const C=require('./core.js'),data=JSON.parse(fs.readFileSync(path.join(OUT,'dataset.metadata.json'),'utf8'));
const cases=data.cases,checks=[];
function check(name,fn){fn();checks.push(name);}
function played(a,c,mode='LOCAL'){
 const range=mode==='LOCAL'?c.local_audio.seconds:c.full_audio.seconds;
 a.playback.push({at:C.time(),mode,recording_id:c.recording_id,requested_range:range,actual_ranges:[[range[0],Math.min(range[0]+.5,range[1])]],phase:'BEFORE_STAGE1'});
}
function answer1(a,c){a.stage1.draft={A:'YES',B:'YES',local_quality:c.local_audio.available?'VALID':'UNUSABLE',local_issue:'',heard_note:'测试用合成答案',confidence:'HIGH'};}
let state=C.fresh(data);const c=cases.find(c=>c.local_audio.available),a=C.get(state,c);
check('initial 446 independent blank answers',()=>{
 assert.deepEqual(C.exportState(state,data).progress,{stage1:0,stage2:0,complete:0,total:446});
 assert(JSON.stringify(state).length*2<3*1024*1024);
 assert(!('history' in state));
});
check('cannot complete without choices or listening',()=>{
 assert.throws(()=>C.submit1(a,c));answer1(a,c);assert.throws(()=>C.submit1(a,c),/先播放/);
});
played(a,c);C.submit1(a,c);
check('stage1 only export and resume',()=>{
 const x=C.exportState(state,data);assert.equal(x.progress.stage1,1);assert.equal(x.progress.complete,0);
 assert.deepEqual(C.importState(JSON.parse(JSON.stringify(x)),state,data).reannotations,state.reannotations);
});
check('target quote and tampered identity rejected',()=>{
 const side=C.side(c,'A'),bounds=c.span[side+'_char_range'];
 if(bounds[0]<bounds[1])assert.throws(()=>C.validateEvidence({view:'A',range:bounds,quote:c[side].slice(...bounds)},c),/争议/);
 const bad=C.exportState(state,data);bad.cases[0].a_side=bad.cases[0].a_side==='reference'?'hypothesis':'reference';
 assert.throws(()=>C.importState(bad,state,data),/不匹配/);
 const short={...bad,dataset_id:'old120'};assert.throws(()=>C.importState(short,state,data),/不属于/);
});
check('multi-turn evidence exact location and scope validated',()=>{
 const view=c.context_views.find(v=>v.text.trim().length);
 const evidence={view:view.turn_id,range:[0,Array.from(view.text).length],quote:view.text,source:'MEETING_CONTEXT'};
 C.validateEvidence(evidence,c);assert.throws(()=>C.validateEvidence({...evidence,quote:'伪造'},c),/不匹配/);
 Object.assign(a.stage2.draft,{judgment:'SUPPORT_B',evidence_source:'TEXT',text_evidence:[evidence],reason:'合成测试理由',confidence:'MEDIUM',
  integrated:{mode:'INDEPENDENT',A:'NO',B:'YES',notes:'合成测试',copied_stage1_revision:null}});
 C.submit2(a,c);assert.equal(C.exportState(state,data).progress.complete,1);
});
check('first answer survives revision and invalidates stage2',()=>{
 const first=C.clone(a.stage1.first);C.edit(a,1,'A','NO');a.stage1.draft.A='NO';a.status=C.status(a);
 C.submit1(a,c);assert.deepEqual(a.stage1.first,first);assert.equal(a.stage1.revisions.length,2);assert.equal(a.stage2.submitted,false);
 C.exportState(state,data);
});
check('unavailable and empty candidates retained',()=>{
 const unavailable=cases.find(c=>!c.local_audio.available),u=C.get(state,unavailable);answer1(u,unavailable);
 C.submit1(u,unavailable);assert.equal(u.stage1.submitted,true);
 assert(cases.some(c=>!c.span.reference_span||!c.span.hypothesis_span));
 assert(cases.some(c=>c.span.reference_span==='他'&&c.span.hypothesis_span==='它'));
});
check('cross-track audio evidence needs correct track and bounds',()=>{
 const ac=cases.find(c=>c.dataset==='alimeeting'&&c.local_audio.available),aa=C.get(state,ac);answer1(aa,ac);played(aa,ac);C.submit1(aa,ac);
 Object.assign(aa.stage2.draft,{judgment:'INSUFFICIENT',evidence_source:'AUDIO',confidence:'LOW',
  audio_evidence:{start:'0',end:'1',heard:'',tags:['方言／口音'],recording_id:'wrong'},
  integrated:{mode:'SAME_STAGE1',A:'YES',B:'YES',notes:'',copied_stage1_revision:1}});
 assert.throws(()=>C.submit2(aa,ac),/轨道/);
 aa.stage2.draft.audio_evidence.recording_id=ac.audio_tracks[1].recording_id;C.submit2(aa,ac);
 C.exportState(state,data);
});

// A small DOM harness exercises actual event handlers, without launching a browser.
// Media rendering and native file:// browser behavior remain untested.
const html=fs.readFileSync(path.join(OUT,'human_annotation_v2.html'),'utf8');
const dataText=html.match(/<script id="dataset" type="application\/json">([\s\S]*?)<\/script>/)[1];
const htmlTags=[...html.matchAll(/<([a-z]+)\b([^>]*\bid="([^"]+)"[^>]*)>/g)];
const storage=new Map(),blobs=new Map();let blobNo=0,download=null;
class Element{
 constructor(tag,id=''){this.tagName=tag.toUpperCase();this.id=id;this.children=[];this.listeners={};this.dataset={};this.attributes={};this.style={};this.hidden=false;this.disabled=false;this.checked=false;this.value='';this.textContent='';this.currentTime=0;this.playbackRate=1;this.seeking=false;this.paused=true;this.classes=new Set();
  this.classList={toggle:(s,on)=>{const yes=on===undefined?!this.classes.has(s):on;if(yes)this.classes.add(s);else this.classes.delete(s);return yes;},add:s=>this.classes.add(s),remove:s=>this.classes.delete(s),contains:s=>this.classes.has(s)};
 }
 append(...items){this.children.push(...items);for(const item of items)if(item&&typeof item==='object')item.parent=this;}
 replaceChildren(...items){this.children=[];this.append(...items);}
 setAttribute(k,v){this.attributes[k]=v;}removeAttribute(k){delete this.attributes[k];if(k==='src')this.src='';}
 addEventListener(type,f){(this.listeners[type]??=[]).push(f);}
 dispatch(type){if(this['on'+type])this['on'+type]();for(const f of this.listeners[type]||[])f();}
 click(){if(this.disabled)return;if(this.type==='radio'){for(const e of allElements())if(e.type==='radio'&&e.name===this.name)e.checked=false;this.checked=true;}if(this.type==='checkbox')this.checked=!this.checked;this.dispatch('click');if(this.tagName==='A')download={filename:this.download,blob:blobs.get(this.href)};}
 querySelectorAll(selector){const found=[];const visit=node=>{for(const x of node.children||[]){if(match(x,selector))found.push(x);visit(x);}};visit(this);return found;}
 scrollIntoView(){} remove(){if(this.parent)this.parent.children=this.parent.children.filter(x=>x!==this);}
 load(){} pause(){if(!this.paused){this.paused=true;this.dispatch('pause');}}
 async play(){this.paused=false;this.dispatch('play');}
}
const elements=new Map();for(const [,tag,attrs,id]of htmlTags){assert(!elements.has(id),'duplicate ID '+id);const e=new Element(tag,id);e.hidden=/\bhidden\b/.test(attrs);elements.set(id,e);}
elements.get('dataset').textContent=dataText;
function allElements(){const out=[];for(const el of elements.values()){out.push(el);const walk=e=>{for(const x of e.children||[]){out.push(x);walk(x);}};walk(el);}return out;}
function match(e,s){if(!e||!e.tagName)return false;const tag=s.match(/^[a-z]+/);if(tag&&e.tagName!==tag[0].toUpperCase())return false;
 if(s.includes(':checked')&&!e.checked)return false;for(const [,key,value]of s.matchAll(/\[([^=]+)="([^"]*)"\]/g))if(e[key]!==value)return false;return true;}
let context;
const document={getElementById:id=>{assert(elements.has(id),'missing DOM ID '+id);return elements.get(id);},createElement:tag=>new Element(tag),createTextNode:text=>({textContent:text}),querySelector:s=>allElements().find(e=>match(e,s)),head:new Element('head')};
document.head.append=script=>{setImmediate(()=>{try{const code=fs.readFileSync(path.join(OUT,script.src),'utf8');vm.runInContext(code,context);script.onload?.();}catch(e){script.onerror?.(e);}});};
const sandbox={document,Blob,Uint8Array,ArrayBuffer,DataView,Map,Set,JSON,Date,Math,Number,Object,Array,String,Promise,Error,atob,
 console,setTimeout,clearTimeout,URL:{createObjectURL:b=>{const id='blob:test-'+(++blobNo);blobs.set(id,b);return id;},revokeObjectURL:id=>blobs.delete(id)},
 localStorage:{getItem:k=>storage.get(k)||null,setItem:(k,v)=>{assert(v.length*2<5*1024*1024,'simulated localStorage quota exceeded');storage.set(k,v);}},confirm:()=>true,addEventListener:()=>{}};
sandbox.window=sandbox;sandbox.globalThis=sandbox;context=vm.createContext(sandbox);
const flush=async()=>{for(let n=0;n<12;n++)await new Promise(resolve=>setImmediate(resolve));};
const $=id=>document.getElementById(id);
const choose=(id,value)=>{const el=$(id).querySelectorAll('input').find(x=>x.value===value);assert(el,id+' option '+value);el.click();};
const saved=()=>JSON.parse([...storage.values()][0]);
function sourcePCM(recording){
 const assets=JSON.parse(fs.readFileSync(path.resolve(OUT,'../review_audio.json'),'utf8'));
 const asset=assets.find(a=>a.recording_id===recording),wav=fs.readFileSync(path.resolve(OUT,'..',asset.path));
 for(let at=12;at+8<=wav.length;){const n=wav.readUInt32LE(at+4);if(wav.toString('ascii',at,at+4)==='data')return wav.subarray(at+8,at+8+n);at+=8+n+(n%2);}
 throw Error('source WAV has no data chunk');
}
async function integration(){
 for(const file of [path.resolve(HERE,'../../asr_attribution_annotation/core.js'),path.join(HERE,'core.js'),path.join(HERE,'audio.js'),path.join(HERE,'app.js')])vm.runInContext(fs.readFileSync(file,'utf8'),context,{filename:file});
 await flush();assert.equal($('stage2').hidden,true);assert.equal($('list').children.length,446);assert($('audio').src.startsWith('blob:'));
 checks.push('actual app initializes all 446 controls with stage2 hidden');
 const firstCase=cases[0];assert(firstCase.local_audio.available);
 $('playLocal').click();await flush();$('audio').currentTime=.35;$('audio').dispatch('timeupdate');$('audio').pause();
 const wav=Buffer.from(await blobs.get($('audio').src).arrayBuffer());assert.equal(wav.toString('ascii',0,4),'RIFF');
 assert.equal(wav.length,44+(firstCase.local_audio.source_sample_range[1]-firstCase.local_audio.source_sample_range[0])*2);
 assert(wav.subarray(44).equals(sourcePCM(firstCase.recording_id).subarray(firstCase.local_audio.source_sample_range[0]*2,firstCase.local_audio.source_sample_range[1]*2)));
 checks.push('offline JS asset loads and bounded WAV blob has expected exact sample length');
 $('submitStage1').click();assert($('stage1Notice').textContent.includes('尚未完成'));assert.equal($('stage2').hidden,true);
 choose('s1A','YES');choose('s1B','YES');choose('localQuality','VALID');choose('s1Confidence','HIGH');$('submitStage1').click();
 assert.equal($('stage2').hidden,false);assert($('stage1Notice').textContent.includes('已完成'));
 $('meetingContext').open=true;$('meetingContext').ontoggle();assert($('contextViews').children.length>0);
 const article=$('contextViews').children[0],body=article.children[1];body.children[0].click();body.children[2].click();article.children[3].click();
 choose('contextJudgment','SUPPORT_B');choose('evidenceSource','TEXT');choose('s2Confidence','HIGH');
 $('contextReason').value='测试上下文引文';$('contextReason').oninput();choose('integratedMode','INDEPENDENT');choose('integratedA','NO');choose('integratedB','YES');$('submitStage2').click();
 let state=saved();assert.equal(state.reannotations[firstCase.candidate_id].status,'COMPLETE');assert(state.reannotations[firstCase.candidate_id].stage2.draft.text_evidence[0].view.startsWith('context_'));
 checks.push('play → stage1 → expanded meeting evidence → stage2 → autosave completes');
 $('exportJson').click();assert(download&&download.filename.startsWith('idea1_meeting_equal_review_v2_446_'));
 const exported=JSON.parse(await download.blob.text());assert.equal(exported.progress.complete,1);
 // A fresh execution restores persisted state (the storage map is the only source).
 for(const el of allElements())if(el.listeners)el.listeners={};
 vm.runInContext(fs.readFileSync(path.join(HERE,'app.js'),'utf8'),context);await flush();assert.equal($('stage2').hidden,false);assert($('recordStatus').textContent.includes('两阶段完成'));
 $('importFile').files=[{size:JSON.stringify(exported).length,text:async()=>JSON.stringify(exported)}];await $('importFile').onchange();await flush();assert.equal(saved().reannotations[firstCase.candidate_id].status,'COMPLETE');
 checks.push('persisted reload and actual JSON export/import handlers round-trip answers');
 const unavailable=cases.findIndex(c=>!c.local_audio.available);$('jump').value=String(unavailable+1);$('jumpButton').click();await flush();assert($('playLocal').disabled);assert(!$('audio').src);
 choose('s1A','UNCERTAIN');choose('s1B','UNCERTAIN');choose('localQuality','UNUSABLE');choose('s1Confidence','LOW');$('submitStage1').click();assert.equal($('stage2').hidden,false);
 checks.push('missing localization shown; unavailable stage1 can be submitted without inventing playback');
 const empty=cases.findIndex(c=>!c.span.reference_span||!c.span.hypothesis_span);$('jump').value=String(empty+1);$('jumpButton').click();await flush();assert(($('localA').textContent+$('localB').textContent).includes('∅ 此位置没有说出'));
 $('modelSeen').checked=true;$('modelSeen').onchange();assert(saved().reannotations[cases[empty].candidate_id].history_views.length);
 checks.push('empty candidate readable and prior model exposure declaration saved');
 $('exportJson').click();const last=JSON.parse(await download.blob.text());C.validate(last,data);
 // Large-crop retrieval spans several chunks; verify continuity by sample bytes.
 const track=data.audio_tracks[0],start=29.9,end=60.1,blob=await context.MeetingAudio.clip(track,[start,end]);
 const out=Buffer.from(await blob.arrayBuffer());assert.equal(out.length,44+Math.round((end-start)*16000)*2);
 assert(out.subarray(44).equals(sourcePCM(track.recording_id).subarray(Math.round(start*16000)*2,Math.round(end*16000)*2)));
 checks.push('multi-chunk audio composition equals original PCM bytes across boundaries');
 console.log(JSON.stringify({checks:checks.length,passed:checks,real_browser_test:false,scope:'Node core + DOM/media-event harness; no browser rendering or audio listening'},null,2));
}
integration().catch(e=>{console.error(e);process.exitCode=1;});
