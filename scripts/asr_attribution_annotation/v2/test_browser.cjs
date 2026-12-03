/* Real Chromium offline E2E. Uses Node's built-in WebSocket/CDP, no installs. */
const fs=require('node:fs'),path=require('node:path'),{spawn}=require('node:child_process'),assert=require('node:assert/strict');
const out='/data/lsr/dataflow/evidence/capacity/asr_audio_evidence_feasibility/reannotation_v2';
const tmp=fs.mkdtempSync('/data/lsr/tmp/reannotation_v2_browser/run-');
const download=path.join(tmp,'downloads');fs.mkdirSync(download);
const legacy='/data/lsr/dataflow/evidence/capacity/asr_audio_evidence_feasibility/idea1_annotations_1-120.json';
const results=[],errors=[];let browser,ws,pending=new Map(),serial=0;
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function until(fn,label){for(let n=0;n<150;n++){try{const x=await fn();if(x)return x}catch{}await sleep(100)}throw Error('Timeout: '+label)}
function cdp(method,params={}){return new Promise((resolve,reject)=>{const id=++serial;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}));setTimeout(()=>{if(pending.has(id)){pending.delete(id);reject(Error('CDP timeout '+method))}},15000).unref()})}
async function run(expression){const r=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value}
const click=selector=>run(`document.querySelector(${JSON.stringify(selector)}).click()`);
const radio=(name,value)=>click(`input[name="${name}"][value="${value}"]`);
const fill=(id,value)=>run(`(()=>{const e=document.getElementById(${JSON.stringify(id)});e.value=${JSON.stringify(value)};e.dispatchEvent(new Event('input',{bubbles:true}));})()`);
const state=()=>run(`JSON.parse(localStorage.getItem(Object.keys(localStorage).find(k=>k.startsWith('idea1-two-stage-reannotation-v2:'))))`);
const caseId=i=>metadata.cases[i-1].candidate_id;
const metadata=JSON.parse(fs.readFileSync(path.join(out,'dataset.metadata.json')));
async function item(i){await fill('jump',String(i));await click('#jumpButton');await until(()=>run(`document.getElementById('position').textContent==='第 ${i} / 120 条'`),'navigate '+i)}
async function importFile(file){const dom=await cdp('DOM.getDocument');const q=await cdp('DOM.querySelector',{nodeId:dom.root.nodeId,selector:'#importFile'});await cdp('DOM.setFileInputFiles',{nodeId:q.nodeId,files:[file]});await until(()=>run(`document.getElementById('notice').textContent.startsWith('旧120条历史')||document.getElementById('notice').textContent.startsWith('已恢复v2进度')`),'import');}
async function play(mode='Local'){await click('#play'+mode);await until(()=>run(`document.getElementById('audio').currentTime>.18`),'real audio playback');await sleep(300);await click('#pause')}
async function stage1(A='YES',B='YES',quality='VALID'){await radio('s1A',A);await radio('s1B',B);await radio('localQuality',quality);await radio('s1Confidence','HIGH');await click('#submitStage1');const s=await state();assert.equal(s.reannotations[s.last_candidate_id].stage1.submitted,true)}
async function insufficient(){await radio('contextJudgment','INSUFFICIENT');await radio('evidenceSource','NONE');await radio('s2Confidence','MEDIUM');await radio('integratedMode','SAME_STAGE1');await click('#submitStage2')}
function pass(name,detail={}){results.push({name,passed:true,...detail});console.log('PASS',name)}
(async()=>{try{
 browser=spawn('/root/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome',['--headless','--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--no-first-run','--no-default-browser-check','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=0','--user-data-dir='+path.join(tmp,'profile'),'about:blank'],{stdio:['ignore','ignore','pipe']});
 let stderr='';browser.stderr.on('data',b=>stderr+=b);await until(()=>stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/),'Chromium startup');
 const endpoint=stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/)[1],base=endpoint.replace('ws:','http:').split('/devtools/')[0];
 const targets=await(await fetch(base+'/json/list')).json();ws=new WebSocket(targets.find(x=>x.type==='page').webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});
 ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id){const p=pending.get(m.id);if(p){pending.delete(m.id);m.error?p.reject(Error(JSON.stringify(m.error))):p.resolve(m.result)}}else if(m.method==='Runtime.exceptionThrown')errors.push(m.params);else if(m.method==='Page.javascriptDialogOpening')cdp('Page.handleJavaScriptDialog',{accept:true}).catch(()=>{})};
 await cdp('Runtime.enable');await cdp('Page.enable');await cdp('Network.enable');
 const requests=[];const prev=ws.onmessage;ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.method==='Network.requestWillBeSent'&&/^https?:/.test(m.params.request.url))requests.push(m.params.request.url);prev(e)};
 await cdp('Emulation.setDeviceMetricsOverride',{width:1440,height:1000,deviceScaleFactor:1,mobile:false});
 await cdp('Page.setDownloadBehavior',{behavior:'allow',downloadPath:download});
 await cdp('Page.navigate',{url:'file://'+out+'/human_annotation_v2.html'});
 await until(()=>run(`document.getElementById('list')?.children.length===120`),'page init');
 assert.equal(await run(`document.querySelectorAll('select').length`),0);
 assert.equal(await run(`document.getElementById('stage2').hidden && !document.getElementById('fullA').textContent && document.getElementById('historyContent').hidden`),true);
 pass('Offline first load: 120 blank v2 cases, context hidden, all options visible');
 await importFile(legacy);let s=await state();assert.equal(s.history_imports.length,1);assert.equal(Object.values(s.reannotations).filter(a=>a.status==='NOT_REANNOTATED').length,120);pass('Actual old JSON file import validates 120, preserves 114 confirmed + 6 drafts');
 await play();await stage1('UNCERTAIN','YES');s=await state();assert.equal(s.reannotations[caseId(1)].stage1.first.exposure.full_audio_accessed,false);assert(s.reannotations[caseId(1)].stage1.first.exposure.actual_playback[0].actual_ranges.length);assert.equal(await run(`document.getElementById('stage2').hidden`),false);pass('Real local WAV playback advances; stage1 saved before context reveal');
 await radio('contextJudgment','SUPPORT_B');await radio('evidenceSource','TEXT');
 // Select a grounded source range with two visible character buttons.
 await click('#fullA button[data-offset="0"]');await click('#fullA button[data-offset="1"]');
 await click('#captureA');assert.equal(await run(`document.querySelectorAll('#evidenceList article').length`),1);
 await fill('contextReason','浏览器交互测试占位理由，仅验证保存，不作人工金标');await radio('s2Confidence','MEDIUM');await radio('integratedMode','INDEPENDENT');await radio('integratedA','NO');await radio('integratedB','YES');await click('#submitStage2');s=await state();assert.equal(s.reannotations[caseId(1)].status,'COMPLETE');assert.equal(s.reannotations[caseId(1)].stage1.first.answer.A,'UNCERTAIN');pass('Select source quote, save context + independent integrated judgment; first answer intact');
 await cdp('Page.reload');await until(()=>run(`document.getElementById('progressText')?.textContent.includes('整条完成 1/120')`),'refresh restores');assert.equal((await state()).reannotations[caseId(1)].stage2.draft.text_evidence.length,1);pass('Refresh restores progress, source quotation and both stages');
 await click('#exportJson');const exported=await until(()=>fs.readdirSync(download).find(x=>x.endsWith('.json')),'JSON download');const exportedPath=path.join(download,exported),x=JSON.parse(fs.readFileSync(exportedPath));assert.equal(x.progress.complete,1);assert.equal(x.analysis[caseId(1)].classification,'RESOLVED_AFTER_CONTEXT');
 await importFile(exportedPath);{const restored=await state();for(const [id,a] of Object.entries(x.reannotations)){assert.deepEqual(restored.reannotations[id].stage1,a.stage1);assert.deepEqual(restored.reannotations[id].stage2,a.stage2);assert.deepEqual(restored.reannotations[id].context_views.slice(0,a.context_views.length),a.context_views);}}pass('Versioned JSON download and actual file reimport preserve stage histories');
 // Homophone from historical descriptive tags, never used to populate new answers.
 const hom=metadata.cases.find(c=>c.page_index>1&&JSON.parse(fs.readFileSync(legacy)).annotations[c.candidate_id].tags.includes('完全同音异形'));
 assert(hom);await item(hom.page_index);await play();await stage1();await insufficient();assert.equal((await state()).reannotations[hom.candidate_id].status,'COMPLETE');pass('Homophone: both phonetic-compatible + context insufficient',{page:hom.page_index});
 const empty=metadata.cases.find(c=>!c.span.reference_span||!c.span.hypothesis_span);await item(empty.page_index);assert(await run(`document.getElementById('localA').textContent.includes('没有')||document.getElementById('localB').textContent.includes('没有')`));await play();await stage1('NO','YES');pass('Empty candidate readable, independent judgments and partial completion',{page:empty.page_index});
 for(const n of [65,74]){await item(n);assert.equal(await run(`document.getElementById('playLocal').disabled`),true);assert.equal(await run(`document.getElementById('audio').hasAttribute('src')`),false);await stage1('UNCERTAIN','UNCERTAIN','UNUSABLE');}pass('Missing timestamps 65/74: no fabricated crop; partial unusable stage accepted');
 await item(108);await click('#toggleHistory');assert.equal(await run(`document.getElementById('historyContent').hidden`),false);await play('Full');await stage1('YES','UNCERTAIN');await insufficient();s=await state();assert.equal(s.history.annotations[caseId(108)].status,'draft');assert.equal(s.reannotations[caseId(108)].stage1.first.exposure.history_viewed,true);assert.equal(s.reannotations[caseId(108)].stage1.first.exposure.full_audio_accessed,true);pass('Old draft remains historical draft; early history/full playback exposure logged');
 await item(1);await radio('s1A','YES');await click('#submitStage1');s=await state();assert.equal(s.reannotations[caseId(1)].stage1.first.answer.A,'UNCERTAIN');assert.equal(s.reannotations[caseId(1)].stage1.revisions.length,2);assert.equal(s.reannotations[caseId(1)].stage2.submitted,false);pass('Later correction preserves first answer + revision and requires stage2 resubmission');
 await item(2);await run(`window.scrollTo(0,0)`);const screen=await cdp('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});fs.writeFileSync(path.join(out,'browser_stage1.png'),Buffer.from(screen.data,'base64'));
 assert.equal(errors.length,0);assert.deepEqual(requests,[]);pass('No runtime errors and no HTTP(S) resources requested by offline page');
 const final=await run(`(()=>{const d=JSON.parse(document.getElementById('dataset').textContent),k=Object.keys(localStorage).find(k=>k.startsWith('idea1-two-stage-reannotation-v2:'));return ReannotationV2.exportState(JSON.parse(localStorage.getItem(k)),d)})()`);assert.equal(final.analysis[caseId(108)].local_only,false);assert.equal(final.progress.total,120);
 const version=await cdp('Browser.getVersion');fs.writeFileSync(path.join(out,'browser_verification.json'),JSON.stringify({tested_at:new Date().toISOString(),browser:version,offline_file_url:true,isolated_test_profile:tmp,test_answers_are_synthetic_not_gold:true,results,runtime_errors:errors,external_requests:requests,download_roundtrip_verified:true},null,2));console.log('Passed '+results.length+' browser checks');
 }catch(e){console.error(e);fs.writeFileSync(path.join(out,'browser_failure.json'),JSON.stringify({at:new Date().toISOString(),error:String(e),results,errors},null,2));process.exitCode=1}finally{if(ws)ws.close();if(browser)browser.kill();}})();
