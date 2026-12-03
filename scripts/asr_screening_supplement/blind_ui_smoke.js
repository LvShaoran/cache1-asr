const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(process.argv[2],'utf8');
const data=html.match(/<script id="dataset" type="application\/json">([\s\S]*?)<\/script>/)[1];
const code=html.match(/<script id="app">([\s\S]*?)<\/script>/)[1];
class Element{
 constructor(){this.children=[];this.textContent='';this.value='';this.checked=false;this.hidden=false;}
 append(...x){this.children.push(...x)}
 replaceChildren(...x){this.children=x}
 play(){return Promise.resolve()}
}
const nodes={dataset:new Element()};nodes.dataset.textContent=data;
const ctx=vm.createContext({document:{getElementById:id=>nodes[id]||(nodes[id]=new Element()),createElement:()=>new Element(),createTextNode:s=>({textContent:s})},
 localStorage:{getItem:()=>null,setItem:()=>{}},console,Blob,URL,setTimeout,confirm:()=>true});
vm.runInContext(code,ctx);
assert.equal(nodes.transcripts.hidden,true);
nodes.reveal.onclick();assert.equal(nodes.transcripts.hidden,true);
nodes.listened.checked=true;nodes.listened.onchange();nodes.reveal.onclick();assert.equal(nodes.transcripts.hidden,false);
nodes.confirm.onclick();assert.match(nodes.error.textContent,/标注人/);
nodes.annotator.value='smoke';nodes.annotator.oninput();
vm.runInContext("for(const z of Object.values(rec().segments))z.judgment='MATCH';rec().full_heard=true;rec().omission='NO';",ctx);
nodes.confirm.onclick();assert.match(nodes.error.textContent,/已确认/);
assert.equal(vm.runInContext('rec().status',ctx),'confirmed');
vm.runInContext("rec().omission='YES';rec().omission_start='0';rec().omission_end='0';",ctx);
nodes.confirm.onclick();assert.match(nodes.error.textContent,/共同漏词/);
console.log('PASS: audio-first reveal, confirmation, persistence, omission validation; DOM smoke only, not browser rendering');
