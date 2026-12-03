/* Offline PCM chunks load as local scripts; playback uses only bounded WAV blobs. */
(function(root){
'use strict';
const cache=new Map(),pending=new Map();
function register(id,base64){
 const raw=atob(base64),bytes=new Uint8Array(raw.length);
 for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
 cache.set(id,bytes);while(cache.size>12)cache.delete(cache.keys().next().value);
 const job=pending.get(id);if(job){job.resolve(bytes);pending.delete(id);}
}
function chunk(c){
 if(cache.has(c.id)){const value=cache.get(c.id);cache.delete(c.id);cache.set(c.id,value);return Promise.resolve(value);}
 if(pending.has(c.id))return pending.get(c.id).promise;
 let resolve,reject;const promise=new Promise((yes,no)=>{resolve=yes;reject=no;});
 pending.set(c.id,{promise,resolve,reject});
 const script=document.createElement('script');script.src=c.path;script.async=true;
 script.onerror=()=>{pending.delete(c.id);reject(Error('缺少离线音频文件，请保留audio_assets文件夹：'+c.path));script.remove();};
 script.onload=()=>{script.remove();if(pending.has(c.id)){pending.delete(c.id);reject(Error('音频块未能载入'));}};
 document.head.append(script);return promise;
}
function header(frames,rate){
 const buffer=new ArrayBuffer(44),d=new DataView(buffer);
 function str(at,s){for(let i=0;i<s.length;i++)d.setUint8(at+i,s.charCodeAt(i));}
 str(0,'RIFF');d.setUint32(4,36+frames*2,true);str(8,'WAVE');str(12,'fmt ');d.setUint32(16,16,true);
 d.setUint16(20,1,true);d.setUint16(22,1,true);d.setUint32(24,rate,true);d.setUint32(28,rate*2,true);
 d.setUint16(32,2,true);d.setUint16(34,16,true);str(36,'data');d.setUint32(40,frames*2,true);return buffer;
}
async function clip(track,range){
 const lo=Math.max(0,Math.round(range[0]*track.sample_rate)),hi=Math.min(track.frames,Math.round(range[1]*track.sample_rate));
 if(!(hi>lo))throw Error('音频范围无效');
 const chunks=track.chunks.filter(c=>c.start_sample<hi&&c.end_sample>lo),parts=[header(hi-lo,track.sample_rate)];let count=0;
 for(const c of chunks){const bytes=await chunk(c),a=Math.max(lo,c.start_sample),b=Math.min(hi,c.end_sample);
  if(bytes.byteLength!==(c.end_sample-c.start_sample)*2)throw Error('音频块长度不匹配');
  parts.push(bytes.slice((a-c.start_sample)*2,(b-c.start_sample)*2));count+=b-a;
 }
 if(count!==hi-lo)throw Error('所选音频区间未完整打包');
 return new Blob(parts,{type:'audio/wav'});
}
root.MeetingAudio={register,clip,header};
})(globalThis);
