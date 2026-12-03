"""Two sentences only; offline single-process GPU smoke test, exits after use."""
import os,sys,json,time,resource,hashlib,subprocess,fcntl
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment
os.environ.update(environment())
os.environ['CUDA_VISIBLE_DEVICES']='4'
OUT=Path('/data/lsr/dataflow/evidence/translation/qwen25_local_pilot/smoke')
MODEL=Path('/data/lsr/models/Qwen2.5-1.5B-Instruct')
def save(name,data):
 p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def gpu_process_memory():
 text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
 return [int(row.split(',')[1]) for row in text.splitlines() if row.split(',')[0].strip()==str(os.getpid())]
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 with (OUT/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (OUT/'result.json').exists():raise RuntimeError('Test already completed; refusing duplicate inference')
  save('status.json',dict(stage='checking',pid=os.getpid(),gpu=4))
  start=time.monotonic()
  try:
   manifest=json.loads((MODEL/'local_manifest.json').read_text())
   for row in manifest['files']:
    p=MODEL/row['path'];h=hashlib.sha256()
    with p.open('rb') as f:
     for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    assert p.stat().st_size==row['bytes'] and h.hexdigest()==row['sha256']
   free=int(subprocess.check_output(['nvidia-smi','--id=4','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=10).strip())
   if free<8192:raise RuntimeError('Insufficient free GPU memory for isolated test')
   import torch
   from transformers import AutoTokenizer,AutoModelForCausalLM
   torch.set_num_threads(2)
   torch.cuda.set_per_process_memory_fraction(6*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
   torch.cuda.reset_peak_memory_stats()
   save('status.json',dict(stage='loading',pid=os.getpid(),gpu=4,torch_allocator_limit_gib=6))
   t=time.monotonic()
   tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
   model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},low_cpu_mem_usage=True,attn_implementation='sdpa').eval()
   torch.cuda.synchronize();load_seconds=time.monotonic()-t
   snapshots=[dict(stage='loaded',gpu_process_mib=gpu_process_memory())]
   examples=[('zh-en','Chinese','English','会议改到明天下午三点，请不要迟到。'),('en-zh','English','Chinese','Please send the revised report before Friday. Do not include personal information.')]
   results=[]
   for direction,source,target,text in examples:
    save('status.json',dict(stage='translating',direction=direction,pid=os.getpid(),gpu=4))
    messages=[dict(role='system',content=f'Translate from {source} to {target}. Preserve meaning, numbers and negation. Return only the translation, without explanations.'),dict(role='user',content=text)]
    prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    inputs=tokenizer(prompt,return_tensors='pt').to('cuda:0');n=inputs['input_ids'].shape[1];t=time.monotonic()
    with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=128,do_sample=False,pad_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize();ids=output[0,n:].tolist();translation=tokenizer.decode(ids,skip_special_tokens=True)
    eos=model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos
    results.append(dict(direction=direction,source=text,translation=translation,input_tokens=n,output_tokens=len(ids),ended_with_eos=bool(ids and ids[-1] in eos),seconds=time.monotonic()-t))
    snapshots.append(dict(stage=direction,gpu_process_mib=gpu_process_memory()))
    del inputs,output
   result=dict(model='Qwen2.5-1.5B-Instruct',revision=manifest['revision'],gpu=4,pid=os.getpid(),dtype='bfloat16',max_new_tokens=128,do_sample=False,offline=True,model_files_verified=True,load_seconds=load_seconds,total_seconds=time.monotonic()-start,peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,torch_peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,gpu_memory_snapshots=snapshots,results=results,interpretation='Two-sentence functionality check, not benchmark or leak proof')
   save('result.json',result)
   del model,tokenizer
   import gc;gc.collect();torch.cuda.empty_cache()
   save('status.json',dict(stage='complete_process_exiting',pid=os.getpid(),gpu=4,updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
   print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
  except BaseException as exc:
   save('status.json',dict(stage='failed',error_type=type(exc).__name__,pid=os.getpid(),gpu=4));raise
if __name__=='__main__':main()
