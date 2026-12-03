"""Detached bounded retry supervisor for frozen AMI/ICSI acquisition only."""
import datetime,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path

ROOT=Path('/data/lsr/dataflow')
DS=sys.argv[1]
assert DS in ('ami','icsi')
REG=ROOT/f'data_registry/{DS}/candidates'

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,value):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def update(phase,attempt,child=None,**extra):
 done=[json.loads(p.read_text()) for p in REG.glob('*.verification.json')]
 plan=json.loads((REG/'sampling_plan.frozen.json').read_text())
 hours=sum(r['duration_seconds'] for r in done)/3600
 state=dict(state=phase,pid=os.getpid(),child_pid=child,attempt=attempt,max_attempts=12,
  heartbeat_at=now(),verified_meetings=len(done),planned_meetings=len(plan['selected']),verified_hours=hours,
  independent_of_client_connection=True,new_qualified_hours_credited=0,**extra)
 save(REG/'worker_state.json',state)
 with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  f=ROOT/'data_registry/CAPACITY.md';lines=f.read_text().splitlines()
  ident='en06' if DS=='ami' else 'en07';name=DS.upper();target=5 if DS=='ami' else 4;budget=6.5 if DS=='ami' else 5.2
  labels={'running':'后台续传中','retry_wait':'后台等待重试','complete':'候选已补齐','failed':'后台已停止，查看错误'}
  label=labels[phase];link=f'{DS}/candidates/'+('summary.json' if phase=='complete' else 'worker_state.json')
  for i,line in enumerate(lines):
   if line.startswith(f'| {ident} | [{name}／会议]'):
    lines[i]=f'| {ident} | [{name}／会议]({link}) | {target} | {budget} | {len(done)} / {len(plan["selected"])} 场 | {hours:.6f} | {label} | 原链接低并发续传，断点保留；临时错误退避重试，校验错误停止。服务器独立任务，客户端断开不影响；当前第 {attempt}/12 次尝试，新增合格小时 0。 |'
   elif line.startswith(f'| {ident} | {name}／英文会议 |') and len(line.split('|'))==6:
    fields=line.split('|');fields[3]=' '+label+' '
    fields[4]=f' 已核对 {len(done)}/{len(plan["selected"])} 场、{hours:.6f} h；候选预算 {budget} h。完整文件和断点保留，原小样本复核结论不变。本任务只下载及核验，不运行模型。[后台状态]({DS}/candidates/worker_state.json) · [日志]({DS}/candidates/acquisition.log)。 '
    lines[i]='|'.join(fields)
   elif line.startswith('AMI / ICSI 的分子仅统计'):
    lines[i]='AMI / ICSI 的分子仅统计已有完整会议 verification 记录，分母为冻结计划；后台任务及重试状态见各行链接，日志为对应 candidates/acquisition.log。任务独立于客户端连接，不承诺服务器重启后自动恢复。'
  t=f.with_suffix('.md.tmp');t.write_text('\n'.join(lines)+'\n');t.replace(f)
 return state

def main():
 signal.signal(signal.SIGHUP,signal.SIG_IGN)
 with (REG/'worker.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for attempt in range(1,13):
   print(json.dumps(dict(event='attempt_start',dataset=DS,attempt=attempt,time=now())),flush=True)
   process=subprocess.Popen(['/usr/bin/python3','-u','-B',str(ROOT/'scripts/candidate_acquisition/acquire_meetings.py'),DS],cwd=ROOT,stdin=subprocess.DEVNULL)
   while True:
    update('running',attempt,process.pid)
    try:code=process.wait(timeout=30);break
    except subprocess.TimeoutExpired:pass
   state=json.loads((REG/'status.json').read_text())
   if code==0 and state.get('status')=='candidate_acquired_integrity_verified':
    update('complete',attempt,exit_code=code);print(json.dumps(dict(event='complete',dataset=DS,time=now())),flush=True);return
   if not state.get('retryable') or attempt==12:
    update('failed',attempt,exit_code=code,error=state.get('error','Worker stopped without completion'))
    print(json.dumps(dict(event='stopped',dataset=DS,attempt=attempt,retryable=state.get('retryable',False))),flush=True);return
   delay=min(300,60*2**(attempt-1));deadline=time.time()+delay
   print(json.dumps(dict(event='retry_wait',dataset=DS,delay_seconds=delay,attempt=attempt)),flush=True)
   while time.time()<deadline:
    update('retry_wait',attempt,error=state.get('error'),next_retry_at=datetime.datetime.fromtimestamp(deadline,datetime.timezone.utc).isoformat())
    time.sleep(min(30,max(0,deadline-time.time())))

if __name__=='__main__':main()
