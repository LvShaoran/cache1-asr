"""Pause only our own experiment worker, preserving checkpoints and model services."""
import fcntl
import json
import os
from pathlib import Path
import signal
import time
import sys
sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment
os.environ.update(environment())
from run import save,now

out=Path('/data/lsr/dataflow/evidence/capacity/english_pause_validation')
state=json.loads((out/'status.json').read_text());pid=state['pid']
expected='/data/lsr/dataflow/scripts/meeting_diagnostics/english_pause.py'
proc=Path('/proc')/str(pid)/'cmdline'
if proc.exists():
    argv=proc.read_bytes().split(b'\0')
    assert expected.encode() in argv, 'PID no longer belongs to this experiment'
    os.kill(pid,signal.SIGTERM)
with (out/'run.lock').open('a') as lock:
    for attempt in range(100):
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:time.sleep(.1)
    else:raise RuntimeError('Worker did not release lock; inspect before any restart')
    old=json.loads((out/'status.json').read_text())
    save(out/'pause_checkpoint.json',{'paused_at':now(),'reason':'Explicit user request to pause and inspect AMI','previous_status':old,
         'completed_row_files':sum(1 for p in (out/'tracks').glob('*/*/rows/*.json')),
         'complete_track_summaries':sum(1 for p in (out/'tracks').glob('*/*/summary.json')),
         'note':'Any in-flight HTTP response may finish at the server without being cached; no new worker requests after SIGTERM. Model services left running.'})
    old.update(stage='paused_by_user',updated_at=now(),error=None)
    save(out/'status.json',old)
print(json.dumps({'paused':True,'worker_pid':pid,'checkpoint':str(out/'pause_checkpoint.json')},ensure_ascii=False))
