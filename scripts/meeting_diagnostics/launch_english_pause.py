"""Detached English meeting experiment; no model service restarts."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment

out=Path('/data/lsr/dataflow/evidence/capacity/english_pause_validation');out.mkdir(parents=True,exist_ok=True)
with (out/'launch.lock').open('a') as launch:
    fcntl.flock(launch,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (out/'run.lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'status.json').exists() and json.loads((out/'status.json').read_text())['stage']=='complete':raise SystemExit('Already complete')
    cmd=['/data/lsr/envs/dataflow/bin/python','-B',str(Path(__file__).with_name('english_pause.py'))]
    with (out/'processing.log').open('ab') as log:
        p=subprocess.Popen(cmd,cwd='/data/lsr/dataflow/DataFlow',env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    state={'pid':p.pid,'command':cmd};(out/'launch.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state))
