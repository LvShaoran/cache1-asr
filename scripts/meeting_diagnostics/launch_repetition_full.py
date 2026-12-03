"""Start the full comparison detached; do not restart any model service."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment

out=Path('/data/lsr/dataflow/evidence/capacity/aishell4_pause_validation/repetition_full')
out.mkdir(parents=True,exist_ok=True)
with (out/'launch.lock').open('a') as launch_lock:
    fcntl.flock(launch_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (out/'run.lock').open('a') as run_lock:fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'status.json').exists() and json.loads((out/'status.json').read_text())['stage']=='complete':
        raise SystemExit('Already complete; not starting duplicate task.')
    command=['/data/lsr/envs/dataflow/bin/python','-B',str(Path(__file__).with_name('repetition_full.py'))]
    with (out/'processing.log').open('ab') as log:
        p=subprocess.Popen(command,cwd='/data/lsr/dataflow/DataFlow',env=environment(),stdin=subprocess.DEVNULL,
                           stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    state={'pid':p.pid,'command':command};(out/'launch.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state))
