"""Launch only the authorized first AISHELL-4 meeting experiment, detached."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment

out=Path('/data/lsr/dataflow/evidence/capacity/aishell4_resegmentation')
out.mkdir(parents=True,exist_ok=True)
with (out/'run.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
cmd=['/data/lsr/envs/dataflow/bin/python','-B',str(Path(__file__).with_name('resegment.py'))]
with (out/'processing.log').open('ab') as log:
    p=subprocess.Popen(cmd,cwd='/data/lsr/dataflow/DataFlow',env=environment(),stdin=subprocess.DEVNULL,
                       stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result={'pid':p.pid,'command':cmd}
(out/'launch.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
