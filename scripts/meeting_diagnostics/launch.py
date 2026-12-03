"""Detached, resumable AISHELL-4 diagnostic worker; local services only."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit-recordings',type=int,default=0)
    args=parser.parse_args()
    out=Path('/data/lsr/dataflow/evidence/capacity/aishell4_diagnostics')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    command=['/data/lsr/envs/dataflow/bin/python','-B',str(Path(__file__).with_name('run.py'))]
    if args.limit_recordings:
        command+=['--limit-recordings',str(args.limit_recordings)]
    with (out/'processing.log').open('ab') as log:
        child=subprocess.Popen(command,cwd='/data/lsr/dataflow',env=environment(),
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    result={'pid':child.pid,'command':command}
    (out/'launch.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':
    main()
