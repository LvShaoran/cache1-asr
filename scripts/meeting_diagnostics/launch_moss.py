"""Run one whole-meeting MOSS comparison on a specified GPU, detached."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment
parser=argparse.ArgumentParser();parser.add_argument('--gpu',type=int,required=True);args=parser.parse_args()
out=Path('/data/lsr/dataflow/evidence/capacity/aishell4_moss');out.mkdir(parents=True,exist_ok=True)
with (out/'orchestrator.lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
free=int(subprocess.check_output(['nvidia-smi',f'--id={args.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
assert free>=40000,'Insufficient free GPU memory for whole meeting'
env=environment();env['CUDA_VISIBLE_DEVICES']=str(args.gpu);env['TRANSFORMERS_OFFLINE']='1'
cmd=['/data/lsr/envs/dataflow/bin/python','-B',str(Path(__file__).with_name('moss_experiment.py'))]
with (out/'processing.log').open('ab') as log:
    child=subprocess.Popen(cmd,cwd='/data/lsr/dataflow/DataFlow',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
state={'pid':child.pid,'gpu':args.gpu,'command':cmd};(out/'launch.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state))
