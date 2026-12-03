"""Use the migrated project environment with all writable caches under /data/lsr."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/processing'
sys.path.insert(0, '/data/lsr/local_services')
from runtime_env import environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--limit-per-source', type=int, default=0)
    args = parser.parse_args()
    env = environment()
    env.update(PYTHONPATH=str(ROOT / 'DataFlow'), PYTHONNOUSERSITE='1',
               CUDA_VISIBLE_DEVICES='', DF_LOGGING_LEVEL='WARNING')
    env['PATH'] = '/data/lsr/envs/dataflow/bin:' + env.get('PATH', '')
    command = ['/data/lsr/envs/dataflow/bin/python', '-B',
               str(Path(__file__).with_name('run.py')), '--limit-per-source', str(args.limit_per_source)]
    if not args.background:
        os.chdir(ROOT / 'DataFlow')
        os.execve(command[0], command, env)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'processing.log').open('ab') as log:
        child = subprocess.Popen(command, cwd=ROOT / 'DataFlow', env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps({'pid': child.pid, 'log': str(OUT / 'processing.log'),
                      'status': str(OUT / 'status.json')}))


if __name__ == '__main__':
    main()
