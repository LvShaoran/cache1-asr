"""Launch requested bounded meeting downloader with fixed logs and PID, no model jobs."""
import argparse,json,os,subprocess,datetime
from pathlib import Path
def main():
 parser=argparse.ArgumentParser();parser.add_argument('dataset',choices=['ami','icsi']);ds=parser.parse_args().dataset
 root=Path('/data/lsr/dataflow');reg=root/f'data_registry/{ds}/candidates';reg.mkdir(parents=True,exist_ok=True)
 state=reg/'job.json'
 if state.exists():
  old=json.loads(state.read_text());p=Path('/proc')/str(old['pid'])/'cmdline'
  if p.exists() and any(x in p.read_bytes() for x in [b'acquire_meetings.py',b'meeting_download_worker.py']):raise RuntimeError('Existing downloader still running')
 env=os.environ.copy();env.update(TMPDIR='/data/lsr/tmp',TMP='/data/lsr/tmp',TEMP='/data/lsr/tmp',XDG_CACHE_HOME='/data/lsr/.cache',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 cmd=['/usr/bin/nohup','/usr/bin/python3','-u','-B',str(root/'scripts/candidate_acquisition/meeting_download_worker.py'),ds]
 with (reg/'acquisition.log').open('ab') as log:p=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 value={'pid':p.pid,'command':cmd,'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Frozen meeting acquisition only; no ASR or model processing','log':str(reg/'acquisition.log'),'worker_state':str(reg/'worker_state.json'),'detachment':'nohup; new session; stdin /dev/null; log files; no terminal dependency','retry_policy':'one audio stream per dataset; 4 per-range attempts; up to 12 job attempts for transient transfer errors only'};state.write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
if __name__=='__main__':main()
