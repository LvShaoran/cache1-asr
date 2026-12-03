"""Whole-meeting MOSS inference in its existing environment; no project ASR scoring."""
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment
os.environ.update(environment())
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,'/data/lsr/MOSS-Transcribe-Diarize')

ROOT=Path('/data/lsr/dataflow')
OUT=ROOT/'evidence/capacity/aishell4_moss'
MODEL=Path('/data/lsr/models/MOSS-Transcribe-Diarize')
RID='20200616_M_R001S01C01'


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    from moss_transcribe_diarize.app.model_runner import ModelRunner
    from moss_transcribe_diarize import parse_transcript
    from moss_transcribe_diarize.inference_utils import DEFAULT_PROMPT
    OUT.mkdir(parents=True,exist_ok=True)
    rec=json.loads((ROOT/'evidence/capacity/remaining_processing/recordings/aishell4'/f'{RID}.json').read_text())
    assert sha(rec['normalized_audio_path'])==rec['normalized_audio_sha256']
    files=list(MODEL.glob('*.json'))+list(MODEL.glob('*.py'))+list(MODEL.glob('*.safetensors'))
    files += [Path(__file__),Path('/data/lsr/MOSS-Transcribe-Diarize/moss_transcribe_diarize/inference_utils.py'),
              Path('/data/lsr/MOSS-Transcribe-Diarize/moss_transcribe_diarize/app/model_runner.py'),
              Path('/data/lsr/MOSS-Transcribe-Diarize/moss_transcribe_diarize/transcript_parser.py')]
    protocol={'recording_id':RID,'audio_path':rec['normalized_audio_path'],'audio_sha256':rec['normalized_audio_sha256'],
              'duration_seconds':rec['duration_seconds'],'model':str(MODEL),'files_sha256':{str(p):sha(p) for p in files},
              'max_new_tokens':32768,'max_length':131072,'decoding':'greedy','dtype':'bf16',
              'whole_recording_single_request':True,'prompt':DEFAULT_PROMPT,
              'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers']}}
    pp=OUT/'moss_protocol.json'
    if pp.exists():assert json.loads(pp.read_text())==protocol,'MOSS protocol changed'
    else:save(pp,protocol)
    last=[0.0]
    def progress(stage,progress,tokens):
        if time.monotonic()-last[0]<5:return
        last[0]=time.monotonic()
        save(OUT/'moss_status.json',{'updated_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'stage':stage,'generated_tokens':tokens,'pid':os.getpid(),'max_new_tokens':32768})
    if not (OUT/'moss_raw.json').exists():
        runner=ModelRunner(MODEL,device='cuda:0',dtype='bf16')
        result=runner.transcribe(rec['normalized_audio_path'],max_length=131072,max_new_tokens=32768,
                                decoding='greedy',status_callback=progress)
        save(OUT/'moss_raw.json',result.to_dict())
    raw=json.loads((OUT/'moss_raw.json').read_text())
    (OUT/'moss_raw.txt').write_text(raw['text'])
    parsed=[{'start':s.start,'end':s.end,'speaker':s.speaker,'text':s.text} for s in parse_transcript(raw['text'])]
    save(OUT/'moss_parsed.json',parsed)
    if raw['generated_tokens']>=32768:raise RuntimeError('MOSS token cap reached; preserve output, do not treat as complete')
    save(OUT/'moss_status.json',{'stage':'complete','generated_tokens':raw['generated_tokens'],
        'segments':len(parsed),'elapsed_seconds':raw['elapsed_sec'],'pid':os.getpid()})


if __name__=='__main__':
    try:main()
    except Exception as exc:
        save(OUT/'moss_status.json',{'stage':'failed','error':f'{type(exc).__name__}: {exc}','pid':os.getpid()})
        traceback.print_exc();raise
