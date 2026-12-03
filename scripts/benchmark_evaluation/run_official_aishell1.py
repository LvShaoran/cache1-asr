"""Acquire the complete official AISHELL-1 test partition and run frozen ASR evaluation.
Public pinned mirror only; preserves prior evidence, train candidates and services.
"""
import argparse
import collections
import concurrent.futures as futures
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import wave

ROOT=Path('/data/lsr/dataflow')
OUT=ROOT/'evidence/capacity/official_benchmarks/aishell1_test'
DATA=ROOT/'datasets/aishell1/official_test'
REPO='shenyunhang/AISHELL-1'
REV='2724409d538167445e43ebf846990319f12a1cbf'
URL='https://hf-mirror.com/datasets/'+REPO+'/resolve/'+REV+'/'
API='https://hf-mirror.com/api/datasets/'+REPO+'/tree/'+REV+'/'
sys.path.insert(0,'/data/lsr/local_services')
from runtime_env import environment
ENV=environment()
ENV['PATH']='/data/lsr/envs/dataflow/bin:'+ENV['PATH']
ENV['PYTHONPATH']=str(ROOT/'DataFlow')
os.environ.update(ENV)
sys.path.insert(0,str(ROOT/'DataFlow'))
from dataflow.utils.speech.benchmark import file_hash,digest


def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');temp.replace(path)
def status(stage,**extra):
    state=dict(updated_at=now(),stage=stage,pid=os.getpid(),**extra)
    save(OUT/'status.json',state);print(json.dumps(state,ensure_ascii=False),flush=True)
    if stage in {'acquiring_test_audio','verifying_all_test_audio','evaluating_official_test','complete','failed'}:publish_docs(state)
def freeze(path,value):
    if path.exists():
        if json.loads(path.read_text())!=value:raise RuntimeError('Frozen metadata differs: '+str(path))
    else:save(path,value)


def fetch_json(url,path):
    if path.exists():return json.loads(path.read_text())
    path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_suffix('.part')
    result=subprocess.run(['/usr/bin/curl','-q','-fLsS','--connect-timeout','15','--max-time','90',
                           '--retry','2','--retry-delay','2',url,'-o',str(part)],capture_output=True,env=ENV)
    if result.returncode:raise RuntimeError(f'Metadata fetch failed (curl {result.returncode}): {path.name}')
    value=json.loads(part.read_text());part.replace(path);return value


def prepare():
    status('preparing_official_test_manifest')
    upstream=OUT/'upstream'
    tree=fetch_json(API+'data_aishell/wav/test?limit=1000',upstream/'test_speakers.json')
    if len(tree)!=20 or any(x['type']!='directory' for x in tree):raise RuntimeError('Unexpected official test speaker tree')
    speakers=sorted(x['path'].split('/')[-1] for x in tree)
    def speaker(s):
        rows=fetch_json(API+'data_aishell/wav/test/'+s+'?limit=1000',upstream/(s+'.json'))
        if len(rows)>=1000:raise RuntimeError('Pagination needed; do not silently truncate')
        if any(x['type']!='file' or not x['path'].startswith('data_aishell/wav/test/'+s+'/') or not x['path'].endswith('.wav') for x in rows):raise RuntimeError('Unexpected test member')
        return rows
    with futures.ThreadPoolExecutor(max_workers=4) as pool:members=[r for rows in pool.map(speaker,speakers) for r in rows]
    if len(members)!=7176 or len({r['path'] for r in members})!=7176:raise RuntimeError('Expected 7176 distinct official test WAVs')
    trans_path=ROOT/'data_registry/aishell1/candidates_20261101/upstream/aishell_transcript_v0.8.txt'
    texts={}
    for line_number,line in enumerate(trans_path.open(),1):
        cells=line.strip().split(maxsplit=1)
        if len(cells)!=2:raise RuntimeError('Malformed transcript line '+str(line_number))
        if cells[0] in texts:raise RuntimeError('Duplicate reference ID')
        texts[cells[0]]=cells[1]
    local=collections.defaultdict(list)
    for p in (ROOT/'datasets/aishell1').rglob('*.wav'):local[p.stem].append(p)
    rows=[]
    for item in sorted(members,key=lambda r:r['path']):
        sample=Path(item['path']).stem;speaker_id=Path(item['path']).parent.name
        expected=item.get('lfs',{}).get('oid')
        if not isinstance(expected,str) or len(expected)!=64:raise RuntimeError('Missing source SHA256')
        if sample not in texts:raise RuntimeError('Test audio has no reference: '+sample)
        path=DATA/speaker_id/(sample+'.wav')
        for existing in local.get(sample,[]):
            if existing.stat().st_size==item['size'] and file_hash(existing)==expected:
                path=existing;break
        rows.append(dict(dataset='aishell1',recording_id=sample,speaker_id=speaker_id,language='zh',
                         split='test',strategy='provided_segments',audio_path=str(path),text=texts[sample],
                         source_path=item['path'],source_bytes=item['size'],source_audio_sha256=expected,
                         source_repo=REPO,source_revision=REV,official_split='test'))
    previous=ROOT/'data_registry/aishell1/candidates_20261101/manifest.jsonl'
    old=[json.loads(line) for line in previous.open() if line.strip()]
    overlap_ids=set(r['recording_id'] for r in rows)&{r['sample_id'] for r in old}
    overlap_speakers=set(speakers)&{r['speaker_id'] for r in old}
    if overlap_ids or overlap_speakers:raise RuntimeError('Test overlaps prior candidate IDs/speakers; investigate before running')
    plan=dict(dataset='aishell1',official_split='test',expected_samples=7176,expected_speakers=20,
              speakers=speakers,source_repo=REPO,revision=REV,official_resource='https://www.openslr.org/33/',
              transport='Pinned third-party mirror of official test directory; SHA256 verified against mirror LFS metadata.',
              source_transcript=str(trans_path),source_transcript_sha256=file_hash(trans_path),
              prior_candidate_manifest_sha256=file_hash(previous),prior_candidate_splits=dict(collections.Counter(r['official_split'] for r in old)),
              prior_candidate_id_overlap=sorted(overlap_ids),prior_candidate_speaker_overlap=sorted(overlap_speakers),
              independence='No ID/speaker overlap with prior local train candidates; model pretraining exposure is unknown.',
              source_bytes=sum(r['source_bytes'] for r in rows),
              policy='All official test rows, original references/boundaries, no filtering, no smoothing/semantic judge; fixed existing pipeline rules.',
              records=rows)
    freeze(OUT/'acquisition_manifest.json',plan)
    return plan


pace_lock=threading.Lock();next_request=0.
def pace():
    global next_request
    with pace_lock:
        start=max(time.monotonic(),next_request);next_request=start+.16
    delay=start-time.monotonic()
    if delay>0:time.sleep(delay)


def acquire(plan):
    completed=0;failures=[]
    def one(row):
        path=Path(row['audio_path']);part=path.with_suffix('.wav.part')
        if path.exists():
            if path.stat().st_size!=row['source_bytes'] or file_hash(path)!=row['source_audio_sha256']:raise RuntimeError('Existing file mismatch; not overwritten: '+str(path))
            return 'reused'
        path.parent.mkdir(parents=True,exist_ok=True)
        if not(part.exists() and part.stat().st_size==row['source_bytes'] and file_hash(part)==row['source_audio_sha256']):
            pace()
            proc=subprocess.run(['/usr/bin/curl','-q','-fLsS','--connect-timeout','15','--max-time','120',
                  '--retry','2','--retry-delay','3','--retry-max-time','200','--max-filesize',str(row['source_bytes']),
                  URL+row['source_path']+'?download=true','-o',str(part)],capture_output=True,env=ENV)
            if proc.returncode:return 'failed_transfer_'+str(proc.returncode)
        if part.stat().st_size!=row['source_bytes'] or file_hash(part)!=row['source_audio_sha256']:return 'failed_integrity'
        part.replace(path);return 'downloaded'
    counts=collections.Counter()
    for round_number in range(3):
        todo=plan['records'] if round_number==0 else failures;failures=[]
        with futures.ThreadPoolExecutor(max_workers=16) as pool:
            jobs={pool.submit(one,r):r for r in todo}
            for future in futures.as_completed(jobs):
                result=future.result();counts[result]+=1
                if result.startswith('failed'):failures.append(jobs[future])
                else:completed+=1
                if (completed+len(failures))%100==0:
                    status('acquiring_test_audio',completed=completed,total=7176,round=round_number,failed_this_round=len(failures),transfer_counts=dict(counts))
        if not failures:break
    if failures:
        save(OUT/'download_failures.json',[r['recording_id'] for r in failures]);raise RuntimeError('Some test WAVs are still missing; partial files retained')
    status('verifying_all_test_audio',completed=completed,total=7176)
    seconds=0.;pcm_seen={};duplicate=[];file_records=[]
    for row in plan['records']:
        path=Path(row['audio_path'])
        if file_hash(path)!=row['source_audio_sha256']:raise RuntimeError('Post-download source hash mismatch')
        with wave.open(str(path),'rb') as wav:
            if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate())!=(1,2,16000):raise RuntimeError('Unexpected test WAV format')
            frames=wav.getnframes();pcm=wav.readframes(frames)
            if frames<=0 or len(pcm)!=frames*2:raise RuntimeError('Truncated/empty WAV')
        h=hashlib.sha256(pcm).hexdigest()
        if h in pcm_seen:duplicate.append([pcm_seen[h],row['recording_id']])
        else:pcm_seen[h]=row['recording_id']
        seconds+=frames/16000
        file_records.append(dict(recording_id=row['recording_id'],frames=frames,pcm_sha256=h,source_sha256=row['source_audio_sha256']))
    save(OUT/'integrity.json',dict(updated_at=now(),samples=7176,speakers=20,seconds=seconds,hours=seconds/3600,
       full_decode_and_source_hash_verified=True,pcm_duplicate_pairs=duplicate,duplicates_policy='Official test rows retained, not filtered.',
       prior_id_overlap=plan['prior_candidate_id_overlap'],prior_speaker_overlap=plan['prior_candidate_speaker_overlap'],files=file_records))
    manifest=OUT/'input.jsonl'
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in plan['records'])
    if manifest.exists() and manifest.read_text()!=content:raise RuntimeError('Input manifest is frozen')
    if not manifest.exists():manifest.write_text(content)
    return manifest


def publish_docs(state):
    marker='<!-- aishell1-official-test -->';end='<!-- /aishell1-official-test -->'
    stage=state['stage']
    body=f"{marker}\n## AISHELL-1 完整官方 test 评测\n\n更新：{now()}；状态 `{stage}`。按用户要求，不再恢复AMI/ICSI批量；先评测AISHELL-1完整官方test，再准备AISHELL-2。\n\n范围固定7176条、20说话人，使用官方单句边界与原参考；标准化、Silero VAD/信号诊断、默认Qwen及异常时1.1重试、双路对齐、基础/数字字形WER-CER。顺滑/语义归因/SED/说话人推理关闭，无高错误样本过滤。源音频通过固定版本第三方镜像获取，LFS SHA256与完整解码核验；清单与此前train候选ID和说话人交集为0，不保证预训练模型未见过公开测试集。\n"
    if 'completed' in state:body+=f"\n音频获取/核验进度：{state['completed']}/7176。\n"
    if stage=='complete':
        summary=json.loads((OUT/'evaluation/summary.json').read_text())
        metrics=summary['groups']['aishell1/zh/provided_segments/test']['metrics']
        body+='\n| 口径 | CER | WER |\n|---|---:|---:|\n'
        for key,label in [('basic','基础清洗'),('normalized','数字/字形规则')]:
            vals=[metrics['selected/'+key+'/'+m] for m in ['cer','wer']]
            body+='| '+label+' | '+' | '.join(f"{v['rate']:.4%}（{v['errors']}/{v['reference_units']}）" for v in vals)+' |\n'
        body+='\n全量独立编辑距离复算及清单覆盖核验见verification.json；逐说话人见speaker_metrics.json。阈值结论仅限本次完整官方test及声明规则，不推广至所有口音/会议场景；不自动增加人工合格小时。\n'
    elif stage=='failed':body+='\n任务中止，已完成缓存/下载保留；须核查status.json，不将部分结果当作全量。\n'
    body+='\n[进度](../evidence/capacity/official_benchmarks/aishell1_test/status.json) · [pipeline进度](../evidence/capacity/official_benchmarks/aishell1_test/evaluation/status.json) · [固定清单](../evidence/capacity/official_benchmarks/aishell1_test/acquisition_manifest.json) · [完整性](../evidence/capacity/official_benchmarks/aishell1_test/integrity.json) · [结果](../evidence/capacity/official_benchmarks/aishell1_test/evaluation/summary.json) · [试听](../evidence/capacity/official_benchmarks/aishell1_test/evaluation/review.html)。尚未生成的链接表示对应阶段未完成。\n'+end
    lockpath=ROOT/'evidence/capacity/processing/capacity.lock';lockpath.parent.mkdir(parents=True,exist_ok=True)
    with lockpath.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=ROOT/'data_registry/CAPACITY.md';text=p.read_text()
        if marker in text:text=text[:text.index(marker)]+body+text[text.index(end)+len(end):]
        else:
            first=text.index('<!--');text=text[:first]+body+'\n\n'+text[first:]
        lines=text.splitlines();lines[2]=f'最后修改：{now()}（北京时间）。'
        temp=p.with_suffix('.md.tmp');temp.write_text('\n'.join(lines)+'\n');temp.replace(p)


def verify_evaluation(manifest,summary):
    from dataflow.utils.speech.error_rates import normalize_text,character_tokens,edit_distance
    import jieba
    tokenizer=jieba.Tokenizer();tokenizer.tmp_dir='/data/lsr/.cache';tokenizer.initialize()
    expected={r['recording_id']:r for r in (json.loads(x) for x in manifest.open())}
    seen=set();totals=collections.defaultdict(collections.Counter);speakers={}
    for path in sorted((OUT/'evaluation/recordings').glob('*.json')):
        row=json.loads(path.read_text());rid=row['recording_id']
        if rid in seen or rid not in expected:raise RuntimeError('Duplicate/unexpected evaluated sample')
        seen.add(rid);source=expected[rid]
        if len(row['segments'])!=1 or len(row['blocks'])!=1 or len(row['references'])!=1:raise RuntimeError('Official single-clip boundary changed')
        if row['blocks'][0]['text']!=source['text']:raise RuntimeError('Official reference changed')
        speaker=speakers.setdefault(source['speaker_id'],dict(samples=0,metrics=collections.defaultdict(collections.Counter)))
        speaker['samples']+=1
        for stage,rules in [('basic',False),('normalized',True)]:
            for version,field in [('default','default_transcript'),('selected','transcript')]:
                a,b=[normalize_text(x,language='zh',normalize_numbers=rules,normalize_glyphs=rules) for x in [source['text'],row['segments'][0][field]]]
                for name,x,y in [('cer',character_tokens(a),character_tokens(b)),('wer',[x for x in tokenizer.cut(''.join(a.split()),HMM=False) if x.strip()],[x for x in tokenizer.cut(''.join(b.split()),HMM=False) if x.strip()])]:
                    counts=dict(errors=edit_distance(x,y),reference_units=len(x));key=version+'/'+stage+'/'+name
                    stored=row['blocks'][0]['scores' if version=='selected' else 'default_scores'][stage][name]
                    if any(counts[k]!=stored[k] for k in counts):raise RuntimeError('Independent edit-distance mismatch')
                    totals[key].update(counts);speaker['metrics'][key].update(counts)
    if seen!=set(expected):raise RuntimeError('Not all 7176 official rows evaluated')
    primary=summary['groups']['aishell1/zh/provided_segments/test']['metrics']
    for key,counts in totals.items():
        if any(counts[k]!=primary[key][k] for k in counts):raise RuntimeError('Aggregate mismatch')
    for speaker in speakers.values():
        for counts in speaker['metrics'].values():counts['rate']=counts['errors']/counts['reference_units'] if counts['reference_units'] else None
    save(OUT/'speaker_metrics.json',speakers)
    save(OUT/'verification.json',dict(updated_at=now(),samples=len(seen),speakers=len(speakers),
        complete_official_test=True,original_references_unchanged=True,independent_dp_counts_match=True,
        summary_sha256=file_hash(OUT/'evaluation/summary.json'),input_sha256=file_hash(manifest),
        qualified_hours_added=0))


def model_revision(model_path,service_record):
    p=Path(model_path)
    files=sorted([x for x in p.iterdir() if x.is_file() and (x.suffix in {'.json','.safetensors'} or x.name.endswith('.model'))])
    hashes={x.name:file_hash(x) for x in files}
    return dict(model_path=str(p),model_files=hashes,service_record_sha256=file_hash(service_record))


def evaluate(manifest):
    import requests
    from dataflow.serving.qwen_asr_serving import QwenASRServing
    from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
    from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechBenchmarkPipeline
    session=requests.Session();session.trust_env=False
    models=session.get('http://127.0.0.1:8002/v1/models',timeout=15);models.raise_for_status()
    model='/data/lsr/models/Qwen3-ASR-1.7B'
    if model not in [r['id'] for r in models.json()['data']]:raise RuntimeError('Unexpected ASR model')
    health=session.get('http://127.0.0.1:8010/health',timeout=15);health.raise_for_status()
    align_model='/data/lsr/models/Qwen3-ForcedAligner-0.6B'
    if health.json().get('model')!=align_model:raise RuntimeError('Unexpected alignment model')
    revisions=dict(asr=model_revision(model,Path('/data/lsr/local_services/asr.json')),
                   aligner=model_revision(align_model,Path('/data/lsr/local_services/aligner.json')))
    freeze(OUT/'model_revisions.json',revisions)
    services=[]
    try:
        asr=QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions',model,language='zh',read_timeout=240)
        retry=QwenASRServing('http://127.0.0.1:8002/v1/audio/transcriptions',model,language='zh',read_timeout=240,repetition_penalty=1.1)
        aligner=QwenForcedAlignerServing('http://127.0.0.1:8010/v1/align',read_timeout=180)
        services=[asr,retry,aligner]
        for service in services:service.session.trust_env=False
        status('evaluating_official_test',total=7176,pipeline_status=str(OUT/'evaluation/status.json'))
        summary=SpeechBenchmarkPipeline(asr,aligner,str(manifest),str(OUT/'evaluation'),digest(revisions['asr']),digest(revisions['aligner']),
                    retry_serving=retry,vad_backend='silero',enable_smoothing=False, enable_sed=False).forward()
        if summary['recordings']!=7176:raise RuntimeError('Incomplete official test evaluation')
        verify_evaluation(manifest,summary)
        status('complete',total=7176,summary_path=str(OUT/'evaluation/summary.json'))
    finally:
        for service in services:service.cleanup()
        session.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--download-only',action='store_true');parser.add_argument('--background',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.background:
        with (OUT/'worker.lock').open('a') as check:
            fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (OUT/'processing.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve())],stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,cwd=str(ROOT/'DataFlow'),env=ENV,start_new_session=True,close_fds=True)
        save(OUT/'worker.json',dict(pid=child.pid,launched_at=now(),script=str(Path(__file__).resolve()),log=str(OUT/'processing.log')))
        print(json.dumps(dict(background_pid=child.pid,log=str(OUT/'processing.log'))),flush=True);return
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=prepare()
        if args.prepare_only:
            status('manifest_prepared',samples=7176,speakers=20,source_bytes=plan['source_bytes']);return
        manifest=acquire(plan)
        if not args.download_only:evaluate(manifest)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('failed',error_type=type(exc).__name__,message=str(exc)[:400]);raise
