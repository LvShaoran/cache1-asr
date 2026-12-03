"""Acquire ~130 NEW timeline hours and process intact channels with frozen ASR.

The controller owns its lock and passes it to every child, including downloaders.
No pilot outputs or existing pipeline code are modified. Downloaded source tars
are resumable and verified against pinned LFS SHA256 before member extraction.
"""
import argparse
import collections
from contextlib import ExitStack
import fcntl
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time

import requests
import soundfile as sf

import acquire as pilot
import process as adapter
from process_b00001 import ENV, now, file_hash, save, write, freeze, model_revision, add_metrics, verify_batch

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/duplexconv_bulk'
DATA = ROOT / 'datasets/duplexconv/bulk'
PYTHON = '/data/lsr/envs/dataflow/bin/python'
TARGET_PER_DOMAIN = 65 * 3600
DOMAINS = ('Edu', 'none_Edu')
MODEL = '/data/lsr/models/Qwen3-ASR-1.7B'
ALIGNER = '/data/lsr/models/Qwen3-ForcedAligner-0.6B'
MIN_FREE = 100 * 1024**3


def read(path):
    return json.loads(Path(path).read_text())


def database():
    db = sqlite3.connect(OUT / 'ledger.sqlite3', timeout=60)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA busy_timeout=60000')
    return db


def ensure_disk():
    if shutil.disk_usage(ROOT).free < MIN_FREE:
        raise RuntimeError('Free disk below 100 GiB reserve')


def pcm_identity(path):
    h = hashlib.sha256()
    with sf.SoundFile(path) as f:
        h.update(f'{f.samplerate}/{f.channels}/{f.subtype}:'.encode())
        if f.subtype != 'PCM_16':
            raise ValueError('Expected source PCM16; do not silently quantize')
        for block in f.blocks(blocksize=65536, dtype='int16', always_2d=True):
            h.update(block.astype('<i2', copy=False).tobytes())
    return h.hexdigest()


def validate_annotation(info, frames, sr, channels):
    if info['fs'] != sr or info['nTrack'] != channels or len(info['asr']) != channels:
        raise ValueError('Annotation/channel layout mismatch')
    count = 0
    for track in info['asr']:
        for sentence in track:
            adapter.source_text(sentence)
            a, b = sentence.get('startInMs'), sentence.get('endInMs')
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (a, b)):
                raise ValueError('Invalid source timestamp')
            if not 0 <= round(a*sr/1000) < round(b*sr/1000) <= frames:
                raise ValueError('Source interval outside WAV')
            count += 1
    if not count:
        raise ValueError('No source intervals; cannot claim processed conversation')
    return count


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    for part in ('archives', 'audio', 'annotations'):
        (DATA / part).mkdir(parents=True, exist_ok=True)
    for part in ('samples', 'logs', 'downloads'):
        (OUT / part).mkdir(parents=True, exist_ok=True)
    with database() as db:
        db.executescript('''
        CREATE TABLE IF NOT EXISTS metadata(sid TEXT PRIMARY KEY, domain TEXT, raw TEXT);
        CREATE TABLE IF NOT EXISTS acquired(sid TEXT PRIMARY KEY, domain TEXT, seconds REAL,
            pcm_sha TEXT UNIQUE, payload TEXT);
        CREATE TABLE IF NOT EXISTS excluded(sid TEXT PRIMARY KEY, pcm_sha TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS rejected(sid TEXT PRIMARY KEY, domain TEXT, reason TEXT);
        CREATE TABLE IF NOT EXISTS checkpoints(domain TEXT PRIMARY KEY, shard TEXT, complete INTEGER);
        ''')
    protocol = dict(version='duplexconv-bulk-1', revision=pilot.REV,
        target_new_hours=130, target_seconds_per_domain=TARGET_PER_DOMAIN,
        selection='Sorted source shards, original tar order; 65 new timeline hours per domain; whole last sample; pilot and exact multichannel PCM duplicates excluded',
        languages='Same pilot zh ASR routing; all source LID labels and English retained, no translation',
        pipeline='native channel extraction -> source utterance clips -> provided_segments -> normalization/VAD/signal -> ASR/conditional1.1 -> dual alignment -> unfiltered basic/normalized counts',
        disabled=['SED','diarization','smoothing','translation','semantic_judge','quality_filter'],
        reference_kind='machine-assisted source reference; disagreement is not human gold accuracy',
        duration='decoded frames/sample rate, counted once per original multichannel recording; not per-channel speech hours',
        pilot_manifest_sha256=file_hash(pilot.OUT/'manifest.jsonl'),
        code_sha256={str(p):file_hash(p) for p in [Path(__file__),Path(pilot.__file__),Path(adapter.__file__),ROOT/'scripts/emilia_acquisition/process_b00001.py',
            ROOT/'DataFlow/dataflow/statics/pipelines/api_pipelines/core_speech_benchmark_pipeline.py',
            *sorted((ROOT/'DataFlow/dataflow/operators/core_speech').rglob('*.py')),
            *sorted((ROOT/'DataFlow/dataflow/utils/speech').glob('*.py')),
            *[ROOT/'DataFlow/dataflow/serving'/n for n in ['api_asr_serving.py','qwen_asr_serving.py','qwen_forced_aligner_serving.py']]]},
        trees={d:file_hash(OUT/(d+'_tree.json')) for d in DOMAINS},
        disk_budget_gib=1024, disk_stop_free_gib=100)
    freeze(OUT/'protocol.json',protocol)
    if not (OUT/'metadata_ready.json').exists():
        for domain in DOMAINS:
            p=pilot.OUT/'source_metadata'/domain/'jsons.tar.gz'
            if file_hash(p)!=pilot.SOURCES[domain]['json_sha256']:
                raise RuntimeError('Existing metadata checksum mismatch')
            with database() as db, tarfile.open(p,'r|gz') as tar:
                for m in tar:
                    if not m.isfile() or not m.name.endswith('.json'):continue
                    sid=Path(m.name).stem
                    if not re.fullmatch(re.escape(domain)+r'--\d+',sid):raise ValueError('Unsafe metadata ID')
                    raw=tar.extractfile(m).read().decode('utf-8')
                    prior=db.execute('SELECT raw FROM metadata WHERE sid=?',(sid,)).fetchone()
                    if prior and prior[0]!=raw:raise RuntimeError('Conflicting annotation identity')
                    db.execute('INSERT OR IGNORE INTO metadata VALUES(?,?,?)',(sid,domain,raw))
        with database() as db:
            for r in read(pilot.OUT/'summary.json')['records']:
                if file_hash(r['audio_path'])!=r['audio_sha256']:raise RuntimeError('Pilot source changed')
                db.execute('INSERT OR IGNORE INTO excluded VALUES(?,?)',(r['sample_id'],pcm_identity(r['audio_path'])))
        save(OUT/'metadata_ready.json',dict(updated_at=now(),source_archives_verified=True,pilot_exclusions=10))
    return protocol


def download_archive(source, domain):
    """Resume only exact Content-Range responses; verify full SHA before use."""
    target=DATA/'archives'/Path(source['path']).name
    expected=source['lfs']['oid'];size=source['size']
    if target.exists():
        if target.stat().st_size!=size or file_hash(target)!=expected:
            raise RuntimeError('Existing archive checksum mismatch')
        return target
    part=target.with_suffix('.tar.part')
    for attempt in range(30):
        ensure_disk()
        start=part.stat().st_size if part.exists() else 0
        if start>size:raise RuntimeError('Partial file larger than source')
        if start==size:break
        save(OUT/'downloads'/f'{domain}.json',dict(stage='downloading',updated_at=now(),archive=source['path'],downloaded_bytes=start,total_bytes=size,attempt=attempt+1))
        headers={'Accept-Encoding':'identity','Range':f'bytes={start}-{size-1}'}
        try:
            with requests.get(pilot.BASE+source['path'],params={'download':'true','resume_at':start,'request':time.time_ns()},
                    headers=headers,stream=True,timeout=(25,90)) as response:
                if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{size-1}/{size}':
                    raise ValueError('Server did not honor exact resume range')
                position=start;last=time.monotonic()
                with part.open('ab') as f:
                    for chunk in response.iter_content(1024**2):
                        if position+len(chunk)>size:raise ValueError('Oversized response')
                        f.write(chunk);position+=len(chunk)
                        if time.monotonic()-last>15:
                            ensure_disk();f.flush()
                            save(OUT/'downloads'/f'{domain}.json',dict(stage='downloading',updated_at=now(),archive=source['path'],downloaded_bytes=position,total_bytes=size))
                            last=time.monotonic()
                    f.flush();os.fsync(f.fileno())
                if position!=size:raise ValueError('Truncated download')
            break
        except (requests.RequestException,ValueError) as exc:
            print('download_retry',domain,attempt+1,type(exc).__name__,flush=True)
            if attempt==29:raise RuntimeError('Download retries exhausted') from None
            time.sleep(min(30,attempt+2))
    if part.stat().st_size!=size or file_hash(part)!=expected:
        raise RuntimeError('Downloaded archive SHA256 mismatch; partial retained for inspection')
    part.replace(target)
    save(target.with_suffix('.verified.json'),dict(source_path=source['path'],size=size,sha256=expected,revision=pilot.REV,verified_at=now()))
    return target


def acquire_domain(domain):
    with database() as db:
        excluded={x[0] for x in db.execute('SELECT sid FROM excluded')}
    for source in sorted(read(OUT/(domain+'_tree.json')),key=lambda x:x['path']):
        if not source['path'].endswith('.tar'):continue
        with database() as db:
            seconds=db.execute('SELECT COALESCE(SUM(seconds),0) FROM acquired WHERE domain=?',(domain,)).fetchone()[0]
            checkpoint=db.execute('SELECT shard,complete FROM checkpoints WHERE domain=?',(domain,)).fetchone()
        if seconds>=TARGET_PER_DOMAIN:break
        if checkpoint and checkpoint[1] and source['path']<=checkpoint[0]:continue
        path=download_archive(source,domain)
        save(OUT/'downloads'/f'{domain}.json',dict(stage='extracting_and_verifying',archive=source['path'],updated_at=now()))
        with tarfile.open(path,'r:') as tar:
            for member in tar:
                if not member.isfile() or not member.name.lower().endswith('.wav'):continue
                sid=Path(member.name).stem
                if not re.fullmatch(re.escape(domain)+r'--\d+',sid):raise ValueError('Unexpected audio ID')
                if sid in excluded:continue
                with database() as db:
                    if db.execute('SELECT 1 FROM acquired WHERE sid=?',(sid,)).fetchone():continue
                    if db.execute('SELECT 1 FROM rejected WHERE sid=?',(sid,)).fetchone():continue
                    metadata=db.execute('SELECT raw FROM metadata WHERE sid=? AND domain=?',(sid,domain)).fetchone()
                if not metadata:raise RuntimeError('Audio missing source annotation')
                raw=metadata[0];info=json.loads(raw);info=info.get('wavInfo',info)
                ensure_disk()
                audio=DATA/'audio'/(sid+'.wav');annotation=DATA/'annotations'/(sid+'.json')
                if not audio.exists():
                    temp=audio.with_suffix('.wav.part')
                    with tar.extractfile(member) as src,temp.open('wb') as dst:
                        shutil.copyfileobj(src,dst,1024**2)
                    if temp.stat().st_size!=member.size:raise RuntimeError('Incomplete tar member')
                    temp.replace(audio)
                # On resume compare bytes to the verified archive before using existing output.
                archive_hash=hashlib.sha256()
                with tar.extractfile(member) as src:
                    for block in iter(lambda:src.read(1024**2),b''):archive_hash.update(block)
                if file_hash(audio)!=archive_hash.hexdigest():raise RuntimeError('Extracted source differs from verified tar')
                if annotation.exists() and annotation.read_text()!=raw:raise RuntimeError('Existing annotation differs')
                if not annotation.exists():write(annotation,raw)
                try:
                    facts=sf.info(audio)
                    if facts.subtype!='PCM_16':raise ValueError('Non PCM16 source')
                    count=validate_annotation(info,facts.frames,facts.samplerate,facts.channels)
                    row=dict(sample_id=sid,domain=domain,annotation_path=str(annotation),annotation_sha256=file_hash(annotation),
                             source_sample_rate=info['fs'],source_channels=info['nTrack'],source_duration_seconds=info['timeLenInSec'],
                             source_text_intervals_by_channel=pilot.intervals(info))
                    verified=pilot.verify_audio(audio,row)
                    pcm_sha=pcm_identity(audio)
                except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
                    with database() as db:db.execute('INSERT OR REPLACE INTO rejected VALUES(?,?,?)',(sid,domain,'integrity_or_annotation:'+type(exc).__name__+':'+str(exc)[:300]))
                    continue
                payload=dict(row,**verified,source_audio_archive=source['path'],source_archive_sha256=source['lfs']['oid'],
                             actual_tar_member=member.name,member_offset=member.offset_data,full_source_tar_sha256_verified=True,
                             pcm_sha256=pcm_sha,source_utterances=count)
                with database() as db:
                    db.execute('BEGIN IMMEDIATE')
                    duplicate=db.execute('SELECT sid FROM acquired WHERE pcm_sha=? UNION ALL SELECT sid FROM excluded WHERE pcm_sha=?',(pcm_sha,pcm_sha)).fetchone()
                    if duplicate:
                        db.execute('INSERT OR REPLACE INTO rejected VALUES(?,?,?)',(sid,domain,'duplicate_pcm:'+duplicate[0]))
                        continue
                    db.execute('INSERT INTO acquired VALUES(?,?,?,?,?)',(sid,domain,verified['duration_seconds'],pcm_sha,json.dumps(payload,ensure_ascii=False)))
                    seconds=db.execute('SELECT SUM(seconds) FROM acquired WHERE domain=?',(domain,)).fetchone()[0]
                save(OUT/'downloads'/f'{domain}.json',dict(stage='extracting_and_verifying',updated_at=now(),archive=source['path'],acquired_hours=seconds/3600,last_sample=sid))
                if seconds>=TARGET_PER_DOMAIN:break
        with database() as db:db.execute('INSERT OR REPLACE INTO checkpoints VALUES(?,?,1)',(domain,source['path']))
    with database() as db:
        seconds=db.execute('SELECT COALESCE(SUM(seconds),0) FROM acquired WHERE domain=?',(domain,)).fetchone()[0]
    if seconds<TARGET_PER_DOMAIN:raise RuntimeError('Source exhausted before quota')
    save(OUT/'downloads'/f'{domain}.json',dict(stage='complete',updated_at=now(),acquired_hours=seconds/3600,target_hours=65))


def script_flags(text):
    flags=[]
    if re.search('[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]',text):flags.append('hangul_output_check_language')
    if re.search('[\u3040-\u30ff]',text):flags.append('kana_output_check_language')
    if re.search('[\u0400-\u052f]',text):flags.append('cyrillic_output_check_language')
    return flags


def sample_review(directory, rows):
    h=html.escape
    page=['<!doctype html><meta charset="utf-8"><title>DuplexConv 逐声道复核</title>',
          '<style>body{max-width:1100px;margin:30px auto;font:16px system-ui}pre{white-space:pre-wrap}details{border:1px solid #ccc;padding:12px;margin:10px 0}.flag{color:#a20}</style>',
          '<h1>DuplexConv 逐声道复核</h1><p>来源为机器辅助参考；原始声道保留，未混音。文字体系异常仅标记待核，不自动翻译、替换或免错。</p>',
          '<p><a href="summary.json">统计</a> · <a href="transcripts.jsonl">转写</a></p>']
    last=None
    for r in sorted(rows,key=lambda x:(x['channel_index'],x['start_seconds'],x['recording_id'])):
        if r['channel_index']!=last:
            last=r['channel_index'];url=h(os.path.relpath(r['channel_audio_path'],directory),quote=True)
            page.append(f'<h2>{h(r["sample_id"])} / 声道 {last}</h2><audio controls preload="none" src="{url}"></audio>')
        cer=r['scores']['normalized']['cer']['rate'];label=f'CER {cer:.2%}' if cer is not None else '空参考，保留插入'
        page.append(f'<details><summary>{r["start_seconds"]:.3f}–{r["end_seconds"]:.3f}s · {label}</summary>')
        if r['review_flags']:page.append('<p class="flag">需复核：'+h(', '.join(r['review_flags']))+'</p>')
        page.append('<audio controls preload="none" src="'+h(os.path.relpath(r['normalized_audio_path'],directory),quote=True)+'"></audio>')
        page.append('<p>来源文字：</p><pre>'+h(r['source_text'])+'</pre><p>新转写：</p><pre>'+h(r['transcript'])+'</pre></details>')
    write(directory/'review.html','\n'.join(page))


def process_sample(sid,lane):
    from dataflow.serving.qwen_asr_serving import QwenASRServing
    from dataflow.serving.qwen_forced_aligner_serving import QwenForcedAlignerServing
    from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechBenchmarkPipeline
    from dataflow.utils.speech.benchmark import digest
    directory=OUT/'samples'/sid;directory.mkdir(parents=True,exist_ok=True)
    for path,expected in read(OUT/'protocol.json')['code_sha256'].items():
        if file_hash(path)!=expected:raise RuntimeError('Frozen processing code changed')
    with database() as db:record=json.loads(db.execute('SELECT payload FROM acquired WHERE sid=?',(sid,)).fetchone()[0])
    ensure_disk()
    save(directory/'status.json',dict(stage='preparing_channels',pid=os.getpid(),updated_at=now()))
    rows=adapter.adapt_record(record,directory)
    freeze(directory/'plan.json',dict(source=record,records=rows,lane=lane))
    evaluation=directory/'evaluation';evaluation.mkdir(exist_ok=True)
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    path=evaluation/'input.jsonl'
    if path.exists() and path.read_text()!=content:raise RuntimeError('Frozen input changed')
    if not path.exists():write(path,content)
    config=read(OUT/'services.json');service=config['lanes'][lane]
    with ExitStack() as resources:
        asr=QwenASRServing(service['asr_url'],MODEL,language='zh',read_timeout=240)
        retry=QwenASRServing(service['asr_url'],MODEL,language='zh',repetition_penalty=1.1,read_timeout=240)
        aligner=QwenForcedAlignerServing(service['aligner_url'],read_timeout=180)
        for client in (asr,retry,aligner):client.session.trust_env=False;resources.callback(client.cleanup)
        save(directory/'status.json',dict(stage='full_pipeline',pid=os.getpid(),updated_at=now(),clips=len(rows),pipeline_status=str(evaluation/'status.json')))
        result=SpeechBenchmarkPipeline(asr,aligner,str(path),str(evaluation),digest(config['models']['asr']),digest(config['models']['aligner']),retry_serving=retry, enable_sed=False).forward()
    key='duplexconv/zh/provided_segments/development'
    alias=dict(result,groups={'emilia_b00001/zh/provided_segments/development':result['groups'][key]})
    verify_batch(evaluation,rows,alias)
    inputs={r['recording_id']:r for r in rows};exports=[]
    for line in (evaluation/'transcripts.jsonl').read_text().splitlines():
        r=json.loads(line);src=inputs[r['recording_id']]
        r.update({k:src[k] for k in ('sample_id','domain','channel_index','source_utterance_index','start_seconds','end_seconds','channel_audio_path','source_text_field','source_annotation')})
        r.update(review_flags=script_flags(r['transcript']),reference_status='machine_generated_unreviewed',
                 alignment_time_basis='clip-relative; add start_seconds for original sample timeline')
        exports.append(r)
    write(directory/'transcripts.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in exports))
    summary=dict(status='complete',updated_at=now(),sample_id=sid,domain=record['domain'],channels=record['channels'],clips=len(rows),
                 timeline_seconds=record['duration_seconds'],metrics=result['groups'][key]['metrics'],
                 retry_count=result['retry_count'],still_flagged=result['still_flagged'],
                 asr_alignment_status=result['asr_alignment_status'],source_alignment_status=result['reference_alignment_status'],
                 source_empty_reference_clips=sum(not r['text'].strip() for r in rows),
                 language_script_flags=sum(bool(r['review_flags']) for r in exports),qualified_hours_added=0)
    save(directory/'summary.json',summary);sample_review(directory,exports)
    save(directory/'done.json',dict(files={n:file_hash(directory/n) for n in ['summary.json','transcripts.jsonl','plan.json','review.html']},verification_sha256=file_hash(evaluation/'verification.json')))
    save(directory/'status.json',dict(stage='complete',pid=os.getpid(),updated_at=now(),clips=len(rows)))


def valid_done(sid):
    directory=OUT/'samples'/sid;p=directory/'done.json'
    if not p.exists():return False
    d=read(p)
    if any(not (directory/n).exists() or file_hash(directory/n)!=sha for n,sha in d['files'].items()):
        raise RuntimeError('Completed sample changed: '+sid)
    if file_hash(directory/'evaluation/verification.json')!=d['verification_sha256']:raise RuntimeError('Verification changed')
    return True


def services():
    lanes=[]
    with requests.Session() as s:
        s.trust_env=False
        for port in [8002,8102,8202,8302,8402,8502,8602,8702,8802,8902,9002,9102]:
            align=port+8
            a=s.get(f'http://127.0.0.1:{port}/v1/models',timeout=10);a.raise_for_status()
            b=s.get(f'http://127.0.0.1:{align}/health',timeout=10);b.raise_for_status()
            if MODEL not in [x['id'] for x in a.json()['data']] or b.json().get('model')!=ALIGNER:raise RuntimeError('Unexpected service model')
            paths=([Path('/data/lsr/local_services/asr.json'),Path('/data/lsr/local_services/aligner.json')] if port==8002 else
                   [Path(f'/data/lsr/local_services/emilia_parallel/asr_{port}.json'),Path(f'/data/lsr/local_services/emilia_parallel/aligner_{align}.json')])
            lanes.append(dict(asr_url=f'http://127.0.0.1:{port}/v1/audio/transcriptions',aligner_url=f'http://127.0.0.1:{align}/v1/align',
                              service_record_sha256=[file_hash(p) for p in paths]))
    models=dict(asr=model_revision(MODEL,'/data/lsr/local_services/asr.json'),aligner=model_revision(ALIGNER,'/data/lsr/local_services/aligner.json'))
    value=dict(lanes=lanes,models=models)
    freeze(OUT/'services.json',value)
    return value


def report(active,downloaders,completed,failures,final=False):
    with database() as db:
        records=[json.loads(x[0]) for x in db.execute('SELECT payload FROM acquired ORDER BY sid')]
        rejected=[dict(sample_id=s,domain=d,reason=r) for s,d,r in db.execute('SELECT * FROM rejected ORDER BY sid')]
    counts=collections.Counter();hours=collections.Counter();metrics={};flags=0;retries=0;clips=0;channels=0;seconds=0
    for sid,s in completed.items():
        counts[s['domain']]+=1;clips+=s['clips'];channels+=s['channels'];seconds+=s['timeline_seconds']
        flags+=s['language_script_flags'];retries+=s['retry_count'];add_metrics(metrics,s['metrics'])
    for r in records:hours[r['domain']]+=r['duration_seconds']/3600
    downloads={d:read(OUT/'downloads'/f'{d}.json') for d in DOMAINS if (OUT/'downloads'/f'{d}.json').exists()}
    finished=all(downloads.get(d,{}).get('stage')=='complete' for d in DOMAINS) and len(completed)==len(records) and not active and not failures
    state=dict(stage='complete' if finished else 'running_with_failures' if failures else 'downloading_and_processing',updated_at=now(),pid=os.getpid(),
               target_new_hours=130,acquired_samples=len(records),acquired_hours=sum(hours.values()),acquired_hours_by_domain=dict(hours),
               processed_samples=len(completed),processed_timeline_hours=seconds/3600,processed_clips=clips,processed_channels=channels,
               active_samples={s:dict(pid=v['child'].pid,lane=v['lane']) for s,v in active.items()},downloaders={d:c.pid for d,c in downloaders.items()},
               downloads=downloads,failures=failures,rejected_or_duplicate_candidates=len(rejected),language_script_flagged_clips=flags,
               retry_count=retries,disk_free_bytes=shutil.disk_usage(ROOT).free,metrics=metrics,qualified_hours_added=0)
    if final and not finished:state['stage']='incomplete_with_failures'
    save(OUT/'status.json',state);save(OUT/'summary.json',state)
    write(OUT/'manifest.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    write(OUT/'rejected_candidates.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rejected))
    page=['<!doctype html><meta charset="utf-8"><title>DuplexConv 130 小时复核</title>',
          '<style>body{max-width:1100px;margin:30px auto;font:16px system-ui}td,th{padding:6px;border:1px solid #ddd}table{border-collapse:collapse}</style>',
          '<h1>DuplexConv 新增约 130 小时</h1><p>完整多声道原音频时间轴计时；逐声道、按来源句子范围处理。来源文字为机器辅助参考，CER/WER 不代表人工金标准准确率。</p>',
          '<p>'+html.escape(f"{state['updated_at']} · {state['stage']} · 下载 {state['acquired_hours']:.3f}h · 完整处理 {state['processed_timeline_hours']:.3f}h / {clips}句")+'</p>',
          '<p><a href="status.json">状态</a> · <a href="summary.json">统计</a> · <a href="rejected_candidates.jsonl">完整性/重复排除记录</a></p>',
          '<table><tr><th>样本</th><th>声道/句子</th><th>规则CER</th><th>语言文字待核</th></tr>']
    for sid,s in sorted(completed.items()):
        rate=s['metrics']['selected/normalized/cer']['rate'];label=f'{rate:.2%}' if rate is not None else '无参考分母'
        page.append(f'<tr><td><a href="samples/{sid}/review.html">{sid}</a></td><td>{s["channels"]}/{s["clips"]}</td><td>{label}</td><td>{s["language_script_flags"]}</td></tr>')
    page.append('</table>');write(OUT/'review.html','\n'.join(page))
    start='<!-- duplexconv-bulk -->';end='<!-- /duplexconv-bulk -->'
    body=f'''{start}
## DuplexConv 新增约130小时：下载及完整pipeline

更新：{now()}；状态 `{state['stage']}`；控制PID `{os.getpid()}`。目标新增130小时，教学/闲聊各65小时，按完整多声道音频时间轴计一次，最后一条不截断；排除原10个pilot和相同多声道PCM，不重复运行pilot。

已获取 {len(records):,} 个完整音频 / {state['acquired_hours']:.6f} h；完整处理 {len(completed):,} 个 / {state['processed_timeline_hours']:.6f} h / {clips:,} 句；活动处理 {len(active)} 路，失败记录 {len(failures)}。完整性/标注/重复排除候选 {len(rejected)} 条，明确保留原因。文字体系异常待核 {flags} 条，不自动改写或免错。

固定来源 qualialabsAI/DuplexConv@{pilot.REV}；复用原元数据，源tar按LFS SHA256核验，音频全声道严格解码，以frames/sample_rate核时。原PCM逐声道提取、来源句子边界切片；normalization → Silero VAD/信号 → Qwen ASR/异常长输出1.1重试 → 双路对齐 → 基础/数字字形CER-WER。SED/diarization/顺滑/翻译/语义豁免/质量过滤关闭。原语言标签保留，延续pilot的zh ASR路由；机器来源参考不作人工金标准、合格小时不增加。

复用已部署的12套ASR/Aligner，不新增模型副本；样本任务动态分配空闲路，每个样本独立冻结输入/服务/缓存。磁盘预算1TiB，剩余低于100GiB停止；文件锁由子进程继承，断线可继续。

[状态](../evidence/capacity/duplexconv_bulk/status.json) · [复核](../evidence/capacity/duplexconv_bulk/review.html) · [汇总](../evidence/capacity/duplexconv_bulk/summary.json) · [日志](../evidence/capacity/duplexconv_bulk/controller.log)。续跑：`/data/lsr/envs/dataflow/bin/python -B /data/lsr/dataflow/scripts/duplexconv_acquisition/bulk.py --background`，不要并行启动第二份控制器。
{end}'''
    with (ROOT/'evidence/capacity/processing/capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=ROOT/'data_registry/CAPACITY.md';text=p.read_text()
        if start in text:text=text[:text.index(start)]+body+text[text.index(end)+len(end):]
        else:
            i=text.index('\n')+1;text=text[:i]+'\n'+body+'\n'+text[i:]
        write(p,text)
    return state


def spawn(args,log,lock):
    with log.open('ab',buffering=0) as f:
        return subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),*args,'--lock-fd',str(lock.fileno())],
            cwd=ROOT/'DataFlow',env=ENV,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
            start_new_session=True,close_fds=True,pass_fds=(lock.fileno(),))


def run(lock):
    setup();config=services()
    assigned=read(OUT/'assignments.json') if (OUT/'assignments.json').exists() else {}
    completed={}
    for d in (OUT/'samples').iterdir():
        if d.is_dir() and valid_done(d.name):completed[d.name]=read(d/'summary.json')
    failures={};downloaders={};active={};disabled_lanes=set()
    for domain in DOMAINS:
        p=OUT/'downloads'/f'{domain}.json'
        if not p.exists() or read(p).get('stage')!='complete':
            downloaders[domain]=spawn(['--download-domain',domain],OUT/'logs'/f'download_{domain}.log',lock)
    last=0
    while True:
        for domain,child in list(downloaders.items()):
            if child.poll() is None:continue
            if child.returncode:failures['download/'+domain]=dict(exit_code=child.returncode)
            del downloaders[domain]
        for sid,item in list(active.items()):
            child=item['child']
            if child.poll() is None:continue
            if child.returncode==0 and valid_done(sid):completed[sid]=read(OUT/'samples'/sid/'summary.json')
            else:
                failures[sid]=dict(exit_code=child.returncode,lane=item['lane'])
                disabled_lanes.add(item['lane'])
            del active[sid]
        with database() as db:ready=[s for s, in db.execute('SELECT sid FROM acquired ORDER BY sid') if s not in completed and s not in active and s not in failures]
        for lane in range(len(config['lanes'])):
            if lane in disabled_lanes:continue
            if any(i['lane']==lane for i in active.values()):continue
            sid=next((s for s in ready if assigned.get(s,lane)==lane),None)
            if sid is None:continue
            ensure_disk();assigned[sid]=lane;save(OUT/'assignments.json',assigned);ready.remove(sid)
            directory=OUT/'samples'/sid;directory.mkdir(exist_ok=True)
            active[sid]=dict(lane=lane,child=spawn(['--sample',sid,'--lane',str(lane)],directory/'processing.log',lock))
        if time.monotonic()-last>=20:
            report(active,downloaders,completed,failures);last=time.monotonic()
        schedulable=any(assigned.get(s,lane)==lane for s in ready for lane in range(len(config['lanes'])) if lane not in disabled_lanes)
        if not downloaders and not active and not schedulable:break
        time.sleep(3)
    state=report(active,downloaders,completed,failures,final=True)
    if state['stage']!='complete':raise RuntimeError('Incomplete run; inspect failure/status logs')
    # Export the complete collection only after every selected source is accounted for.
    target=OUT/'transcripts.jsonl';temp=target.with_suffix('.jsonl.tmp')
    with temp.open('wb') as dest:
        for sid in sorted(completed):
            with (OUT/'samples'/sid/'transcripts.jsonl').open('rb') as src:shutil.copyfileobj(src,dest)
    temp.replace(target)
    save(OUT/'verification.json',dict(completed_samples=len(completed),clips=state['processed_clips'],
         per_sample_counts_and_coverage_verified=True,transcripts_sha256=file_hash(target),
         manifest_sha256=file_hash(OUT/'manifest.jsonl'),qualified_hours_added=0))


def main():
    p=argparse.ArgumentParser();p.add_argument('--background',action='store_true');p.add_argument('--lock-fd',type=int)
    p.add_argument('--download-domain',choices=DOMAINS);p.add_argument('--sample');p.add_argument('--lane',type=int)
    p.add_argument('--setup-only',action='store_true');args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    lock=os.fdopen(args.lock_fd,'a+') if args.lock_fd is not None else (OUT/'worker.lock').open('a+')
    if args.lock_fd is None:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('Existing DuplexConv bulk worker/children own lock; no duplicate launch.');return
    if args.setup_only:setup();return
    if args.background:
        child=spawn([],OUT/'controller.log',lock)
        save(OUT/'worker.json',dict(pid=child.pid,launched_at=now()))
        print(json.dumps(dict(pid=child.pid,status=str(OUT/'status.json'))));return
    try:
        if args.download_domain:acquire_domain(args.download_domain)
        elif args.sample:
            if not re.fullmatch(r'(Edu|none_Edu)--\d+',args.sample) or args.lane not in range(12):raise ValueError('Invalid sample/lane')
            process_sample(args.sample,args.lane)
        else:run(lock)
    except Exception as exc:
        path=(OUT/'downloads'/f'{args.download_domain}.json' if args.download_domain else
              OUT/'samples'/args.sample/'status.json' if args.sample else OUT/'status.json')
        save(path,dict(stage='failed',updated_at=now(),pid=os.getpid(),error_type=type(exc).__name__))
        raise


if __name__=='__main__':main()
