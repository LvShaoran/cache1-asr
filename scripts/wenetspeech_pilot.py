"""Bounded official WenetSpeech source retrieval for unlabel listening only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import requests
import time
import subprocess
import tarfile
import io
import collections
import codecs
import html
import math
import wave

ROOT=Path('/data/lsr/dataflow')
OUT=ROOT/'evidence/capacity/wenetspeech_unlabel_pilot'
DATA=ROOT/'datasets/wenetspeech/unlabel_pilot'


def md5(path):
    h=hashlib.md5()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()


def listing():
    r=requests.get('https://modelscope.cn/api/v1/datasets/wenet/WenetSpeech/oss/tree/',
       params=dict(MaxLimit=1000,Revision='master',Recursive='true',FilterDir='true'),timeout=60)
    r.raise_for_status();value=r.json()
    if value['Code']!=200:raise RuntimeError('Dataset listing failed')
    items=value['Data']
    safe=[{k:v for k,v in x.items() if k!='Url'} for x in items]
    (OUT/'official_objects.json').write_text(json.dumps(safe,indent=2)+'\n')
    return items


def fetch(key,limit=None):
    items=listing();obj=next(x for x in items if x['Key']==key)
    full_size=obj['Size'];size=min(full_size,limit) if limit else full_size
    if size>700*1024**2:raise RuntimeError('Pilot transfer exceeds per-object bound')
    name=Path(key).name if limit is None else key.replace('/','_')+'.prefix'
    target=DATA/'sources'/name;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if target.stat().st_size!=size:raise RuntimeError('Existing download size mismatch')
        return target
    part=target.with_suffix(target.suffix+'.part')
    for attempt in range(8):
        start=part.stat().st_size if part.exists() else 0
        if start==size:break
        if start>size:raise RuntimeError('Oversized partial download')
        try:
            with requests.get(obj['Url'],headers={'Range':f'bytes={start}-{size-1}','Accept-Encoding':'identity'},stream=True,timeout=(20,90)) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{size-1}/{full_size}':raise ValueError('Range mismatch')
                with part.open('ab') as f:
                    total=start
                    for chunk in r.iter_content(1024**2):
                        if total+len(chunk)>size:raise ValueError('Oversized body')
                        f.write(chunk);total+=len(chunk)
                    f.flush();os.fsync(f.fileno())
                if total!=size:raise ValueError('Short body')
            break
        except (requests.RequestException,ValueError) as e:
            print('retry',attempt+1,type(e).__name__,flush=True)
            if attempt==7:raise RuntimeError('Bounded download failed') from None
            time.sleep(3)
    part.replace(target)
    details=dict(key=key,source_size=full_size,downloaded_bytes=size,full_object=size==full_size)
    (OUT/(name+'.download.json')).write_text(json.dumps(details,indent=2)+'\n')
    print(json.dumps(details),flush=True)
    return target


def main():
    p=argparse.ArgumentParser();p.add_argument('--metadata',action='store_true');p.add_argument('--list',action='store_true');p.add_argument('--audio-prefix')
    p.add_argument('--inspect-metadata',action='store_true')
    p.add_argument('--extract-prefixes',action='store_true');p.add_argument('--build-review',action='store_true')
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.list:
        items=listing();print([(x['Key'],x['Size']) for x in items[:8]],'total',len(items))
    if args.metadata:
        path=fetch('WenetSpeech.json.aes.tgz')
        expected=next(line.split()[0] for line in (OUT/'metadata_v1.list.txt').read_text().splitlines() if line.endswith(' WenetSpeech.json.aes.tgz'))
        if md5(path)!=expected:raise RuntimeError('Official metadata MD5 mismatch')
        password=Path('/data/lsr/.cache/wenetspeech/password');password.parent.mkdir(parents=True,exist_ok=True)
        if not password.exists():
            matches=re.findall(r"echo '([^']+)' > SAFEBOX/password",(ROOT/'data_registry/CAPACITY.md').read_text())
            if not matches:raise RuntimeError('Previously granted credential not found')
            fd=os.open(password,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            with os.fdopen(fd,'w') as f:f.write(matches[-1]+'\n')
        print('official_metadata_md5_verified; credential available without logging',flush=True)
    if args.audio_prefix:
        fetch(args.audio_prefix,64*1024**2+16)
    if args.inspect_metadata:
        counts=collections.Counter();first=[]
        for item in audio_records():
            counts.update(tuple(s.get('subsets',[])) for s in item.get('segments',[]))
            first.append(item)
            if len(first)==12:break
        (OUT/'metadata_first_records.json').write_text(json.dumps(first,ensure_ascii=False,indent=2)+'\n')
        print('first_record_subsets',counts)
        print('records',[(x['aid'],x['duration'],len(x['segments'])) for x in first])
    if args.extract_prefixes:extract_prefixes()
    if args.build_review:build_review()


def audio_records():
    """Read the official JSON audio array with bounded per-record buffering."""
    source=DATA/'sources/WenetSpeech.json.aes.tgz'
    with (OUT/'metadata_decrypt.log').open('wb') as err:
        proc=subprocess.Popen(['openssl','aes-256-cbc','-d','-salt','-pbkdf2','-pass','file:/data/lsr/.cache/wenetspeech/password','-in',str(source)],stdout=subprocess.PIPE,stderr=err)
        try:
            with tarfile.open(fileobj=proc.stdout,mode='r|gz') as tar:
                member=next(m for m in tar if m.isfile() and Path(m.name).name=='WenetSpeech.json')
                stream=codecs.getreader('utf-8')(tar.extractfile(member))
                buffer='';decoder=json.JSONDecoder()
                while True:
                    buffer+=stream.read(65536)
                    match=re.search(r'"audios"\s*:\s*\[',buffer)
                    if match:buffer=buffer[match.end():];break
                    if len(buffer)>1024**2:raise ValueError('Audio array not found')
                while True:
                    buffer=buffer.lstrip(' \r\n\t,')
                    if buffer.startswith(']'):break
                    try:value,end=decoder.raw_decode(buffer)
                    except json.JSONDecodeError:
                        chunk=stream.read(65536)
                        if not chunk:raise RuntimeError('Incomplete metadata JSON')
                        buffer+=chunk
                        if len(buffer)>128*1024**2:raise ValueError('Oversized metadata record')
                        continue
                    buffer=buffer[end:]
                    yield value
        finally:
            proc.stdout.close()
            if proc.poll() is None:proc.terminate()
            proc.wait()


def extract_prefixes():
    rows=[];directory=DATA/'original_audio';directory.mkdir(parents=True,exist_ok=True)
    for source in ['youtube','podcast']:
        key=f'audio/train/{source}/B00000.aes.tgz'
        path=DATA/'sources'/(key.replace('/','_')+'.prefix')
        with (OUT/(source+'_prefix_decrypt.log')).open('wb') as err:
            proc=subprocess.Popen(['openssl','aes-256-cbc','-d','-salt','-pbkdf2','-nopad','-pass','file:/data/lsr/.cache/wenetspeech/password','-in',str(path)],stdout=subprocess.PIPE,stderr=err)
            try:
                with tarfile.open(fileobj=proc.stdout,mode='r|gz') as tar:
                    count=0
                    for m in tar:
                        if not m.isfile() or not m.name.endswith('.opus'):continue
                        aid=Path(m.name).stem
                        if not re.fullmatch(r'[YXP][A-Za-z0-9_-]+',aid):raise ValueError('Unexpected source identity')
                        dst=directory/(aid+'.opus');part=dst.with_suffix('.opus.part')
                        h=hashlib.md5();length=0
                        with tar.extractfile(m) as audio,part.open('wb') as f:
                            for chunk in iter(lambda:audio.read(1024**2),b''):f.write(chunk);h.update(chunk);length+=len(chunk)
                        if length!=m.size:raise RuntimeError('Incomplete member')
                        if dst.exists():
                            if md5(dst)!=h.hexdigest():raise RuntimeError('Existing source changed')
                            part.unlink()
                        else:part.replace(dst)
                        rows.append(dict(aid=aid,source=source,archive=key,tar_member=m.name,audio_path=str(dst),bytes=length,md5=h.hexdigest()))
                        count+=1
                        if count==5:break
                    if count<5:raise RuntimeError('Prefix did not contain five complete members')
            finally:
                proc.stdout.close()
                if proc.poll() is None:proc.terminate()
                proc.wait()
    (OUT/'extracted_sources.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    print('complete_original_files',len(rows),'bytes',sum(r['bytes'] for r in rows),flush=True)


def uncovered(record):
    spans=[]
    for s in sorted(record['segments'],key=lambda x:x['begin_time']):
        a,b=s['begin_time'],s['end_time']
        if not 0<=a<b<=record['duration']+.05:raise ValueError('Invalid metadata interval')
        b=min(b,record['duration'])
        if spans and a<=spans[-1][1]:spans[-1][1]=max(b,spans[-1][1])
        else:spans.append([a,b])
    gaps=[];end=0.
    for a,b in spans:
        if a>end:gaps.append([end,a])
        end=max(end,b)
    if end<record['duration']:gaps.append([end,record['duration']])
    return gaps


def build_review():
    rows=json.loads((OUT/'extracted_sources.json').read_text());wanted={r['aid'] for r in rows}
    metadata={};cache=OUT/'selected_source_metadata.json'
    if cache.exists():metadata=json.loads(cache.read_text())
    else:
        count=0
        for record in audio_records():
            count+=1
            if record['aid'] in wanted:metadata[record['aid']]=record
            if count%10000==0:print('metadata_scanned',count,'matched',len(metadata),flush=True)
            if set(metadata)==wanted:break
        if set(metadata)!=wanted:raise RuntimeError('Extracted member missing official metadata')
        cache.write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    clips=[];(DATA/'clips').mkdir(exist_ok=True)
    ffmpeg='/data/lsr/envs/dataflow/bin/ffmpeg'
    for r in rows:
        record=metadata[r['aid']]
        if record['md5']!=r['md5'] or md5(Path(r['audio_path']))!=record['md5']:raise RuntimeError('Source audio official MD5 mismatch')
        if Path(record['path']).name!=Path(r['audio_path']).name:raise RuntimeError('Source association mismatch')
        check=subprocess.run([ffmpeg,'-nostdin','-v','error','-xerror','-err_detect','explode','-i',r['audio_path'],'-f','null','-'],capture_output=True,timeout=120)
        if check.returncode or check.stderr.strip():raise RuntimeError('Source strict decode failed')
        gaps=uncovered(record)
        candidates=[(a,b) for a,b in gaps if b-a>=8]
        short_fallback=False
        if not candidates:
            longest=max(gaps,key=lambda x:x[1]-x[0])
            if longest[1]-longest[0]<2:raise RuntimeError('No two-second uncovered range in selected source')
            candidates=[longest];short_fallback=True
        # Stable draw among all >=8s uncovered spans, no VAD/ASR/energy preselection.
        a,b=min(candidates,key=lambda x:hashlib.sha256(f'wenet-unlabel-listen-v1:{r["aid"]}:{x[0]}:{x[1]}'.encode()).hexdigest())
        start=math.ceil(a*16000)+1;end=min(math.floor(b*16000)-1,start+30*16000)
        if any(start/16000<s['end_time'] and end/16000>s['begin_time'] for s in record['segments']):raise RuntimeError('Preview intersects official labeled interval')
        clip=DATA/'clips'/(r['aid']+'_unlabel.wav')
        # Decode then trim by samples; no approximate compressed seek at the cut.
        cmd=[ffmpeg,'-nostdin','-v','error','-xerror','-i',r['audio_path'],'-af',f'aresample=16000,atrim=start_sample={start}:end_sample={end},asetpts=PTS-STARTPTS',
             '-ac','1','-ar','16000','-c:a','pcm_s16le','-y',str(clip)]
        result=subprocess.run(cmd,capture_output=True,timeout=120)
        if result.returncode or result.stderr.strip():raise RuntimeError('Preview decode failed')
        with wave.open(str(clip)) as wav:
            frames=wav.getnframes();sr=wav.getframerate()
            if frames!=end-start or sr!=16000 or wav.getnchannels()!=1:raise RuntimeError('Preview frame count mismatch')
        clips.append(dict(**r,tags=record.get('tags',[]),source_duration_seconds=record['duration'],
            official_source_md5_verified=True,source_full_decode_passed=True,clip_path=str(clip),start_seconds=start/sr,end_seconds=end/sr,
            duration_seconds=frames/sr,uncovered_interval=[a,b],sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),
            selection_basis='Complement of ALL official annotated intervals; deterministic >=8s gap, otherwise longest >=2s gap; max30s preview',
            short_uncovered_range_fallback=short_fallback,
            annotated_interval_overlap_seconds=0,reference_text=None,asr_run=False))
    (OUT/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in clips))
    summary=dict(status='complete',scope='Unannotated-time previews derived from official full train audio; no named U split is present in inspected metadata',
        samples=len(clips),preview_seconds=sum(r['duration_seconds'] for r in clips),original_files=len(rows),
        original_timeline_seconds=sum(r['source_duration_seconds'] for r in clips),
        audio_archive_prefix_bytes=sum(p.stat().st_size for p in (DATA/'sources').glob('*.prefix')),
        metadata_archive_bytes=(DATA/'sources/WenetSpeech.json.aes.tgz').stat().st_size,
        extracted_audio_bytes=sum(r['bytes'] for r in rows),preview_wav_bytes=sum(Path(r['clip_path']).stat().st_size for r in clips),
        source='Official ModelScope wenet/WenetSpeech; archive checksums from official GitHub metadata/v1.list',
        metadata_md5_verified=True,full_audio_archive_md5_verified=False,individual_source_audio_md5_verified=True,
        limitations=['Not a representative random corpus sample: first five complete members from each first shard.',
                     'Uncovered time can contain silence, music, non-Mandarin or hard speech; no VAD or quality prefilter applied.',
                     'No ASR, translation, annotation acceptance or bulk acquisition authorized by this pilot.'])
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    h=html.escape
    page=['<!doctype html><meta charset="utf-8"><title>WenetSpeech 未标注范围试听</title>',
          '<style>body{max-width:1050px;margin:30px auto;font:17px system-ui}section{padding:18px;border:1px solid #ddd;margin:14px 0}audio{width:100%}</style>',
          '<h1>WenetSpeech 未标注范围试听</h1>',
          '<p>从官方训练长音频中，取未被任何官方标注区间覆盖的时间范围。不是单独命名的 U split，也不是 S/L 已标注片段。优先取至少8秒的未标注范围；没有时保留最长的至少2秒范围，每段最多30秒。未做VAD、ASR或音质筛选，可能包含音乐、静音或其他语言。</p>',
          f'<p>共 {len(clips)} 段，{summary["preview_seconds"]:.2f} 秒；YouTube / Podcast 各5段。标签描述原录音，不保证这段截取中有相同内容。</p>',
          '<p><a href="summary.json">下载与核验信息</a> · <a href="manifest.jsonl">片段来源与时间</a></p>']
    for n,r in enumerate(clips,1):
        url=h(os.path.relpath(r['clip_path'],OUT),quote=True);full=h(os.path.relpath(r['audio_path'],OUT),quote=True)
        page.append(f'<section><h2>{n}. {h(r["source"])} · {h(" / ".join(r["tags"]))}</h2><p>{h(r["aid"])} · {r["start_seconds"]:.3f}–{r["end_seconds"]:.3f}s · {r["duration_seconds"]:.2f}s</p><audio controls preload="none" src="{url}"></audio><p>没有参考文字；未运行转写。</p><details><summary>原始完整音频（包含已标注及未标注范围）</summary><audio controls preload="none" src="{full}"></audio></details></section>')
    (OUT/'review.html').write_text('\n'.join(page))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
