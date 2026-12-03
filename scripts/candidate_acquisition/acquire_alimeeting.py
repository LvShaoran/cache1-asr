"""AliMeeting paired near/far acquisition. No ASR or repeated pilot review.

Updated 2026-11-01. Cache compressed training archives as verified ranges;
freeze whole-meeting selection after reading metadata, retain selected audio only.
"""
import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import threading
import time
import wave

ROOT = Path('/data/lsr/dataflow')
REG = ROOT / 'data_registry/alimeeting/candidates'
CACHE = Path('/data/lsr/.cache/dataflow_downloads/alimeeting')
TMP = Path('/data/lsr/tmp/alimeeting_acquisition')
DATA = ROOT / 'datasets/alimeeting/candidates'
CHUNK = 64 * 1024 * 1024
PROTOCOL = json.loads((REG / 'acquisition_protocol.json').read_text())
STATUS_LOCK = threading.Lock()

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def rank(value):
    return hashlib.sha256(('alimeeting-candidates-v1:' + value).encode()).hexdigest()

def progress(phase, **extra):
    with STATUS_LOCK:
        value = dict(status=phase, updated_at=now(), pid=os.getpid(),
                     target_hours=4.5, candidate_budget_hours=5.85,
                     new_qualified_hours_credited=0, **extra)
        save(REG / 'status.json', value)

def download_chunk(label, index):
    spec = PROTOCOL['archives'][label]
    start, end = index * CHUNK, min((index + 1) * CHUNK, spec['bytes']) - 1
    folder = CACHE / label
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f'{index:05d}.chunk'
    receipt = folder / f'{index:05d}.json'
    if dest.exists():
        assert receipt.exists() and dest.stat().st_size == end - start + 1
        assert digest(dest) == json.loads(receipt.read_text())['sha256']
        return
    part = folder / f'{index:05d}.partial'
    if index == 0 and not part.exists():
        prefix = TMP / (label + '_prefix.part')
        if prefix.exists():
            headers = (TMP / (label + '.headers')).read_text()
            assert f'bytes 0-{prefix.stat().st_size-1}/{spec["bytes"]}' in headers
            assert spec['etag'] in headers
            shutil.copyfile(prefix, part)
    for attempt in range(6):
        offset = part.stat().st_size if part.exists() else 0
        assert offset <= end - start + 1
        if offset == end - start + 1:
            break
        req_start = start + offset
        header = folder / f'{index:05d}.headers'
        tail = folder / f'{index:05d}.tail'
        tail.unlink(missing_ok=True)
        result = subprocess.run([
            '/usr/bin/curl', '-fLsS', '--connect-timeout', '15', '--max-time', '180',
            '--range', f'{req_start}-{end}', '--max-filesize', str(end-req_start+1),
            '-H', f'If-Match: "{spec["etag"]}"', '-D', str(header),
            spec['official_url'] + f'?range={req_start}-{end}', '-o', str(tail)
        ], capture_output=True)
        text = header.read_text(errors='replace') if header.exists() else ''
        ranges = re.findall(r'(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$', text)
        valid = (ranges and tuple(map(int, ranges[-1])) == (req_start, end, spec['bytes'])
                 and spec['etag'] in text and tail.exists()
                 and 0 < tail.stat().st_size <= end-req_start+1 and result.returncode in (0, 18, 28))
        if valid:
            with part.open('ab') as out, tail.open('rb') as source:
                shutil.copyfileobj(source, out, 1024*1024)
            tail.unlink()
        else:
            print(json.dumps({'source': label, 'chunk': index, 'attempt': attempt,
                              'curl_exit': result.returncode, 'valid_range': False}), flush=True)
        if part.exists() and part.stat().st_size == end-start+1:
            break
        time.sleep(2)
    assert part.exists() and part.stat().st_size == end-start+1, f'Incomplete {label} chunk {index}'
    part.rename(dest)
    save(receipt, dict(start=start, end=end, total=spec['bytes'], sha256=digest(dest), etag=spec['etag']))

def download_all():
    jobs = [(label, i) for label, spec in PROTOCOL['archives'].items()
            for i in range((spec['bytes']+CHUNK-1)//CHUNK)]
    progress('downloading_archives', total_compressed_bytes=sum(s['bytes'] for s in PROTOCOL['archives'].values()))
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pending = {pool.submit(download_chunk, *job): job for job in jobs}
        completed = 0
        for future in concurrent.futures.as_completed(pending):
            future.result()
            completed += 1
            if completed % 8 == 0 or completed == len(jobs):
                received = sum(p.stat().st_size for p in CACHE.glob('*/*.chunk'))
                progress('downloading_archives', verified_chunks=completed, total_chunks=len(jobs),
                         verified_compressed_bytes=received, elapsed_seconds=time.monotonic()-start)
                print(json.dumps({'chunks': completed, 'total': len(jobs), 'verified_GB': received/1e9}), flush=True)
    for label, spec in PROTOCOL['archives'].items():
        h = hashlib.sha256()
        for p in sorted((CACHE/label).glob('*.chunk')):
            with p.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024), b''):
                    h.update(block)
        expected = spec.get('sha256_from_pinned_mirror')
        if expected:
            assert h.hexdigest() == expected, f'{label} upstream SHA256 mismatch'
        save(REG/'upstream'/(label+'_archive_validation.json'), dict(
            bytes=spec['bytes'], sha256=h.hexdigest(), upstream_sha256_verified=bool(expected),
            all_ranges_etag_verified=True, etag=spec['etag']))

class ChunkStream(io.RawIOBase):
    def __init__(self, label):
        self.paths = iter(sorted((CACHE/label).glob('*.chunk')))
        self.handle = None
    def readable(self): return True
    def readinto(self, buf):
        while True:
            if self.handle is None:
                path = next(self.paths, None)
                if path is None: return 0
                self.handle = path.open('rb')
            n = self.handle.readinto(buf)
            if n: return n
            self.handle.close(); self.handle = None
    def close(self):
        if self.handle: self.handle.close()
        super().close()

def iterate_archive(label, handler):
    # Explicit gzip stream drain validates the gzip trailer beyond tar's end markers.
    import gzip
    with ChunkStream(label) as chunks, io.BufferedReader(chunks, 1024*1024) as raw:
        with gzip.GzipFile(fileobj=raw, mode='rb') as gz:
            with tarfile.open(fileobj=gz, mode='r|') as archive:
                for member in archive:
                    if not member.isfile(): continue
                    assert '..' not in Path(member.name).parts and not member.name.startswith('/')
                    handler(archive, member)
            while gz.read(1024*1024): pass

def index_archive(label):
    output = REG/(label+'_metadata.json')
    if output.exists(): return json.loads(output.read_text())
    rows = []
    progress('indexing_metadata', archive=label)
    def handle(tar, member):
        name = member.name
        match = re.search(r'(R\d+_M\d+)', Path(name).name)
        if not match: return
        row = dict(member=name, source_bytes=member.size, meeting_id=match.group(1), field=label)
        if name.lower().endswith('.wav'):
            head = tar.extractfile(member).read(65536)
            with wave.open(io.BytesIO(head)) as wav:
                row.update(kind='audio', frames=wav.getnframes(), sample_rate=wav.getframerate(),
                           channels=wav.getnchannels(), duration_seconds=wav.getnframes()/wav.getframerate())
            speaker = re.search(r'SPK\d+', Path(name).name)
            row['speaker_id'] = speaker.group() if speaker else None
        elif name.lower().endswith('.textgrid'):
            data = tar.extractfile(member).read()
            p = REG/'upstream'/label/name
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists(): assert p.read_bytes() == data
            else: p.write_bytes(data)
            row.update(kind='annotation', path=str(p), sha256=hashlib.sha256(data).hexdigest())
        else: return
        rows.append(row)
    iterate_archive(label, handle)
    save(output, rows)
    return rows

def freeze(near, far):
    groups = {}
    for item in near+far:
        group = groups.setdefault(item['meeting_id'], dict(meeting_id=item['meeting_id'], near=[], far=[], annotations=[]))
        group['annotations' if item['kind']=='annotation' else item['field']].append(item)
    eligible = []
    for group in groups.values():
        if not group['near'] or not group['far'] or not group['annotations']: continue
        group['speaker_ids'] = sorted({x['speaker_id'] for x in group['near'] if x['speaker_id']})
        assert len(group['speaker_ids']) == len(group['near'])
        group['duration_seconds'] = max(x['duration_seconds'] for x in group['near']+group['far'])
        group['room_id'] = group['meeting_id'].split('_')[0]
        eligible.append(group)
    assert eligible
    # One independent holdout selected before any acoustic/model scores.
    ordered = sorted(eligible, key=lambda r:rank(r['meeting_id']))
    hold = next(r for r in ordered if len(r['speaker_ids']) in (2,3,4))
    hsp = set(hold['speaker_ids'])
    pool = [r for r in ordered if not set(r['speaker_ids'])&hsp and r['room_id'] != hold['room_id']]
    selected=[hold];rooms={hold['room_id']};duration=hold['duration_seconds']
    # Cover each speaker-count category first, then spread rooms where possible.
    for n in (2,3,4):
        r = next((r for r in pool if len(r['speaker_ids'])==n and r['room_id'] not in rooms), None)
        if r:
            selected.append(r);rooms.add(r['room_id']);duration+=r['duration_seconds']
    for distinct_room in (True,False):
        for r in pool:
            if r in selected or (distinct_room and r['room_id'] in rooms): continue
            if duration>=5.85*3600 and len(selected)>=5: break
            selected.append(r);rooms.add(r['room_id']);duration+=r['duration_seconds']
        if duration>=5.85*3600 and len(selected)>=5: break
    assert duration>=5.85*3600 and len(selected)>=5
    for r in selected:
        r['collection_role']='sealed_holdout' if r['meeting_id']==hold['meeting_id'] else 'development'
        r['source_split']='Train'
        for a in r['near']+r['far']:
            a['audio_path']=str(DATA/r['collection_role']/r['meeting_id']/a['field']/Path(a['member']).name)
    plan=dict(created_at=now(), selected=selected, target_hours=4.5, candidate_budget_hours=5.85,
              selection='Fixed SHA256 meeting order; 2/3/4 speaker coverage when available; distinct rooms first; complete paired near/far sessions; no quality scores.',
              holdout='One meeting selected before processing; speaker and room disjoint from selected development meetings. Future acquisitions must honor these source IDs.',
              prior_pilot='Old Eval review remains valid; no repeat pilot review, no Eval to Train relabeling.',
              metadata_sha256={label:digest(REG/(label+'_metadata.json')) for label in ('near','far')})
    p=REG/'sampling_plan.frozen.json'
    if p.exists():
        old=json.loads(p.read_text());assert old['selected']==selected;return old
    save(p,plan);return plan

def extract(plan):
    import soundfile as sf
    wanted={a['member']:a for r in plan['selected'] for a in r['near']+r['far']}
    verified={}
    for label in ('near','far'):
        progress('extracting_and_validating_selected_audio', archive=label, selected_meetings=len(plan['selected']))
        def handle(tar, member):
            if member.name not in wanted: return
            meta=wanted[member.name];p=Path(meta['audio_path']);p.parent.mkdir(parents=True,exist_ok=True)
            h=hashlib.sha256()
            with tar.extractfile(member) as source:
                if p.exists():
                    for b in iter(lambda:source.read(1024*1024),b''): h.update(b)
                    assert digest(p)==h.hexdigest()
                else:
                    part=p.with_suffix('.wav.part')
                    with part.open('wb') as out:
                        for b in iter(lambda:source.read(1024*1024),b''):out.write(b);h.update(b)
                    part.rename(p)
            pcm=hashlib.sha256();frames=0
            with sf.SoundFile(p) as audio:
                assert audio.frames==meta['frames'] and audio.samplerate==meta['sample_rate'] and audio.channels==meta['channels']
                for b in audio.blocks(blocksize=65536,dtype='int16',always_2d=True):
                    frames+=len(b);pcm.update(b.astype('<i2').tobytes())
            assert frames==meta['frames'] and p.stat().st_size==meta['source_bytes']
            result=dict(meta,audio_sha256=h.hexdigest(),decoded_pcm16le_sha256=pcm.hexdigest(),full_decode_passed=True)
            verified[member.name]=result
            save(REG/'audio_verification'/(rank(member.name)+'.json'),result)
        iterate_archive(label,handle)
    assert set(verified)==set(wanted)
    manifests=[]
    for r in plan['selected']:
        result=dict(r)
        result['near']=[verified[a['member']] for a in r['near']]
        result['far']=[verified[a['member']] for a in r['far']]
        result.update(asr_status='not_run',alignment_status='not_run',new_qualified_hours_credited=0,
                      manual_review_status='new_candidate_pending; prior_pilot_review_not_repeated')
        # Validate original TextGrid interval bounds without modifying source text.
        interval_count=0;outside=0
        for ann in r['annotations']:
            raw=Path(ann['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==ann['sha256']
            try:text=raw.decode('utf-8-sig')
            except UnicodeDecodeError:text=raw.decode('utf-16')
            intervals=re.findall(r'intervals \[\d+\]:\s*xmin\s*=\s*([\d.]+)\s*xmax\s*=\s*([\d.]+)',text)
            assert intervals,'Unrecognized TextGrid format; preserve and inspect'
            interval_count+=len(intervals)
            for a,b in intervals:
                assert 0<=float(a)<=float(b)
                outside+=float(b)>r['duration_seconds']+.02
        result.update(annotation_intervals=interval_count,annotation_outside_audio_count=outside)
        manifests.append(result)
        save(REG/(r['meeting_id']+'.verification.json'),result)
    for role in ('all','development','sealed_holdout'):
        rows=manifests if role=='all' else [r for r in manifests if r['collection_role']==role]
        (REG/('manifest.jsonl' if role=='all' else f'manifest.{role}.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    dev={s for r in manifests if r['collection_role']=='development' for s in r['speaker_ids']}
    hold={s for r in manifests if r['collection_role']=='sealed_holdout' for s in r['speaker_ids']}
    assert not dev&hold
    result=dict(status='candidate_acquired_integrity_verified',updated_at=now(),meetings=len(manifests),
                candidate_hours=sum(r['duration_seconds'] for r in manifests)/3600,speakers=len(dev|hold),
                near_files=sum(len(r['near']) for r in manifests),far_files=sum(len(r['far']) for r in manifests),
                speaker_overlap_development_holdout=0,source_split='Train',full_decode_passed=True,
                near_upstream_sha256_verified=True,far_hash_scope='local_SHA256; official_ETag_per_range; gzip_CRC',
                new_qualified_hours_credited=0,prior_pilot_review_repeated=False,
                annotation_outside_audio_count=sum(r['annotation_outside_audio_count'] for r in manifests),
                counting='Complete meeting common time axis, maximum native track duration once; near/far not additive')
    save(REG/'summary.json',result);save(REG/'status.json',result);print(json.dumps(result),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--download-only',action='store_true');args=parser.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    with (REG/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert shutil.disk_usage(CACHE).free>150*1024**3,'Insufficient free space for bounded training archive cache'
        download_all()
        if args.download_only:return
        near=index_archive('near');far=index_archive('far')
        plan=freeze(near,far);extract(plan)

if __name__=='__main__':
    try:main()
    except Exception as error:
        progress('stopped_on_error',error=str(error))
        raise
