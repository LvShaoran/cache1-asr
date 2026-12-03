"""Acquire a small paired, original multichannel DuplexConv pilot via tar ranges."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import re
import tarfile
import time
import requests
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
import soundfile as sf

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/duplexconv_pilot'
DATA = ROOT / 'datasets/duplexconv/pilot'
REV = '0bb99da7ab7a2f6f86d6b23df92c9383e711d09a'
BASE = f'https://hf-mirror.com/datasets/qualialabsAI/DuplexConv/resolve/{REV}/'
SOURCES = {
 'Edu': dict(audio_path='Edu/audios/Edu_0001.tar', audio_size=7799214080,
             audio_sha256='cc2de50abb77ea34893bd1bdb0bd1d8ae808a41396e93c1f907e46ec15f1d18e',
             json_path='Edu/jsons.tar.gz', json_size=56907357,
             json_sha256='1e6451ed46ce7ad03b3baf53efc240b7fdd9a752e6ca3cbac3a78fd8f2693240'),
 'none_Edu': dict(audio_path='none_Edu/audios/none_Edu_0001.tar', audio_size=7596472320,
             audio_sha256='4b21054d85777a9204183fd99560f0035b9f393a41006c3228672fe2a0ed00aa',
             json_path='none_Edu/jsons.tar.gz', json_size=150562768,
             json_sha256='56e9bd338e60c0b404bffa01dfe09b5758ba75d6dee2efc1b97bb02dd42e1b16')}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def fetch(path, size, start=None, end=None):
    """Bound every body and validate byte ranges; don't fall back to full tars."""
    limit = size if start is None else end - start + 1
    for attempt in range(6):
        headers = {'Accept-Encoding': 'identity'}
        if start is not None:
            headers['Range'] = f'bytes={start}-{end}'
        try:
            with requests.get(BASE + path, params={'download': 'true', 'pilot_offset': str(start),
                              'request': str(time.time_ns())}, headers=headers, stream=True, timeout=(20, 90)) as r:
                if start is None:
                    if r.status_code != 200:
                        raise ValueError('Unexpected HTTP status ' + str(r.status_code))
                else:
                    if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise ValueError('Range response mismatch or HTTP ' + str(r.status_code))
                body = bytearray()
                for b in r.iter_content(1024**2):
                    if len(body) + len(b) > limit:
                        raise ValueError('Response exceeds requested byte budget')
                    body.extend(b)
                if len(body) != limit:
                    raise ValueError('Incomplete response')
                return bytes(body)
        except (requests.RequestException, ValueError) as exc:
            print('retry', path, attempt + 1, type(exc).__name__, flush=True)
            if attempt == 5:
                raise RuntimeError('Download failed: ' + path) from None
            time.sleep(min(30, 5 * (attempt + 1)))


class RemoteTar:
    def __init__(self, domain):
        self.domain = domain
        self.info = SOURCES[domain]
        self.pos = 0
        self.cache = OUT / 'ranges' / domain
        self.cache.mkdir(parents=True, exist_ok=True)

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos if whence == 1 else self.info['audio_size']) + offset
        return self.pos

    def read(self, n):
        if n <= 0:
            return b''
        start = self.pos
        end = min(self.info['audio_size'] - 1, start + n - 1)
        if start > end:
            return b''
        # Cache small tar header reads in blocks to avoid separate requests for
        # padding/checksum/PAX records. Never fetch whole source archives.
        fetch_start = start // 65536 * 65536 if n <= 65536 else start
        fetch_end = min(self.info['audio_size'] - 1, max(end, fetch_start + 65535)) if n <= 65536 else end
        p = self.cache / f'{fetch_start}-{fetch_end}.bin'
        if not p.exists():
            if fetch_end - fetch_start + 1 > 128 * 1024**2:
                raise RuntimeError('Pilot member exceeds 128 MiB bound')
            b = fetch(self.info['audio_path'], self.info['audio_size'], fetch_start, fetch_end)
            part = p.with_suffix('.part')
            part.write_bytes(b)
            part.replace(p)
        b = p.read_bytes()
        if len(b) != fetch_end - fetch_start + 1:
            raise RuntimeError('Cached range length mismatch')
        b = b[start - fetch_start:end - fetch_start + 1]
        self.pos += len(b)
        return b


def probe():
    save(OUT / 'sources.json', dict(repo='qualialabsAI/DuplexConv', revision=REV, sources=SOURCES))
    for domain in SOURCES:
        remote = RemoteTar(domain)
        with tarfile.open(fileobj=remote, mode='r:') as tar:
            for m in tar:
                if m.isfile() and m.name.lower().endswith('.wav'):
                    print(json.dumps(dict(domain=domain, first_member=m.name, bytes=m.size,
                                          offset=m.offset_data), ensure_ascii=False), flush=True)
                    save(OUT / f'{domain}_first_member.json', dict(name=m.name, size=m.size, offset=m.offset_data))
                    break


def metadata():
    for domain, source in SOURCES.items():
        p = OUT / 'source_metadata' / domain / 'jsons.tar.gz'
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            b = fetch(source['json_path'], source['json_size'])
            if hashlib.sha256(b).hexdigest() != source['json_sha256']:
                raise RuntimeError('Metadata source checksum mismatch')
            part = p.with_suffix('.part')
            part.write_bytes(b)
            part.replace(p)
        if p.stat().st_size != source['json_size'] or sha(p) != source['json_sha256']:
            raise RuntimeError('Metadata integrity failure')
        with tarfile.open(p, 'r:gz') as tar:
            for m in tar:
                if m.isfile() and m.name.endswith('.json'):
                    value = json.load(tar.extractfile(m))
                    print(json.dumps(dict(domain=domain, json_member=m.name, root_keys=list(value)[:20]), ensure_ascii=False), flush=True)
                    info = value.get('wavInfo', value)
                    print(json.dumps(dict(domain=domain, info_keys=list(info)[:30],
                        channels=info.get('nTrack'), duration=info.get('timeLenInSec'),
                        sentence_example=info.get('asr', [[]])[0][:1]), ensure_ascii=False)[:2000], flush=True)
                    break


def union(spans):
    result = []
    for a, b in sorted(spans):
        if result and a <= result[-1][1]:
            result[-1][1] = max(b, result[-1][1])
        else:
            result.append([a, b])
    return result


def intervals(info):
    """Nonempty source-text intervals; not measured clean speech or speaker identity."""
    return [union([(s['startInMs'] / 1000, s['endInMs'] / 1000) for s in channel
                   if (s.get('txt') or s.get('labels', {}).get('txt') or '').strip()])
            for channel in info['asr']]


def select():
    rows = []
    for domain, source in SOURCES.items():
        p = OUT / 'source_metadata' / domain / 'jsons.tar.gz'
        if p.stat().st_size != source['json_size'] or sha(p) != source['json_sha256']:
            raise RuntimeError('Metadata archive not verified')
        selected = 0
        with tarfile.open(p, mode='r|gz') as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith('.json'):
                    continue
                raw = tar.extractfile(member).read()
                value = json.loads(raw)
                info = value.get('wavInfo', value)
                spans = intervals(info)
                seconds = [sum(b - a for a, b in track) for track in spans]
                if not (60 <= info['timeLenInSec'] <= 180 and len(seconds) == info['nTrack'] >= 2
                        and min(seconds) >= 15):
                    continue
                sid = Path(member.name).stem
                if not re.fullmatch(r'(Edu|none_Edu)--\d+', sid):
                    raise RuntimeError('Unexpected annotation identity')
                path = DATA / 'annotations' / (sid + '.json')
                if path.exists() and path.read_bytes() != raw:
                    raise RuntimeError('Existing annotation differs')
                path.write_bytes(raw)
                rows.append(dict(sample_id=sid, domain=domain, source_json_member=member.name,
                    annotation_path=str(path), annotation_sha256=hashlib.sha256(raw).hexdigest(),
                    expected_audio_member=sid + '.wav', source_audio_archive=source['audio_path'],
                    source_sample_rate=info['fs'], source_channels=info['nTrack'],
                    source_duration_seconds=info['timeLenInSec'],
                    source_text_interval_seconds_by_channel=seconds,
                    source_text_intervals_by_channel=spans))
                selected += 1
                if selected == 5:
                    break
        if selected != 5:
            raise RuntimeError('Not enough eligible pilot samples')
    plan = dict(repo='qualialabsAI/DuplexConv', revision=REV, license='CC BY-NC 4.0',
                scope='10 released WAV/JSON sample pairs; not necessarily 10 distinct original full conversations',
                selection='First five in each verified Edu/none_Edu metadata archive, duration60..180s, >=2 channels and >=15s nonempty-text interval union on every channel',
                representation='Intact multichannel WAVs; no downmix, channel split, crop or resampling',
                duration_policy='Sum each selected sample timeline once, not multiplied by number of channels',
                limitations='Source range metadata is automatic; interval length is not clean-speech duration; selection is a functional pilot, not representative benchmark sampling',
                audio_integrity='Pinned revision HTTP Content-Range, tar header checksum, WAV full decode and local SHA256; full audio tar LFS checksum not verified because only selected members fetched',
                records=rows)
    path = OUT / 'plan.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        raise RuntimeError('Frozen selection changed')
    save(path, plan)
    print(json.dumps(dict(selected=len(rows), timeline_minutes=sum(r['source_duration_seconds'] for r in rows) / 60), ensure_ascii=False), flush=True)
    return plan


def verify_audio(path, row):
    with sf.SoundFile(path) as audio:
        sr, channels, frames, subtype = audio.samplerate, audio.channels, audio.frames, audio.subtype
        counted = sum(len(block) for block in audio.blocks(blocksize=65536, dtype='int16', always_2d=True))
        if (sr, channels) != (row['source_sample_rate'], row['source_channels']) or frames <= 0 or counted != frames:
            raise RuntimeError('WAV format or frame count mismatch')
    seconds = frames / sr
    if abs(seconds - row['source_duration_seconds']) > .02:
        raise RuntimeError('Source metadata duration differs from WAV')
    for track in row['source_text_intervals_by_channel']:
        if any(a < 0 or not a < b <= seconds + .02 for a, b in track):
            raise RuntimeError('Reference interval outside audio')
    result = subprocess.run(['/data/lsr/envs/dataflow/bin/ffmpeg', '-nostdin', '-hide_banner', '-v', 'error',
                             '-xerror', '-err_detect', 'explode', '-i', str(path), '-map', '0:a:0', '-f', 'null', '-'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=120)
    if result.returncode or result.stderr.strip():
        raise RuntimeError('Strict WAV decode failed')
    return dict(audio_path=str(path), audio_sha256=sha(path), audio_bytes=path.stat().st_size,
                sample_rate=sr, channels=channels, subtype=subtype, decoded_frames=frames,
                duration_seconds=seconds, all_channels_decoded=True, ffmpeg_strict_decode_passed=True)


def acquire():
    plan = select()
    results = []
    for domain, source in SOURCES.items():
        wanted = {row['expected_audio_member']: row for row in plan['records'] if row['domain'] == domain}
        remote = RemoteTar(domain)
        with tarfile.open(fileobj=remote, mode='r:') as tar:
            for member in tar:
                if not member.isfile() or Path(member.name).name not in wanted:
                    continue
                row = wanted.pop(Path(member.name).name)
                path = DATA / 'audio' / (row['sample_id'] + '.wav')
                if path.exists():
                    blob = path.read_bytes()
                    if len(blob) != member.size:
                        raise RuntimeError('Existing WAV size mismatch')
                else:
                    blob = tar.extractfile(member).read()
                    if len(blob) != member.size:
                        raise RuntimeError('Incomplete member body')
                    part = path.with_suffix('.wav.part')
                    part.write_bytes(blob)
                    part.replace(path)
                facts = verify_audio(path, row)
                result = dict(row, **facts, actual_tar_member=member.name,
                              member_offset=member.offset_data, member_size=member.size,
                              full_source_tar_sha256_verified=False)
                results.append(result)
                save(OUT / 'status.json', dict(status='acquiring', completed=len(results), target=10,
                    timeline_seconds=sum(r['duration_seconds'] for r in results)))
                print(json.dumps(dict(sample_id=row['sample_id'], seconds=facts['duration_seconds'], channels=facts['channels']), ensure_ascii=False), flush=True)
                if not wanted:
                    break
            if wanted:
                raise RuntimeError('Selected annotations missing from first audio shard')
    if len(results) != 10 or len({r['audio_sha256'] for r in results}) != 10:
        raise RuntimeError('Missing or duplicated pilot audio')
    (OUT / 'manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in results))
    summary = dict(status='complete', updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                   samples=len(results), timeline_seconds=sum(r['duration_seconds'] for r in results),
                   total_channels=sum(r['channels'] for r in results), audio_bytes=sum(r['audio_bytes'] for r in results),
                   downloaded_metadata_archive_bytes=sum(s['json_size'] for s in SOURCES.values()),
                   cached_audio_range_bytes=sum(p.stat().st_size for p in (OUT / 'ranges').rglob('*.bin')),
                   metadata_source_sha256_verified=True, all_selected_channels_full_decode=True,
                   full_audio_source_archive_sha256_verified=False, qualified_hours=0,
                   processing_started=False, annotation_kind='LLM-assisted source labels, not human gold reference',
                   records=results)
    save(OUT / 'summary.json', summary)
    save(OUT / 'status.json', {k: v for k, v in summary.items() if k != 'records'})
    print(json.dumps({k: v for k, v in summary.items() if k != 'records'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--metadata', action='store_true')
    parser.add_argument('--acquire', action='store_true')
    args = parser.parse_args()
    if args.probe:
        probe()
    if args.metadata:
        metadata()
    if args.acquire:
        acquire()
