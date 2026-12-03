"""Acquire and audit the pinned KeSpeech mirror test; no ASR or model loading."""
import argparse
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path('/data/lsr/dataflow')
REG = ROOT / 'data_registry/kespeech'
OUT = ROOT / 'evidence/capacity/kespeech_mirror_test'
DATA = ROOT / 'datasets/kespeech/mirror_test'
CACHE = Path('/data/lsr/.cache/dataflow_downloads/kespeech_mirror_test')
REV = '969ce4a117ff3fccaa63cc9d3293c8d1eae995f5'
REPO = 'TwinkStart/KeSpeech'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def status(stage, **kw):
    value = dict(stage=stage, updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'), pid=os.getpid(), **kw)
    save(OUT / 'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def prepare():
    for p in [OUT, DATA, CACHE]: p.mkdir(parents=True, exist_ok=True)
    assert json.loads((REG / 'test_mirror_api.json').read_text())['sha'] == REV
    items = sorted(json.loads((REG / 'test_mirror_tree.json').read_text()), key=lambda x: x['path'])
    probe = json.loads((ROOT / 'evidence/capacity/kespeech_access_check/probe.json').read_text())
    assert probe['revision'] == REV and len(items) == len(probe['shards']) == 8
    expected = {x['file']: x['rows'] for x in probe['shards']}
    assert sum(expected.values()) == 19723
    for i, item in enumerate(items):
        assert item['path'] == f'data/test-{i:05d}-of-00008.parquet'
        assert item['lfs']['size'] == item['size']
        assert re.fullmatch('[0-9a-f]{64}', item['lfs']['oid'])
    protocol = dict(repo=REPO, revision=REV, mirror_split='test', official_split_verified=False,
        selection='All 8 mirror test shards, all 19723 rows; no CER, dialect or speaker filtering.',
        source_tree_sha256=sha(REG / 'test_mirror_tree.json'), shards=items, expected_rows=expected,
        source_bytes=sum(x['size'] for x in items), inference=False,
        validation='LFS SHA256 per shard; unique source IDs; every audio fully decoded; source Text/Dialect preserved.',
        concurrency=1, audio_decode_block_frames=65536,
        caveat='Official Tasks manifest and mirror redistribution provenance not independently verified; not claimed as full official test.')
    path = OUT / 'acquisition_protocol.json'
    if path.exists(): assert json.loads(path.read_text()) == protocol
    else: save(path, protocol)
    return items, expected


def download(item, index):
    import requests
    target = CACHE / Path(item['path']).name
    part = target.with_suffix('.parquet.part')
    size, digest = item['size'], item['lfs']['oid']
    if target.exists():
        assert target.stat().st_size == size and sha(target) == digest, 'Existing shard checksum mismatch'
        return target
    url = f'https://hf-mirror.com/datasets/{REPO}/resolve/{REV}/{item["path"]}'
    offset = part.stat().st_size if part.exists() else 0
    assert offset <= size, 'Partial file exceeds expected size'
    status('downloading', file=target.name, shard_index=index, total_shards=8, received_bytes=offset, file_bytes=size)
    last = time.monotonic()
    with requests.Session() as session:
        while offset < size:
            end = min(offset + 8 * 1024 * 1024, size) - 1
            for attempt in range(6):
                try:
                    with session.get(url + f'?range={offset}-{end}', headers={'Range': f'bytes={offset}-{end}', 'Accept-Encoding': 'identity'}, stream=True, timeout=(20, 60)) as response:
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {offset}-{end}/{size}':
                            raise ValueError('Server did not honor exact bounded range')
                        data = response.raw.read(end - offset + 2)
                        if len(data) != end - offset + 1: raise OSError('Incomplete range')
                    break
                except (requests.RequestException, OSError, ValueError) as exc:
                    status('download_retry', file=target.name, received_bytes=offset, file_bytes=size, attempt=attempt+1, error_type=type(exc).__name__)
                    if attempt == 5: raise RuntimeError(f'Range failed for {target.name} at {offset}') from None
                    time.sleep(min(5 * (attempt + 1), 20))
            with part.open('ab') as f:
                f.write(data)
                f.flush()
            offset = end + 1
            if time.monotonic() - last >= 10:
                status('downloading', file=target.name, shard_index=index, total_shards=8, received_bytes=offset, file_bytes=size)
                last = time.monotonic()
    assert part.stat().st_size == size and sha(part) == digest, 'SHA256 mismatch; partial file preserved'
    part.replace(target)
    return target


def run():
    import pyarrow.parquet as pq
    import soundfile as sf
    import psutil
    items, expected = prepare()
    groups = defaultdict(lambda: dict(recordings=0, seconds=0.0, speakers=set()))
    ids, speakers, rows = set(), set(), []
    for index, item in enumerate(items, 1):
        path = download(item, index)
        status('extracting_verifying', file=path.name, completed_shards=index-1, total_shards=8, recordings=len(rows))
        parquet = pq.ParquetFile(path)
        assert parquet.metadata.num_rows == expected[item['path']]
        assert parquet.schema_arrow.names == ['ID', 'Text', 'Dialect', 'WavPath', 'audio']
        shard_rows = 0
        for batch in parquet.iter_batches(batch_size=1, use_threads=False):
            assert psutil.Process().memory_info().rss < 3 * 1024**3, 'Acquisition RSS exceeded 3 GiB'
            r = batch.to_pylist()[0]
            uid, text, dialect, original = (r[k] for k in ['ID', 'Text', 'Dialect', 'WavPath'])
            assert isinstance(uid, str) and re.fullmatch('[A-Za-z0-9_-]+', uid) and uid not in ids
            assert isinstance(text, str) and isinstance(dialect, str) and dialect
            source = Path(original)
            assert len(source.parts) == 4 and source.parts[0] == 'Audio' and source.parts[2] in ['phase1', 'phase2']
            assert source.stem == uid and source.suffix == '.wav'
            speaker = source.parts[1]
            blob = r['audio']['bytes']
            assert isinstance(blob, bytes) and blob
            digest = hashlib.sha256(blob).hexdigest()
            dest = DATA / 'audio' / (uid + '.wav')
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists(): assert sha(dest) == digest, 'Existing audio checksum mismatch'
            else:
                temp = dest.with_suffix('.wav.part'); temp.write_bytes(blob); temp.replace(dest)
            frames = 0
            with sf.SoundFile(dest) as f:
                sr, channels, expected_frames = f.samplerate, f.channels, f.frames
                for block in f.blocks(blocksize=65536, dtype='float32', always_2d=True):
                    import numpy as np
                    assert np.isfinite(block).all(), 'Nonfinite decoded audio'
                    frames += len(block)
            assert sr > 0 and frames == expected_frames and frames > 0
            duration = frames / sr
            row = dict(dataset='kespeech', mirror_split='test', official_split_verified=False, sample_id=uid,
                speaker_id=speaker, phase=source.parts[2], reference_text=text, dialect=dialect,
                source_wav_path=original, embedded_audio_path=r['audio']['path'], source_shard=item['path'],
                source_shard_row=shard_rows, revision=REV, audio_path=str(dest), audio_sha256=digest,
                sample_rate=sr, channels=channels, frames=frames, duration_seconds=duration, full_decode_verified=True)
            rows.append(row); ids.add(uid); speakers.add(speaker)
            group = groups[dialect]; group['recordings'] += 1; group['seconds'] += duration; group['speakers'].add(speaker)
            shard_rows += 1
            if shard_rows % 250 == 0:
                status('extracting_verifying', file=path.name, completed_shards=index-1, total_shards=8, recordings=len(rows))
        assert shard_rows == expected[item['path']]
        save(OUT / 'shards' / (path.stem + '.json'), dict(source_file=item['path'], sha256=item['lfs']['oid'], rows=shard_rows, full_decode_verified=True))
    assert len(rows) == len(ids) == 19723
    manifest = OUT / 'manifest.jsonl'
    content = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    if manifest.exists(): assert manifest.read_text() == content
    else:
        temp = manifest.with_suffix('.jsonl.tmp'); temp.write_text(content); temp.replace(manifest)
    summary = dict(stage='complete', repo=REPO, revision=REV, mirror_split='test', official_split_verified=False,
        recordings=len(rows), speakers=len(speakers), hours=sum(r['duration_seconds'] for r in rows)/3600,
        source_bytes=sum(x['size'] for x in items), raw_audio_bytes=sum(Path(r['audio_path']).stat().st_size for r in rows),
        groups={k: dict(recordings=v['recordings'], speakers=len(v['speakers']), hours=v['seconds']/3600) for k, v in sorted(groups.items())},
        all_shards_lfs_sha256_verified=True, full_decode_verified=True, all_mirror_rows_included=True,
        manifest_sha256=sha(manifest), asr_started=False,
        note='Mandarin and subdialects counted separately; speaker counts across dialect groups may overlap.')
    save(OUT / 'summary.json', summary)
    status('complete', recordings=len(rows), hours=summary['hours'], total_shards=8, completed_shards=8, summary=str(OUT/'summary.json'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = os.fdopen(args.lock_fd, 'a') if args.lock_fd is not None else (OUT/'acquisition.lock').open('a')
    with lock:
        if args.lock_fd is None: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare_only:
            items, expected = prepare()
            print(json.dumps(dict(shards=len(items), rows=sum(expected.values()), bytes=sum(x['size'] for x in items))))
        elif args.background:
            prepare()
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', ARROW_NUM_THREADS='1', TMPDIR='/data/lsr/tmp')
            with (OUT/'acquisition.log').open('a') as log:
                proc = subprocess.Popen(['/data/lsr/envs/dataflow/bin/python', '-B', str(Path(__file__).resolve()), '--lock-fd', str(lock.fileno())],
                    env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(lock.fileno(),))
            save(OUT/'launcher.json', dict(pid=proc.pid))
            print('Started', proc.pid)
        else:
            try: run()
            except Exception as exc:
                status('failed', error_type=type(exc).__name__, error=str(exc)[:250]); raise


if __name__ == '__main__': main()
