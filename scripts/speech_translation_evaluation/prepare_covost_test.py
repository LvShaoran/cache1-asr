"""Download pinned complete CoVoST2 test shards; validate against official TSVs."""
import csv
import fcntl
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/translation/covost2_test'
UPSTREAM = ROOT / 'evidence/translation/covost2_dev_pilot/upstream'
CACHE = Path('/data/lsr/.cache/dataflow_downloads/covost2_test')
DATA = ROOT / 'datasets/covost2/test'
REV = '17c8c81e331e7a6929118121771a58c7ef7331d8'
CONFIGS = [('zh-CN_en', 'zh-en', 'zh', 4898), ('en_zh-CN', 'en-zh', 'en', 15531)]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024**2), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def status(stage, **kw):
    save(OUT / 'status.json', dict(stage=stage, updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), **kw))


def official_test(cfg, expected):
    archive = UPSTREAM / f'covost_v2.{cfg}.tsv.tar.gz'
    pilot = json.loads((UPSTREAM.parent / 'sample_manifest.json').read_text())
    expected_sha = next(x['official_tsv_sha256'] for x in pilot['inventory'] if x['config'] == cfg)
    if sha(archive) != expected_sha:
        raise ValueError('Official TSV archive hash changed')
    refs = {}
    with tarfile.open(archive) as tar:
        members = [m for m in tar if m.isfile() and m.name.endswith('.tsv')]
        if len(members) != 1:
            raise ValueError('Unexpected archive layout')
        for row in csv.DictReader(io.TextIOWrapper(tar.extractfile(members[0]), encoding='utf-8'), delimiter='\t'):
            if row['split'] != 'test':
                continue
            if row['path'] in refs or not isinstance(row['translation'], str):
                raise ValueError('Invalid official test row')
            refs[row['path']] = row['translation']
    if len(refs) != expected:
        raise ValueError(f'Official test count {len(refs)} != {expected}')
    return refs, expected_sha


def download(item):
    dest = CACHE / item['path']
    dest.parent.mkdir(parents=True, exist_ok=True)
    def valid(path):
        return path.exists() and path.stat().st_size == item['size'] and sha(path) == item['lfs']['oid']
    if dest.exists():
        if not valid(dest):
            raise ValueError('Existing shard failed checksum: ' + str(dest))
        return dest
    part = dest.with_suffix('.parquet.part')
    if not valid(part):
        url = f"https://hf-mirror.com/datasets/fixie-ai/covost2/resolve/{REV}/{item['path']}?download=true"
        subprocess.run(['curl', '-fLsS', '--connect-timeout', '30', '--max-time', '1800',
                        '--retry', '5', '--retry-delay', '5', '-C', '-', '-o', str(part), url], check=True)
    if not valid(part):
        raise ValueError('Downloaded shard failed checksum: ' + str(part))
    part.replace(dest)
    return dest


def main():
    for p in [OUT, CACHE, DATA, OUT / 'upstream']:
        p.mkdir(parents=True, exist_ok=True)
    with (OUT / 'download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            prepare()
        except Exception as exc:
            status('failed', error_type=type(exc).__name__, reason=str(exc), resumable=True)
            raise


def prepare():
    plan = []
    for cfg, direction, lang, count in CONFIGS:
        tree_path = UPSTREAM / f'covost_{lang}_tree.json'
        tree = json.loads(tree_path.read_text())
        shards = sorted([x for x in tree if x['path'].startswith(cfg + '/test-')], key=lambda x: x['path'])
        if len(shards) != 8:
            raise ValueError('Expected 8 test shards per direction')
        plan.extend(shards)
        shutil.copyfile(tree_path, OUT / 'upstream' / tree_path.name)
    frozen = dict(repository='fixie-ai/covost2', revision=REV, shards=plan,
                  total_bytes=sum(x['size'] for x in plan), target_records=20429)
    pp = OUT / 'download_plan.json'
    if pp.exists() and json.loads(pp.read_text()) != frozen:
        raise ValueError('Frozen download plan changed')
    save(pp, frozen)
    rows = []
    inventories = []
    mismatches = []
    complete_shards = 0
    for cfg, direction, lang, expected in CONFIGS:
        refs, tsv_sha = official_test(cfg, expected)
        seen = set()
        for item in [x for x in plan if x['path'].startswith(cfg + '/')]:
            status('downloading', current=item['path'], completed_shards=complete_shards, total_shards=16,
                   extracted_records=len(rows), target_records=20429, download_bytes=frozen['total_bytes'])
            path = download(item)
            shard_rows = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=32, use_threads=False):
                for r in batch.to_pylist():
                    name = Path(r['file']).name
                    if name not in refs or name in seen:
                        raise ValueError('Unexpected/duplicate test filename: ' + name)
                    seen.add(name)
                    if not isinstance(r['sentence'], str) or not r['sentence'].strip():
                        raise ValueError('Missing source transcript: ' + name)
                    if r['translation'] != refs[name]:
                        mismatches.append(dict(config=cfg, file=name, mirror=r['translation'], official=refs[name]))
                    payload = r['audio']['bytes']
                    audio, sr = sf.read(io.BytesIO(payload), dtype='float32')
                    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
                        raise ValueError('Invalid decoded audio: ' + name)
                    fmt = sf.info(io.BytesIO(payload)).format
                    suffix = {'MP3': '.mp3', 'MPEG-1/2 Audio': '.mp3', 'FLAC': '.flac', 'WAV': '.wav'}.get(fmt)
                    if suffix is None:
                        raise ValueError('Unknown audio format: ' + fmt)
                    sid = cfg + '__' + Path(name).stem
                    audio_path = DATA / cfg / (sid + suffix)
                    audio_path.parent.mkdir(exist_ok=True)
                    audio_sha = hashlib.sha256(payload).hexdigest()
                    if audio_path.exists():
                        if sha(audio_path) != audio_sha:
                            raise ValueError('Existing audio changed: ' + str(audio_path))
                    else:
                        tmp = audio_path.with_suffix(suffix + '.part')
                        tmp.write_bytes(payload)
                        tmp.replace(audio_path)
                    rows.append(dict(sample_id=sid, dataset='covost2', split='test', direction=direction,
                        speech=dict(audio_path=str(audio_path), strategy='provided_segments', text=r['sentence']),
                        translation_references=[refs[name]], source_file=name, speaker_id=r['client_id'],
                        source_audio_sha256=audio_sha, duration_seconds=len(audio)/sr, sample_rate=sr,
                        official_split='test', mirror_revision=REV, mirror_path=item['path'], mirror_row_id=r['id']))
                    shard_rows += 1
            complete_shards += 1
            inventories.append(dict(path=item['path'], bytes=item['size'], sha256=item['lfs']['oid'], records=shard_rows, official_tsv_sha256=tsv_sha))
            print(item['path'], 'verified/extracted', shard_rows, 'total', len(rows), flush=True)
        if seen != set(refs):
            raise ValueError(f'Official test coverage mismatch for {cfg}: {len(seen)} / {len(refs)}')
    rows.sort(key=lambda r: (r['direction'], r['sample_id']))
    content = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    inp = OUT / 'input.jsonl'
    if inp.exists() and inp.read_text() != content:
        raise ValueError('Frozen test input changed')
    tmp = inp.with_suffix('.jsonl.tmp'); tmp.write_text(content); tmp.replace(inp)
    save(OUT / 'reference_mismatches.json', mismatches)
    manifest = dict(dataset='CoVoST2', split='test', repository='fixie-ai/covost2', revision=REV,
        records=len(rows), counts={d:n for _,d,_,n in CONFIGS}, audio_seconds=sum(r['duration_seconds'] for r in rows),
        input_sha256=sha(inp), inventory=inventories, official_test_filename_sets_equal=True,
        all_audio_decoded=True, reference_policy='Always use official test TSV translations; mirror differences logged, never drop samples',
        mirror_translation_mismatches=len(mismatches),
        missing_translation_references=[r['sample_id'] for r in rows if not r['translation_references'][0].strip()],
        source_transcripts='Pinned repack Common Voice source transcripts',
        license='CoVoST2 metadata CC-BY-NC-4.0; source Common Voice audio CC0; research evaluation only')
    save(OUT / 'manifest.json', manifest)
    status('complete', records=len(rows), counts=manifest['counts'], audio_seconds=manifest['audio_seconds'],
           verified_shards=16, input_sha256=manifest['input_sha256'])


if __name__ == '__main__':
    main()
