"""Resumable, duration-limited acquisition of the frozen original Emilia/ZH plan.

No model inference. SQLite is the authoritative selected-candidate ledger;
manifest.jsonl is its periodically exported, reproducible view.
"""
import argparse
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
import soundfile as sf

ROOT = Path('/data/lsr/dataflow')
DEFAULT_OUT = ROOT / 'evidence/capacity/emilia_zh_acquisition'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def atomic(path, content):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def decode_audio(blob):
    """Hash full interleaved PCM16LE, including rate/channels; never sum channels."""
    digest = hashlib.sha256()
    with sf.SoundFile(io.BytesIO(blob)) as f:
        sr, channels, expected = f.samplerate, f.channels, f.frames
        digest.update(struct.pack('<II', sr, channels))
        frames = 0
        for block in f.blocks(blocksize=65536, dtype='int16', always_2d=True):
            frames += len(block)
            digest.update(block.astype('<i2', copy=False).tobytes())
        if frames <= 0 or frames != expected:
            raise ValueError('decoded_frame_count_mismatch')
    return dict(frames=frames, sample_rate=sr, channels=channels,
                duration_seconds=frames / sr, pcm_sha256=digest.hexdigest())


def valid_range(status, content_range, offset, size):
    if status == 200 and offset == 0:
        return
    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', content_range or '')
    if status != 206 or not match:
        raise ValueError('range_response_invalid')
    start, end, total = map(int, match.groups())
    if start != offset or not start <= end < size or total != size:
        raise ValueError('range_response_mismatch')


class Worker:
    def __init__(self, out=DEFAULT_OUT, update_docs=True):
        self.out = Path(out)
        self.plan = json.loads((self.out / 'plan.json').read_text())
        self.data = Path(self.plan['data_dir'])
        (self.data / 'archives').mkdir(parents=True, exist_ok=True)
        (self.data / 'audio').mkdir(exist_ok=True)
        self.db = sqlite3.connect(self.out / 'ledger.sqlite3')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY,value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS clips (
            sample_id TEXT PRIMARY KEY, pcm_sha256 TEXT UNIQUE NOT NULL,
            seconds REAL NOT NULL, payload TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS members (
            shard TEXT, member TEXT, result TEXT, detail TEXT,
            PRIMARY KEY(shard,member));
          CREATE TABLE IF NOT EXISTS shards (
            path TEXT PRIMARY KEY, sha256 TEXT, bytes INTEGER, complete INTEGER);
        ''')
        plan_hash = sha_file(self.out / 'plan.json')
        previous = self.db.execute("SELECT value FROM config WHERE key='plan_sha256'").fetchone()
        if previous and previous[0] != plan_hash:
            raise RuntimeError('Frozen plan changed; refusing to mix ledgers')
        self.db.execute("INSERT OR IGNORE INTO config VALUES ('plan_sha256',?)", (plan_hash,))
        self.db.commit()
        self.count, self.seconds = self.db.execute('SELECT COUNT(*),COALESCE(SUM(seconds),0) FROM clips').fetchone()
        self.target = self.plan['target_seconds']
        self.last_status = 0
        self.current = None
        self.phase = 'starting'
        self.download_bytes = 0
        self.download_size = 0
        self.update_docs = update_docs

    def snapshot(self, force=False, **extra):
        if not force and time.monotonic() - self.last_status < 20:
            return
        self.db.commit()
        counts = dict(self.db.execute('SELECT result,COUNT(*) FROM members GROUP BY result'))
        shards, source_bytes = self.db.execute('SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM shards').fetchone()
        status = dict(updated_at=now(), pid=os.getpid(), status=self.phase,
                      repo=self.plan['repo'], revision=self.plan['revision'], language='zh',
                      target_hours=self.target / 3600, selected_clips=self.count,
                      selected_decoded_seconds=self.seconds, selected_decoded_hours=self.seconds / 3600,
                      overshoot_seconds=max(0, self.seconds - self.target),
                      qualified_hours=0, duration_basis='full decoded frames/sample_rate; unique ID and PCM16LE hash',
                      current_shard=self.current, current_download_bytes=self.download_bytes,
                      current_download_expected_bytes=self.download_size,
                      checksum_verified_shards=shards, verified_archive_bytes=source_bytes,
                      member_results=counts, manifest=str(self.out / 'manifest.jsonl'),
                      ledger=str(self.out / 'ledger.sqlite3'), data_dir=str(self.data), **extra)
        atomic(self.out / 'status.json', json.dumps(status, ensure_ascii=False, indent=2) + '\n')
        self.last_status = time.monotonic()
        print(f'{now()} {self.phase}: {self.count} clips, {self.seconds/3600:.6f} h; '
              f'{self.current or "-"} {self.download_bytes}/{self.download_size} bytes', flush=True)
        return status

    def export(self):
        self.db.commit()
        temp = self.out / 'manifest.jsonl.tmp'
        with temp.open('w') as f:
            for (payload,) in self.db.execute('SELECT payload FROM clips ORDER BY rowid'):
                f.write(payload + '\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, self.out / 'manifest.jsonl')

    def document(self):
        if not self.update_docs:
            return
        status = json.loads((self.out / 'status.json').read_text())
        label = {'complete': '候选获取完成', 'failed': '中断，待续跑',
                 'downloading': '后台下载中', 'decoding': '后台解码核时中',
                 'verifying_archive': '校验分片中', 'starting': '后台启动中'}.get(self.phase, self.phase)
        body = f'''## Emilia 中文 1,300 小时候选获取

更新：{now()}（北京时间）；状态：**{label}**，PID `{os.getpid()}`。

| 范围 | 目标时长 | 已完整解码、去重保留 | 已保留条数 | 人工合格时长 |
|---|---:|---:|---:|---:|
| 原版 Emilia/ZH，仅中文 | 1,300 h | {self.seconds/3600:.6f} h | {self.count:,} | 0 h（未验收） |

固定来源 `amphion/Emilia-Dataset@{self.plan['revision']}`，经已授权 HF 镜像获取，不混入 Emilia-YODAS。许可按原版数据卡 CC BY-NC 4.0。按冻结哈希顺序取分片，源 tar 校验大小及 LFS SHA256；每条完整解码，以采样帧数/采样率计时，不乘声道数，按 ID 和解码 PCM16 哈希去重。此为保留片段总时长，含停顿，不是 VAD 净发声时长或质量验收时长。

达到 1,300 h 自动停止，保留最后一条完整音频并记录超出 {status['overshoot_seconds']:.6f} s。保留源 tar 和选中 MP3；最后 tar 未选中的额外音频不计入上表。已校验源包 {status['checksum_verified_shards']} 个、{status['verified_archive_bytes']:,} 字节。未调用 ASR/翻译/质量评估。

音频：`datasets/emilia/zh/audio/`；源包：`datasets/emilia/zh/archives/`。实时状态（约 20 秒更新）：[status.json](../evidence/capacity/emilia_zh_acquisition/status.json)，[日志](../evidence/capacity/emilia_zh_acquisition/acquisition.log)，[冻结计划](../evidence/capacity/emilia_zh_acquisition/plan.json)，[清单](../evidence/capacity/emilia_zh_acquisition/manifest.jsonl)。SQLite 为断点权威账本，清单及本节在各分片完成/任务结束时刷新；以上快照可能落后于实时状态。

断线继续运行；中断后执行 `/data/lsr/envs/dataflow/bin/python /data/lsr/dataflow/scripts/emilia_acquisition/worker.py --background` 续跑（文件锁防重复，下载和核时可恢复）。
'''
        path = ROOT / 'data_registry/CAPACITY.md'
        start, end = '<!-- emilia-zh-acquisition -->', '<!-- /emilia-zh-acquisition -->'
        block = start + '\n' + body + end
        text = path.read_text()
        if start in text:
            a = text.index(start)
            b = text.index(end, a) + len(end)
            text = text[:a] + block + text[b:]
        else:
            a = text.index('\n') + 1
            text = text[:a] + '\n' + block + '\n' + text[a:]
        text = re.sub(r'最后修改：[^\n]+', f'最后修改：{now()}（北京时间）。', text, count=1)
        atomic(path, text)

    def download(self, row):
        path = self.data / 'archives' / Path(row['path']).name
        part = path.with_suffix('.tar.part')
        size = row['size']
        digest = row['lfs']['oid']
        self.download_size = size
        if path.exists():
            self.phase = 'verifying_archive'
            self.download_bytes = path.stat().st_size
            self.snapshot(force=True)
            if path.stat().st_size != size or sha_file(path) != digest:
                raise RuntimeError('Existing source archive checksum mismatch')
        else:
            if shutil.disk_usage(self.data).free < size * 3 + 10 * 1024**3:
                raise RuntimeError('Insufficient disk headroom')
            token = os.environ.get('HF_TOKEN')
            if not token:
                token = Path('/data/lsr/.cache/huggingface/token').read_text().strip()
            url = f"{self.plan['endpoint']}/datasets/{self.plan['repo']}/resolve/{self.plan['revision']}/{row['path']}"
            self.phase = 'downloading'
            for attempt in range(30):
                offset = part.stat().st_size if part.exists() else 0
                self.download_bytes = offset
                self.snapshot(force=True)
                if offset == size:
                    break
                if offset > size:
                    raise RuntimeError('Partial archive larger than expected')
                try:
                    headers = {'Authorization': 'Bearer ' + token, 'Accept-Encoding': 'identity',
                               'Range': f'bytes={offset}-'}
                    # Cache-bust resolve redirects: a cached prefix must never be appended.
                    with requests.get(url, headers=headers, params={'download': 'true', 'resume': str(offset),
                                      'attempt': str(time.time_ns())}, stream=True, timeout=(30, 90)) as r:
                        valid_range(r.status_code, r.headers.get('Content-Range'), offset, size)
                        with part.open('ab') as f:
                            for chunk in r.iter_content(1024 * 1024):
                                if self.download_bytes + len(chunk) > size:
                                    raise ValueError('response_exceeds_expected_size')
                                f.write(chunk)
                                self.download_bytes += len(chunk)
                                self.snapshot()
                            f.flush()
                            os.fsync(f.fileno())
                    if part.stat().st_size == size:
                        break
                except (requests.RequestException, ValueError) as exc:
                    # Do not log exception strings: signed URLs can contain credentials.
                    print(f'{now()} transfer retry {attempt + 1}/30: {type(exc).__name__}', flush=True)
                time.sleep(min(60, 2 ** min(attempt, 6)))
            if not part.exists() or part.stat().st_size != size:
                raise RuntimeError('Transfer retries exhausted; partial bytes retained')
            self.phase = 'verifying_archive'
            self.snapshot(force=True)
            if sha_file(part) != digest:
                # Retain evidence but permit a fresh transfer on the next launch.
                os.replace(part, part.with_name(part.name + f'.bad-{time.time_ns()}'))
                raise RuntimeError('Source SHA256 mismatch; bad partial quarantined')
            os.replace(part, path)
        self.db.execute('INSERT OR IGNORE INTO shards VALUES (?,?,?,0)', (row['path'], digest, size))
        self.db.commit()
        return path

    def record(self, shard, member, result, detail=''):
        self.db.execute('INSERT INTO members VALUES (?,?,?,?)', (shard, member, result, detail))

    def accept(self, shard, name, meta, blob):
        sample_id = Path(name).stem
        try:
            if not re.fullmatch(r'ZH_[A-Za-z0-9_]+', sample_id):
                raise ValueError('invalid_sample_id')
            if meta['id'] != sample_id or Path(meta['wav']).stem != sample_id or meta['language'].lower() != 'zh':
                raise ValueError('metadata_identity_or_language_mismatch')
            decoded = decode_audio(blob)
        except (ValueError, KeyError, TypeError, AttributeError, sf.LibsndfileError, RuntimeError) as exc:
            self.record(shard, name, 'rejected', type(exc).__name__)
            return
        if self.db.execute('SELECT 1 FROM clips WHERE sample_id=?', (sample_id,)).fetchone():
            self.record(shard, name, 'duplicate_id', sample_id)
            return
        if self.db.execute('SELECT 1 FROM clips WHERE pcm_sha256=?', (decoded['pcm_sha256'],)).fetchone():
            self.record(shard, name, 'duplicate_pcm', decoded['pcm_sha256'])
            return
        dest = self.data / 'audio' / sample_id.split('_')[1] / (sample_id + '.mp3')
        dest.parent.mkdir(exist_ok=True)
        source_hash = hashlib.sha256(blob).hexdigest()
        if dest.exists():
            if sha_file(dest) != source_hash:
                raise RuntimeError('Existing candidate bytes differ')
        else:
            temp = dest.with_suffix('.mp3.part')
            with temp.open('wb') as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, dest)
        try:
            metadata_delta = decoded['duration_seconds'] - float(meta['duration'])
            if not math.isfinite(metadata_delta):
                metadata_delta = None
        except (KeyError, ValueError, TypeError):
            metadata_delta = None
        payload = dict(sample_id=sample_id, audio_path=str(dest), source_repo=self.plan['repo'],
                       source_revision=self.plan['revision'], source_shard=shard, source_member=name,
                       source_metadata=meta, audio_bytes=len(blob), audio_sha256=source_hash,
                       metadata_duration_delta_seconds=metadata_delta,
                       metadata_duration_flag=metadata_delta is None or abs(metadata_delta) > .1,
                       capacity_kind='candidate', **decoded)
        self.db.execute('INSERT INTO clips VALUES (?,?,?,?)',
                        (sample_id, decoded['pcm_sha256'], decoded['duration_seconds'], json.dumps(payload, ensure_ascii=False)))
        self.record(shard, name, 'selected')
        self.count += 1
        self.seconds += decoded['duration_seconds']

    def process(self, archive, row):
        self.phase = 'decoding'
        self.snapshot(force=True)
        shard = row['path']
        pending = {}
        with tarfile.open(archive, mode='r|') as tar:
            for member in tar:
                if self.seconds >= self.target:
                    break
                name = member.name
                key = str(PurePosixPath(name).with_suffix(''))
                unsafe = PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts
                if unsafe or not member.isfile():
                    if not member.isdir():
                        raise RuntimeError('Unsafe archive member; no extraction performed')
                    continue
                if name.endswith('.json'):
                    if member.size > 2 * 1024**2:
                        raise RuntimeError('Oversize metadata')
                    try:
                        pending[key] = json.load(tar.extractfile(member))
                    except (ValueError, UnicodeError):
                        pending[key] = None
                    if len(pending) > 10000:
                        raise RuntimeError('Unexpected metadata/audio pairing')
                elif name.endswith('.mp3'):
                    meta = pending.pop(key, None)
                    if self.db.execute('SELECT 1 FROM members WHERE shard=? AND member=?', (shard, name)).fetchone():
                        continue
                    if meta is None or member.size > 128 * 1024**2:
                        self.record(shard, name, 'rejected', 'missing_metadata_or_oversize_audio')
                    else:
                        self.accept(shard, name, meta, tar.extractfile(member).read())
                    if self.count % 100 == 0:
                        self.db.commit()
                    self.snapshot()
            else:
                if pending:
                    raise RuntimeError('Metadata without paired audio at end of archive')
                self.db.execute('UPDATE shards SET complete=1 WHERE path=?', (shard,))
        self.db.commit()
        self.export()
        self.snapshot(force=True)
        self.document()

    def run(self):
        self.snapshot(force=True)
        self.export()
        self.document()
        try:
            for row in self.plan['source_shards']:
                if self.seconds >= self.target:
                    break
                prior = self.db.execute('SELECT complete FROM shards WHERE path=?', (row['path'],)).fetchone()
                if prior and prior[0]:
                    continue
                self.current = row['path']
                archive = self.download(row)
                self.process(archive, row)
            if self.seconds < self.target:
                raise RuntimeError('Source exhausted before target duration')
            self.phase = 'complete'
            self.snapshot(force=True)
            self.export()
            self.document()
        except Exception as exc:
            self.phase = 'failed'
            self.snapshot(force=True, error_type=type(exc).__name__)
            self.export()
            self.document()
            # Fixed local errors are safe; never print unknown network exception text.
            print(f'{now()} stopped: {type(exc).__name__}; see ledger/status, resume supported', flush=True)
            raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    DEFAULT_OUT.mkdir(parents=True, exist_ok=True)
    if args.lock_fd is not None:
        lock = os.fdopen(args.lock_fd, 'a+')
    else:
        lock = (DEFAULT_OUT / 'worker.lock').open('a+')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Emilia acquisition already running; no duplicate launched.')
            return
    if args.background:
        sys.path.insert(0, '/data/lsr/local_services')
        from runtime_env import environment
        env = environment()
        env['HF_HUB_OFFLINE'] = '0'
        with (DEFAULT_OUT / 'acquisition.log').open('a') as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--lock-fd', str(lock.fileno())],
                                     cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True,
                                     close_fds=True, pass_fds=(lock.fileno(),))
        atomic(DEFAULT_OUT / 'worker.pid', str(child.pid) + '\n')
        print(json.dumps(dict(pid=child.pid, status=str(DEFAULT_OUT / 'status.json'),
                              log=str(DEFAULT_OUT / 'acquisition.log'))))
    else:
        Worker().run()


if __name__ == '__main__':
    main()
