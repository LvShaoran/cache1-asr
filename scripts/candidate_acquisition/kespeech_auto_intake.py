"""Local KeSpeech split-archive intake. No network, model loading or service changes."""
import collections
from datetime import datetime
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import tarfile
import time
import wave
from zoneinfo import ZoneInfo

ROOT = Path('/data/lsr/dataflow')
BASE = ROOT/'evidence/capacity/production_1000h'
DATA = ROOT/'datasets/kespeech'
OUT = BASE/'kespeech_auto_intake'
MIN_FREE = 500 * 1024**3
LABELS = ('Beijing', 'Northeastern', 'Ji-Lu', 'Jiao-Liao', 'Zhongyuan', 'Lan-Yin', 'Jiang-Huai', 'Southwestern')


def retryable_transport(tail):
    last = (tail.strip().splitlines() or [''])[-1]
    return last in {
        'RuntimeError: SED service connection error or timeout',
        'RuntimeError: SED label service connection error or timeout',
        'RuntimeError: Alignment service connection error or timeout',
    } or re.fullmatch(r'RuntimeError: ASR input \d+ failed due to a connection error or timeout', last) is not None


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def space(path=DATA, minimum=MIN_FREE):
    free = shutil.disk_usage(path).free
    if free < minimum:
        raise RuntimeError('Waiting for disk space: keep at least 500 GiB free')
    return free


def expected_volumes():
    rows = read(BASE/'kespeech_acquisition/file_list.json')
    result = {r['server_filename']: r['size'] for r in rows if re.fullmatch(r'KeSpeech\.tar\.gz\.a[a-i]', r['server_filename'])}
    if len(result) != 9:
        raise ValueError('Expected official aa-ai volume inventory')
    return dict(sorted(result.items()))


def snapshot(data, expected):
    result = []
    for name, size in expected.items():
        p = data/name
        if p.exists():
            if not p.is_file() or p.is_symlink():
                raise ValueError('Volume must be an ordinary file: '+name)
            s = p.stat()
            result.append(dict(name=name, expected_bytes=size, bytes=s.st_size,
                               mtime_ns=s.st_mtime_ns, inode=s.st_ino, ready=s.st_size == size))
        else:
            result.append(dict(name=name, expected_bytes=size, bytes=0, ready=False))
    return result


def stable_upload(current, previous, timestamp, interval=1800):
    return (all(r['ready'] for r in current) and previous is not None and
            previous['volumes'] == current and timestamp-previous['observed_at_epoch'] >= interval)


class VolumeReader(io.RawIOBase):
    """Concatenate ordered files without allocating a second 144 GB archive."""
    def __init__(self, paths):
        self.paths = list(paths)
        self.i = 0
        self.file = None
        self.digests = []
        self.total = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        while self.i < len(self.paths):
            if self.file is None:
                self.file = self.paths[self.i].open('rb')
                self.h = hashlib.sha256()
                self.md5 = hashlib.md5()
                self.count = 0
            n = self.file.readinto(buffer)
            if n:
                part = memoryview(buffer)[:n]
                self.h.update(part)
                self.md5.update(part)
                self.count += n
                self.total += n
                return n
            self.file.close()
            self.file = None
            self.digests.append(dict(name=self.paths[self.i].name, bytes=self.count,
                                     sha256=self.h.hexdigest(), md5=self.md5.hexdigest()))
            self.i += 1
        return 0

    def close(self):
        if self.file is not None:
            self.file.close()
        super().close()


def safe_member(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or not p.parts or p.parts[0] != 'KeSpeech':
        raise ValueError('Unsafe or unexpected archive path: '+name)
    return Path(*p.parts)


def upstream_md5(data, names):
    p = data/'KeSpeech.splits.md5.txt'
    if not p.exists():
        return None
    hashes = {}
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r'([0-9a-fA-F]{32})\s+\*?(.+)', line.strip())
        if not m:
            raise ValueError('Invalid original MD5 file')
        name = PurePosixPath(m[2]).name
        if name in hashes:
            raise ValueError('Duplicate MD5 entry: '+name)
        hashes[name] = m[1].lower()
    if set(hashes) != set(names):
        raise ValueError('Original MD5 list must cover exactly aa-ai')
    return hashes


def inspect_pcm(payload):
    with wave.open(io.BytesIO(payload)) as w:
        frames, rate, channels, width = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
        if (rate, channels, width, w.getcomptype()) != (16000, 1, 2, 'NONE') or frames <= 0:
            raise ValueError('Expected nonempty 16 kHz mono PCM16 audio')
        pcm = w.readframes(frames)
        if len(pcm) != frames*channels*width:
            raise ValueError('Truncated WAV data')
    return frames, hashlib.sha256(pcm).hexdigest()


def stream_metadata(source, target, size, minimum=MIN_FREE, progress=lambda n: None):
    """Copy arbitrarily large task metadata using bounded memory, including trials."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or any(p.is_symlink() for p in target.parents):
        raise ValueError('Symlink in metadata destination')
    existed = target.exists()
    if existed and target.stat().st_size != size:
        raise ValueError('Existing extracted file differs: '+str(target))
    tmp = target.with_name(target.name+'.intake-part')
    if tmp.is_symlink():
        raise ValueError('Symlink in metadata temporary path')
    digest = hashlib.sha256()
    copied = 0
    last = 0.
    with (target if existed else tmp).open('rb' if existed else 'wb') as output:
        while copied < size:
            space(target.parent, minimum)
            block = source.read(min(8*1024**2, size-copied))
            if not block:
                raise ValueError('Truncated tar member: '+str(target))
            digest.update(block)
            if existed:
                if output.read(len(block)) != block:
                    raise ValueError('Existing extracted file differs: '+str(target))
            else:
                output.write(block)
            copied += len(block)
            if time.monotonic()-last > 10:
                progress(copied)
                last = time.monotonic()
    if not existed:
        tmp.replace(target)
    return digest.hexdigest()


def extract(data=DATA, out=OUT, expected=None, minimum=MIN_FREE, progress=lambda **kw: None):
    expected = expected or expected_volumes()
    before = snapshot(data, expected)
    if not all(r['ready'] for r in before):
        raise ValueError('Volumes are not complete')
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out/'extraction_receipt.json'
    destination = data/'auto_extracted'
    if receipt_path.exists():
        receipt = read(receipt_path)
        if receipt['volumes'] != before or not (destination/'KeSpeech/Metadata').is_dir():
            raise ValueError('Completed extraction/source identity changed')
        for p, digest in receipt['metadata_sha256'].items():
            if sha(p) != digest:
                raise ValueError('Extracted metadata changed: '+p)
        return receipt
    space(data, minimum)
    md5 = upstream_md5(data, expected)
    destination.mkdir(exist_ok=True)
    index = out/'extraction_index.sqlite3'
    db = sqlite3.connect(index)
    db.execute('CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, bytes INTEGER, sha256 TEXT, frames INTEGER, pcm_sha256 TEXT)')
    count = audio_count = audio_frames = extracted_bytes = 0
    last = 0.
    seen = set()
    raw = VolumeReader([data/n for n in expected])
    try:
        with io.BufferedReader(raw, buffer_size=1024**2) as buffer, gzip.GzipFile(fileobj=buffer) as stream:
            with tarfile.open(fileobj=stream, mode='r|') as archive:
                for member in archive:
                    relative = safe_member(member.name)
                    if str(relative) in seen:
                        raise ValueError('Duplicate archive member: '+member.name)
                    seen.add(str(relative))
                    target = destination/relative
                    if any(p.is_symlink() for p in [target, *target.parents]):
                        raise ValueError('Symlink in extraction destination')
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    elif member.isfile():
                        space(data, minimum)
                        frames = 0
                        pcm_hash = None
                        if target.suffix.lower() == '.wav':
                            if member.size > 512*1024**2:
                                raise ValueError('Unexpected single WAV above 512 MiB: '+member.name)
                            payload = archive.extractfile(member).read()
                            if len(payload) != member.size:
                                raise ValueError('Truncated tar member')
                            digest = hashlib.sha256(payload).hexdigest()
                            frames, pcm_hash = inspect_pcm(payload)
                            audio_count += 1
                            audio_frames += frames
                            target.parent.mkdir(parents=True, exist_ok=True)
                            if target.exists():
                                if target.stat().st_size != member.size or sha(target) != digest:
                                    raise ValueError('Existing extracted file differs: '+str(target))
                            else:
                                tmp = target.with_name(target.name+'.intake-part')
                                tmp.write_bytes(payload)
                                tmp.replace(target)
                        else:
                            with archive.extractfile(member) as source:
                                digest = stream_metadata(source, target, member.size, minimum=minimum,
                                    progress=lambda n: progress(files=count, audio_files=audio_count,
                                        decoded_hours=audio_frames/16000/3600, compressed_bytes_read=raw.total,
                                        extracted_bytes=extracted_bytes+n, current_member=member.name,
                                        current_member_bytes=n, current_member_total_bytes=member.size))
                        db.execute('INSERT OR REPLACE INTO files VALUES(?,?,?,?,?)',
                                   (str(relative), member.size, digest, frames, pcm_hash))
                        count += 1
                        extracted_bytes += member.size
                    else:
                        raise ValueError('Archive links/devices are not allowed: '+member.name)
                    archive.members.clear()
                    if time.monotonic()-last > 10:
                        db.commit()
                        progress(files=count, audio_files=audio_count, decoded_hours=audio_frames/16000/3600,
                                 compressed_bytes_read=raw.total, extracted_bytes=extracted_bytes)
                        last = time.monotonic()
            # Tar EOF alone is insufficient: consume the gzip trailer and check CRC/ISIZE.
            while stream.read(8*1024**2):
                pass
        if snapshot(data, expected) != before or len(raw.digests) != len(expected):
            raise ValueError('Volumes changed while reading, or compressed stream incomplete')
        for row in raw.digests:
            if row['bytes'] != expected[row['name']]:
                raise ValueError('Wrong volume length')
            if md5 and row['md5'] != md5[row['name']]:
                raise ValueError('Upstream MD5 mismatch: '+row['name'])
        db.commit()
        for directory in ['Audio', 'Metadata', 'Tasks']:
            if not (destination/'KeSpeech'/directory).is_dir():
                raise ValueError('Missing KeSpeech/'+directory)
        metadata = {str(p): sha(p) for directory in ['Metadata', 'Tasks']
                    for p in sorted((destination/'KeSpeech'/directory).rglob('*')) if p.is_file()}
        receipt = dict(status='verified', finished_at=now(), volumes=before, volume_hashes=raw.digests,
                       upstream_md5_verified=md5 is not None, gzip_crc_verified=True, tar_complete=True,
                       files=count, audio_files=audio_count, all_pcm_decoded=True,
                       total_audio_hours=audio_frames/16000/3600, extracted_bytes=extracted_bytes,
                       metadata_sha256=metadata, directory=str(destination/'KeSpeech'), index=str(index))
        save(receipt_path, receipt)
        return receipt
    finally:
        db.close()


def kaldi(path):
    result = {}
    with Path(path).open(encoding='utf-8-sig') as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.rstrip('\r\n').split(maxsplit=1)
            if len(parts) != 2 or parts[0] in result:
                raise ValueError(f'Invalid/duplicate Kaldi row: {path}:{number}')
            result[parts[0]] = parts[1]
    return result


def locate(root, name):
    paths = [p for p in root.rglob(name) if p.is_file()]
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one {name} under {root}; found {len(paths)}')
    return paths[0]


def task_splits(root):
    candidates = []
    for path in (root/'Tasks').rglob('*'):
        if not path.is_dir() or path.name.lower() not in {'asr', 'speech_recognition', 'speechrecognition'}:
            continue
        groups = {k: [] for k in ('train', 'dev', 'test')}
        for child in sorted(path.iterdir()):
            match = re.fullmatch(r'(train|dev|test)(?:[_-]phase[12])?', child.name.lower())
            if child.is_dir() and match:
                groups[match[1]].append(child)
        if all(groups.values()):
            candidates.append(groups)
    if len(candidates) != 1:
        raise ValueError('Cannot uniquely identify official Tasks/ASR/{train,dev,test}; do not guess training membership')
    return candidates[0]


def canonical_dialect(value):
    key = re.sub(r'[-_\s]', '', value).lower()
    mapping = {re.sub(r'[-_\s]', '', x).lower(): x for x in LABELS}
    if key not in mapping:
        raise ValueError('Unknown official dialect label: '+value)
    return mapping[key]


def audio_relative(value):
    if any(c in value for c in '|;\n\r'):
        raise ValueError('Executable wav.scp entries are not supported')
    match = re.search(r'(?:^|/)Audio/[^\s]+$', value)
    if not match:
        raise ValueError('Unexpected wav.scp path: '+value)
    return safe_member('KeSpeech/'+match.group(0).lstrip('/'))


def select_speakers(rows, hours):
    groups = collections.defaultdict(list)
    available = collections.Counter()
    for row in rows:
        groups[row['speaker_id']].append(row)
        available[row['dialect']] += row['duration_seconds']
    if not available or sum(available.values()) < hours*3600:
        raise ValueError('Eligible official train dialect audio is below requested hours')
    targets = {k: hours*3600*v/sum(available.values()) for k, v in available.items()}
    by_dialect = {k: sorted({r['speaker_id'] for r in rows if r['dialect'] == k},
                            key=lambda s: hashlib.sha256(('kespeech-50h-v1/'+s).encode()).hexdigest()) for k in available}
    selected = set()
    durations = collections.Counter()
    while sum(durations.values()) < hours*3600 or set(durations) != set(available):
        options = [k for k in available if by_dialect[k]]
        if not options:
            raise ValueError('Speaker selection exhausted')
        label = max(options, key=lambda k: (durations[k] == 0, (targets[k]-durations[k])/targets[k], k))
        speaker = by_dialect[label].pop(0)
        if speaker in selected:
            continue
        selected.add(speaker)
        for row in groups[speaker]:
            durations[row['dialect']] += row['duration_seconds']
    return sorted([r for s in selected for r in groups[s]], key=lambda r: (r['dialect'], r['speaker_id'], r['recording_id']))


def prepare_manifest(receipt, out=OUT, hours=50, mirror=None, exclusions=None):
    manifest = out/'manifest.jsonl'
    summary_path = out/'selection.json'
    if summary_path.exists():
        summary = read(summary_path)
        if summary['target_hours'] != hours or sha(manifest) != summary['manifest_sha256']:
            raise ValueError('Frozen selection changed')
        for path, digest in summary['protected'].items():
            if sha(path) != digest:
                raise ValueError('Selection source changed: '+path)
        return summary
    root = Path(receipt['directory'])
    meta = root/'Metadata'
    paths = {key: locate(meta, key) for key in
             ['phase1.text', 'phase1.wav.scp', 'phase1.utt2style', 'phase1.utt2subdialect', 'utt2spk']}
    values = {k: kaldi(v) for k, v in paths.items()}
    speakers = values['utt2spk']
    splits = task_splits(root)
    split_ids = {}
    task_text = {}
    for name, folders in splits.items():
        split_ids[name] = set()
        task_text[name] = {}
        for folder in folders:
            wavpath, textpath = locate(folder, 'wav.scp'), locate(folder, 'text')
            wavs, texts = kaldi(wavpath), kaldi(textpath)
            if set(wavs) != set(texts) or not set(wavs) <= speakers.keys():
                raise ValueError('Official task wav/text/speaker coverage differs: '+name)
            if split_ids[name] & set(wavs):
                raise ValueError('Ambiguous duplicate task membership: '+name)
            split_ids[name].update(wavs)
            task_text[name].update(texts)
            if (folder/'utt2spk').exists():
                task_speakers = kaldi(folder/'utt2spk')
                if set(task_speakers) != set(wavs) or any(speakers[k] != v for k, v in task_speakers.items()):
                    raise ValueError('Task speaker map differs from metadata')
            for uid in set(wavs) & values['phase1.wav.scp'].keys():
                if audio_relative(wavs[uid]) != audio_relative(values['phase1.wav.scp'][uid]):
                    raise ValueError('Task/metadata audio path differs: '+uid)
    spk_sets = {k: {speakers[u] for u in ids} for k, ids in split_ids.items()}
    for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]:
        if split_ids[a] & split_ids[b] or spk_sets[a] & spk_sets[b]:
            raise ValueError('Official train/dev/test ID or speaker overlap')
    forbidden_ids = split_ids['dev'] | split_ids['test']
    forbidden_speakers = spk_sets['dev'] | spk_sets['test']
    forbidden_hashes = set()
    protected = dict(receipt['metadata_sha256'])
    protected[str(out/'extraction_receipt.json')] = sha(out/'extraction_receipt.json')
    if mirror:
        protected[str(mirror)] = sha(mirror)
        with Path(mirror).open() as f:
            for line in f:
                r = json.loads(line)
                forbidden_ids.add(r['sample_id'])
                forbidden_speakers.add(r['speaker_id'])
                forbidden_hashes.add(r['audio_sha256'])
    if exclusions:
        protected[str(exclusions)] = sha(exclusions)
        with Path(exclusions).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['dataset'].lower() != 'kespeech':
                    continue
                forbidden_ids.add(r['id'])
                if r['id'] in speakers:
                    forbidden_speakers.add(speakers[r['id']])
                elif re.fullmatch(r'\d+_[A-Za-z0-9_]+', r['id']):
                    forbidden_speakers.add(r['id'].split('_')[0])
                else:
                    raise ValueError('Unmapped reserved KeSpeech identity: '+r['id'])
    candidates = []
    duplicates = collections.Counter()
    pcm_seen = set()
    with sqlite3.connect(receipt['index']) as db:
        for uid in sorted(split_ids['train'] & values['phase1.utt2style'].keys()):
            style = values['phase1.utt2style'][uid].lower()
            # Official Phase1 also contains Accent; retain only the requested Dialect class.
            if style not in {'mandarin', 'accent', 'dialect'}:
                raise ValueError('Unknown annotated speech style: '+style)
            if style != 'dialect' or uid in forbidden_ids or speakers[uid] in forbidden_speakers:
                continue
            dialect = canonical_dialect(values['phase1.utt2subdialect'][uid])
            text = values['phase1.text'][uid]
            if not text.strip() or text != task_text['train'][uid]:
                raise ValueError('Empty or inconsistent source transcript: '+uid)
            rel = audio_relative(values['phase1.wav.scp'][uid])
            if len(rel.parts) != 5 or rel.parts[2] != speakers[uid] or rel.parts[3] != 'phase1' or rel.stem != uid:
                raise ValueError('Audio path/ID/speaker/phase mismatch: '+uid)
            ix = db.execute('SELECT sha256,frames,pcm_sha256 FROM files WHERE path=?', (str(rel),)).fetchone()
            if not ix or not ix[1] or not ix[2]:
                raise ValueError('Audio missing from full extraction/decode index: '+uid)
            if ix[0] in forbidden_hashes or ix[2] in pcm_seen:
                duplicates[dialect] += 1
                continue
            pcm_seen.add(ix[2])
            candidates.append(dict(dataset='kespeech', recording_id=uid, speaker_id=speakers[uid], language='zh',
                split='development', official_split='train', official_split_verified=True, phase='phase1',
                style='Dialect', dialect=dialect, collection_role='production_candidate', strategy='provided_segments',
                audio_path=str(root.parent/rel), source_audio_sha256=ix[0], pcm_sha256=ix[2],
                frames=ix[1], duration_seconds=ix[1]/16000, text=text, full_decode_verified=True))
    selected = select_speakers(candidates, hours)
    for row in selected:
        if sha(row['audio_path']) != row['source_audio_sha256']:
            raise ValueError('Selected audio changed after extraction')
    content = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in selected)
    if manifest.exists() and manifest.read_text() != content:
        raise ValueError('Existing intake manifest differs')
    manifest.write_text(content)
    def groups(rows):
        labels = {}
        for label in LABELS:
            subset = [r for r in rows if r['dialect'] == label]
            labels[label] = dict(recordings=len(subset), speakers=len({r['speaker_id'] for r in subset}),
                                 hours=sum(r['duration_seconds'] for r in subset)/3600)
        return labels
    summary = dict(stage='ready', created_at=now(), target_hours=hours, recordings=len(selected),
        speakers=len({r['speaker_id'] for r in selected}), hours=sum(r['duration_seconds'] for r in selected)/3600,
        eligible_hours=sum(r['duration_seconds'] for r in candidates)/3600, eligible_by_dialect=groups(candidates),
        selected_by_dialect=groups(selected), manifest_sha256=sha(manifest), protected=protected,
        split_records={k: len(v) for k, v in split_ids.items()}, duplicates_excluded=dict(duplicates),
        forbidden_speakers=len(forbidden_speakers), train_dev_test_speaker_overlap=0,
        policy='Official ASR train, Phase1, human Dialect only; fixed hash speaker order and proportional dialect coverage; '
               'retain all eligible unique utterances of selected speakers; no ASR score filtering; never count as quality accepted',
        benchmark=False, automatic_quality_acceptance=False)
    save(summary_path, summary)
    return summary
