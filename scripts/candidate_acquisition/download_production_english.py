"""Download-only English production sources; never import or start model services."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import zipfile

ROOT = Path('/data/lsr/dataflow')
OUT = ROOT / 'evidence/capacity/production_1000h/english_acquisition'
LOCK = threading.Lock()
STATE = {}


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def update(task=None, **fields):
    with LOCK:
        if task:
            STATE.setdefault('tasks', {}).setdefault(task, {}).update(fields, updated_at=now())
        else:
            STATE.update(fields)
        STATE.update(updated_at=now(), pid=os.getpid(), download_only=True,
                     automatic_pipeline_start=False)
        save(OUT / 'status.json', STATE)


def validate_plan():
    plan = json.loads((OUT / 'plan.json').read_text())
    assert plan['download_only'] and not plan['automatic_pipeline_start']
    for path, expected in plan['protected'].items():
        assert digest(path) == expected, 'Protected source changed: ' + path
    ex = json.loads(Path(plan['exclusions_path']).read_text())
    blocked = set(ex['ami_excluded_sessions'])
    blocked_speakers = set(ex['ami_excluded_speakers'])
    train = set((ROOT / 'data_registry/ami/candidates/upstream/split_train.orig').read_text().split())
    seen = set()
    for m in plan['ami']['selected']:
        sid = m['meeting_id']
        assert sid in train and sid not in blocked and sid not in seen
        assert not set(m['speaker_ids']) & blocked_speakers
        assert m['audio_files']
        seen.add(sid)
    assert len(ex['benchmark_recording_ids']) == 5559
    return plan, ex


def verify_archive(spec, task):
    p = Path(spec['path'])
    assert p.stat().st_size == spec['bytes'], 'Archive size mismatch: ' + p.name
    update(task, stage='verifying_archive', file=p.name, bytes=p.stat().st_size)
    actual = digest(p)
    assert actual == spec['sha256'], 'Archive SHA256 mismatch: ' + p.name
    md5 = digest(p, 'md5') if spec.get('md5') else None
    if spec.get('md5'):
        assert md5 == spec['md5'], 'Archive upstream MD5 mismatch'
    save(OUT / 'libri' / (p.name + '.verification.json'),
         dict(path=str(p), bytes=p.stat().st_size, sha256=actual, official_md5=md5,
              verified_at=now(), scope='Archive integrity; utterance extraction pending'))


def download_archive(spec):
    task = 'librispeech'
    p = Path(spec['path'])
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        verify_archive(spec, task)
        return
    part = p.with_suffix(p.suffix + '.part')
    log = OUT / 'libri' / 'curl.stderr.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(24):
        size = part.stat().st_size if part.exists() else 0
        assert size <= spec['bytes'], 'Partial exceeds pinned archive size'
        if size == spec['bytes']:
            break
        url = spec['urls'][attempt % len(spec['urls'])]
        update(task, stage='downloading_archive', file=p.name, received_bytes=size,
               total_bytes=spec['bytes'], attempt=attempt+1)
        command = ['/usr/bin/curl', '-fLsS', '--connect-timeout', '25', '--max-time', '300',
                   '--limit-rate', '8M', '--continue-at', '-', '--output', str(part), url]
        with log.open('ab') as err:
            child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=err)
            try:
                while child.poll() is None:
                    update(task, received_bytes=part.stat().st_size if part.exists() else 0)
                    time.sleep(5)
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=10)
        update(task, last_curl_exit=child.returncode,
               received_bytes=part.stat().st_size if part.exists() else 0)
        if part.exists() and part.stat().st_size == spec['bytes']:
            break
        time.sleep(min(30, 2 + attempt * 2))
    else:
        raise RuntimeError('Archive transfer exceeded bounded attempts; partial preserved')
    assert part.exists() and part.stat().st_size == spec['bytes']
    # Verify the partial before publishing the final archive name.
    update(task, stage='verifying_downloaded_archive', received_bytes=part.stat().st_size)
    assert digest(part) == spec['sha256'], 'Downloaded archive SHA256 mismatch; partial retained'
    assert digest(part, 'md5') == spec['md5'], 'Downloaded archive MD5 mismatch; partial retained'
    part.replace(p)
    save(OUT / 'libri' / (p.name + '.verification.json'),
         dict(path=str(p), bytes=p.stat().st_size, sha256=spec['sha256'], official_md5=spec['md5'],
              verified_at=now(), scope='Archive integrity; utterance extraction pending'))


def acquire_libri(plan, ex):
    spec = plan['librispeech']
    verify_archive(spec['reuse_archive'], 'librispeech')
    download_archive(spec['download_archive'])
    update('librispeech', stage='archives_verified_selection_pending',
           archives=[spec['reuse_archive']['path'], spec['download_archive']['path']],
           selected_target_hours=plan['targets_hours']['librispeech_selected_total'],
           note='Reuse train-clean-100 first; exclude frozen IDs/speakers/books; extraction not yet run.')
    return {'stage': 'archives_verified_selection_pending', 'pipeline_run': False}


def verify_track(track, blocked_hashes):
    import soundfile as sf
    p = Path(track['path'])
    h = digest(p)
    assert h not in blocked_hashes, 'Audio duplicates benchmark: ' + track['id']
    pcm = hashlib.sha256()
    frames = 0
    with sf.SoundFile(p) as f:
        assert f.samplerate == 16000 and f.channels == 1
        expected = f.frames
        for block in f.blocks(blocksize=65536, dtype='int16', always_2d=True):
            frames += len(block)
            pcm.update(block.astype('<i2', copy=False).tobytes())
    assert frames == expected and frames > 0
    return dict(track, frames=frames, sample_rate=16000, channels=1,
                duration_seconds=frames/16000, audio_sha256=h,
                decoded_pcm16le_sha256=pcm.hexdigest(), full_decode_passed=True,
                upstream_hash_available=False, verified_at=now())


def acquire_ami(plan, ex):
    from range_audio import download, TransientDownloadError
    tracks_dir = OUT / 'ami' / 'tracks'
    tracks_dir.mkdir(parents=True, exist_ok=True)
    blocked_hashes = set(ex['benchmark_audio_hashes'])
    total_tracks = sum(len(m['audio_files']) for m in plan['ami']['selected'])
    completed = []
    count = 0
    seen_hashes = set()
    with zipfile.ZipFile(plan['ami']['annotation_archive']) as z:
        for meeting in plan['ami']['selected']:
            annotations = []
            for member in meeting['annotation_members']:
                assert '..' not in Path(member).parts and not Path(member).is_absolute()
                p = OUT / 'ami' / 'upstream' / member
                p.parent.mkdir(parents=True, exist_ok=True)
                data = z.read(member)
                if p.exists():
                    assert p.read_bytes() == data
                else:
                    p.write_bytes(data)
                annotations.append(dict(path=str(p), sha256=hashlib.sha256(data).hexdigest()))
            tracks = []
            for t in meeting['audio_files']:
                update('ami', stage='downloading_and_validating', current_meeting=meeting['meeting_id'],
                       current_track=t['id'], completed_tracks=count, total_tracks=total_tracks,
                       completed_meetings=len(completed), total_meetings=len(plan['ami']['selected']))
                receipt = tracks_dir / (t['id'] + '.json')
                if receipt.exists():
                    v = json.loads(receipt.read_text())
                    assert v['path'] == t['path'] and digest(t['path']) == v['audio_sha256']
                    assert v['full_decode_passed'] and v['audio_sha256'] not in blocked_hashes
                else:
                    for attempt in range(3):
                        try:
                            download(t['url'], t['path'])
                            break
                        except TransientDownloadError:
                            if attempt == 2:
                                raise
                            time.sleep(15)
                    v = verify_track(t, blocked_hashes)
                    save(receipt, v)
                assert v['audio_sha256'] not in seen_hashes, 'Duplicate selected AMI track'
                seen_hashes.add(v['audio_sha256'])
                tracks.append(v)
                count += 1
            row = dict(meeting, audio_files=tracks, annotations=annotations,
                       duration_seconds=max(t['duration_seconds'] for t in tracks),
                       summed_track_seconds=sum(t['duration_seconds'] for t in tracks),
                       dataset='ami', language='en', scene='meeting', collection_role='production_candidate',
                       asr_status='not_run', pipeline_status='pending_resource_availability',
                       full_decode_passed=True, counting='Meeting shared timeline once')
            save(OUT / 'ami' / 'meetings' / (meeting['meeting_id'] + '.json'), row)
            completed.append(row)
            manifest = OUT / 'ami' / 'manifest.jsonl'
            tmp = manifest.with_suffix('.jsonl.tmp')
            tmp.write_text(''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in completed))
            tmp.replace(manifest)
            update('ami', completed_tracks=count, completed_meetings=len(completed),
                   verified_meeting_hours=sum(x['duration_seconds'] for x in completed)/3600)
    result = dict(stage='audio_and_annotations_verified', meetings=len(completed), tracks=count,
                  meeting_timeline_hours=sum(x['duration_seconds'] for x in completed)/3600,
                  track_hours=sum(x['summed_track_seconds'] for x in completed)/3600,
                  benchmark_session_overlap=0, reserved_speaker_overlap=0, pipeline_run=False)
    save(OUT / 'ami' / 'verification.json', result)
    update('ami', **result)
    return result


def main(check=False):
    plan, ex = validate_plan()
    if check:
        print(json.dumps(dict(status='plan_checked', selected_ami_meetings=len(plan['ami']['selected']),
                              protected_sources=len(plan['protected']), models_loaded=False)))
        return
    with (OUT / 'worker.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        update(stage='running', started_at=now(), worker_sha256=digest(__file__))
        errors = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {pool.submit(fn, plan, ex): name for name, fn in
                    [('librispeech', acquire_libri), ('ami', acquire_ami)]}
            for future in as_completed(jobs):
                name = jobs[future]
                try:
                    future.result()
                except Exception as error:
                    errors[name] = dict(type=type(error).__name__, message=str(error)[:500])
                    update(name, stage='failed', error=errors[name])
        update(stage='download_failed' if errors else 'downloads_complete_selection_pending',
               finished_at=now(), errors=errors,
               remaining='LibriSpeech safe utterance extraction; pipeline stays paused')
        if errors:
            raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    main(args.check)
