"""Small split archives exercise integrity, recovery, and train/test isolation."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
import wave

import kespeech_auto_intake as k


def wav(value):
    b = io.BytesIO()
    with wave.open(b, 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(value.to_bytes(2, 'little')*16000)
    return b.getvalue()


def fixture(folder, phase_names=False, extra=None, overlap=False, accent=False):
    files = {}
    rows = [('1_a', '1', 'train', 'Dialect', 'Beijing'),
            ('1_b', '1', 'train', 'Dialect', 'Beijing'),
            ('2_a', '2', 'train', 'Dialect', 'Southwestern'),
            ('3_a', '3', 'train', 'Accent' if accent else 'Mandarin', 'Mandarin'),
            ('4_a', '1' if overlap else '4', 'dev', 'Dialect', 'Beijing'),
            ('5_a', '5', 'test', 'Dialect', 'Beijing')]
    tables = {x: [] for x in ['phase1.text', 'phase1.wav.scp', 'phase1.utt2style', 'phase1.utt2subdialect', 'utt2spk']}
    tasks = {s: {'text': [], 'wav.scp': [], 'utt2spk': []} for s in ['train', 'dev', 'test']}
    for i, (uid, spk, split, style, label) in enumerate(rows):
        path = f'Audio/{spk}/phase1/{uid}.wav'
        files['KeSpeech/'+path] = wav(i+1)
        values = {'phase1.text': '原始参考文本', 'phase1.wav.scp': '/old/root/KeSpeech/'+path,
                  'phase1.utt2style': style, 'phase1.utt2subdialect': label, 'utt2spk': spk}
        for key, value in values.items():
            tables[key].append(uid+' '+value+'\n')
        for key in tasks[split]:
            tasks[split][key].append(uid+' '+values['utt2spk' if key == 'utt2spk' else 'phase1.'+key]+'\n')
    for name, lines in tables.items():
        files['KeSpeech/Metadata/'+name] = ''.join(lines).encode()
    for split, tables in tasks.items():
        for name, lines in tables.items():
            files[f'KeSpeech/Tasks/ASR/{split}'+('_phase1' if phase_names else '')+'/'+name] = ''.join(lines).encode()
    if extra:
        files.update(extra)
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w') as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    payload = gzip.compress(stream.getvalue())
    cuts = [0, len(payload)//3, 2*len(payload)//3, len(payload)]
    expected = {}
    for i, suffix in enumerate(['aa', 'ab', 'ac']):
        name = 'KeSpeech.tar.gz.'+suffix
        data = payload[cuts[i]:cuts[i+1]]
        (folder/name).write_bytes(data)
        expected[name] = len(data)
    return expected


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir='/data/lsr/tmp', prefix='kespeech-intake-test-')
        self.root = Path(self.tmp.name)
        self.data = self.root/'data'
        self.out = self.root/'out'
        self.data.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def extract(self, **kw):
        return k.extract(self.data, self.out, self.expected, minimum=0, **kw)

    def test_full_stream_selection_and_restart(self):
        self.expected = fixture(self.data)
        receipt = self.extract()
        self.assertEqual(receipt['audio_files'], 6)
        self.assertAlmostEqual(receipt['total_audio_hours'], 6/3600)
        self.assertTrue(receipt['gzip_crc_verified'])
        self.assertFalse(receipt['upstream_md5_verified'])
        selection = k.prepare_manifest(receipt, self.out, hours=2.5/3600)
        self.assertEqual(selection['recordings'], 3)
        rows = [json.loads(x) for x in (self.out/'manifest.jsonl').read_text().splitlines()]
        self.assertEqual({r['speaker_id'] for r in rows}, {'1', '2'})
        self.assertEqual({r['dialect'] for r in rows}, {'Beijing', 'Southwestern'})
        self.assertEqual(receipt, self.extract())
        self.assertEqual(selection, k.prepare_manifest(receipt, self.out, hours=2.5/3600))

    def test_phase_partition_directories(self):
        self.expected = fixture(self.data, phase_names=True)
        receipt = self.extract()
        self.assertEqual(k.prepare_manifest(receipt, self.out, hours=2/3600)['recordings'], 3)

    def test_official_accent_style_is_excluded(self):
        self.expected = fixture(self.data, accent=True)
        selection = k.prepare_manifest(self.extract(), self.out, hours=2/3600)
        self.assertEqual(selection['recordings'], 3)
        self.assertNotIn('3_a', (self.out/'manifest.jsonl').read_text())

    def test_large_trials_stream_to_disk_and_validate_restart(self):
        big = self.root/'large_trials'
        size = 513*1024**2
        with big.open('wb') as f:
            f.seek(size-1)
            f.write(b'Z')
        archive_path = self.data/'KeSpeech.tar.gz.aa'
        with tarfile.open(archive_path, mode='w:gz') as archive:
            for name, content in [('KeSpeech/Audio/1/phase1/1.wav', wav(1)),
                                  ('KeSpeech/Metadata/phase1.text', b'1 text')]:
                member = tarfile.TarInfo(name)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
            member = tarfile.TarInfo('KeSpeech/Tasks/SpeakerVeri/eval_combined/trials')
            member.size = size
            with big.open('rb') as f:
                archive.addfile(member, f)
        self.expected = {archive_path.name: archive_path.stat().st_size}
        receipt = self.extract()
        target = self.data/'auto_extracted/KeSpeech/Tasks/SpeakerVeri/eval_combined/trials'
        self.assertEqual(target.stat().st_size, size)
        self.assertEqual(k.sha(target), k.sha(big))
        self.assertTrue(receipt['gzip_crc_verified'])
        # Restart validates the existing large member using bounded read sizes.
        class BoundedReader:
            def __init__(self, stream): self.stream = stream
            def read(self, n=-1):
                if not 0 <= n <= 8*1024**2:
                    raise AssertionError('Unbounded read')
                return self.stream.read(n)
        with big.open('rb') as f:
            self.assertEqual(k.stream_metadata(BoundedReader(f), target, size, minimum=0), k.sha(big))
        self.assertEqual(self.extract(), receipt)

    def test_incomplete_and_growing_upload(self):
        self.expected = fixture(self.data)
        snapshot = k.snapshot(self.data, self.expected)
        previous = dict(volumes=snapshot, observed_at_epoch=100)
        self.assertFalse(k.stable_upload(snapshot, previous, 1899))
        self.assertTrue(k.stable_upload(snapshot, previous, 1900))
        (self.data/'KeSpeech.tar.gz.ac').write_bytes(b'x')
        changed = k.snapshot(self.data, self.expected)
        self.assertFalse(k.stable_upload(changed, previous, 2000))
        with self.assertRaisesRegex(ValueError, 'not complete'):
            self.extract()

    def test_crc_failure_never_publishes_receipt(self):
        self.expected = fixture(self.data)
        path = self.data/'KeSpeech.tar.gz.ac'
        b = bytearray(path.read_bytes())
        b[-8] ^= 1
        path.write_bytes(b)
        with self.assertRaises((gzip.BadGzipFile, EOFError)):
            self.extract()
        self.assertFalse((self.out/'extraction_receipt.json').exists())

    def test_unsafe_member(self):
        self.expected = fixture(self.data, extra={'KeSpeech/../escaped.txt': b'bad'})
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            self.extract()
        self.assertFalse((self.out/'extraction_receipt.json').exists())

    def test_md5_and_conflicting_file(self):
        self.expected = fixture(self.data)
        md5 = ''.join(hashlib.md5((self.data/n).read_bytes()).hexdigest()+'  '+n+'\n' for n in self.expected)
        (self.data/'KeSpeech.splits.md5.txt').write_text(md5)
        self.assertTrue(self.extract()['upstream_md5_verified'])
        target = self.data/'auto_extracted/KeSpeech/Metadata/utt2spk'
        target.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'metadata changed'):
            self.extract()

    def test_incorrect_md5(self):
        self.expected = fixture(self.data)
        (self.data/'KeSpeech.splits.md5.txt').write_text(''.join('0'*32+'  '+n+'\n' for n in self.expected))
        with self.assertRaisesRegex(ValueError, 'MD5 mismatch'):
            self.extract()
        self.assertFalse((self.out/'extraction_receipt.json').exists())

    def test_split_speaker_overlap_rejected(self):
        self.expected = fixture(self.data, overlap=True)
        receipt = self.extract()
        with self.assertRaisesRegex(ValueError, 'speaker overlap'):
            k.prepare_manifest(receipt, self.out, hours=1/3600)

    def test_reserved_mirror_speaker_excluded(self):
        self.expected = fixture(self.data)
        receipt = self.extract()
        mirror = self.root/'mirror.jsonl'
        mirror.write_text(json.dumps(dict(sample_id='1_reserved', speaker_id='1', audio_sha256='unknown'))+'\n')
        selection = k.prepare_manifest(receipt, self.out, hours=.5/3600, mirror=mirror)
        self.assertEqual(selection['recordings'], 1)
        row = json.loads((self.out/'manifest.jsonl').read_text())
        self.assertEqual(row['speaker_id'], '2')

    def test_truncated_pcm(self):
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            k.inspect_pcm(wav(1)[:-10])

    def test_only_known_current_transport_errors_retry(self):
        for name in ['SED service', 'SED label service', 'Alignment service']:
            self.assertTrue(k.retryable_transport('Traceback\nRuntimeError: '+name+' connection error or timeout'))
        self.assertTrue(k.retryable_transport('RuntimeError: ASR input 0 failed due to a connection error or timeout'))
        self.assertFalse(k.retryable_transport('RuntimeError: SED service failed (HTTP 401)'))
        self.assertFalse(k.retryable_transport('RuntimeError: SED service connection error or timeout\nAssertionError: different input'))

    def test_archive_change_during_extraction(self):
        self.expected = fixture(self.data)
        changed = []
        def progress(**kw):
            if not changed:
                p = self.data/'KeSpeech.tar.gz.aa'
                stat = p.stat()
                os.utime(p, ns=(stat.st_atime_ns, stat.st_mtime_ns+1000000000))
                changed.append(True)
        with self.assertRaisesRegex(ValueError, 'Volumes changed'):
            self.extract(progress=progress)
        self.assertFalse((self.out/'extraction_receipt.json').exists())


if __name__ == '__main__':
    unittest.main()
