"""Offline integrity/stop/resume checks; all fixtures remain in the workspace."""
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import numpy as np
import soundfile as sf
from worker import Worker, decode_audio, valid_range


def audio(seconds, channels=1, frequency=440):
    sr = 16000
    wave = (.2 * np.sin(2 * np.pi * frequency * np.arange(int(seconds * sr)) / sr)).astype('float32')
    if channels > 1:
        wave = np.column_stack([wave] * channels)
    out = io.BytesIO()
    sf.write(out, wave, sr, format='WAV', subtype='PCM_16')
    return out.getvalue()


def metadata(sample_id, language='zh'):
    return dict(id=sample_id, wav=sample_id + '.mp3', language=language,
                duration=9999, text='测试原文', speaker='speaker')


def add(tar, name, blob):
    info = tarfile.TarInfo(name)
    info.size = len(blob)
    tar.addfile(info, io.BytesIO(blob))


class IntegrityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='emilia-test-', dir='/data/lsr/tmp')
        self.out = Path(self.tmp.name)
        self.plan = dict(data_dir=str(self.out / 'data'), target_seconds=3,
                         repo='fixture', revision='fixture', source_shards=[])
        (self.out / 'plan.json').write_text(json.dumps(self.plan))
        self.worker = Worker(self.out, update_docs=False)

    def tearDown(self):
        self.worker.db.close()
        self.tmp.cleanup()

    def test_stereo_duration_and_pcm_hash(self):
        mono = decode_audio(audio(1.25))
        stereo = decode_audio(audio(1.25, channels=2))
        self.assertEqual(stereo['duration_seconds'], 1.25)
        self.assertEqual(stereo['frames'], 20000)
        self.assertNotEqual(mono['pcm_sha256'], stereo['pcm_sha256'])

    def test_dedup_corruption_resume_and_whole_final_clip(self):
        blob = audio(1.25)
        row = dict(path='fixture.tar')
        # Model an interrupted run after the first selected clip was committed.
        self.worker.accept('fixture.tar', 'ZH_A.mp3', metadata('ZH_A'), blob)
        self.worker.db.commit()
        self.worker.db.close()
        self.worker = Worker(self.out, update_docs=False)
        archive = self.out / 'fixture.tar'
        entries = [('ZH_A', blob, 'zh'), ('ZH_B', blob, 'zh'),
                   ('nested/ZH_A', audio(.5, frequency=220), 'zh'),
                   ('ZH_C', b'not audio', 'zh'), ('ZH_D', audio(.5), 'en'),
                   ('ZH_E', audio(2, frequency=330), 'zh'), ('ZH_F', audio(10), 'zh')]
        with tarfile.open(archive, 'w') as tar:
            for name, content, lang in entries:
                add(tar, name + '.json', json.dumps(metadata(Path(name).name, lang)).encode())
                add(tar, name + '.mp3', content)
        self.worker.process(archive, row)
        self.assertEqual(self.worker.count, 2)
        self.assertEqual(self.worker.seconds, 3.25)
        counts = dict(self.worker.db.execute('SELECT result,COUNT(*) FROM members GROUP BY result'))
        self.assertEqual(counts, dict(selected=2, duplicate_pcm=1, duplicate_id=1, rejected=2))
        payloads = [json.loads(line) for line in (self.out / 'manifest.jsonl').read_text().splitlines()]
        self.assertEqual([p['sample_id'] for p in payloads], ['ZH_A', 'ZH_E'])
        self.assertTrue(all(p['metadata_duration_flag'] for p in payloads))
        self.assertEqual(sum(p['frames']/p['sample_rate'] for p in payloads), 3.25)
        self.assertTrue(all(Path(p['audio_path']).is_file() for p in payloads))
        self.worker.db.close()
        self.worker = Worker(self.out, update_docs=False)
        self.worker.process(archive, row)
        self.assertEqual(self.worker.count, 2)
        self.assertEqual(self.worker.seconds, 3.25)

    def test_unsafe_member_refused(self):
        archive = self.out / 'unsafe.tar'
        with tarfile.open(archive, 'w') as tar:
            add(tar, '../escaped.mp3', b'data')
        with self.assertRaisesRegex(RuntimeError, 'Unsafe'):
            self.worker.process(archive, dict(path='unsafe.tar'))
        self.assertFalse((self.out.parent / 'escaped.mp3').exists())

    def test_existing_output_cannot_be_silently_overwritten(self):
        path = self.out / 'data/audio/A/ZH_A.mp3'
        path.parent.mkdir()
        path.write_bytes(b'different')
        with self.assertRaisesRegex(RuntimeError, 'bytes differ'):
            self.worker.accept('fixture.tar', 'ZH_A.mp3', metadata('ZH_A'), audio(1))
        self.assertEqual(path.read_bytes(), b'different')
        self.assertEqual(self.worker.count, 0)

    def test_http_range_validation(self):
        valid_range(206, 'bytes 100-199/200', 100, 200)
        valid_range(200, None, 0, 200)
        for status, header, offset in [(200, None, 100), (206, 'bytes 0-99/200', 100),
                                        (206, 'bytes 100-199/201', 100), (403, None, 0)]:
            with self.assertRaises(ValueError):
                valid_range(status, header, offset, 200)


if __name__ == '__main__':
    unittest.main()
