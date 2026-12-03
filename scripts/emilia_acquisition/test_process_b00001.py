import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import process_b00001 as worker


class ProductionAdapterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='emilia-pipeline-test-', dir='/data/lsr/tmp')
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_batch_coverage(self):
        rows = list(range(31507))
        batches = list(worker.batches(rows))
        self.assertEqual(len(batches[0]), 20)
        self.assertEqual(len(batches[1]), 250)
        self.assertEqual([v for b in batches for v in b], rows)

    def test_strict_decode_good_corrupt_and_hash_mismatch(self):
        path = self.root / 'test.wav'
        with wave.open(str(path), 'wb') as f:
            f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            f.writeframes(b'\0\0' * 16000)
        row = dict(recording_id='clip', audio_path=str(path), source_audio_sha256=worker.file_hash(path), source_duration_seconds=1)
        self.assertEqual(worker.preflight(row)['status'], 'passed')
        path.write_bytes(b'bad encoded audio')
        with self.assertRaisesRegex(RuntimeError, 'hash mismatch'):
            worker.preflight(row)
        row['source_audio_sha256'] = worker.file_hash(path)
        self.assertEqual(worker.preflight(row)['status'], 'decode_error')

    def test_freeze_refuses_changed_protocol(self):
        path = self.root / 'frozen.json'
        worker.freeze(path, {'a': 1})
        worker.freeze(path, {'a': 1})
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            worker.freeze(path, {'a': 2})
        self.assertEqual(json.loads(path.read_text()), {'a': 1})

    def test_micro_aggregate_and_failure_coverage(self):
        completed = []
        for index, denominator in enumerate((2, 100)):
            directory = self.root / str(index)
            directory.mkdir()
            (directory / 'transcripts.jsonl').write_text(json.dumps(dict(recording_id=str(index))) + '\n')
            counts = dict(errors=1, reference_units=denominator, substitutions=1, deletions=0, insertions=0, rate=1/denominator)
            metrics = {f'{v}/{rule}/{m}': counts for v in ('default', 'selected') for rule in ('basic', 'normalized') for m in ('cer', 'wer')}
            summary = dict(recordings=1, retry_count=index, still_flagged=0,
                           asr_alignment_status={'valid': 1}, reference_alignment_status={'valid': 1},
                           groups={'emilia_b00001/zh/provided_segments/development': {'metrics': metrics}})
            completed.append((directory, summary, dict(hours=.5)))
        checks = {'a': {'status': 'passed'}, 'b': {'status': 'passed'},
                  'c': {'status': 'decode_error', 'source_duration_seconds': 3600}}
        plan = dict(count=3, hours=2, reference_kind='automatic')
        with patch.object(worker, 'OUT', self.root):
            result = worker.aggregate(plan, checks, completed, 'complete_with_decode_failures')
        self.assertEqual(result['metrics']['selected/normalized/cer']['rate'], 2/102)
        self.assertEqual(result['processed_clips'], 2)
        self.assertEqual(result['decode_rejected'], 1)
        self.assertEqual(result['pending_clips'], 0)
        self.assertEqual(result['qualified_hours_added'], 0)
        self.assertEqual(len((self.root / 'transcripts.jsonl').read_text().splitlines()), 2)
        with patch.object(worker, 'OUT', self.root):
            with self.assertRaisesRegex(RuntimeError, 'accounted for'):
                worker.aggregate(dict(plan, count=4), checks, completed, 'complete')


if __name__ == '__main__':
    unittest.main()
