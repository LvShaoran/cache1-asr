import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

import process as adapter


class ChannelAdapterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='duplexconv-test-', dir='/data/lsr/tmp')
        self.root = Path(self.temp.name)
        self.sr = 48000
        # Distinct interleaved values expose averaging, swapped channels and offsets.
        self.pcm = np.column_stack([np.arange(self.sr) % 15000, -(np.arange(self.sr) % 13000)]).astype('int16')
        self.audio = self.root / 'original.wav'
        sf.write(self.audio, self.pcm, self.sr, subtype='PCM_16')
        self.annotation = self.root / 'original.json'
        self.info = dict(nTrack=2, fs=self.sr, asr=[
            [dict(startInMs=0, endInMs=800, labels={'txt': '甲说话'}),
             dict(startInMs=800, endInMs=1000, txt='', labels={'txt': '不应替代空参考'})],
            [dict(startInMs=400, endInMs=1000, labels={'txt': '乙插话'})]])

    def tearDown(self):
        self.temp.cleanup()

    def source(self):
        self.annotation.write_text(json.dumps(self.info, ensure_ascii=False))
        return dict(sample_id='fixture', domain='Edu', audio_path=str(self.audio),
                    annotation_path=str(self.annotation), audio_sha256=adapter.file_hash(self.audio),
                    annotation_sha256=adapter.file_hash(self.annotation), decoded_frames=self.sr)

    def test_channels_overlap_offsets_and_empty_reference(self):
        rows = adapter.adapt_record(self.source(), self.root / 'out')
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]['text'], '')
        self.assertEqual(rows[1]['source_text_field'], 'txt')
        self.assertEqual(rows[2]['source_text_field'], 'labels.txt')
        self.assertEqual((rows[0]['start_seconds'], rows[0]['end_seconds']), (0, .8))
        self.assertEqual((rows[2]['start_seconds'], rows[2]['end_seconds']), (.4, 1))
        for row in rows:
            actual, sr = sf.read(row['audio_path'], dtype='int16', always_2d=True)
            self.assertEqual(sr, self.sr)
            expected = self.pcm[row['source_start_sample']:row['source_end_sample'], row['channel_index']]
            self.assertTrue(np.array_equal(actual[:, 0], expected))
            self.assertEqual(actual.shape[1], 1)
        self.assertEqual(adapter.adapt_record(self.source(), self.root / 'out'), rows)

    def test_missing_text_and_out_of_range_not_silently_changed(self):
        with self.assertRaises(ValueError):
            adapter.source_text({'labels': {}})
        self.info['asr'][0][0]['endInMs'] = 1001
        with self.assertRaisesRegex(ValueError, 'outside WAV'):
            adapter.adapt_record(self.source(), self.root / 'out')

    def test_existing_wrong_channel_pcm_refused(self):
        output = self.root / 'out'
        (output / 'channels').mkdir(parents=True)
        sf.write(output / 'channels/fixture_ch00.wav', self.pcm[:, 1], self.sr, subtype='PCM_16')
        with self.assertRaisesRegex(RuntimeError, 'PCM differs'):
            adapter.adapt_record(self.source(), output)


if __name__ == '__main__':
    unittest.main()
