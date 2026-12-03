import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
from run_local_senior_libri import senior_eligible, validate_audio, tokens, accumulate


class LocalEvaluationTests(unittest.TestCase):
    def test_scope_depends_on_source_not_error_rate(self):
        self.assertTrue(senior_eligible(dict(pool='development_candidate',sample_type='plain',source_cer=9)))
        self.assertFalse(senior_eligible(dict(pool='manual_holdout_candidate',sample_type='plain',source_cer=0)))
        self.assertFalse(senior_eligible(dict(pool='development_candidate',sample_type='marked',source_cer=0)))

    def test_baseline_must_have_identical_pcm(self):
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp') as tmp:
            p=Path(tmp);pcm=np.arange(1600,dtype='int16')
            sf.write(p/'source.wav',pcm,16000,subtype='PCM_16')
            sf.write(p/'old.wav',pcm,16000,subtype='PCM_16')
            row=dict(audio_path=str(p/'source.wav'),legacy_normalized_audio=str(p/'old.wav'),
                recording_id='example',source_duration_seconds=.1,
                expected_pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest())
            self.assertTrue(validate_audio(row)['audio_verified'])
            sf.write(p/'old.wav',pcm+1,16000,subtype='PCM_16')
            with self.assertRaises(ValueError):validate_audio(row)

    def test_english_words_and_case(self):
        self.assertEqual(tokens('Hello WORLD!', 'en', False, None)['wer'],['hello','world'])

    def test_micro_average_keeps_zero_reference_insertions(self):
        total={}
        accumulate(total,{'selected/basic/wer':dict(errors=3,reference_units=0)})
        accumulate(total,{'selected/basic/wer':dict(errors=1,reference_units=10)})
        self.assertEqual(total['selected/basic/wer']['rate'],.4)


if __name__=='__main__':unittest.main()
