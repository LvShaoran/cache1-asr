"""Offline regression checks for whole-dialogue comparison and uncertain references."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import run_dialogue_pause as run
from dataflow.example.CoreSpeech.delivery.pipeline import SpeechDeliveryPipeline as SpeechBenchmarkPipeline
from dataflow.utils.speech.benchmark import file_hash


class ASR:
    model_name = 'synthetic'
    language = 'zh'
    api_url = 'http://unused.invalid'
    repetition_penalty = None

    def __init__(self):
        self.output = iter(['甲', '乙', '幻觉'])

    def generate_from_input(self, user_inputs, system_prompt=''):
        return [next(self.output)]


class Aligner:
    def align(self, audio_paths, texts, languages):
        return [[dict(text=t, start_seconds=0, end_seconds=.05)] for t in texts]


class DialogueTests(unittest.TestCase):
    def test_lexical_keeps_parenthetical_words(self):
        self.assertEqual(run.lexical('[*]花色。（嗯嗯）[+][LAUGHTER]'), '花色。（嗯嗯）')

    def test_whole_blocks_keep_unknown_region_insertions_and_skipped_provenance(self):
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp') as tmp, patch.object(run, 'OUT', Path(tmp)):
            root = Path(tmp)
            audio = root / 'audio.wav'
            # Distinct PCM prevents the legitimate audio cache from merging mock calls.
            pcm = np.random.default_rng(7).integers(-5000, 5000, 52 * 16000, dtype='int16')
            sf.write(audio, pcm, 16000, subtype='PCM_16')
            refs = [dict(id='a', start_seconds=0, end_seconds=28, text='甲乙',
                         speaker_id='A', legacy_transcript='甲乙', legacy_status='returned', reference_uncertain=False),
                    dict(id='b', start_seconds=51, end_seconds=52, text='',
                         speaker_id='B', legacy_transcript=None, legacy_status='skipped_event_no_asr', reference_uncertain=True)]
            source = dict(recording_id='one', dataset='seniortalk', language='zh', split='development',
                          strategy='mixed_meeting_pauses', audio_path=str(audio), frames=52 * 16000,
                          source_audio_sha256=file_hash(audio), references=refs)
            path = root / 'input.jsonl'
            path.write_text(json.dumps(source) + '\n')
            job = dict(id='one', dataset='seniortalk', recording_id='one', input=str(path))
            dest = root / 'recordings/one'
            SpeechBenchmarkPipeline(ASR(), Aligner(), str(path), str(dest), 'fake1', 'fake2',
                                    enable_retry=False, vad_backend='rms', enable_sed=False).forward()
            result = run.verify(job)
            self.assertEqual(result['references'], 2)
            self.assertEqual(result['segments'], 3)
            self.assertEqual(result['metrics']['legacy/normalized/cer']['errors'], 0)
            self.assertEqual(result['metrics']['selected/normalized/cer']['errors'], 2)
            self.assertEqual(result['metrics']['selected/normalized/cer']['reference_units'], 2)
            self.assertEqual(result['groups']['uncertain_reference']['selected/normalized/cer']['reference_units'], 0)
            self.assertEqual(result['groups']['uncertain_reference']['selected/normalized/cer']['errors'], 2)
            self.assertEqual(result['reference_statuses']['skipped_event_no_asr'], 1)


if __name__ == '__main__':
    unittest.main()
