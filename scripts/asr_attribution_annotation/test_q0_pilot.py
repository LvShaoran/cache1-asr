"""Regression checks for input reuse and metric denominators; no model inference."""
import json
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import q0_pilot as scoring
import analyze_q0_pilot as analysis

OLD = scoring.ROOT / 'q0_annotation_pilot/runs/e19a7fd4a6ed76958de5'


class PilotTests(unittest.TestCase):
    def test_draft_scores_exported_but_excluded_from_gold(self):
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp') as temp:
            out = Path(temp)
            for name in ('scores.jsonl', 'annotations.input.json', 'protocol.json'):
                (out / name).write_bytes((OLD / name).read_bytes())
            manifest = scoring.read(OLD / 'manifest.json')
            manifest[0]['gold']['status'] = 'draft'
            scoring.write(out / 'manifest.json', manifest)
            with contextlib.redirect_stdout(io.StringIO()):
                analysis.main(out)
            metrics = scoring.read(out / 'metrics.json')
            self.assertEqual(metrics['count'], 59)
            self.assertEqual(metrics['scored_count'], 60)
            self.assertEqual(metrics['draft_indices_excluded'], [1])
            self.assertEqual(metrics['reference_context']['correct_lower_count'], 12)
            self.assertEqual(metrics['gold_counts']['BOTH_COMPATIBLE'], 25)
            self.assertEqual(len(scoring.read(out / 'per_case.pretty.json')), 60)

    def test_missing_window_and_abstention_denominators(self):
        rows = [dict(speaker_id='a', gold='REFERENCE_ONLY', human_homophone_tag=False,
            audibility='CLEAR', confidence='HIGH', second_review='NO', full_delta=.2,
            full_signed_correct_margin=.2, window_delta=None, window_signed_correct_margin=None),
            dict(speaker_id='b', gold='HYPOTHESIS_ONLY', human_homophone_tag=False,
            audibility='CLEAR', confidence='HIGH', second_review='NO', full_delta=.1,
            full_signed_correct_margin=-.1, window_delta=-.1, window_signed_correct_margin=.1),
            dict(speaker_id='c', gold='BOTH_COMPATIBLE', human_homophone_tag=True,
            audibility='CLEAR', confidence='HIGH', second_review='NO', full_delta=.02,
            full_signed_correct_margin=None, window_delta=.02, window_signed_correct_margin=None)]
        result = analysis.summarize(rows, 'full', [0, .03, .15])
        self.assertEqual(result['single_side_count'], 2)
        self.assertEqual(result['correct_lower_count'], 1)
        sweep = result['margin_sweep_exploratory_not_calibrated']
        self.assertEqual(sweep[0]['homophone_forced_choice'], 1)
        self.assertEqual(sweep[1]['homophone_forced_choice'], 0)
        self.assertEqual(sweep[2]['single_coverage'], .5)
        self.assertEqual(sweep[2]['single_conditional_accuracy'], 1)
        self.assertEqual(analysis.summarize(rows, 'window', [0])['single_side_count'], 1)

    def test_exact_reuse_and_changed_text_rejection(self):
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp') as temp:
            out = Path(temp)
            scoring.write(out / 'protocol.json', scoring.read(OLD / 'protocol.json'))
            manifest = scoring.read(OLD / 'manifest.json')[:1]
            # Gold does not enter the acoustic measurement identity.
            manifest[0]['gold']['status'] = 'draft'
            scoring.write(out / 'manifest.json', manifest)
            scoring.reuse_scores(out, OLD)
            self.assertEqual(scoring.read(out / 'reuse.json')['count'], 1)
            manifest[0]['controlled_pairs']['reference_context']['reference'] += '变更'
            scoring.write(out / 'manifest.json', manifest)
            with self.assertRaises(AssertionError):
                scoring.reuse_scores(out, OLD)


if __name__ == '__main__':
    unittest.main()
