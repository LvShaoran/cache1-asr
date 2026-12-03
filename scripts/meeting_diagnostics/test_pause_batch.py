import tempfile
import unittest
from pathlib import Path
from pause_batch import projected_references,evaluate


class BatchTests(unittest.TestCase):
    def test_missing_alignment_marks_only_intersecting_segments(self):
        rows=[dict(sample_id='x',start_sample=8000,end_sample=24000,reference_lexical='你好',reference_alignment=[])]
        parts,uncertain,missing=projected_references([0,16000,32000,48000],rows)
        self.assertEqual(uncertain,[0,1]);self.assertEqual(missing,['x']);self.assertEqual(dict(parts),{})

    def test_scoring_keeps_missing_projection_and_empty_reference_insertions(self):
        old=[dict(sample_id='a',start_sample=0,end_sample=16000,reference_lexical='你好',transcript='你好',other_speaker_overlap_seconds=0)]
        new=[dict(segment_id='b',start_sample=0,end_sample=16000,transcript='你好'),
             dict(segment_id='c',start_sample=16000,end_sample=32000,transcript='啊')]
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp') as tmp:
            blocks,totals=evaluate(old,new,[0,16000,32000],Path(tmp))
        self.assertEqual(totals['all']['baseline']['official']['cer']['errors'],0)
        self.assertEqual(totals['all']['baseline']['pause']['cer']['errors'],1)
        self.assertEqual(totals['all']['baseline']['pause']['cer']['reference_units'],2)


if __name__=='__main__':unittest.main()
