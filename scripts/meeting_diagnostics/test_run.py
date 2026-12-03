import unittest
from run import union, intersect_duration, overlap_intervals, speaker_mapping, add_score, finish, validate_segments
from collections import Counter


class IntervalsTest(unittest.TestCase):
    def test_union_prevents_double_counting(self):
        spans=union([(0,3),(1,2),(3,4),(6,8)])
        self.assertEqual(spans,[[0,4],[6,8]])
        self.assertEqual(intersect_duration(spans,2,7),3)

    def test_overlap_distinct_speakers_and_boundary(self):
        turns=[dict(start=0,end=4,speaker='a'),dict(start=1,end=3,speaker='a'),
               dict(start=2,end=5,speaker='b'),dict(start=5,end=6,speaker='c')]
        self.assertEqual(overlap_intervals(turns),[[2,4]])

    def test_triple_overlap_counted_once(self):
        turns=[dict(start=0,end=4,speaker='a'),dict(start=1,end=5,speaker='b'),
               dict(start=2,end=6,speaker='c')]
        self.assertEqual(overlap_intervals(turns),[[1,5]])

    def test_mapping_does_not_depend_on_labels(self):
        pred=[dict(start=0,end=2,speaker='x'),dict(start=3,end=5,speaker='y')]
        rows=[dict(reference_applicability='lexical',start_sample=0,end_sample=32000,speaker_id='b'),
              dict(reference_applicability='lexical',start_sample=48000,end_sample=80000,speaker_id='a')]
        self.assertEqual(speaker_mapping(pred,rows)['mapping'],{'x':'b','y':'a'})

    def test_micro_score_and_event_only(self):
        g=Counter()
        for errors,chars in [(2,10),(1,2)]:
            add_score(g,{'source_scores':dict(character_errors=errors,reference_characters=chars,word_errors=1,reference_words=2)})
        add_score(g,{'source_scores':None})
        self.assertEqual(finish(g)['cer'],.25)
        self.assertEqual(g['scored_rows'],2)
        self.assertEqual(g['rows'],3)

    def test_invalid_prediction_rejected(self):
        with self.assertRaises(ValueError):
            validate_segments([dict(start=0,end=11,speaker='a')],10)


if __name__=='__main__':
    unittest.main()
