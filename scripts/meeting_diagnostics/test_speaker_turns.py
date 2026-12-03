import unittest
from speaker_turns import *


class SpeakerTurnsTest(unittest.TestCase):
    def test_interruption_does_not_split_a(self):
        ann={'diarization':{'segments':[{'start':0,'end':8,'speaker':'A'},{'start':3,'end':5,'speaker':'B'}]},
             'predicted_overlap_intervals':[[3,5]],'sed_events':[]}
        result=make_segments(np.zeros(10*16000),ann,[[0,8]])
        a=[s for s in result if s['predicted_speaker']=='A']
        self.assertEqual(len(a),1)
        self.assertEqual(a[0]['turn_start_sample'],0)
        self.assertEqual(a[0]['turn_end_sample'],8*16000)

    def test_track_independent_of_other_speakers(self):
        ann={'diarization':{'segments':[{'start':1,'end':10,'speaker':'A'}]},'predicted_overlap_intervals':[],'sed_events':[]}
        wave=np.zeros(12*16000)
        a=make_segments(wave,ann,[])[0]
        ann['diarization']['segments'].append({'start':2,'end':9,'speaker':'B'})
        b=next(s for s in make_segments(wave,ann,[]) if s['predicted_speaker']=='A')
        self.assertEqual((a['start_sample'],a['end_sample']),(b['start_sample'],b['end_sample']))

    def test_short_gap_merge_not_long_gap(self):
        self.assertEqual(merge_gaps([[0,10],[12,15],[20,25]],3),[[0,15],[20,25]])

    def test_components_keep_unmatched_reference_and_prediction(self):
        old=[dict(start_sample=1,end_sample=3,sample_id='a'),dict(start_sample=8,end_sample=9,sample_id='b')]
        new=[dict(start_sample=2,end_sample=4,segment_id='x'),dict(start_sample=5,end_sample=6,segment_id='y')]
        gs=components(old,new)
        self.assertEqual(len(gs),3)
        self.assertEqual(sum(len(g['old']) for g in gs),2)
        self.assertEqual(sum(len(g['new']) for g in gs),2)

    def test_long_turn_bounded_with_no_same_track_duplicate(self):
        ann={'diarization':{'segments':[dict(start=0,end=61,speaker='A')]},'predicted_overlap_intervals':[],'sed_events':[]}
        rs=make_segments(np.zeros(61*16000),ann,[])
        self.assertTrue(all(r['duration_seconds']<=25 for r in rs))
        self.assertTrue(all(a['end_sample']==b['start_sample'] for a,b in zip(rs,rs[1:])))
        self.assertEqual(sum(r['end_sample']-r['start_sample'] for r in rs),61*16000)


if __name__=='__main__':unittest.main()
