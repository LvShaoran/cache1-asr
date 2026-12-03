"""Boundary and counterfactual checks for local score pooling."""
import copy
import unittest
from compare_character_windows import character_window, frame_bounds, pool, prediction, metric


def fixture():
    case = dict(duration_sec=2, reference='甲，乙丙丁', hypothesis='甲乙丁',
                span=dict(reference_char_range=[2,4], hypothesis_char_range=[1,2], reference_span='乙丙',hypothesis_span='乙'))
    def align(chars, intervals):
        return {'status':'valid','items':[dict(text=c,start_seconds=a,end_seconds=b) for c,(a,b) in zip(chars,intervals)]}
    record = dict(references=[{'reference_alignment':align('甲乙丙丁',[(.1,.2),(.2,.4),(.4,.6),(.6,.8)])}],
                  segments=[{'asr_alignment':align('甲乙丁',[(.1,.2),(.2,.5),(.5,.8)])}])
    return case, record


class CharacterWindowsTest(unittest.TestCase):
    def test_punctuation_and_union(self):
        c,r=fixture(); w=character_window(c,r,1)
        self.assertEqual(w['seconds'],[.1,.8])
        self.assertEqual(w['sides']['reference']['target_normalized_range'],[1,3])
        self.assertEqual(w['sides']['reference']['expanded_text'],'甲，乙丙丁')

    def test_empty_candidate_covers_other_side_speech(self):
        c,r=fixture();c['hypothesis']='甲丁';c['span']['hypothesis_char_range']=[1,1];c['span']['hypothesis_span']=''
        r['segments'][0]['asr_alignment']['items']=[r['segments'][0]['asr_alignment']['items'][i] for i in (0,2)]
        w=character_window(c,r,1)
        self.assertTrue(w['available']);self.assertEqual(w['seconds'],[.1,.8])
        self.assertIn('hypothesis:empty_target_uses_adjacent_characters',w['notes'])

    def test_boundary_and_nested_windows(self):
        c,r=fixture();c['span'].update(reference_char_range=[0,1],reference_span='甲',hypothesis_char_range=[0,1],hypothesis_span='甲')
        a,b=character_window(c,r,1),character_window(c,r,2)
        self.assertEqual(a['sides']['reference']['preceding_char_count'],0)
        self.assertLessEqual(a['seconds'][1],b['seconds'][1])

    def test_invalid_and_multichar_are_not_silently_repaired(self):
        c,r=fixture();r['segments'][0]['asr_alignment']['status']='invalid_alignment'
        self.assertFalse(character_window(c,r,1)['available'])
        c,r=fixture();r['segments'][0]['asr_alignment']['items'][0]['text']='甲甲'
        self.assertEqual(character_window(c,r,1)['reason'],'alignment_not_one_character_per_item')

    def test_bad_time_and_text_are_rejected(self):
        for mode in ('backwards','outside','nan','wrong_text'):
            c,r=fixture();item=r['segments'][0]['asr_alignment']['items'][1]
            if mode=='backwards':item['start_seconds']=.05
            if mode=='outside':item['end_seconds']=3
            if mode=='nan':item['start_seconds']=float('nan')
            if mode=='wrong_text':item['text']='戊'
            self.assertFalse(character_window(c,r,1)['available'])

    def test_zero_duration_not_invented(self):
        c,r=fixture();r['segments'][0]['asr_alignment']['items'][1]['end_seconds']=.2
        w=character_window(c,r,1)
        self.assertTrue(w['available'])
        self.assertIn('hypothesis:contains_zero_duration_aligned_character',w['notes'])

    def test_grid_edges_and_partial_cells(self):
        self.assertEqual(frame_bounds([.24,.56],20),(3,7))
        self.assertEqual(frame_bounds([.241,.561],20),(3,8))
        self.assertEqual(frame_bounds([.24,2],10),(3,10))
        with self.assertRaises(ValueError):frame_bounds([1,2],10)

    def test_same_frames_and_outside_changes_have_no_effect(self):
        pair={'reference':dict(q0_nll_per_frame=[1,2,3,4],target_frames=4,q0_nll_mean=2.5),
              'hypothesis':dict(q0_nll_per_frame=[6,4,5,9],target_frames=4,q0_nll_mean=6)}
        w={'seconds':[.08,.24]};s=pool(pair,w)
        self.assertEqual(s['delta'],2);self.assertEqual(s['frame_range'],[1,3])
        altered=copy.deepcopy(pair)
        for side in altered:altered[side]['q0_nll_per_frame'][0]=10000
        self.assertEqual(pool(altered,w),s)
        self.assertNotEqual(pool(altered)['delta'],s['delta'])

    def test_prediction_threshold_conflict_and_missing(self):
        row=dict(page_index=1,candidate_id='x',text_delta=1,scores={'char1':dict(available=True,reference_context={'delta':-.03})})
        self.assertEqual(prediction(row,'char1',.03,'fusion')['prediction'],'ERROR')
        row['scores']['char1']['reference_context']['delta']=-.031
        self.assertEqual(prediction(row,'char1',.03,'fusion')['prediction'],'EMPTY')
        self.assertEqual(prediction(row,'char1',.03,'q0_only')['prediction'],'CORRECT')
        row['scores']['char1']={'available':False,'reason':'invalid_alignment'}
        self.assertEqual(prediction(row,'char1',.03,'fusion')['prediction'],'NOT_EVALUATED')

    def test_metrics_abstention_unknown_missing_and_correct_positive(self):
        humans={str(i):{'human_integrated':l} for i,l in enumerate(['REFERENCE_ONLY','HYPOTHESIS_ONLY','UNCERTAIN','REFERENCE_ONLY','BOTH_COMPATIBLE'])}
        preds=[dict(candidate_id=str(i),page_index=i,prediction=p,conflict=False) for i,p in enumerate(['EMPTY','CORRECT','ERROR','NOT_EVALUATED','ERROR'])]
        m=metric(preds,humans,'human_integrated')
        self.assertEqual((m['TP'],m['FP'],m['FN'],m['TN'],m['unknown'],m['not_evaluated']),(0,1,1,1,1,1))
        p=metric(preds,humans,'human_integrated','CORRECT')
        self.assertEqual((p['TP'],p['FP'],p['FN'],p['TN']),(1,0,1,1))

    def test_gold_does_not_change_window_or_prediction(self):
        c,r=fixture();w=character_window(c,r,1);c['gold']={'audio_support':'REFERENCE_ONLY'}
        self.assertEqual(character_window(c,r,1),w)


if __name__=='__main__':
    unittest.main()
