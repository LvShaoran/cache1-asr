import copy
import math
import unittest

from evaluate_fusion import (apply_corrections, directions, fuse, metric, predict,
                             selection_key, support)


class FusionTests(unittest.TestCase):
    def test_user_nine_combinations(self):
        rows = [('R','R','ERROR','ERROR'),('R','H','EMPTY','CORRECT'),('R','NONE','ERROR','ERROR'),
                ('H','R','EMPTY','ERROR'),('H','H','CORRECT','CORRECT'),('H','NONE','CORRECT','CORRECT'),
                ('NONE','R','ERROR','ERROR'),('NONE','H','CORRECT','CORRECT'),('NONE','NONE','EMPTY','EMPTY')]
        for t,q,a,b in rows:
            with self.subTest(text=t,q0=q):
                self.assertEqual(fuse(t,q,'equal')[0],a)
                self.assertEqual(fuse(t,q,'q0_first')[0],b)

    def test_only_conflicts_can_differ_at_same_threshold(self):
        for t in ('R','H','NONE'):
            for q in ('R','H','NONE'):
                different=fuse(t,q,'equal')[0]!=fuse(t,q,'q0_first')[0]
                self.assertEqual(different,t!='NONE' and q!='NONE' and t!=q)

    def test_boundary_and_zero(self):
        self.assertEqual(directions(2,.03,2,.03),('R','NONE'))
        self.assertEqual(directions(-2,-.03,2,.03),('H','NONE'))
        self.assertEqual(directions(1,math.nextafter(.03,math.inf),2,.03),('NONE','R'))
        self.assertEqual(directions(-1,math.nextafter(-.03,-math.inf),2,.03),('NONE','H'))
        self.assertEqual(directions(0,0,1,0),('NONE','NONE'))

    def test_invalid_is_not_none(self):
        with self.assertRaises(ValueError): directions(math.nan,.04,2,.03)
        with self.assertRaises(ValueError): directions(2,.04,0,.03)
        with self.assertRaises(ValueError): predict({'status':'INVALID'},'equal',2,.03)

    def test_predictions_do_not_read_human_fields(self):
        m=dict(status='VALID',page_index=1,candidate_id='one',score_reference=3,score_hypothesis=1,q0_reference_nll=1,q0_hypothesis_nll=1.1)
        before=predict(m,'equal',2,.03)
        m.update(human_integrated='HYPOTHESIS_ONLY',human_audio='NEITHER_COMPATIBLE',gold='UNCERTAIN')
        self.assertEqual(before,predict(m,'equal',2,.03))

    def test_mapping(self):
        a={'A':'YES','B':'NO'}
        self.assertEqual(support({'a_side':'reference'},a),'REFERENCE_ONLY')
        self.assertEqual(support({'a_side':'hypothesis'},a),'HYPOTHESIS_ONLY')
        self.assertEqual(support({'a_side':'reference'},{'A':'UNCERTAIN','B':'NO'}),'UNCERTAIN')

    def make_metric(self, pairs):
        preds=[];humans={}
        for i,(p,label) in enumerate(pairs,1):
            preds.append(dict(candidate_id=str(i),page_index=i,prediction=p,conflict=False))
            humans[str(i)]=dict(human_integrated=label)
        return metric(preds,humans)

    def test_empty_keeps_false_negative_and_splits_true_negative(self):
        m=self.make_metric([('ERROR','REFERENCE_ONLY'),('ERROR','BOTH_COMPATIBLE'),
                            ('CORRECT','REFERENCE_ONLY'),('EMPTY','NEITHER_COMPATIBLE'),
                            ('CORRECT','HYPOTHESIS_ONLY'),('EMPTY','BOTH_COMPATIBLE'),
                            ('ERROR','UNCERTAIN'),('EMPTY','UNCERTAIN')])
        self.assertEqual([m[k] for k in ('TP','FP','FN','TN')],[1,1,2,2])
        self.assertEqual(m['labeled'],6)
        self.assertEqual(m['unknown_alarms'],1)
        self.assertEqual(m['pages']['FN_empty'],[4])
        self.assertEqual(m['pages']['TN_empty'],[6])
        self.assertAlmostEqual(m['recall'],1/3)
        self.assertAlmostEqual(m['f1'],.4)

    def test_no_alarm_precision_null_not_perfect(self):
        m=self.make_metric([('EMPTY','REFERENCE_ONLY'),('EMPTY','HYPOTHESIS_ONLY')])
        self.assertIsNone(m['precision'])
        self.assertEqual(m['recall'],0)
        self.assertEqual(m['f1'],0)
        self.assertEqual(m['coverage'],0)
        m=self.make_metric([('ERROR','UNCERTAIN')])
        self.assertIsNone(m['f1'])
        self.assertIsNone(m['accuracy'])

    def test_correction_keeps_original_and_audio(self):
        humans={'one':dict(page_index=37,human_integrated_original='HYPOTHESIS_ONLY',human_integrated='HYPOTHESIS_ONLY',human_audio='REFERENCE_ONLY')}
        corrections={'items':[dict(page_index=37,candidate_id='one',field='human_integrated',original_label='HYPOTHESIS_ONLY',corrected_label='REFERENCE_ONLY')]}
        apply_corrections(humans,corrections)
        self.assertEqual(humans['one']['human_integrated'],'REFERENCE_ONLY')
        self.assertEqual(humans['one']['human_integrated_original'],'HYPOTHESIS_ONLY')
        self.assertEqual(humans['one']['human_audio'],'REFERENCE_ONLY')
        with self.assertRaises(AssertionError): apply_corrections(humans,corrections)

    def test_sensitivity_does_not_change_predictions(self):
        predictions=[dict(candidate_id='one',page_index=31,prediction='ERROR',conflict=False)]
        before=copy.deepcopy(predictions)
        humans={'one':dict(human_integrated='HYPOTHESIS_ONLY')}
        self.assertEqual(metric(predictions,humans)['FP'],1)
        held=metric(predictions,humans,hold_pages=[31])
        self.assertEqual(held['unknown_alarms'],1)
        self.assertEqual(predictions,before)

    def test_selection_f1_then_fp_then_baseline_distance(self):
        def entry(tp,fp,fn,t,q):
            return dict(integrated=dict(TP=tp,FP=fp,FN=fn),text_threshold=t,q0_threshold=q)
        # Same F1=.5, but second entry has fewer FP.
        self.assertLess(selection_key(entry(1,0,2,4,.2)),selection_key(entry(1,1,1,2,.03)))
        self.assertLess(selection_key(entry(3,1,1,2,.03)),selection_key(entry(1,0,2,2,.03)))
        self.assertLess(selection_key(entry(1,0,2,2,.03)),selection_key(entry(1,0,2,2,.05)))


if __name__ == '__main__':
    unittest.main()
