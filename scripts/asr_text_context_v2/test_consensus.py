import unittest
from evaluate_consensus import predict,metrics,support

class ConsensusTests(unittest.TestCase):
    def row(self,t,q):
        sr,sh=(3,1) if t=='reference' else (1,3) if t=='hypothesis' else (2,2)
        delta=.04 if q=='reference' else -.04 if q=='hypothesis' else 0
        return {'status':'VALID','score_reference':sr,'score_hypothesis':sh,'q0_reference_nll':1.,'q0_hypothesis_nll':1.+delta,'mapped_text_preference':t,'q0_preference':q}
    def test_all_direction_combinations(self):
        for t in ['reference','hypothesis','NONE']:
            for q in ['reference','hypothesis','NONE']:
                expected='NO_CONSENSUS' if 'NONE' in (t,q) else 'CONFLICT' if t!=q else 'PREDICTED_ERROR' if t=='reference' else 'PREDICTED_CORRECT'
                self.assertEqual(predict(self.row(t,q)),expected)
    def test_threshold_not_argmax(self):
        r=self.row('NONE','reference');r['score_reference']=3
        self.assertEqual(predict(r),'NO_CONSENSUS')
    def test_q0_exact_threshold_abstains(self):
        r=self.row('reference','NONE');r.update(q0_reference_nll=0,q0_hypothesis_nll=.03)
        self.assertEqual(predict(r),'NO_CONSENSUS')
    def test_both_neither_and_abstention_denominators(self):
        rows=[dict(page_index=i,consensus_prediction=p,label=l,clarification='') for i,(p,l) in enumerate([
          ('PREDICTED_ERROR','REFERENCE_ONLY'),('NO_CONSENSUS','NEITHER_COMPATIBLE'),
          ('PREDICTED_CORRECT','HYPOTHESIS_ONLY'),('CONFLICT','BOTH_COMPATIBLE'),('PREDICTED_CORRECT','UNCERTAIN')])]
        m=metrics(rows,'label');self.assertEqual(m['error']['recall'],{'n':1,'d':2,'rate':.5})
        self.assertEqual(m['correct']['recall'],{'n':1,'d':2,'rate':.5})
        self.assertEqual(m['correct']['uncertain_pages'],[4])
        self.assertEqual(m['correct']['strict_one_side_recall']['d'],1)
    def test_clarification_hold_keeps_predictions(self):
        rows=[dict(page_index=31,consensus_prediction='PREDICTED_CORRECT',label='HYPOTHESIS_ONLY',clarification='不确定')]
        m=metrics(rows,'label',True);self.assertEqual(m['correct']['selected'],1)
        self.assertIsNone(m['correct']['recall']['rate']);self.assertEqual(m['correct']['uncertain_pages'],[31])
    def test_human_mapping_independent(self):
        self.assertEqual(support({'a_side':'hypothesis'},{'A':'YES','B':'NO'}),'HYPOTHESIS_ONLY')
        self.assertEqual(support({'a_side':'reference'},{'A':'YES','B':'NO'}),'REFERENCE_ONLY')

if __name__=='__main__':unittest.main()
