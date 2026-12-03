import unittest
from evaluate_single_direction import predict
from evaluate_consensus import metrics

class SingleDirectionTests(unittest.TestCase):
    def row(self,t,q):
        a,b=(3,1) if t=='reference' else (1,3) if t=='hypothesis' else (2,2)
        d=.04 if q=='reference' else -.04 if q=='hypothesis' else 0
        return dict(status='VALID',score_reference=a,score_hypothesis=b,q0_reference_nll=1,q0_hypothesis_nll=1+d,mapped_text_preference=t,q0_preference=q)
    def test_nine_combinations(self):
        expected={('reference','reference'):('PREDICTED_ERROR','BOTH_AGREE'),('hypothesis','hypothesis'):('PREDICTED_CORRECT','BOTH_AGREE'),
          ('reference','hypothesis'):('CONFLICT','CONFLICT'),('hypothesis','reference'):('CONFLICT','CONFLICT'),
          ('reference','NONE'):('PREDICTED_ERROR','TEXT_ONLY'),('hypothesis','NONE'):('PREDICTED_CORRECT','TEXT_ONLY'),
          ('NONE','reference'):('PREDICTED_ERROR','Q0_ONLY'),('NONE','hypothesis'):('PREDICTED_CORRECT','Q0_ONLY'),('NONE','NONE'):('BOTH_ABSTAIN','BOTH_ABSTAIN')}
        for sides,out in expected.items():
            with self.subTest(sides=sides):self.assertEqual(predict(self.row(*sides)),out)
    def test_small_text_margin_not_direction(self):
        r=self.row('NONE','reference');r['score_reference']=3
        self.assertEqual(predict(r),('PREDICTED_ERROR','Q0_ONLY'))
    def test_exact_q0_threshold_not_direction(self):
        r=self.row('hypothesis','NONE');r.update(q0_reference_nll=0,q0_hypothesis_nll=.03)
        self.assertEqual(predict(r),('PREDICTED_CORRECT','TEXT_ONLY'))
    def test_invalid_not_abstention(self):
        r=self.row('NONE','reference');r['status']='INVALID'
        self.assertEqual(predict(r),('INVALID','INVALID'))
    def test_recall_keeps_missed_conflict_abstention(self):
        rows=[dict(page_index=i,consensus_prediction=p,label=l,clarification='') for i,(p,l) in enumerate([
          ('PREDICTED_ERROR','REFERENCE_ONLY'),('CONFLICT','REFERENCE_ONLY'),('BOTH_ABSTAIN','NEITHER_COMPATIBLE'),
          ('PREDICTED_CORRECT','BOTH_COMPATIBLE'),('BOTH_ABSTAIN','HYPOTHESIS_ONLY'),('PREDICTED_CORRECT','UNCERTAIN')])]
        m=metrics(rows,'label');self.assertEqual(m['error']['recall']['d'],3);self.assertEqual(m['error']['recall']['n'],1)
        self.assertEqual(m['correct']['recall']['d'],2);self.assertEqual(m['correct']['recall']['n'],1)
        self.assertEqual(m['correct']['uncertain_pages'],[5])

if __name__=='__main__':unittest.main()
