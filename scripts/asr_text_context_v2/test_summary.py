import copy
import json
import unittest
from pilot import ROOT,OLD,BASE
from summarize_batch import relation,make_row,statistics,render_html

class SummaryTests(unittest.TestCase):
    def setUp(self):
        run=ROOT/'runs/515e8d84e6c0adf44550'
        self.r=next(r for r in json.loads((run/'results.json').read_text()) if r['page_index']==40)
        self.m={k:self.r[k] for k in ['request_id','page_index','candidate_id','mapping']}
        self.req=next(r['request'] for r in json.loads((run/'requests.json').read_text()) if r['request_id']==self.r['request_id'])
        self.old=json.loads((OLD/'text'/f"{self.r['candidate_id']}.json").read_text())
        qs=json.loads((BASE/'evidence/capacity/asr_audio_evidence_feasibility/q0_annotation_pilot/runs/38f2197be41b3186ba02/per_case.pretty.json').read_text())
        self.q=next(q for q in qs if q['candidate_id']==self.r['candidate_id'])
    def row(self,r=None):return make_row(self.m,self.req,self.r if r is None else r,self.q,self.old)
    def test_private_mapping_not_assumed(self):
        row=self.row();self.assertEqual(row['mapping']['A'],'hypothesis')
        self.assertEqual(row['mapped_text_preference'],'hypothesis')
        self.assertEqual(row['score_hypothesis'],row['score_A'])
    def test_invalid_raw_margin_not_usable(self):
        r=copy.deepcopy(self.r);r.update(status='INVALID',validation_error='synthetic failure')
        row=self.row(r);self.assertEqual(row['raw_delta'],2)
        self.assertIsNone(row['threshold_preference']);self.assertEqual(row['signal_relation'],'INVALID_OR_PENDING')
    def test_pending_not_insufficient(self):
        row=make_row(self.m,self.req,None,self.q,self.old)
        self.assertEqual(row['status'],'PENDING');self.assertIsNone(row['score_A'])
    def test_denominators_exclude_invalid(self):
        good=self.row();bad=copy.deepcopy(good);bad.update(status='INVALID',mapped_text_preference=None,validation_error='failure',signal_relation='INVALID_OR_PENDING')
        s=statistics([good,bad]);self.assertEqual(s['total'],2);self.assertEqual(s['valid'],1)
        self.assertEqual(sum(s['threshold_preferences'].values()),1)
    def test_direction_categories(self):
        self.assertEqual(relation('reference','hypothesis','VALID'),'OPPOSITE_DIRECTION')
        self.assertEqual(relation('NONE','NONE','VALID'),'BOTH_ABSTAIN')
        self.assertEqual(relation('NONE','reference','VALID'),'Q0_ONLY')
        self.assertEqual(relation('hypothesis','NONE','VALID'),'TEXT_ONLY')
    def test_html_escapes_untrusted_model_text(self):
        row=self.row();row['reason']='</script><script>alert(1)</script>'
        doc=render_html([row],{})
        self.assertNotIn(row['reason'],doc);self.assertIn('&lt;script&gt;alert(1)&lt;/script&gt;',doc)

if __name__=='__main__':unittest.main()
