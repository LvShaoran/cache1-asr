import copy
import json
from pathlib import Path
import tempfile
import unittest
from batch import ROOT,TRIAL,PRIOR_LEDGERS,prior_budget,verify_reuse,validate_record,BatchTransport,BudgetStop

class BatchTests(unittest.TestCase):
    def setUp(self):
        self.schema=json.loads((ROOT/'output.schema.json').read_text())
        self.records=json.loads((TRIAL/'results.json').read_text())
        self.requests={r['request_id']:r['request'] for r in json.loads((TRIAL/'requests.json').read_text())}
        r=self.records[0];self.mapping={k:r[k] for k in ['request_id','candidate_id','page_index','mapping']}
    def test_eight_exact_reuse(self):
        for r in self.records:
            m={k:r[k] for k in ['request_id','candidate_id','page_index','mapping']}
            self.assertTrue(verify_reuse(m,self.requests[r['request_id']],self.schema)['reused'])
    def test_changed_request_rejected(self):
        request=copy.deepcopy(self.requests[self.mapping['request_id']]);request['temperature']=1
        with self.assertRaises(ValueError):verify_reuse(self.mapping,request,self.schema)
    def test_changed_mapping_rejected(self):
        self.mapping['mapping']={'A':'hypothesis','B':'reference'}
        with self.assertRaises(ValueError):verify_reuse(self.mapping,self.requests[self.mapping['request_id']],self.schema)
    def test_invalid_keeps_raw_no_preference(self):
        raw='not json'
        r=validate_record(self.mapping,self.requests[self.mapping['request_id']],raw,self.schema)
        self.assertEqual(r['status'],'INVALID');self.assertEqual(r['raw'],raw);self.assertIsNone(r['usable_preference'])
    def test_all_prior_bills_counted(self):self.assertEqual(prior_budget(PRIOR_LEDGERS),11.35524)
    def test_duplicate_bills_rejected(self):
        with self.assertRaises(BudgetStop):prior_budget(PRIOR_LEDGERS+PRIOR_LEDGERS[-1:])
    def test_remaining_budget_and_request_limit(self):
        with tempfile.TemporaryDirectory(dir='/data/lsr/tmp') as d:
            p={'additional_cap_cny':8.64476,'prior_spend_cny':11.35524,'prior_ledger_hashes':{}}
            t=BatchTransport('https://example.invalid/v1/chat/completions','unused',d,p)
            self.assertEqual(t.policy['max_requests'],112)
            self.assertAlmostEqual(t.policy['budget_cny']+t.policy['prior_spend_cny'],20)
            self.assertEqual(t.policy['retries'],0)
            self.assertGreater(t.bound(32768,2048),6)

if __name__=='__main__':unittest.main()
