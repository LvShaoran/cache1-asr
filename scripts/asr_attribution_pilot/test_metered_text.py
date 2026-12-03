"""Offline checks for the pilot's spending and retry boundaries."""
import json
from pathlib import Path
import tempfile
import unittest
import requests
from metered_text import MeteredText,BudgetStop

class Reply:
    status_code=200
    headers={'x-request-id':'fixture-request'}
    def __init__(self,value):self.value=value
    def json(self):return self.value

class Session:
    def __init__(self):self.posts=[];self.timeout=False
    def get(self,url,**kwargs):
        if url.endswith('/api/pricing'):
            return Reply(dict(data=[dict(model_name='gpt-5.6-sol',model_ratio=4,completion_ratio=3.75,
                             quota_type=0,create_cache_ratio=1.25,enable_groups=['default'])],
                              group_ratio={'default':1},currency_policy='official_cny_1to1'))
        if url.endswith('/api/status'):
            return Reply(dict(data=dict(quota_per_unit=500000,quota_display_type='CNY',price=7.3,stripe_unit_price=8)))
        return Reply(dict(success=True,data=[dict(request_id='fixture-request',model_name='gpt-5.6-sol',
                          type=2,quota=1000,group='default',prompt_tokens=100,completion_tokens=40)]))
    def post(self,url,**kwargs):
        self.posts.append(kwargs['json'])
        if self.timeout:raise requests.Timeout()
        return Reply(dict(choices=[dict(message=dict(content='{}'),finish_reason='stop')],
                          usage=dict(prompt_tokens=100,completion_tokens=40),model='gpt-5.6-sol',id='fixture'))
    def close(self):pass

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir='/data/lsr/tmp');self.session=Session()
        self.client=MeteredText('https://example.invalid/v1/chat/completions','fake',self.temp.name,self.session)
    def tearDown(self):self.temp.cleanup()
    def ledger(self):return json.loads((Path(self.temp.name)/'ledger.json').read_text())
    def test_cached_response_and_cny_invoice(self):
        self.assertEqual(self.client.generate_from_input(['hi'],'text only'),['{}'])
        self.assertEqual(self.client.generate_from_input(['hi'],'text only'),['{}'])
        self.assertEqual(len(self.session.posts),1)
        result=self.client.reconcile()['requests'][0]
        self.assertEqual(result['charged_cny'],.002)
        self.assertFalse(result['invoice_pending'])
    def test_timeout_retains_reservation_and_never_retries(self):
        self.session.timeout=True
        for text in ['hi','hi','another']:
            with self.assertRaises(BudgetStop):self.client.generate_from_input([text],'text only')
        self.assertEqual(len(self.session.posts),1)
        self.assertEqual(self.ledger()['requests'][0]['status'],'reserved')
    def test_budget_limit_before_post(self):
        with self.assertRaises(BudgetStop):self.client.generate_from_input(['x'*100000],'text only')
        self.assertEqual(self.session.posts,[])
    def test_request_limit_before_fifth_post(self):
        for i in range(4):self.client.generate_from_input([str(i)],'text only')
        with self.assertRaises(BudgetStop):self.client.generate_from_input(['fifth'],'text only')
        self.assertEqual(len(self.session.posts),4)
    def test_input_is_text_and_output_is_bounded(self):
        self.client.generate_from_input(['hi'],'text only')
        payload=self.session.posts[0]
        self.assertEqual(payload['max_completion_tokens'],2048)
        self.assertTrue(all(isinstance(m['content'],str) for m in payload['messages']))
        self.assertLessEqual(self.ledger()['requests'][0]['charged_or_reserved_cny'],5)

if __name__=='__main__':unittest.main()
