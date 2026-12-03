"""Offline budget tests; no network or credentials."""
import json
from pathlib import Path
import tempfile
import unittest
from budget_serving import BudgetServing, BudgetStop


class Reply:
    status_code = 200
    headers = {'X-Request-Id': 'not-used', 'x-request-id': 'test-request'}
    def __init__(self, obj): self.obj = obj
    def json(self): return self.obj


class FakeSession:
    def __init__(self): self.posts = 0; self.fail = False; self.ct = 40; self.price = 7.3
    def get(self, url, **kwargs):
        if url.endswith('/api/pricing'):
            return Reply(dict(data=[dict(model_name='gpt-5.6-sol', model_ratio=4, completion_ratio=3.75,
                              quota_type=0, create_cache_ratio=1.25, enable_groups=['default'])],
                              group_ratio={'default': 1}, pricing_version='fixture'))
        if url.endswith('/api/status'):
            return Reply(dict(data=dict(quota_per_unit=500000, price=self.price, stripe_unit_price=8, quota_display_type='USD')))
        return Reply(dict(success=True, data=[dict(request_id='test-request', model_name='gpt-5.6-sol',
                          type=2, quota=1000, prompt_tokens=100, completion_tokens=self.ct, group='default',
                          other='{"group_ratio":1}')]))
    def post(self, url, **kwargs):
        self.posts += 1
        if self.fail:
            import requests
            raise requests.Timeout()
        return Reply(dict(choices=[dict(message=dict(content='{"translation":"hello"}'), finish_reason='stop')],
                          usage=dict(prompt_tokens=100, completion_tokens=self.ct), id='response', model='gpt-5.6-sol'))


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='/data/lsr/tmp')
        self.session = FakeSession()
        self.service = BudgetServing('https://example.invalid/v1/chat/completions', 'fake', self.temp.name, self.session)
    def tearDown(self): self.temp.cleanup()
    def ledger(self): return json.loads((Path(self.temp.name)/'ledger.json').read_text())
    def test_charge_and_cache(self):
        result = self.service.generate_from_input(['你好'], 'Translate')
        self.assertEqual(result, ['{"translation":"hello"}'])
        self.assertEqual(self.ledger()['requests'][0]['charged_or_reserved_cny'], .016)
        self.assertEqual(self.service.generate_from_input(['你好'], 'Translate'), result)
        self.assertEqual(self.session.posts, 1)
    def test_timeout_is_never_retried(self):
        self.session.fail = True
        for _ in range(2):
            with self.assertRaises(BudgetStop): self.service.generate_from_input(['hi'], 'Translate')
        self.assertEqual(self.session.posts, 1)
        self.assertGreater(self.ledger()['requests'][0]['charged_or_reserved_cny'], 0)
        with self.assertRaises(BudgetStop): self.service.generate_from_input(['different'], 'Translate')
        self.assertEqual(self.session.posts, 1)
    def test_over_budget_before_post(self):
        with self.assertRaises(BudgetStop): self.service.generate_from_input(['x'*100000], 'Translate')
        self.assertEqual(self.session.posts, 0)
    def test_changed_price_before_post(self):
        self.session.price = 9
        with self.assertRaises(BudgetStop): self.service.generate_from_input(['hi'], 'Translate')
        self.assertEqual(self.session.posts, 0)
    def test_missing_billing_id_stops(self):
        original = self.session.post
        def post(*args, **kwargs):
            r = original(*args, **kwargs); r.headers = {}; r.obj['id'] = None; return r
        self.session.post = post
        with self.assertRaises(BudgetStop): self.service.generate_from_input(['hi'], 'Translate')
        self.assertEqual(self.ledger()['requests'][0]['status'], 'reserved')
    def test_completion_limit_violation_stops(self):
        self.session.ct = 513
        with self.assertRaises(BudgetStop): self.service.generate_from_input(['hi'], 'Translate')
        self.assertEqual(self.ledger()['requests'][0]['status'], 'billing_limit_violation')
        with self.assertRaises(BudgetStop): self.service.generate_from_input(['different'], 'Translate')
        self.assertEqual(self.session.posts, 1)
    def test_deferred_invoice_retains_worst_group_cost(self):
        self.service.defer_invoice = True
        self.service._billed = lambda _: self.fail('Should not query invoice')
        self.service.generate_from_input(['hi'], 'Translate')
        row = self.ledger()['requests'][0]
        self.assertTrue(row['invoice_pending'])
        self.assertAlmostEqual(row['charged_or_reserved_cny'], (100*10+40*30)/1e6*6*8)
        self.assertNotIn('billing', row)
        self.service.generate_from_input(['hi'], 'Translate')
        self.assertEqual(self.session.posts, 1)
    def test_deferred_large_total_stops_before_new_charge(self):
        self.service.defer_invoice = True
        self.session.ct = 400
        for i in range(40):
            try: self.service.generate_from_input([str(i)], 'Translate')
            except BudgetStop: break
        self.assertLess(self.session.posts, 40)
        self.assertLessEqual(sum(r['charged_or_reserved_cny'] for r in self.ledger()['requests']), 5)


if __name__ == '__main__': unittest.main()
