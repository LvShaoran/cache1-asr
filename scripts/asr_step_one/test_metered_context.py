import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from metered_context import MeteredContext, BudgetStop, digest, save


class MeteredContextTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory(dir='/data/lsr/tmp')
        self.addCleanup(self.directory.cleanup)
        self.session=Mock()
        self.service=MeteredContext('https://example.invalid/v1/chat/completions','test-key',self.directory.name,self.session)
        self.out=Path(self.directory.name)

    def test_cached_response_never_reissues_request(self):
        s=self.service
        request=dict(model=s.model_name,messages=[dict(role='system',content='system'),dict(role='user',content='input')],**s.configs)
        key=digest(request);response=dict(content='saved result',finish_reason='stop')
        save(self.out/(key+'.json'),response)
        save(self.out/'ledger.json',dict(policy=s.policy,requests=[dict(request_sha256=key,status='complete',response_sha256=digest(response))]))
        self.assertEqual(s._one('input','system'),'saved result')
        self.session.post.assert_not_called();self.session.get.assert_not_called()

    def test_uncertain_paid_request_blocks_all_new_calls(self):
        s=self.service
        save(self.out/'ledger.json',dict(policy=s.policy,requests=[dict(request_sha256='uncertain',status='reserved')]))
        with self.assertRaises(BudgetStop):s._one('new input','system')
        self.session.post.assert_not_called();self.session.get.assert_not_called()

    def test_metadata_retry_is_read_only(self):
        bad=Mock(status_code=429);good=Mock(status_code=200);good.json.return_value={'ok':True}
        self.session.get.side_effect=[bad,good]
        with patch('metered_context.time.sleep') as sleep:
            self.assertEqual(self.service._get('/api/log/token',True),{'ok':True})
            sleep.assert_called_once_with(60)
        self.session.post.assert_not_called()

    def test_budget_rechecked_after_reconciliation(self):
        s=self.service
        ledger=dict(policy=s.policy,requests=[dict(request_sha256='done',status='complete',charged_or_reserved_cny=20)])
        save(self.out/'ledger.json',ledger)
        s.verify_pricing=Mock(return_value={});s.reconcile=Mock(return_value=ledger)
        with self.assertRaises(BudgetStop):s._one('next input','system')
        s.reconcile.assert_called_once();self.session.post.assert_not_called()


if __name__=='__main__':unittest.main()
