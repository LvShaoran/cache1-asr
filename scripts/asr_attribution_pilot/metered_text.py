"""Bounded text-only pilot transport; never retries an uncertain paid request."""
import fcntl
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit

import requests

sys.path.insert(0, '/data/lsr/dataflow/scripts/speech_translation_evaluation')
from pilot_budget_serving import BudgetServing, BudgetStop, digest, save


class MeteredText(BudgetServing):
    backend_type = 'TEXT_LLM'
    supports_audio_input = False

    def __init__(self, endpoint, key, directory, session=None):
        self.api_url = endpoint
        self.key = key
        self.out = Path(directory)
        self.out.mkdir(parents=True, exist_ok=True)
        self.session = session or requests.Session()
        parsed = urlsplit(endpoint)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query:
            raise ValueError('Credential-free configured endpoint required')
        self.origin = parsed.scheme + '://' + parsed.netloc
        self.configs = dict(temperature=0, max_completion_tokens=2048, reasoning_effort='low')
        self.policy = dict(version=1, budget_cny=5, max_requests=4, retries=0,
                           model=self.model_name, configs=self.configs,
                           quota_per_cny=500000, input_quota_per_token_bound=10,
                           output_quota_per_token_bound=30, group_ratio_bound=6,
                           input_bound='UTF-8 bytes plus 4096 provider overhead tokens',
                           endpoint_sha256=digest(endpoint))
        ledger = self.out / 'ledger.json'
        if ledger.exists():
            if json.loads(ledger.read_text())['policy'] != self.policy:
                raise BudgetStop('Frozen pilot policy changed')
        else:
            save(ledger, dict(policy=self.policy, requests=[]))
        parent = Path('/data/lsr/dataflow/scripts/speech_translation_evaluation/pilot_budget_serving.py')
        self.cache_identity = dict(revision='asr-attribution-text-pilot-v1', policy=self.policy,
                                   transport_sha256=digest(Path(__file__).read_text()),
                                   pricing_validator_sha256=digest(parent.read_text()))

    def verify_pricing(self):
        pricing = self._verify_pricing()
        if pricing.get('currency_policy') != 'official_cny_1to1' or pricing.get('quota_display_type') != 'CNY':
            raise BudgetStop('Pilot requires verified CNY quota units')
        return pricing

    def bound(self, prompt_tokens, completion_tokens):
        p = self.policy
        return ((prompt_tokens*p['input_quota_per_token_bound'] +
                 completion_tokens*p['output_quota_per_token_bound']) *
                p['group_ratio_bound']/p['quota_per_cny'])

    def _one(self, user_input, system_prompt):
        payload = dict(model=self.model_name, messages=[dict(role='system', content=system_prompt),
                       dict(role='user', content=user_input)], **self.configs)
        request_hash = digest(payload)
        with (self.out/'budget.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            ledger = json.loads((self.out/'ledger.json').read_text())
            prior = next((r for r in ledger['requests'] if r['request_sha256'] == request_hash), None)
            if prior:
                if prior['status'] != 'complete':
                    raise BudgetStop('Uncertain or failed request is never reissued')
                cached = json.loads((self.out/(request_hash+'.json')).read_text())
                if digest(cached) != prior['response_sha256']:
                    raise BudgetStop('Response hash mismatch')
                return cached['content']
            if any(r['status'] != 'complete' for r in ledger['requests']):
                raise BudgetStop('Earlier request needs inspection before any further paid call')
            if len(ledger['requests']) >= self.policy['max_requests']:
                raise BudgetStop('Four-request pilot limit reached')
            pricing = self.verify_pricing()
            input_bound = sum(len(m['content'].encode('utf-8')) for m in payload['messages']) + 4096
            reserve = self.bound(input_bound, self.configs['max_completion_tokens'])
            if sum(r['charged_or_reserved_cny'] for r in ledger['requests']) + reserve > self.policy['budget_cny']:
                raise BudgetStop('Five-CNY budget cannot cover next worst-case reservation')
            row = dict(request_sha256=request_hash, status='reserved', prompt_tokens_bound=input_bound,
                       reserved_cny=reserve, charged_or_reserved_cny=reserve, pricing=pricing)
            ledger['requests'].append(row)
            save(self.out/(request_hash+'.request.json'), payload)
            save(self.out/'ledger.json', ledger)
            started = time.monotonic()
            try:
                reply = self.session.post(self.api_url, headers={'Authorization': 'Bearer '+self.key},
                                          json=payload, timeout=(15, 120), allow_redirects=False)
            except requests.RequestException:
                raise BudgetStop('Transport uncertain; reservation retained, no retry') from None
            if reply.status_code != 200:
                row.update(status='http_error', http_status=reply.status_code)
                save(self.out/'ledger.json', ledger)
                raise BudgetStop('Model HTTP error; no retry')
            try:
                obj = reply.json(); choice = obj['choices'][0]; usage = obj['usage']
                pt, ct = usage['prompt_tokens'], usage['completion_tokens']
                ids = [reply.headers.get(k) for k in ('x-request-id', 'x-oneapi-request-id', 'x-newapi-request-id')] + [obj.get('id')]
                cached = dict(content=choice['message'].get('content'), finish_reason=choice.get('finish_reason'),
                              usage=usage, model=obj.get('model'), request_ids=[x for x in ids if isinstance(x,str) and x],
                              elapsed_seconds=time.monotonic()-started)
                save(self.out/(request_hash+'.json'), cached)
                row.update(response_sha256=digest(cached), request_ids=cached['request_ids'],
                           finish_reason=cached['finish_reason'])
                save(self.out/'ledger.json', ledger)
                if any(type(n) is not int or n < 0 for n in (pt,ct)) or pt > input_bound or ct > self.configs['max_completion_tokens']:
                    raise BudgetStop('Provider token usage exceeded reservation assumptions')
                upper = self.bound(pt,ct)
                row.update(prompt_tokens=pt, completion_tokens=ct, usage_upper_bound_cny=upper,
                           charged_or_reserved_cny=upper, invoice_pending=True,
                           status='complete' if cached['finish_reason']=='stop' and isinstance(cached['content'],str) else 'incomplete_response')
                save(self.out/'ledger.json', ledger)
                if row['status'] != 'complete':
                    raise BudgetStop('Model output incomplete; inspect without paid retry')
                return cached['content']
            except (KeyError,ValueError,TypeError):
                raise BudgetStop('Malformed provider response; retain reservation') from None

    def reconcile(self):
        """One read-only billing query; never repeats inference."""
        ledger = json.loads((self.out/'ledger.json').read_text())
        logs = self._get('/api/log/token', True)
        if logs.get('success') is not True or not isinstance(logs.get('data'),list):
            raise BudgetStop('Billing query unavailable; usage bound remains in force')
        for row in ledger['requests']:
            matches = [x for x in logs['data'] if x.get('request_id') in row.get('request_ids',[])
                       and x.get('model_name')==self.model_name and x.get('type')==2]
            if len(matches)!=1:continue
            billed=matches[0];quota=billed.get('quota')
            if type(quota) is not int or quota<0:raise BudgetStop('Invalid billed quota')
            charge=quota/self.policy['quota_per_cny']
            if charge>row['reserved_cny']:raise BudgetStop('Billed charge exceeded reservation')
            row.update(billing={k:billed.get(k) for k in ('request_id','group','quota','prompt_tokens','completion_tokens')},
                       charged_cny=charge, charged_or_reserved_cny=charge, invoice_pending=False)
        save(self.out/'ledger.json',ledger)
        return ledger
