"""Serial, no-retry proxy client with durable per-request budget reservations.

Adapted from the frozen FLORES client; new pilot has a separate <=4 CNY budget.
Only this pilot's configured text model is supported. Billing is verified from
the provider's token log using its request ID, never from a guessed token group.
Uncertain requests retain their reservation and stop; they are never reissued.
"""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

import requests


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)


class BudgetStop(RuntimeError):
    pass


class BudgetServing:
    model_name = 'gpt-5.6-sol'

    def __init__(self, api_url, key, directory, session=None, defer_invoice=False, budget_cny=4.0, max_requests=20):
        if not 0 < budget_cny <= 5 or not isinstance(max_requests, int) or not 0 < max_requests <= 40:
            raise ValueError("Pilot budget/request limits exceed authorization")
        self.api_url = api_url
        self.key = key
        self.out = Path(directory)
        self.out.mkdir(parents=True, exist_ok=True)
        self.session = session or requests.Session()
        self.defer_invoice = defer_invoice
        self.configs = dict(temperature=0, max_completion_tokens=512, reasoning_effort='low')
        self.policy = dict(version=2, budget_cny=budget_cny, max_requests=max_requests,
                           # Conservative conversion: exceeds displayed 7.3 and covers 8.
                           cny_per_usd_budget=8, input_usd_per_million=20,
                           output_usd_per_million=60, group_multiplier_ceiling=6,
                           quota_per_usd=500000, input_bound='UTF-8 bytes of messages + 256 overhead',
                           retries=0, model=self.model_name, configs=self.configs,
                           endpoint_sha256=digest(api_url))
        ledger_path = self.out/'ledger.json'
        if not ledger_path.exists():
            save(ledger_path, dict(policy=self.policy, requests=[]))
        elif json.loads(ledger_path.read_text())['policy'] != self.policy:
            raise BudgetStop('Existing budget policy differs')
        u = urlsplit(api_url)
        self.origin = u.scheme+'://'+u.netloc

    def _get(self, path, authenticated=False):
        headers = {'Authorization': 'Bearer '+self.key} if authenticated else {}
        try:
            r = self.session.get(self.origin+path, headers=headers, timeout=(10, 25), allow_redirects=False)
            if r.status_code != 200:
                raise BudgetStop('Billing metadata unavailable; no paid request permitted')
            return r.json()
        except (requests.RequestException, ValueError):
            raise BudgetStop('Billing metadata unavailable; no paid request permitted') from None

    def _verify_pricing(self):
        p = self._get('/api/pricing')
        model = [r for r in p.get('data', []) if r.get('model_name') == self.model_name]
        units = self._get('/api/status').get('data', {})
        if len(model) != 1 or units.get('quota_per_unit') != 500000 or units.get('quota_display_type') not in {'USD', 'CNY'}:
            raise BudgetStop('Unknown billing units')
        m = model[0]
        # New-API tier expressions use quota coefficients per token. Bound
        # all tiers (including cache creation) at 10 input / 30 output quota,
        # i.e. 20 / 60 per million at 500000 quota per unit, then convert at 8.
        # Display currency does not change this raw-quota upper bound.
        expected_expr = 'len <= 272000 ? tier("standard", p * 4 + c * 20 + cr * 0.4 + cc * 5) : tier("long_context", p * 8 + c * 30 + cr * 0.8 + cc * 10)'
        if m.get('billing_mode') not in (None, '', 'ratio', 'tiered_expr'):
            raise BudgetStop('Unknown billing mode')
        if m.get('billing_mode') == 'tiered_expr' and m.get('billing_expr') != expected_expr:
            raise BudgetStop('Unknown tiered pricing expression')
        groups = p.get('group_ratio', {})
        missing = set(m['enable_groups']) - set(groups)
        # The current platform exposes default/supplier aliases as automatic
        # routing, not independently priced groups. Bound EVERY physical group.
        if missing:
            aliases = {'default', 'supplier:zcloud', 'supplier:gomax', 'supplier:hy'}
            usable = p.get('usable_group', {})
            if (p.get('currency_policy') != 'official_cny_1to1'
                    or not missing <= aliases or not missing <= set(usable)):
                raise BudgetStop('Unpriced routing group')
            ratios = list(groups.values())
        else:
            ratios = [groups[g] for g in m['enable_groups']]
        if not ratios: raise BudgetStop('No priced groups')
        if (m.get('model_ratio') != 4 or m.get('completion_ratio') != 3.75
                or m.get('quota_type') != 0 or m.get('create_cache_ratio', 1) > 1.25
                or any(not isinstance(r, (float, int)) or not math.isfinite(r) or r <= 0 or r > 6 for r in ratios)
                or not isinstance(units.get('price'), (int, float)) or not 0 < units['price'] <= 8
                or not isinstance(units.get('stripe_unit_price'), (int, float)) or not 0 < units['stripe_unit_price'] <= 8):
            raise BudgetStop('Price exceeds frozen ceiling')
        return dict(pricing_version=p.get('pricing_version'), max_group_ratio=max(ratios),
                    displayed_cny_per_usd=1 if p.get('currency_policy') == 'official_cny_1to1' else units['price'],
                    currency_policy=p.get('currency_policy'), quota_display_type=units['quota_display_type'],
                    billing_mode=m.get('billing_mode'), billing_expr=m.get('billing_expr'))

    def _billed(self, request_ids):
        if not request_ids:
            return None
        for attempt in range(5):
            logs = self._get('/api/log/token', True)
            if logs.get('success') is not True or not isinstance(logs.get('data'), list):
                raise BudgetStop('Billing log unavailable')
            matches = [r for r in logs['data'] if r.get('request_id') in request_ids
                       and r.get('model_name') == self.model_name and r.get('type') == 2]
            if len(matches) == 1:
                r = matches[0]
                quota = r.get('quota')
                if isinstance(quota, bool) or not isinstance(quota, int) or quota < 0:
                    raise BudgetStop('Invalid billed quota')
                other = r.get('other', {})
                if isinstance(other, str):
                    other = json.loads(other)
                return {**{k: r.get(k) for k in ['request_id', 'group', 'quota', 'prompt_tokens', 'completion_tokens']},
                        'group_ratio': other.get('group_ratio'), 'quota_usd': quota / 500000}
            if len(matches) > 1:
                raise BudgetStop('Multiple billing records; retain reservation')
            if attempt < 4:
                time.sleep(1)
        return None

    def _one(self, user_input, system_prompt):
        payload = dict(model=self.model_name, messages=[dict(role='system', content=system_prompt),
                       dict(role='user', content=user_input)], **self.configs)
        key = digest(payload)
        with (self.out/'budget.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            ledger = json.loads((self.out/'ledger.json').read_text())
            existing = [r for r in ledger['requests'] if r['request_sha256'] == key]
            if existing:
                r = existing[0]
                if r['status'] != 'complete':
                    raise BudgetStop('Previous request uncertain or failed; refusing paid retry')
                cached = json.loads((self.out/(key+'.json')).read_text())
                if digest(cached) != r['response_sha256']:
                    raise BudgetStop('Response cache changed')
                return cached['content'] if cached['finish_reason'] == 'stop' else None
            if any(r['status'] != 'complete' for r in ledger['requests']):
                raise BudgetStop('An earlier request remains uncertain; no further paid calls')
            pricing = self._verify_pricing()
            bound = sum(len(m['content'].encode('utf-8')) for m in payload['messages']) + 256
            reserve = (bound*20 + self.configs['max_completion_tokens']*60)/1e6*6*8
            charged = sum(r['charged_or_reserved_cny'] for r in ledger['requests'])
            if len(ledger['requests']) >= self.policy['max_requests'] or charged+reserve > self.policy['budget_cny']:
                raise BudgetStop('Budget cannot cover the next request worst-case reservation')
            row = dict(request_sha256=key, status='reserved', prompt_tokens_bound=bound,
                       max_completion_tokens=self.configs['max_completion_tokens'],
                       reserved_cny=reserve, charged_or_reserved_cny=reserve, pricing=pricing)
            ledger['requests'].append(row)
            save(self.out/'ledger.json', ledger)  # Before POST, including possible timeout.
            start = time.monotonic()
            try:
                reply = self.session.post(self.api_url, headers={'Authorization': 'Bearer '+self.key},
                                          json=payload, timeout=(15, 120), allow_redirects=False)
            except requests.RequestException:
                raise BudgetStop('Translation transport uncertain; reservation retained; no retry') from None
            if reply.status_code != 200:
                row.update(status='http_error', http_status=reply.status_code)
                save(self.out/'ledger.json', ledger)
                raise BudgetStop('Translation HTTP '+str(reply.status_code)+'; no retry')
            try:
                obj = reply.json(); choice = obj['choices'][0]
                usage = obj['usage']
                pt, ct = usage['prompt_tokens'], usage['completion_tokens']
                if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in [pt, ct]):
                    raise ValueError('Invalid usage')
                request_ids = [reply.headers.get(k) for k in ['x-request-id', 'x-oneapi-request-id', 'x-newapi-request-id']]
                request_ids += [obj.get('id')]
                request_ids = [r for r in request_ids if isinstance(r, str) and r]
                cached = dict(content=choice['message'].get('content'), finish_reason=choice.get('finish_reason'),
                              usage=usage, model=obj.get('model'), response_id=obj.get('id'),
                              request_ids=request_ids, elapsed_seconds=time.monotonic()-start)
                save(self.out/(key+'.json'), cached)
                row.update(response_sha256=digest(cached), prompt_tokens=pt, completion_tokens=ct,
                           finish_reason=cached['finish_reason'], request_ids=request_ids)
                save(self.out/'ledger.json', ledger)
                if self.defer_invoice:
                    self.settle_usage_bound(row, cached)
                    save(self.out/'ledger.json', ledger)
                    return cached['content'] if cached['finish_reason'] == 'stop' else None
                billed = self._billed(request_ids)
                if billed is None:
                    raise BudgetStop('Cannot match billing request ID; reservation retained, stopping')
                # A charge is read from the provider, not inferred from a guessed group.
                row.update(billing=billed, charged_or_reserved_cny=billed['quota_usd']*8,
                           estimated_display_cny=billed['quota_usd']*pricing['displayed_cny_per_usd'])
                if (pt > bound or ct > self.configs['max_completion_tokens']
                        or row['charged_or_reserved_cny'] > reserve):
                    row['status'] = 'billing_limit_violation'
                    save(self.out/'ledger.json', ledger)
                    raise BudgetStop('Provider exceeded the declared bound; no further requests')
                row['status'] = 'complete'
                save(self.out/'ledger.json', ledger)
                return cached['content'] if cached['finish_reason'] == 'stop' else None
            except (KeyError, ValueError, TypeError):
                raise BudgetStop('Malformed provider response; reservation retained; no retry') from None

    @staticmethod
    def settle_usage_bound(row, cached):
        """Not an invoice: meter at worst published group/rates until reconciled."""
        if digest(cached) != row['response_sha256']:
            raise BudgetStop('Response digest mismatch')
        pt, ct = cached['usage']['prompt_tokens'], cached['usage']['completion_tokens']
        if (pt > row['prompt_tokens_bound'] or ct > row['max_completion_tokens']
                or min(pt, ct) < 0):
            raise BudgetStop('Reported usage exceeded request bound')
        upper = (pt * 20 + ct * 60) / 1e6 * 6 * 8
        if upper > row['reserved_cny']:
            raise BudgetStop('Usage upper bound exceeded reservation')
        row.update(status='complete', invoice_pending=True, usage_upper_bound_cny=upper,
                   charged_or_reserved_cny=upper, settlement='usage bound, NOT confirmed charge')

    def generate_from_input(self, user_inputs, system_prompt):
        return [self._one(text, system_prompt) for text in user_inputs]

    def cleanup(self):
        self.session.close()
