"""Four bounded requests at a time; durable reservations, no paid retries."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import sys
import threading
import time
from urllib.parse import urlsplit
import requests

from prepare import BASE,ROOT,TEXT,read,save,sha
sys.path.insert(0,str(BASE/'scripts/asr_text_context_v2'))
from pilot import credentials,validate
from metered_context import MeteredContext,BudgetStop,digest

class Transport(MeteredContext):
    def __init__(self):
        p=read(ROOT/'protocol.json');endpoint,key=credentials()
        self.api_url=endpoint;self.key=key;u=urlsplit(endpoint);self.origin=u.scheme+'://'+u.netloc
        self.session=requests.Session();self.out=ROOT/'billing';self.out.mkdir(exist_ok=True)
        self.configs=dict(temperature=0,max_completion_tokens=2048,reasoning_effort='low')
        self.policy=dict(version='meeting-text-v1',model=self.model_name,configs=self.configs,
                         budget_cny=p['additional_cap_cny'],cumulative_cap_cny=70,prior_spend_cny=p['prior_spend_cny'],
                         quota_per_cny=500000,input_quota_per_token_bound=12.5,output_quota_per_token_bound=45,
                         group_ratio_bound=6,max_concurrency=4,paid_retries=0,endpoint_sha256=digest(endpoint))
        self.lock=threading.Lock();self.stopped=False
        lp=self.out/'ledger.json'
        if lp.exists():assert read(lp)['policy']==self.policy
        else:save(lp,dict(policy=self.policy,requests=[]))

    def infer(self,request):
        rid=digest(request);lp=self.out/'ledger.json'
        with self.lock:
            ledger=read(lp)
            old=next((r for r in ledger['requests'] if r['request_sha256']==rid),None)
            if old:
                if old['status']!='complete':raise BudgetStop('Uncertain prior request is never resent')
                cached=read(self.out/(rid+'.json'));assert digest(cached)==old['response_sha256'];return cached
            if self.stopped:raise BudgetStop('Transport stopped')
            if any(r['status'] not in ('complete','reserved') for r in ledger['requests']):raise BudgetStop('Prior transport failure')
            tokens=max(32768,sum(len(m['content'].encode()) for m in request['messages'])+4096)
            reserve=self.bound(tokens,2048)
            if sum(r['charged_or_reserved_cny'] for r in ledger['requests'])+reserve>self.policy['budget_cny']:
                raise BudgetStop('NOT_SENT_BUDGET')
            row=dict(request_sha256=rid,status='reserved',reserved_cny=reserve,charged_or_reserved_cny=reserve,
                     prompt_tokens_bound=tokens,reserved_at=time.time())
            ledger['requests'].append(row);save(self.out/(rid+'.request.json'),request);save(lp,ledger)
        began=time.monotonic()
        try:
            response=requests.post(self.api_url,headers={'Authorization':'Bearer '+self.key},json=request,
                                   timeout=(15,180),allow_redirects=False)
        except requests.RequestException:
            self.stopped=True
            with self.lock:
                ledger=read(lp);r=next(r for r in ledger['requests'] if r['request_sha256']==rid);r['status']='transport_uncertain';save(lp,ledger)
            raise BudgetStop('Transport uncertain; request retained, no paid retry') from None
        if response.status_code!=200:
            self.stopped=True
            with self.lock:
                ledger=read(lp);r=next(r for r in ledger['requests'] if r['request_sha256']==rid);r.update(status='http_error',http_status=response.status_code);save(lp,ledger)
            raise BudgetStop('Model HTTP '+str(response.status_code)+'; no paid retry')
        try:
            obj=response.json();choice=obj['choices'][0];usage=obj['usage'];pt,ct=usage['prompt_tokens'],usage['completion_tokens']
            ids=[response.headers.get(k) for k in ('x-request-id','x-oneapi-request-id','x-newapi-request-id')]+[obj.get('id')]
            cached=dict(content=choice['message'].get('content'),finish_reason=choice.get('finish_reason'),usage=usage,
                        model=obj.get('model'),request_ids=[i for i in ids if isinstance(i,str) and i],elapsed_seconds=time.monotonic()-began)
            valid_usage=type(pt)is int and type(ct)is int and 0<=pt<=tokens and 0<=ct<=2048
            complete=valid_usage and cached['finish_reason']=='stop' and isinstance(cached['content'],str)
            with self.lock:
                save(self.out/(rid+'.json'),cached);ledger=read(lp);r=next(r for r in ledger['requests'] if r['request_sha256']==rid)
                r.update(response_sha256=digest(cached),request_ids=cached['request_ids'],finish_reason=cached['finish_reason'],
                         prompt_tokens=pt,completion_tokens=ct,invoice_pending=True,status='complete' if complete else 'incomplete_response')
                if valid_usage:r.update(usage_upper_bound_cny=self.bound(pt,ct),charged_or_reserved_cny=self.bound(pt,ct))
                save(lp,ledger)
            if not complete:self.stopped=True;raise BudgetStop('Incomplete output or unexpected usage; no paid retry')
            return cached
        except (KeyError,ValueError,TypeError):
            self.stopped=True;raise BudgetStop('Malformed response; reservation kept, no paid retry') from None


def tasks():
    p=read(ROOT/'protocol.json');assert sha(ROOT/'prompt.md')==p['prompt_sha256']
    cases=read(ROOT/'cases.json');by_meeting={}
    for c in cases:by_meeting.setdefault(c['meeting_id'],[]).append(c)
    ordered=[]
    for i in range(max(map(len,by_meeting.values()))):
        for group in by_meeting.values():
            if i<len(group):ordered.append(group[i])
    result=[];system=(ROOT/'prompt.md').read_text()
    for c in ordered:
        for scope in ['meeting']+(['single'] if c['single_context_control'] else []):
            payload=read(ROOT/'inputs'/scope/(c['candidate_id']+'.json'))
            request=dict(model='gpt-5.6-sol',messages=[dict(role='system',content=system),dict(role='user',content=json.dumps(payload,ensure_ascii=False,separators=(',',':')))],
                         temperature=0,max_completion_tokens=2048,reasoning_effort='low')
            result.append(dict(candidate_id=c['candidate_id'],page_index=c['page_index'],scope=scope,request_id=digest(request),request=request))
    return result

def write_status(failure=None):
    ledger=read(ROOT/'billing/ledger.json');allrows=list((ROOT/'text').glob('*/*.json'))
    total=sum(r['charged_or_reserved_cny'] for r in ledger['requests']);p=read(ROOT/'protocol.json')
    result=dict(updated_at=time.time(),responses=len(allrows),requests=len(ledger['requests']),total_expected=p['case_count']+p['single_context_control_count'],
                valid=sum(read(f)['status']=='VALID' for f in allrows),invalid=sum(read(f)['status']=='INVALID' for f in allrows),
                prior_spend_cny=p['prior_spend_cny'],charged_or_reserved_cny=total,cumulative_charged_or_reserved_cny=total+p['prior_spend_cny'],
                invoice_pending=sum(r.get('invoice_pending',True) for r in ledger['requests']),cumulative_cap_cny=70,failure=failure)
    save(ROOT/'text_status.json',result);return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');ap.add_argument('--preflight',action='store_true');ap.add_argument('--reconcile-only',action='store_true');args=ap.parse_args()
    all_tasks=tasks();schema=read(ROOT/'output.schema.json')
    paths=[Path(__file__),BASE/'scripts/asr_text_context_v2/pilot.py',BASE/'scripts/asr_step_one/metered_context.py']
    tp=dict(version='meeting-text-execution-v1',requests=len(all_tasks),max_concurrency=4,paid_retries=0,
            request_hashes=[t['request_id'] for t in all_tasks],code_hashes={str(p):sha(p) for p in paths},
            budget_authorization='User approved cumulative70 CNY; prior13.628024 CNY included',pricing_cache='verified once per invocation; bounded coefficients unchanged')
    if (ROOT/'text_protocol.json').exists():assert read(ROOT/'text_protocol.json')==tp
    else:save(ROOT/'text_protocol.json',tp)
    for scope in ('meeting','single'):(ROOT/'text'/scope).mkdir(parents=True,exist_ok=True)
    transport=Transport()
    if args.reconcile_only:
        transport.reconcile();print(json.dumps(write_status(),ensure_ascii=False));return
    if not(args.preflight or args.execute):print(json.dumps(dict(requests=len(all_tasks),execute=False)));return
    pricing=transport.verify_pricing();save(ROOT/'pricing_verified.json',pricing)
    print('PRICING_VERIFIED requests='+str(len(all_tasks)),flush=True)
    if not args.execute:return
    with (ROOT/'text_execution.lock').open('a') as execution_lock:
        fcntl.flock(execution_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending=[]
        for t in all_tasks:
            path=ROOT/'text'/t['scope']/(t['candidate_id']+'.json')
            if path.exists():assert read(path)['request_id']==t['request_id']
            else:pending.append(t)
        last_reconcile=0;failure=None
        with ThreadPoolExecutor(max_workers=2) as pool:
            while pending and not failure:
                batch=pending[:4];pending=pending[4:];budget_unsent=[]
                futures={pool.submit(transport.infer,t['request']):t for t in batch}
                for future in as_completed(futures):
                    t=futures[future]
                    try:cached=future.result()
                    except BudgetStop as exc:
                        if str(exc)=='NOT_SENT_BUDGET':budget_unsent.append(t)
                        else:failure=str(exc)
                        continue
                    try:
                        checked=validate(cached['content'],json.loads(t['request']['messages'][1]['content']),schema)
                        row=dict(status='VALID',**checked)
                    except (ValueError,KeyError,TypeError) as exc:row=dict(status='INVALID',validation_error=str(exc))
                    row.update(candidate_id=t['candidate_id'],page_index=t['page_index'],scope=t['scope'],request_id=t['request_id'],raw=cached['content'])
                    save(ROOT/'text'/t['scope']/(t['candidate_id']+'.json'),row)
                status=write_status(failure);print(json.dumps(status,ensure_ascii=False),flush=True)
                if failure:break
                if budget_unsent or time.time()-last_reconcile>65:
                    before=sum(r['charged_or_reserved_cny'] for r in read(ROOT/'billing/ledger.json')['requests'])
                    try:transport.reconcile()
                    except BudgetStop as exc:failure=str(exc);break
                    last_reconcile=time.time();after=sum(r['charged_or_reserved_cny'] for r in read(ROOT/'billing/ledger.json')['requests'])
                    if budget_unsent and after>=before:failure='Budget cannot reserve next request even after reconciliation';break
                pending=budget_unsent+pending
        if not failure:
            try:transport.reconcile()
            except BudgetStop as exc:failure=str(exc)
        print(json.dumps(write_status(failure),ensure_ascii=False),flush=True)
        if failure:raise SystemExit(2)

if __name__=='__main__':main()
