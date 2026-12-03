"""One read-only billing query, offline score/coverage verification, and report refresh."""
import fcntl,hashlib,json,math
from collections import Counter
from pathlib import Path
from run_flores_pilot import OUT,ROOT,config,now
from budget_serving import BudgetServing,BudgetStop,digest,save
from dataflow.operators.translation import TranslationQualityEvaluator,TranslationGenerator

def finalize():
 url,key=config();service=BudgetServing(url,key,OUT/'billing')
 logs=service._get('/api/log/token',True)
 if logs.get('success') is not True or not isinstance(logs.get('data'),list):raise BudgetStop('No billing log')
 ledger=json.loads((OUT/'billing/ledger.json').read_text())
 for row in ledger['requests']:
  if not row.get('invoice_pending'):continue
  matches=[r for r in logs['data'] if r.get('request_id') in row.get('request_ids',[]) and r.get('type')==2 and r.get('model_name')==service.model_name]
  if len(matches)!=1:raise BudgetStop('Unique billing record not found; keep conservative bound')
  bill=matches[0];quota=bill.get('quota')
  if isinstance(quota,bool) or not isinstance(quota,int) or quota<0:raise BudgetStop('Bad quota')
  upper=quota/500000*8
  if upper>row['charged_or_reserved_cny']+1e-9:raise BudgetStop('Actual charge exceeded conservative usage bound')
  other=bill.get('other',{})
  if isinstance(other,str):other=json.loads(other)
  safe={k:bill.get(k) for k in ['request_id','group','quota','prompt_tokens','completion_tokens']}
  safe.update(group_ratio=other.get('group_ratio'),quota_usd=quota/500000)
  row.update(billing=safe,invoice_pending=False,charged_or_reserved_cny=upper,
             estimated_display_cny=safe['quota_usd']*row['pricing']['displayed_cny_per_usd'],
             settlement='matched provider invoice',reconciled_without_inference=True)
 save(OUT/'billing/ledger.json',ledger)
 requests=ledger['requests'];assert len(requests)==40 and all(r['status']=='complete' for r in requests)
 assert len({r['request_sha256'] for r in requests})==40
 path=OUT/'evaluation_metered'
 inputs=[json.loads(line) for line in (OUT/'input.jsonl').read_text().splitlines()]
 results=[json.loads(line) for line in (path/'translations.jsonl').read_text().splitlines()]
 assert len(inputs)==len(results)==40
 byhash={r['request_sha256']:r for r in requests}
 for source,result in zip(inputs,results):
  assert all(result[k]==v for k,v in source.items())
  assert result['translation_details']['status']=='generated'
  prompt=TranslationGenerator(service,source['direction'],'unused').system_prompt
  payload=dict(model=service.model_name,messages=[dict(role='system',content=prompt),dict(role='user',content=json.dumps({'source':source['source']},ensure_ascii=False))],**service.configs)
  row=byhash[digest(payload)];cache=json.loads((OUT/'billing'/(row['request_sha256']+'.json')).read_text())
  assert digest(cache)==row['response_sha256']
  assert cache['finish_reason']=='stop'
  assert json.loads(cache['content'])['translation']==result['translation']
  assert row['billing']['prompt_tokens']==row['prompt_tokens'] and row['billing']['completion_tokens']==row['completion_tokens']
 recalculated=TranslationQualityEvaluator().evaluate(results)
 summary=json.loads((path/'summary.json').read_text())
 assert recalculated['groups']==summary['groups']
 archive=ROOT/'datasets/flores200'
 en=(archive/'dev/eng_Latn.dev').read_text().splitlines();zh=(archive/'dev/zho_Hans.dev').read_text().splitlines()
 assert len(en)==len(zh)==997
 for r in inputs:
  i=r['source_line']-1;a,b=(en,zh) if r['direction']=='en-zh' else (zh,en)
  assert r['source']==a[i] and r['references']==[b[i]] and r['official_split']=='dev'
 cost=dict(charged_usd=sum(r['billing']['quota_usd'] for r in requests),
  estimated_cny_at_display_rate=sum(r['estimated_display_cny'] for r in requests),
  conservative_cny=sum(r['charged_or_reserved_cny'] for r in requests),budget_cny=5,
  invoices_pending=0,calls=40,retries=0,prompt_tokens=sum(r['prompt_tokens'] for r in requests),
  completion_tokens=sum(r['completion_tokens'] for r in requests),
  groups=dict(Counter(r['billing']['group'] for r in requests)),
  displayed_cny_per_usd=7.3,budget_cny_per_usd=8,
  interpretation='Matched proxy quota debit. CNY converted using platform displayed rate, not payment receipt.')
 assert cost['conservative_cny']<=5
 save(OUT/'cost_summary.json',cost)
 save(OUT/'verification.json',dict(updated_at=now(),records=40,pairs=20,coverage_match=True,
  original_source_reference_unchanged=True,official_dev_lines_match=True,devtest_used=False,
  saved_request_response_match=True,all_billing_ids_matched=True,all_finish_reasons_stop=True,
  duplicate_paid_requests=0,recomputed_corpus_scores_match=True,
  summary_sha256=hashlib.sha256((path/'summary.json').read_bytes()).hexdigest()))
 save(OUT/'status.json',dict(stage='complete',updated_at=now(),requests=40,failures=0,evaluation_dir=str(path),cost=cost))
 service.cleanup()
 print(json.dumps(cost,ensure_ascii=False,indent=2))

if __name__=='__main__':
 with (OUT/'worker.lock').open('a') as worker, (OUT/'billing/budget.lock').open('a') as lock:
  fcntl.flock(worker,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  finalize()
