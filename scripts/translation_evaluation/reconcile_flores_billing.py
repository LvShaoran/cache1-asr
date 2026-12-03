"""Read-only provider billing reconciliation; never POST or repeat inference."""
import fcntl,json
from run_flores_pilot import OUT,config
from budget_serving import BudgetServing,BudgetStop,digest,save
with (OUT/'worker.lock').open('a') as worker:
 fcntl.flock(worker,fcntl.LOCK_EX|fcntl.LOCK_NB)
 url,key=config();service=BudgetServing(url,key,OUT/'billing')
 with (OUT/'billing/budget.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  ledger=json.loads((OUT/'billing/ledger.json').read_text())
  for row in ledger['requests']:
   if row['status']=='complete':continue
   path=OUT/'billing'/(row['request_sha256']+'.json')
   if row['status']!='reserved' or not path.is_file():raise BudgetStop('No complete response to reconcile; no inference attempted')
   cache=json.loads(path.read_text())
   if digest(cache)!=row['response_sha256']:raise BudgetStop('Response digest mismatch')
   billed=service._billed(cache['request_ids'])
   if billed is None:raise BudgetStop('Matching billing unavailable')
   charge=billed['quota_usd']*8
   if (charge>row['reserved_cny'] or cache['usage']['prompt_tokens']>row['prompt_tokens_bound']
       or cache['usage']['completion_tokens']>row['max_completion_tokens']):raise BudgetStop('Bound violation')
   row.update(status='complete',billing=billed,charged_or_reserved_cny=charge,
              estimated_display_cny=billed['quota_usd']*row['pricing']['displayed_cny_per_usd'],reconciled_without_inference=True)
   save(OUT/'billing/ledger.json',ledger)
   print('Reconciled saved response; additional model calls=0; billed USD=',billed['quota_usd'])
 service.cleanup()
