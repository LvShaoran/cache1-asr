"""Complete the fixed 120-case development batch, reusing eight exact requests."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from urllib.parse import urlsplit
import requests
from pilot import BASE, HERE, ROOT, OLD, PREVIOUS_TRIAL, MeteredContext, BudgetStop, credentials, digest, save, sha, validate

TRIAL=ROOT/'runs/515e8d84e6c0adf44550'
PRIOR_LEDGERS=[OLD/'billing/ledger.json',PREVIOUS_TRIAL/'billing/ledger.json',TRIAL/'billing/ledger.json']

def prior_budget(paths):
    records=[r for p in paths for r in json.loads(p.read_text())['requests']]
    if any(r['status']!='complete' or r.get('invoice_pending',True) for r in records):
        raise BudgetStop('Earlier billing must be complete before a new batch')
    if len({r['request_sha256'] for r in records})!=len(records):
        raise BudgetStop('Prior ledgers contain duplicate paid request hashes')
    return round(sum(r['charged_or_reserved_cny'] for r in records),6)

class BatchTransport(MeteredContext):
    def __init__(self, endpoint, key, directory, protocol):
        self.api_url=endpoint;self.key=key;self.out=Path(directory);self.out.mkdir(parents=True,exist_ok=True)
        self.session=requests.Session();u=urlsplit(endpoint)
        if u.scheme not in ('http','https') or not u.hostname or u.username or u.password or u.query:
            raise ValueError('Credential-free endpoint required')
        self.origin=u.scheme+'://'+u.netloc
        self.configs=dict(temperature=0,max_completion_tokens=2048,reasoning_effort='low')
        self.policy=dict(version='text-v2.3-full-1',budget_cny=protocol['additional_cap_cny'],max_requests=112,retries=0,
            cumulative_budget_cny=20,prior_spend_cny=protocol['prior_spend_cny'],prior_ledger_hashes=protocol['prior_ledger_hashes'],
            model=self.model_name,configs=self.configs,quota_per_cny=500000,input_quota_per_token_bound=12.5,
            output_quota_per_token_bound=45,group_ratio_bound=6,input_bound='max(32768, UTF-8 bytes plus 4096)',endpoint_sha256=digest(endpoint))
        p=self.out/'ledger.json'
        if p.exists():
            if json.loads(p.read_text())['policy']!=self.policy:raise BudgetStop('Frozen budget policy changed')
        else:save(p,dict(policy=self.policy,requests=[]))


def verify_reuse(mapping, request, schema, trial=TRIAL):
    rid=mapping['request_id']
    if digest(request)!=rid:raise ValueError('Request digest changed')
    source_requests={r['request_id']:r['request'] for r in json.loads((trial/'requests.json').read_text())}
    if source_requests.get(rid)!=request:raise ValueError('Reuse request differs')
    records={r['request_id']:r for r in json.loads((trial/'results.json').read_text())}
    r=records[rid]
    for k in ['candidate_id','page_index','mapping']:
        if r[k]!=mapping[k]:raise ValueError('Reuse mapping differs')
    ledger=json.loads((trial/'billing/ledger.json').read_text())
    entry=next(x for x in ledger['requests'] if x['request_sha256']==rid)
    response=json.loads((trial/'billing'/f'{rid}.json').read_text())
    if entry['status']!='complete' or digest(response)!=entry['response_sha256'] or response['content']!=r['raw']:
        raise ValueError('Reuse response hash or content mismatch')
    checked=validate(r['raw'],json.loads(request['messages'][1]['content']),schema)
    if checked['parsed']!=r['parsed'] or checked['derived_scores']!=r['derived_scores']:raise ValueError('Reused validation differs')
    return dict(**mapping,status='VALID',raw=r['raw'],reused=True,reuse_source=str(trial),**checked)


def prepare():
    all_requests=[json.loads(x) for x in (ROOT/'requests.draft.jsonl').read_text().splitlines()]
    by_id={r['request_id']:r['request'] for r in all_requests}
    mapping=sorted(json.loads((ROOT/'mapping.private.json').read_text()),key=lambda r:r['page_index'])
    assert [m['page_index'] for m in mapping]==list(range(1,121)) and len(by_id)==120
    for m in mapping:assert digest(by_id[m['request_id']])==m['request_id']
    schema=json.loads((ROOT/'output.schema.json').read_text())
    assert schema['properties']['schema_version']['const']=='text-context-screen-v2.3'
    for name in ['prompt.md','system_message.txt','output.schema.json','scoring_rules.json']:
        assert (ROOT/name).read_bytes()==(TRIAL/'frozen'/name).read_bytes(),name+' changed since approved trial'
    reused=[]
    for r in json.loads((TRIAL/'results.json').read_text()):
        m=next(m for m in mapping if m['request_id']==r['request_id'])
        reused.append(verify_reuse(m,by_id[m['request_id']],schema))
    assert len(reused)==8
    spent=prior_budget(PRIOR_LEDGERS);assert spent==11.35524
    # Freeze the entire earlier trial and all preparation/code dependencies.
    files=[p for p in TRIAL.rglob('*') if p.is_file()]
    files += [ROOT/n for n in ['prompt.md','system_message.txt','output.schema.json','scoring_rules.json','requests.draft.jsonl','mapping.private.json','preparation.json']]
    files += [HERE/n for n in ['batch.py','pilot.py','test_batch.py']]
    files += [BASE/'scripts/asr_step_one/metered_context.py',BASE/'scripts/speech_translation_evaluation/pilot_budget_serving.py']+PRIOR_LEDGERS
    protocol=dict(version='text-v2.3-full-1',schema_version='text-context-screen-v2.3',count=120,model='gpt-5.6-sol',
        selection='All original 120 development differences, page order; new24 excluded',selected=mapping,
        reuse_source=str(TRIAL),reused_requests=[r['request_id'] for r in reused],new_requests=112,
        prior_spend_cny=spent,additional_cap_cny=round(20-spent,6),cumulative_cap_cny=20,
        prior_ledger_hashes={str(p):sha(p) for p in PRIOR_LEDGERS},
        failure_policy='Retain invalid complete model output and continue independent cases, with no correction/retry. Stop on uncertain/incomplete transport, budget or billing failure.',
        validation='Unchanged approved v2.3 schema, scores and citations; invalid is not INSUFFICIENT; no clipping; semantic entailment unverified.',
        inputs='Exact anonymous 120 payloads; no NLL, human labels, source identities or old answers sent.',
        paid_retries=0,files_sha256={str(p):sha(p) for p in files})
    run=ROOT/'runs'/digest(protocol)[:20]
    if (run/'protocol.json').exists():assert json.loads((run/'protocol.json').read_text())==protocol
    else:
        run.mkdir(parents=True);(run/'frozen').mkdir()
        save(run/'protocol.json',protocol);save(run/'requests.json',all_requests);save(run/'reused.json',reused)
        for p in files:
            # Content-addressed copies preserve duplicate filenames from multiple runs.
            target=run/'frozen/objects'/sha(p);target.parent.mkdir(exist_ok=True)
            if not target.exists():target.write_bytes(p.read_bytes())
        for name in ['prompt.md','system_message.txt','output.schema.json','scoring_rules.json','preparation.json']:
            (run/'frozen'/name).write_bytes((ROOT/name).read_bytes())
        (run/'previous_report_8.md').write_bytes((ROOT/'report.md').read_bytes())
        save(run/'results.json',reused)
    return run,protocol,by_id,schema,reused


def validate_record(mapping, request, raw, schema):
    try:
        checked=validate(raw,json.loads(request['messages'][1]['content']),schema)
        return dict(**mapping,status='VALID',raw=raw,reused=False,**checked)
    except (ValueError,KeyError,TypeError) as exc:
        return dict(**mapping,status='INVALID',raw=raw,reused=False,validation_error=str(exc),
                    usable_preference=None,inference_verified=False)


def write_status(run,protocol,rows,failure=None):
    ledger=json.loads((run/'billing/ledger.json').read_text())
    total=round(sum(r['charged_or_reserved_cny'] for r in ledger['requests']),6)
    save(run/'cost_summary.json',dict(new_requests=len(ledger['requests']),reused_requests=8,
        complete=sum(r['status']=='complete' for r in ledger['requests']),invoice_pending=sum(r.get('invoice_pending',True) for r in ledger['requests']),
        charged_or_reserved_cny=total,prior_spend_cny=protocol['prior_spend_cny'],
        cumulative_charged_or_reserved_cny=round(total+protocol['prior_spend_cny'],6),cumulative_cap_cny=20,paid_retries=0))
    save(run/'status.json',dict(updated_at=datetime.now(timezone.utc).isoformat(),returned=len(rows),
        valid=sum(r['status']=='VALID' for r in rows),invalid=sum(r['status']=='INVALID' for r in rows),
        missing_pages=sorted(set(range(1,121))-{r['page_index'] for r in rows}),failure=failure))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');ap.add_argument('--reconcile-only',action='store_true');args=ap.parse_args()
    run,protocol,by_id,schema,reused=prepare();print('RUN '+str(run),flush=True)
    if not (args.execute or args.reconcile_only):return
    endpoint,key=credentials();transport=BatchTransport(endpoint,key,run/'billing',protocol)
    with (run/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=reused[:];failure=None
        if args.reconcile_only:
            rows=json.loads((run/'results.json').read_text());transport.reconcile();write_status(run,protocol,rows);return
        try:
            for m in protocol['selected']:
                if m['request_id'] in protocol['reused_requests']:continue
                req=by_id[m['request_id']]
                assert req['model']==transport.model_name and all(req[k]==v for k,v in transport.configs.items())
                print('START page '+str(m['page_index']),flush=True)
                raw=transport._one(req['messages'][1]['content'],req['messages'][0]['content'])
                row=validate_record(m,req,raw,schema);rows.append(row)
                save(run/'results.json',sorted(rows,key=lambda r:r['page_index']));write_status(run,protocol,rows)
                print('DONE '+str(m['page_index'])+' '+row['status']+' total='+str(len(rows)),flush=True)
        except BudgetStop as exc:
            failure=str(exc);print('STOP '+failure,flush=True)
        finally:
            # Responses in a previously completed partial run remain in billing cache;
            # walking page order above revalidates them without a new inference call.
            save(run/'results.json',sorted(rows,key=lambda r:r['page_index']))
            try:transport.reconcile()
            except BudgetStop as exc:print('BILLING '+str(exc),flush=True)
            write_status(run,protocol,rows,failure)
            prep=json.loads((run/'frozen/preparation.json').read_text())
            save(run/'verification.json',dict(finished_at=datetime.now(timezone.utc).isoformat(),
                unchanged_dependencies=all(sha(p)==h for p,h in protocol['files_sha256'].items()),
                unchanged_original_120=all(sha(p)==h for p,h in prep['source_files_sha256'].items()),
                reused_exact_requests=8,new_audio_calls=0,new24_included=False,final_verdict_updated=False,failure=failure))
            print('FINISHED '+json.dumps(json.loads((run/'status.json').read_text())),flush=True)

if __name__=='__main__':main()
