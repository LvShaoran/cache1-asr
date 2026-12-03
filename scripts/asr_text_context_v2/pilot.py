"""Eight-case, frozen text-only development trial; no paid retries."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
from urllib.parse import urlsplit
import requests

BASE = Path('/data/lsr/dataflow')
HERE = Path(__file__).resolve().parent
ROOT = BASE/'evidence/capacity/asr_text_context_v2'
OLD = BASE/'evidence/capacity/asr_step_one/runs/59188bbf3f08ec5c130b'
PREVIOUS_TRIAL = ROOT/'runs/cb4015883b4a6d557c25'
PAGES = [3, 9, 27, 40, 46, 47, 76, 92]
sys.path.insert(0, str(BASE/'scripts/asr_step_one'))
from metered_context import MeteredContext, BudgetStop, digest, save

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check_schema(value, schema, path='$'):
    types = {'object':dict, 'array':list, 'string':str, 'integer':int}
    if 'type' in schema and type(value) is not types[schema['type']]:
        raise ValueError(path+': wrong type')
    if 'const' in schema and value != schema['const']: raise ValueError(path+': const')
    if 'enum' in schema and value not in schema['enum']: raise ValueError(path+': enum')
    if isinstance(value, dict):
        if not set(schema.get('required', [])) <= set(value): raise ValueError(path+': missing keys')
        if schema.get('additionalProperties') is False and set(value)-set(schema['properties']):
            raise ValueError(path+': extra keys')
        for k,v in value.items(): check_schema(v, schema['properties'][k], path+'.'+k)
    if isinstance(value, list):
        if not schema.get('minItems',0) <= len(value) <= schema.get('maxItems',10**9): raise ValueError(path+': length')
        for i,v in enumerate(value): check_schema(v, schema['items'], path+f'[{i}]')
    if type(value) is int and value < schema.get('minimum',value): raise ValueError(path+': minimum')
    if type(value) is int and value > schema.get('maximum',value): raise ValueError(path+': maximum')

def score_summary(c):
    """Ordinal text scores only; reject contradictions without changing scores."""
    a,b=c['score_A'],c['score_B']; delta=a-b
    if any(type(x) is not int or not 0<=x<=4 for x in (a,b)):
        raise ValueError('Scores must be integers in [0,4]')
    if c['audio_check']=='REPETITION_OR_RESTART' and abs(delta)>1:
        raise ValueError(f'Repetition score violation: A={a}, B={b}, delta={delta}; raw scores retained, no clipping')
    needs_specific=(abs(delta)>=2 or any(x in (0,1,4) for x in (a,b))
                    or c['audio_check']=='REPETITION_WITH_CONTENT_CONSTRAINT')
    if needs_specific and (c['basis'] not in ('EXPLICIT_CLUE','LANGUAGE_CONSTRAINT') or
                           c['evidence_source']!='TEXT' or not c['evidence']):
        raise ValueError('Scores/content exception require specific quoted evidence')
    if 4 in (a,b) and c['basis']!='EXPLICIT_CLUE':
        raise ValueError('Score 4 requires explicit disambiguating clue')
    bands={0:'EXPLICIT_CONFLICT',1:'POSSIBLE_CONFLICT',2:'INSUFFICIENT',3:'REASONABLY_SUPPORTED',4:'EXPLICIT_SUPPORT'}
    return dict(score_A=a,score_B=b,delta=delta,abs_delta=abs(delta),threshold=2,
        threshold_preference='A' if delta>=2 else 'B' if delta<=-2 else 'NONE',
        score_A_interpretation=bands[a],score_B_interpretation=bands[b],
        requires_specific_evidence=needs_specific,calibrated=False,
        audio_support_prediction=None,final_verdict=None)

def validate(raw, payload, schema):
    parsed = json.loads(raw)
    check_schema(parsed, schema)
    result = copy.deepcopy(parsed)
    c = result['context_support']; scored=parsed['schema_version']=='text-context-screen-v2.3'
    derived=score_summary(c) if scored else None
    j = c.get('judgment')
    if len(c['reason']) > 160 or not c['reason'].strip(): raise ValueError('reason length')
    if j in ('SUPPORT_A','SUPPORT_B') and c['preference'] != j[-1]: raise ValueError('direction mismatch')
    if j == 'BOTH_CONFLICT' and c['preference'] != 'NONE': raise ValueError('conflict preference')
    strong = derived['requires_specific_evidence'] if scored else j in ('SUPPORT_A','SUPPORT_B','BOTH_CONFLICT')
    if strong and (c['evidence_source'] != 'TEXT' or c['basis'] not in ('EXPLICIT_CLUE','LANGUAGE_CONSTRAINT')):
        raise ValueError('strong conclusion without specific text basis')
    if (c['evidence_source'] == 'TEXT') != bool(c['evidence']): raise ValueError('source/evidence mismatch')
    views = {v['turn_id']:v for v in payload['context_views']}
    audit = []
    for e in c['evidence']:
        if e['turn_id'] not in views or not e['quote']: raise ValueError('unknown view or empty quote')
        v = views[e['turn_id']]; text = v['text']; quote = e['quote']; original = e['range'][:]
        positions = [i for i in range(len(text)) if text.startswith(quote,i)]
        if len(positions) != 1: raise ValueError('missing or nonunique quote')
        a,b = e['range']; exact = 0 <= a < b <= len(text) and text[a:b] == quote
        if not exact: a,b = positions[0],positions[0]+len(quote); e['range'] = [a,b]
        s,t = v['target_range']; overlap = max(a,s)<min(b,t) or (s==t and a<s<b)
        outside = ''.join(text[i] for i in range(a,b) if not s<=i<t)
        audit.append(dict(turn_id=e['turn_id'],original_range=original,resolved_range=[a,b],
                          relocated=not exact,overlaps_target=overlap,target_external_text=outside,
                          has_external_content=any(x.isalnum() for x in outside),inference_verified=False))
    if strong and not any(x['has_external_content'] for x in audit):
        raise ValueError('strong conclusion cites only candidate itself')
    checked=dict(parsed=result,citation_audit=audit,structural_valid=True,inference_verified=False)
    if scored: checked['derived_scores']=derived
    return checked

class TrialTransport(MeteredContext):
    def __init__(self, endpoint, key, directory, old_spend):
        self.api_url=endpoint; self.key=key; self.out=Path(directory); self.out.mkdir(parents=True,exist_ok=True)
        self.session=requests.Session(); u=urlsplit(endpoint)
        if u.scheme not in ('http','https') or not u.hostname or u.username or u.password or u.query:
            raise ValueError('Credential-free configured endpoint required')
        self.origin=u.scheme+'://'+u.netloc
        self.configs=dict(temperature=0,max_completion_tokens=2048,reasoning_effort='low')
        self.policy=dict(version='text-v2.3-trial-1',budget_cny=round(20-old_spend,6),max_requests=len(PAGES),retries=0,
            cumulative_budget_cny=20,prior_spend_cny=old_spend,prior_ledger_sha256=sha(OLD/'billing/ledger.json'),
            previous_trial_ledger_sha256=sha(PREVIOUS_TRIAL/'billing/ledger.json'),
            model=self.model_name,configs=self.configs,quota_per_cny=500000,input_quota_per_token_bound=12.5,
            output_quota_per_token_bound=45,group_ratio_bound=6,input_bound='max(32768, UTF-8 bytes plus 4096)',
            endpoint_sha256=digest(endpoint))
        p=self.out/'ledger.json'
        if p.exists():
            if json.loads(p.read_text())['policy'] != self.policy: raise BudgetStop('Trial budget policy changed')
        else: save(p,dict(policy=self.policy,requests=[]))


def credentials():
    values=dict(os.environ)
    for line in (BASE/'DataFlow/.env.core_speech_rag').read_text().splitlines():
        parts=shlex.split(line,comments=True)
        if parts and parts[0]=='export': parts=parts[1:]
        if not parts: continue
        if len(parts)!=1 or '=' not in parts[0]: raise ValueError('Literal env assignment required')
        k,v=parts[0].split('=',1); values[k]=v
    if values['DF_RAG_LLM_MODEL']!='gpt-5.6-sol': raise ValueError('Model alias changed')
    return values['DF_RAG_LLM_API_URL'],values[values.get('DF_RAG_LLM_KEY_ENV','DF_RAG_LLM_API_KEY')]


def prepare():
    records=[json.loads(x) for x in (ROOT/'requests.draft.jsonl').read_text().splitlines()]
    mappings=json.loads((ROOT/'mapping.private.json').read_text())
    by_id={r['request_id']:r for r in records}
    selected=[m for page in PAGES for m in mappings if m['page_index']==page]
    assert len(selected)==len(PAGES)
    prior_paths=[OLD/'billing/ledger.json',PREVIOUS_TRIAL/'billing/ledger.json']
    prior_rows=[r for p in prior_paths for r in json.loads(p.read_text())['requests']]
    assert all(r['status']=='complete' and not r.get('invoice_pending',True) for r in prior_rows)
    old_spend=round(sum(r['charged_or_reserved_cny'] for r in prior_rows),6)
    assert old_spend==11.191364
    files=[ROOT/x for x in ['prompt.md','system_message.txt','output.schema.json','requests.draft.jsonl','mapping.private.json','preparation.json','scoring_rules.json']]
    files += [HERE/'pilot.py',BASE/'scripts/asr_step_one/metered_context.py',BASE/'scripts/speech_translation_evaluation/pilot_budget_serving.py']+prior_paths
    protocol=dict(version='text-v2.3-trial-1',pages=PAGES,model='gpt-5.6-sol',count=len(PAGES),
        selection='Predetermined development diagnostics: collocation, name, semantics, aircraft model ambiguity, three prior text/q0 conflicts, dialect case. Not random or independent evaluation.',
        source_run=str(OLD),selected=selected,prior_spend_cny=old_spend,cumulative_cap_cny=20,
        additional_cap_cny=round(20-old_spend,6),paid_retries=0,
        validation='Strict schema and consistency; exact/unique quotations with audited relocation; target overlap permitted but self-only strong evidence rejected; valid quotation does not certify inference.',
        stop='Stop on first invalid or incomplete response; no automatic paid retry.',
        inputs='Original anonymous payloads, no human labels, q0, earlier answers or expected winner. New24 excluded.',
        files_sha256={str(p):sha(p) for p in files})
    run=ROOT/'runs'/digest(protocol)[:20]; run.mkdir(parents=True,exist_ok=True)
    if (run/'protocol.json').exists(): assert json.loads((run/'protocol.json').read_text())==protocol
    else:
        save(run/'protocol.json',protocol)
        (run/'frozen').mkdir()
        for p in files:
            name=('previous_trial_ledger.json' if p==PREVIOUS_TRIAL/'billing/ledger.json' else p.name)
            (run/'frozen'/name).write_bytes(p.read_bytes())
        (run/'previous_report_v2_1.md').write_bytes((ROOT/'report.md').read_bytes())
        save(run/'requests.json',[by_id[m['request_id']] for m in selected])
    return run,protocol,by_id


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--execute',action='store_true'); args=parser.parse_args()
    run,protocol,by_id=prepare(); print('RUN '+str(run),flush=True)
    if not args.execute: return
    endpoint,key=credentials(); transport=TrialTransport(endpoint,key,run/'billing',protocol['prior_spend_cny'])
    schema=json.loads((run/'frozen/output.schema.json').read_text()); rows=[]; failure=None
    try:
        for m in protocol['selected']:
            req=by_id[m['request_id']]['request']
            assert req['model']==transport.model_name
            assert {k:req[k] for k in transport.configs}==transport.configs
            assert digest(req)==m['request_id']
            print('START page '+str(m['page_index']),flush=True)
            raw=transport._one(req['messages'][1]['content'],req['messages'][0]['content'])
            try: checked=validate(raw,json.loads(req['messages'][1]['content']),schema)
            except (ValueError,KeyError,TypeError) as exc:
                rows.append(dict(**m,status='INVALID',raw=raw,error=str(exc))); raise BudgetStop('Invalid output; no retry')
            rows.append(dict(**m,status='VALID',raw=raw,**checked))
            save(run/'results.json',rows)
            print('DONE page '+str(m['page_index'])+' '+str(checked.get('derived_scores',checked['parsed']['context_support'])),flush=True)
    except BudgetStop as exc:
        failure=str(exc); print('STOP '+failure,flush=True)
    finally:
        save(run/'results.json',rows)
        try: ledger=transport.reconcile()
        except BudgetStop as exc:
            ledger=json.loads((run/'billing/ledger.json').read_text()); print('BILLING '+str(exc),flush=True)
        total=round(sum(r['charged_or_reserved_cny'] for r in ledger['requests']),6)
        save(run/'cost_summary.json',dict(requests=len(ledger['requests']),complete=sum(r['status']=='complete' for r in ledger['requests']),
            invoice_pending=sum(r.get('invoice_pending',True) for r in ledger['requests']),
            charged_or_reserved_cny=total,prior_spend_cny=protocol['prior_spend_cny'],
            cumulative_charged_or_reserved_cny=round(total+protocol['prior_spend_cny'],6),cumulative_cap_cny=20,paid_retries=0))
        prep=json.loads((run/'frozen/preparation.json').read_text())
        save(run/'verification.json',dict(finished_at=datetime.now(timezone.utc).isoformat(),valid_outputs=sum(r['status']=='VALID' for r in rows),
            failure=failure,source_hashes_unchanged=all(sha(p)==h for p,h in prep['source_files_sha256'].items()),
            frozen_files_unchanged=all(sha(p)==h for p,h in protocol['files_sha256'].items()),audio_calls=0,new24_included=False))
        print('FINISHED '+json.dumps(dict(valid=len(rows),reserved_or_charged=total,failure=failure)),flush=True)

if __name__=='__main__': main()
