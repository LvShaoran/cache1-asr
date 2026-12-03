"""Prepare reviewable v2 prompt/schema and 120 gold-free requests. No network."""
import ast
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
HERE=Path(__file__).resolve().parent
BASE=Path('/data/lsr/dataflow')
SOURCE=BASE/'evidence/capacity/asr_step_one/runs/59188bbf3f08ec5c130b'
OUT=BASE/'evidence/capacity/asr_text_context_v2'
def digest(b):return hashlib.sha256(b).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def enum(s):return {'type':'string','enum':s.split()}
def string():return {'type':'string'}
def obj(properties):return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}
def array(items,max_items=None):
    r={'type':'array','items':items}
    if max_items is not None:r['maxItems']=max_items
    return r

def schema():
    return obj({'schema_version':{'const':'text-context-screen-v2.3','type':'string'},
      'semantic_attributes':obj({'entity_type':enum('NONE PERSON LOCATION ORGANIZATION PRODUCT EVENT WORK OTHER_ENTITY MIXED UNKNOWN'),
       'quantitative_type':enum('NOT_QUANTITATIVE NUMBER MONEY DATE TIME PERCENTAGE MEASUREMENT PHONE_OR_IDENTIFIER MIXED UNKNOWN'),
       'linguistic_functions':array(enum('NEGATION MODALITY STATUS_CHANGE TEMPORAL_RELATION QUANTIFIER DISFLUENCY FUNCTION_WORD CONTENT_WORD CODE_SWITCHING ABBREVIATION OTHER')),
       'format_type':array(enum('NUMERAL_STYLE PUNCTUATION CAPITALIZATION WHITESPACE FULL_HALF_WIDTH URL EMAIL UNIT_STYLE SCRIPT_VARIANT DISFLUENCY_STYLE OTHER'))}),
      'context_support':obj({
        'score_A':{'type':'integer','minimum':0,'maximum':4},
        'score_B':{'type':'integer','minimum':0,'maximum':4},
        'basis':enum('EXPLICIT_CLUE LANGUAGE_CONSTRAINT NATURALNESS_ONLY NONE'),
        'evidence_source':enum('TEXT NONE'),
        'evidence':array(obj({'turn_id':string(),'quote':string(),'range':{'type':'array','items':{'type':'integer','minimum':0},'minItems':2,'maxItems':2}}),3),
        'reason':string(),
        'audio_check':enum('REPETITION_OR_RESTART REPETITION_WITH_CONTENT_CONSTRAINT NONE')})})

def main():
    OUT.mkdir(exist_ok=True)
    prompt=(HERE/'prompt.md').read_text();sc=schema()
    # The prompt now lists the complete contract and an example. Keep JSON Schema
    # as a local validator artifact instead of repeating it in every request.
    system=prompt
    manifest=json.loads((SOURCE/'manifest.json').read_text());cases=[c for c in manifest if c['cohort']=='DEVELOPMENT'];assert len(cases)==120
    requests=[];mapping=[];source_hashes={}
    for i,c in enumerate(cases,1):
        path=SOURCE/'text'/f"{c['candidate_id']}.json";b=path.read_bytes();source_hashes[str(path)]=digest(b)
        record=json.loads(b);payload=record['payload']
        assert set(payload)=={'candidates','context_views','task'}
        assert set(payload['candidates'])=={'A','B'}
        assert record['mapping'] in ({'A':'reference','B':'hypothesis'},{'A':'hypothesis','B':'reference'})
        for v in payload['context_views']:
            assert set(v)<= {'turn_id','text','target_range','marked_text','speaker','start_sec','end_sec','asr_visible','source','source_trust'}
            side=record['mapping']['A' if v['turn_id']=='view_1' else 'B']
            a,z=v['target_range'];assert v['text']==c[side] and v['text'][a:z]==c['span'][side+'_span']
        # Exact same payload, model settings and ordering as old text batch.
        request={'model':'gpt-5.6-sol','temperature':0,'max_completion_tokens':2048,'reasoning_effort':'low',
                 'messages':[{'role':'system','content':system},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}]}
        rid=digest(json.dumps(request,ensure_ascii=False,sort_keys=True).encode())
        requests.append({'request_id':rid,'request':request})
        mapping.append({'request_id':rid,'candidate_id':c['candidate_id'],'page_index':c['page_index'],'mapping':record['mapping']})
    save(OUT/'output.schema.json',sc);(OUT/'prompt.md').write_text(prompt);(OUT/'system_message.txt').write_text(system)
    (OUT/'requests.draft.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in requests))
    save(OUT/'mapping.private.json',mapping)
    old_tree=ast.parse((SOURCE/'core_snapshot.py').read_text());old_prompt=next(ast.literal_eval(n.value) for n in old_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PROMPT' for t in n.targets))
    assert digest(old_prompt.encode())==json.loads((SOURCE/'protocol.json').read_text())['prompt_sha256']
    (OUT/'previous_prompt.txt').write_text(old_prompt)
    save(OUT/'scoring_rules.json',{'version':'text-score-rules-v1','score_range':[0,4],
      'score_type':'integer_ordinal_not_calibrated_probability','delta':'score_A - score_B',
      'preference_threshold':2,'threshold_comparison':'abs(delta) >= threshold',
      'repetition_max_abs_delta':1,'repetition_cap_applies_to':'REPETITION_OR_RESTART',
      'repetition_exception':'REPETITION_WITH_CONTENT_CONSTRAINT requires specific independent content evidence; model assertion remains unverified',
      'invalid_policy':'Preserve raw response and scores; validation error, no clipping and no usable screening preference',
      'final_audio_support':None,'combine_with_q0':'Keep separate; no addition or automatic override'})
    save(OUT/'preparation.json',{'prepared_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'version':'text-context-screen-v2.3','status':'DRAFT_READY_NOT_EXECUTED','count':120,'new24_included':False,
      'source_run':str(SOURCE),'model':'gpt-5.6-sol','model_settings':{'temperature':0,'max_completion_tokens':2048,'reasoning_effort':'low'},
      'input_policy':'Same old 120 anonymous text payloads, same A/B order. No human annotations/clarifications, q0 scores, old model answers, candidate sources or expected winners in requests.',
      'development_exposure':'Prompt design informed by known development issues; new outputs are development rerun, not independent test.',
      'prompt_sha256':digest(prompt.encode()),'system_message_sha256':digest(system.encode()),'requests_sha256':digest((OUT/'requests.draft.jsonl').read_bytes()),
      'scoring_rules_sha256':digest((OUT/'scoring_rules.json').read_bytes()),
      'source_files_sha256':source_hashes,'source_files_unchanged':all(digest(Path(p).read_bytes())==h for p,h in source_hashes.items()),
      'new_model_calls':0,'spend_cny':0,'billing_policy':'Reuse metered transport when executing. No paid retries; fresh requests require ledger reservation. Previous 20 CNY budget is not silently reset.',
      'next_execution_checks':['Freeze accepted prompt and schema hash before requests','Validate schema and source quotations; preserve raw response; failure is not INSUFFICIENT','Check observed output length; do not secretly increase frozen tokens or rewrite prompt mid-batch','Report preference coverage separately from strong support and from error precision']} )
    print(json.dumps({'prepared':str(OUT),'requests':len(requests),'calls':0,'prompt_chars':len(prompt),'system_chars':len(system)},ensure_ascii=False))
if __name__=='__main__':main()
