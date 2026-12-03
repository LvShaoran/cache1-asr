"""Frozen, gold-free screening predictions; never alter final verdicts."""
import math

VERSION = 'screening-v1'
MARGIN = 0.03
METHODS = ('literal', 'nll', 'full_no_nll', 'full_with_nll')
ALARM = 'SUSPECTED_ERROR'
QUIET = 'NO_ALARM'
UNKNOWN = 'INSUFFICIENT_EVIDENCE'
RULE_TABLE = [
    {'id':'L1','method':'literal','condition':'raw target reference != hypothesis','audio':ALARM,'context':'NOT_ASSESSED','meaning':'literal mismatch proxy, not verified acoustic error'},
    {'id':'N1','method':'nll','condition':'finite whole-sentence delta > 0.03','audio':ALARM,'context':'NOT_ASSESSED','meaning':'relative q0 preference predicts local error; localization not established'},
    {'id':'N0','method':'nll','condition':'finite delta <= 0.03','audio':QUIET,'context':'NOT_ASSESSED','meaning':'this baseline did not trigger; not proof of correctness'},
    {'id':'N?','method':'nll','condition':'q0 missing or nonfinite','audio':UNKNOWN,'context':'NOT_ASSESSED'},
    {'id':'F0','method':'full*','priority':0,'condition':'cached deterministic format equivalence','audio':QUIET,'context':QUIET,'meaning':'exempt text difference only; common audio errors remain undetected'},
    {'id':'F1','method':'full*','priority':1,'condition':'canonical single-reading pronunciation identical','audio':QUIET,'meaning':'do not penalize spelling through q0; shared pronunciation audio support NOT_ESTABLISHED'},
    {'id':'F2','method':'full_with_nll','priority':2,'condition':'not equivalent/homophone AND delta > 0.03 AND locatable discriminating context favors hypothesis','audio':UNKNOWN,'meaning':'cross-modality evidence conflict; postpone alarm, no claim context overrides actual pronunciation'},
    {'id':'F3','method':'full_with_nll','priority':3,'condition':'not equivalent/homophone AND delta > 0.03 AND no F2 conflict','audio':ALARM,'meaning':'q0 adds a provisional AUDIO_MISMATCH alarm'},
    {'id':'F4','method':'full_with_nll','priority':4,'condition':'not equivalent/homophone AND delta < -0.03','audio':QUIET,'meaning':'no alarm, both-wrong possibility retained'},
    {'id':'F5','method':'full_with_nll','priority':5,'condition':'not equivalent/homophone AND abs(delta)<=0.03 or missing q0','audio':UNKNOWN,'meaning':'score abstention does not mean BOTH_COMPATIBLE'},
    {'id':'F6','method':'full_no_nll','priority':2,'condition':'not equivalent/homophone','audio':UNKNOWN,'meaning':'NLL branch disabled; text alone cannot predict measured pronunciation mismatch'},
    {'id':'C1','method':'full*','condition':'locatable discriminating context excludes hypothesis AND all cited cues explicitly ASR-visible AND canonical identical pronunciation','context':ALARM,'meaning':'CONTEXT_WORD_CHOICE prediction; citation entailment and pronunciation need independent checking'},
    {'id':'C2','method':'full*','condition':'valid context favors hypothesis or explains both','context':QUIET,'meaning':'text rule did not find exclusion; not final correctness'},
    {'id':'C3','method':'full*','condition':'otherwise, including exclusion with unknown/posthoc visibility, nonhomophone or insufficient context','context':UNKNOWN,'meaning':'retain candidate context exclusion and reason; unavailable cue not charged to ASR'},
]
SAMPLING = {
    'version':'agreement-sampling-v1', 'population':'recordings containing the 56 confirmed HYPOTHESIS_ONLY/BOTH_COMPATIBLE differences',
    'deduplicate':'audio SHA256; retain all recording IDs/paths and linked differences; assert identical full transcript pairs',
    'alignment':'rapidfuzz Levenshtein opcodes, original Unicode characters, deterministic tie breaking',
    'raw_segments':'maximal equal opcode runs with >=2 alphanumeric/Han characters',
    'normalized_segments':'same punctuation/whitespace removal as cached step-one; preserve .-+/%:; retain index map; equal normalized runs whose raw substrings differ',
    'selection':'one raw and at most one normalized-only segment per recording, smallest SHA256(seed,audio_sha,kind,ranges,text); no NLL/model/gold severity ranking',
    'seed':'agreement-audit-v1', 'full_audio':'all deduplicated recordings available; separate shared-omission judgment per recording',
    'times':'cached dual character forced-alignment union only if exact character coverage valid; otherwise null; whole recording always available',
    'denominators':'raw and normalized-only fragments separately; common-omission recordings separately; never add to experiment A denominator 56'
}

def result(state, rule, sources=(), detail=None):
    return {'status':state,'rule_ids':[rule],'evidence_sources':list(sources),'detail':detail}

def context_features(f):
    c=f['context']; mapping=f['mapping']
    citations=c.get('citations',[])
    judgment=c.get('usable_judgment','INSUFFICIENT')
    # Only mechanically validated, non-fluency citations can provide a conflict.
    letter=next((k for k,v in mapping.items() if v=='hypothesis'),None) if judgment=='HYPOTHESIS_ONLY' else next((k for k,v in mapping.items() if v=='reference'),None)
    target='NEITHER' if judgment=='BOTH_CONFLICT' else letter
    relevant=[e for e in citations if e.get('citation_verified') is True and e.get('kind') not in ('FLUENCY','CONSISTENT_SPELLING') and e.get('supports')==target]
    valid=f['text_status']=='SUCCESS' and c.get('citation_validation')=='PASSED' and bool(relevant)
    excludes=valid and judgment in ('REFERENCE_ONLY','BOTH_CONFLICT')
    visible=bool(relevant) and all(e.get('asr_visible') is True for e in relevant)
    return judgment,valid,excludes,visible,relevant

def predict(f,method):
    if set(f)!={'candidate_id','raw_reference','raw_hypothesis','form','q0','context','mapping','text_status'}:
        raise ValueError('strict gold-free input schema required')
    if method not in METHODS:raise ValueError('unknown method')
    q=f['q0'];r=q.get('reference_score');h=q.get('hypothesis_score')
    finite=all(type(x) in (int,float) and math.isfinite(x) for x in (r,h))
    delta=h-r if finite else None
    homophone=f['form']['pronunciation_relation']=='IDENTICAL_PRONUNCIATION'
    equiv=f['form']['format_relation']=='DETERMINISTIC_EQUIVALENT'
    j,valid,excludes,visible,citations=context_features(f)
    ctx=result(QUIET,'NOT_ASSESSED')
    if method=='literal':
        audio=result(ALARM if f['raw_reference']!=f['raw_hypothesis'] else QUIET,'L1',['raw_target_strings'])
    elif method=='nll':
        audio=result(UNKNOWN if not finite else ALARM if delta>MARGIN else QUIET,'N?' if not finite else 'N1' if delta>MARGIN else 'N0',['cached_full_sentence_q0'])
    elif equiv:
        audio=result(QUIET,'F0',['cached_text_form']);ctx=result(QUIET,'F0',['cached_text_form'])
    else:
        if homophone:audio=result(QUIET,'F1',['canonical_pronunciation'],'No shared-pronunciation audio support is inferred')
        elif method=='full_no_nll':audio=result(UNKNOWN,'F6',[],'q0 disabled')
        elif not finite or abs(delta)<=MARGIN:audio=result(UNKNOWN,'F5',['cached_full_sentence_q0'])
        elif delta>MARGIN and valid and j=='HYPOTHESIS_ONLY':audio=result(UNKNOWN,'F2',['cached_full_sentence_q0','cached_text_context'],'Prediction-level conflict; not a final support label')
        elif delta>MARGIN:audio=result(ALARM,'F3',['cached_full_sentence_q0'])
        else:audio=result(QUIET,'F4',['cached_full_sentence_q0'])
        if excludes and visible and homophone:ctx=result(ALARM,'C1',['cached_text_context','canonical_pronunciation'])
        elif f['text_status']=='SUCCESS' and f['context'].get('citation_validation')=='PASSED' and j in ('HYPOTHESIS_ONLY','BOTH_EXPLAINABLE'):ctx=result(QUIET,'C2',['cached_text_context'])
        else:ctx=result(UNKNOWN,'C3',['cached_text_context'],{'exclusion_candidate':excludes,'ASR_visible_cues':visible,'pronunciation_identical':homophone})
    types=[]
    if audio['status']==ALARM:types.append('AUDIO_MISMATCH')
    if ctx['status']==ALARM:types.append('CONTEXT_WORD_CHOICE')
    overall=ALARM if types else UNKNOWN if UNKNOWN in (audio['status'],ctx['status']) else QUIET
    return {'method':method,'rule_version':VERSION,'status':overall,'audio':audio,'context':ctx,
            'predicted_error_types':types,'delta':delta if method in ('nll','full_with_nll') else None,
            'q0_used':method in ('nll','full_with_nll'),'audio_support':'NOT_ESTABLISHED',
            'common_error_possible':True,'is_final_verdict':False}
