"""Deterministic evidence-to-label mapping, independently rerunnable from caches."""
import json
from pathlib import Path


def rules():
    return json.loads((Path(__file__).parent/'resources/decision_rules.json').read_text())


def decide(case,audio_record,config,provider=None):
    e=case['evidence'];relation=case['difference_relation'];reasons=[]
    value=dict(attribution='UNRESOLVED_CONFLICT',content_fidelity='UNRESOLVED',
               application_fidelity='UNVERIFIABLE' if relation['semantic_relation']=='REFERENT_UNVERIFIABLE' else 'NOT_APPLICABLE',
               human_review_required=True,review_reason_codes=[])
    case['accepted_audio_evidence']=False
    if provider is not None:
        value['application_fidelity']=provider['application_fidelity']
    if audio_record is None or audio_record['status']!='SUCCESS':
        # No successful audio observation is different from a heard-but-uncertain one.
        e['audio_support']='NOT_EVALUATED'
        failed=audio_record is not None and audio_record['status']=='FAILED'
        e['overall_evidence_status']='PROCESSING_FAILED' if failed else 'UNRESOLVED'
        value['attribution']='PROCESSING_ERROR' if failed else 'UNRESOLVED_CONFLICT'
        reasons.append('AUDIO_PROCESSING_FAILED' if failed else 'AUDIO_NOT_EVALUATED')
    else:
        result=audio_record['result'];support=result['audio_support'];score=result['confidence']
        e['audio_support']=support
        if support=='UNCERTAIN' or score is None or score<config.audio_confidence_threshold:
            e['overall_evidence_status']='UNRESOLVED';reasons.append('AUDIO_EVIDENCE_UNCERTAIN')
        else:
            context=e['context_support'];external=e['external_support']
            context_conflict=context=='CONFLICTING' or (support=='REFERENCE_ONLY' and context=='HYPOTHESIS_ONLY') or (support=='HYPOTHESIS_ONLY' and context=='REFERENCE_ONLY')
            external_conflict=(support=='REFERENCE_ONLY' and external=='HYPOTHESIS_ONLY') or (support=='HYPOTHESIS_ONLY' and external=='REFERENCE_ONLY')
            homophone_conflict=relation['pronunciation_relation']=='IDENTICAL_PRONUNCIATION' and support in ('REFERENCE_ONLY','HYPOTHESIS_ONLY')
            audit_conflict=case.get('consistency_hypothesis_mismatch',False) and support in ('HYPOTHESIS_ONLY','BOTH_COMPATIBLE')
            if context_conflict or external_conflict or homophone_conflict or audit_conflict:
                e['overall_evidence_status']='CONFLICTING';reasons.append('MODEL_DISAGREEMENT')
            else:
                mapping=rules()['mappings'][support.lower()]
                value.update(mapping);case['accepted_audio_evidence']=True
                e['overall_evidence_status']='UNDERDETERMINED' if support=='BOTH_COMPATIBLE' else 'SUFFICIENT'
                if support=='BOTH_COMPATIBLE':
                    if external in ('REFERENCE_ONLY','HYPOTHESIS_ONLY'):
                        value['attribution']='CONTEXT_RESOLVED_REFERENCE' if external=='REFERENCE_ONLY' else 'CONTEXT_RESOLVED_HYPOTHESIS'
                        e['overall_evidence_status']='SUFFICIENT'
                    # A text model's intuition about context is not a verified entity identity.
                    elif context in ('REFERENCE_ONLY','HYPOTHESIS_ONLY'):
                        e['overall_evidence_status']='UNRESOLVED';value['attribution']='UNRESOLVED_CONFLICT'
                        reasons.append('CONTEXT_SUPPORT_REQUIRES_VERIFICATION')
                    elif any(v in ('MISSING','FAILED') for k,v in e['evidence_availability'].items()
                             if k in ('EXTERNAL_ENTITY_KNOWLEDGE','DOMAIN_KNOWLEDGE')):
                        # Missing optional identity resources are defined relative to available resources.
                        if case.get('external_evidence_obtainable'):
                            e['overall_evidence_status']='MISSING_BUT_OBTAINABLE';reasons.append('EXTERNAL_EVIDENCE_MISSING')
                if support in ('HYPOTHESIS_ONLY','NEITHER_COMPATIBLE'):
                    reasons.append('REFERENCE_ERROR_SUSPECTED')
    # Optional module failures are preserved; a valid acoustic observation remains visible.
    if case.get('module_failures'):reasons.append('AUXILIARY_PROCESSING_FAILED')
    value['review_reason_codes']=list(dict.fromkeys(reasons));value['human_review_required']=bool(reasons)
    case['evaluation']=value
    return value
