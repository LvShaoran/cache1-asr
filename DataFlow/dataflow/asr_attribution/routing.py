"""Evidence selection never promotes a text-only judgment to acoustic truth."""
from .validation import exact,member,members,explanation


def plan(case):
    requested=set(case['evidence']['required_evidence_types'])
    requested.update(('TEXT_PAIR','LOCAL_AUDIO'))
    if case['difference_relation']['semantic_relation']=='REFERENT_UNVERIFIABLE':
        requested.add('EXTERNAL_ENTITY_KNOWLEDGE')
    return sorted(requested)


def validate_provider(result):
    exact(result,('external_support','application_fidelity','evidence_ids','reason','available_types'))
    member(result['external_support'],'external_support')
    member(result['application_fidelity'],'application_fidelity')
    members(result['available_types'],'evidence_type')
    if not isinstance(result['evidence_ids'],list) or any(not isinstance(x,str) or not x for x in result['evidence_ids']):
        raise ValueError('Provider evidence ids required')
    if result['external_support'] in ('REFERENCE_ONLY','HYPOTHESIS_ONLY','BOTH_COMPATIBLE','NEITHER_COMPATIBLE') and not result['evidence_ids']:
        raise ValueError('External support needs actual resource references')
    explanation(result['reason'])
    return result
