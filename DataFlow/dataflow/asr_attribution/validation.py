"""Strict response validation: model output is data, never a decision rule."""
import math
from .schema import LABELS


def member(value, field):
    if not isinstance(value, str) or value not in LABELS[field]:
        raise ValueError('Invalid ' + field)
    return value


def members(values, field):
    if not isinstance(values, list) or len(values) != len(set(values)):
        raise ValueError('Invalid list ' + field)
    for value in values:
        member(value, field)
    return values


def exact(obj, fields):
    if not isinstance(obj, dict) or set(obj) != set(fields):
        raise ValueError('Response fields do not match contract')


def confidence(value):
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError('Invalid confidence')


def explanation(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Evidence explanation required')


def validate_audio(value):
    exact(value, ('audio_support', 'confidence', 'reason'))
    member(value['audio_support'], 'audio_support')
    if value['audio_support'] in ('NOT_EVALUATED', 'NOT_APPLICABLE'):
        raise ValueError('Audio judge must report an observation')
    confidence(value['confidence']); explanation(value['reason'])
    return value


def validate_consistency(value, duration):
    exact(value, ('status', 'confidence', 'reason', 'issues'))
    if value['status'] not in ('MISMATCH_FOUND', 'NO_MISMATCH_FOUND', 'UNCERTAIN'):
        raise ValueError('Invalid consistency status')
    confidence(value['confidence']); explanation(value['reason'])
    if not isinstance(value['issues'], list):
        raise ValueError('issues must be a list')
    if value['status'] == 'MISMATCH_FOUND' and not value['issues']:
        raise ValueError('Mismatch requires evidence')
    if value['status'] == 'NO_MISMATCH_FOUND' and value['issues']:
        raise ValueError('Contradictory consistency response')
    for issue in value['issues']:
        exact(issue, ('audio_time_range_sec', 'description'))
        explanation(issue['description'])
        interval = issue['audio_time_range_sec']
        if interval is not None:
            if (not isinstance(interval, list) or len(interval) != 2 or
                any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in interval)
                or not 0 <= interval[0] < interval[1] <= duration + 1e-6):
                raise ValueError('Invalid issue audio interval')
    return value


def validate_text(value):
    exact(value, ('semantic_relation', 'entity_type', 'quantitative_type', 'linguistic_functions',
                  'format_type', 'risk_types', 'severity', 'context_support', 'required_evidence_types', 'confidence', 'reason'))
    for field in ('semantic_relation', 'entity_type', 'quantitative_type', 'severity', 'context_support'):
        member(value[field], field)
    for field in ('linguistic_functions', 'format_type', 'risk_types'):
        members(value[field], field)
    members(value['required_evidence_types'], 'evidence_type')
    if 'NONE_IDENTIFIED' in value['risk_types'] and len(value['risk_types']) > 1:
        raise ValueError('Conflicting risk types')
    confidence(value['confidence']); explanation(value['reason'])
    return value


def validate_case(case):
    for field, value in case['difference_relation'].items():
        if value is not None:
            member(value, field)
    for field, value in case['content_attributes'].items():
        (members if isinstance(value, list) else member)(value, field)
    e = case['evidence']; v = case['evaluation']
    members(e['required_evidence_types'],'evidence_type')
    for key,value in e['evidence_availability'].items():
        member(key,'evidence_type');member(value,'availability')
    members(case['risk']['risk_types'],'risk_types');member(case['risk']['severity'],'severity')
    if 'NONE_IDENTIFIED' in case['risk']['risk_types'] and len(case['risk']['risk_types'])>1:
        raise ValueError('Conflicting risk types')
    for trace in case['provenance'].values():
        if not isinstance(trace,dict) or not isinstance(trace.get('source'),str) or not isinstance(trace.get('model_or_rule_version'),str):
            raise ValueError('Invalid field provenance')
        confidence(trace.get('confidence'))
    for field in ('audio_support', 'context_support', 'external_support', 'overall_evidence_status'):
        member(e[field], field)
    for field in ('attribution', 'content_fidelity', 'application_fidelity'):
        member(v[field], field)
    if type(v['human_review_required']) is not bool or not isinstance(v['review_reason_codes'], list):
        raise ValueError('Invalid review decision')
    if v['human_review_required'] and not v['review_reason_codes']:
        raise ValueError('Review requires reasons')
    if v['content_fidelity'] in ('SUPPORTED', 'CONTRADICTED') and not case.get('accepted_audio_evidence'):
        raise ValueError('Content judgment requires accepted audio evidence')
    if v['attribution'] == 'AUDIO_UNDERDETERMINED' and e['audio_support'] != 'BOTH_COMPATIBLE':
        raise ValueError('Underdetermination requires evidence of compatibility')
    if v['attribution'] == 'BOTH_REFERENCE_AND_ASR_WRONG' and e['audio_support'] != 'NEITHER_COMPATIBLE':
        raise ValueError('Both-wrong attribution requires neither-compatible evidence')
    if v['attribution'] == 'REFERENCE_ERROR' and e['audio_support'] != 'HYPOTHESIS_ONLY':
        raise ValueError('Reference-only error requires hypothesis support')
    if case['difference_relation']['pronunciation_relation'] == 'IDENTICAL_PRONUNCIATION' and e['audio_support'] in ('REFERENCE_ONLY', 'HYPOTHESIS_ONLY'):
        if e['overall_evidence_status'] != 'CONFLICTING':
            raise ValueError('Identical pronunciation conflicts with one-sided acoustic judgment')


def case_json_schema():
    """Machine-readable exported structure; logical constraints are checked above."""
    def obj(properties,required=None,extra=False):
        return dict(type='object',properties=properties,required=list(properties) if required is None else required,additionalProperties=extra)
    def enum(field):return dict(type='string',enum=list(LABELS[field]))
    def arr(field):return dict(type='array',items=enum(field),uniqueItems=True)
    relation=obj({k:enum(k) for k in ('edit_operation','pronunciation_relation','semantic_relation','format_relation')})
    relation['properties']['edit_operation']={'anyOf':[enum('edit_operation'),{'type':'null'}]}
    attributes=obj({k:enum(k) for k in ('entity_type','quantitative_type')} | {k:arr(k) for k in ('linguistic_functions','format_type')})
    evidence=obj({k:enum(k) for k in ('audio_support','context_support','external_support','overall_evidence_status')} |
                 {'required_evidence_types':arr('evidence_type'),
                  'evidence_availability':{'type':'object','propertyNames':enum('evidence_type'),'additionalProperties':enum('availability')}})
    evaluation=obj({k:enum(k) for k in ('attribution','content_fidelity','application_fidelity')} |
                   {'human_review_required':{'type':'boolean'},'review_reason_codes':{'type':'array','items':{'type':'string'}}})
    return {'$schema':'https://json-schema.org/draft/2020-12/schema',**obj({
        'schema_version':{'const':'1.0.0'},'sample_id':{'type':'string','minLength':1},'case_id':{'type':'string','minLength':1},
        'trigger':{'enum':['TEXT_DIFFERENCE','AUDIO_CONSISTENCY_CHECK']},'span':{'type':'object'},
        'difference_relation':relation,'content_attributes':attributes,'evidence':evidence,'evaluation':evaluation,
        'risk':obj({'risk_types':arr('risk_types'),'severity':enum('severity')}),'provenance':{'type':'object'}},extra=True)}
