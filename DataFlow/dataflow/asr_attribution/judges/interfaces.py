"""Small replaceable interfaces. Services must declare an explicit cache identity."""
from typing import Protocol
import json
import re
from pathlib import Path


class TextJudgeProtocol(Protocol):
    cache_identity: dict
    backend_type: str
    supports_audio_input: bool
    def classify(self, case: dict, features: dict, context: dict, policy: dict) -> dict: ...


class AudioCandidateJudgeProtocol(Protocol):
    """Audio evidence backend; full-audio auditing is an independent capability."""
    cache_identity: dict
    backend_type: str
    supports_audio_input: bool
    def compare_candidates(self, audio: dict, reference: str, hypothesis: str, context: dict) -> dict: ...


class FullAudioConsistencyAuditorProtocol(Protocol):
    """Optional capability used only for explicitly selected audio audits."""
    cache_identity: dict
    backend_type: str
    supports_audio_input: bool
    def check_consistency(self, audio: dict, transcript: str, context: dict) -> dict: ...


class AudioJudgeProtocol(AudioCandidateJudgeProtocol, Protocol):
    """Backward-compatible name for the candidate-only audio backend contract."""


class EvidenceProviderProtocol(Protocol):
    cache_identity: dict
    def collect(self, sample: dict, case: dict, required_evidence_types: list) -> dict: ...


def identity(service):
    if service is None:return {'type':'not_configured'}
    value=getattr(service,'cache_identity',None)
    if not isinstance(value,dict) or not isinstance(value.get('revision'),str) or not value['revision'].strip():
        raise ValueError('Adapters require cache_identity with an explicit revision (model/config/version; no secrets)')
    json.dumps(value,allow_nan=False)
    return value


class InvalidJudgeResponse(ValueError):
    def __init__(self, response):
        super().__init__('Judge returned invalid JSON/object')
        self.raw_response=response if isinstance(response,str) else None


def parse_response(response):
    if not isinstance(response,str):raise InvalidJudgeResponse(response)
    text=response.strip()
    wrapped=re.fullmatch(r'<think>.*?</think>\s*<answer>(.*?)</answer>',text,re.S)
    if wrapped:text=wrapped.group(1).strip()
    match=re.fullmatch(r'```(?:json)?\s*\n(.*?)\n```',text,re.S)
    if match:text=match.group(1)
    try:
        def pairs(items):
            obj={}
            for key,value in items:
                if key in obj:raise ValueError('Duplicate JSON key')
                obj[key]=value
            return obj
        result=json.loads(text,object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
        if not isinstance(result,dict):raise ValueError('Object required')
        return result
    except (ValueError,TypeError):raise InvalidJudgeResponse(response) from None


def prompts():
    return json.loads((Path(__file__).parents[1]/'resources/prompts.json').read_text(encoding='utf-8'))


def validate_backend(service, role):
    if service is None:
        return
    kind = getattr(service, 'backend_type', None)
    audio = getattr(service, 'supports_audio_input', None)
    allowed = {'TEXT_LLM'} if role == 'text' else {'ACOUSTIC_MODEL', 'AUDIO_TEXT_MODEL', 'HUMAN_ANNOTATOR'}
    if kind not in allowed or type(audio) is not bool or audio != (role != 'text'):
        raise TypeError('Incompatible backend_type or supports_audio_input for ' + role)


def backend_identity(service, role):
    value = identity(service)
    validate_backend(service, role)
    if service is None:
        return value
    return dict(value, backend_type=service.backend_type, supports_audio_input=service.supports_audio_input)


def text_only(value):
    """Remove modality/evidence fields from structured text classifier input."""
    if isinstance(value, dict):
        return {k:text_only(v) for k,v in value.items()
                if not any(x in k.lower() for x in ('audio','path','provenance','alignment','timestamp'))}
    if isinstance(value, (list,tuple)):
        return [text_only(v) for v in value]
    return value
