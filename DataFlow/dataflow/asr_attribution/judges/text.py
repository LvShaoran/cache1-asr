"""Adapter for existing DataFlow generate_from_input services."""
import json
from .interfaces import identity, prompts, parse_response, text_only
from ..schema import LABELS


class TextJudge:
    backend_type="TEXT_LLM"
    supports_audio_input=False
    def __init__(self, serving, revision, settings=None):
        if not callable(getattr(serving,'generate_from_input',None)):
            raise TypeError('serving must implement generate_from_input')
        self.serving=serving
        self.cache_identity={'revision':revision,'settings':settings or {},'adapter':'text-json-v1',
                             'client':getattr(serving,'cache_identity',{})}
        identity(self)

    def classify(self, case, features, context, policy):
        allowed={k:v for k,v in LABELS.items() if k in ('semantic_relation','entity_type','quantitative_type','linguistic_functions','format_type','risk_types','severity','context_support','evidence_type')}
        payload=text_only(dict(case=case,features=features,context=context,policy=policy,allowed_labels=allowed))
        responses=self.serving.generate_from_input(
            user_inputs=[json.dumps(payload,ensure_ascii=False,allow_nan=False)],system_prompt=prompts()['text'])
        if not isinstance(responses,(list,tuple)) or len(responses)!=1:
            raise ValueError('Text service response count mismatch')
        return parse_response(responses[0])


class OpenAICompatibleTextClient:
    backend_type="TEXT_LLM"
    supports_audio_input=False
    """Serial chat client with finish-reason checks and no nested retry loop."""
    def __init__(self,endpoint,model,revision,api_key=None,timeout=120):
        from .audio import OpenAICompatibleAudioClient
        self.transport=OpenAICompatibleAudioClient(endpoint,model,revision,api_key,timeout)
        self.cache_identity=self.transport.cache_identity

    def generate_from_input(self,user_inputs,system_prompt):
        return [self.transport.complete([dict(role='system',content=system_prompt),dict(role='user',content=value)]) for value in user_inputs]
