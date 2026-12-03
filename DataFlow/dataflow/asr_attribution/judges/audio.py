"""Audio judge adapters. No models, subprocesses or services are started here."""
import base64
import json
from pathlib import Path
from urllib.parse import urlsplit
from .interfaces import identity, parse_response, prompts, validate_backend


class AudioJudge:
    """Client contract: generate_audio_json(audio_path, system_prompt, user_prompt)."""
    def __init__(self, client, revision, settings=None):
        if not callable(getattr(client,'generate_audio_json',None)):
            raise TypeError('Audio client must implement generate_audio_json')
        validate_backend(client, "audio")
        if client.backend_type != "AUDIO_TEXT_MODEL":
            raise TypeError("Prompt adapter requires AUDIO_TEXT_MODEL")
        self.backend_type=client.backend_type
        self.supports_audio_input=client.supports_audio_input
        self.client=client
        self.cache_identity={'revision':revision,'settings':settings or {},'adapter':'audio-json-v1',
                             'client':getattr(client,'cache_identity',{})}
        identity(self)

    def compare_candidates(self,audio,reference,hypothesis,context):
        return self._call('audio_compare',audio,dict(reference=reference,hypothesis=hypothesis,context=context))

    def check_consistency(self,audio,transcript,context):
        return self._call('audio_consistency',audio,dict(transcript=transcript,context=context))

    def _call(self,mode,audio,payload):
        validate_backend(self.client, 'audio')
        payload['audio']= {k:v for k,v in audio.items() if k!='path'}
        result=self.client.generate_audio_json(audio_path=audio['path'],system_prompt=prompts()[mode],
                                               user_prompt=json.dumps(payload,ensure_ascii=False,allow_nan=False))
        return parse_response(result)


class OpenAICompatibleAudioClient:
    """Explicitly configured chat-completions endpoint supporting input_audio.

    Provider/model support must be checked by the caller. This class does not
    assume every OpenAI-compatible text server can accept audio. No hidden retries.
    """
    def __init__(self, endpoint, model, revision, api_key=None, timeout=120, max_audio_bytes=16000000, *, supports_audio_input=False):
        self.backend_type="AUDIO_TEXT_MODEL"
        self.supports_audio_input=supports_audio_input
        parsed=urlsplit(endpoint)
        if parsed.scheme not in ('http','https') or not parsed.netloc or parsed.username or parsed.password or parsed.query:
            raise ValueError('Require a credential-free HTTP(S) endpoint without query parameters')
        if not isinstance(model,str) or not model.strip() or timeout<=0 or max_audio_bytes<=0:
            raise ValueError('Invalid audio client configuration')
        self.endpoint=endpoint;self.model=model;self.api_key=api_key;self.timeout=timeout;self.max_audio_bytes=max_audio_bytes
        self.cache_identity={'revision':revision,'model':model,'endpoint':endpoint,'temperature':0,'max_tokens':2048}
        identity(self)

    def generate_audio_json(self,audio_path,system_prompt,user_prompt):
        validate_backend(self, "audio")
        p=Path(audio_path)
        if p.suffix.lower() not in ('.wav','.mp3'):
            raise ValueError('input_audio client requires WAV or MP3; supply an upstream normalized WAV')
        if p.stat().st_size>self.max_audio_bytes:raise ValueError('Audio upload exceeds configured size limit')
        return self.complete([
            dict(role='system',content=system_prompt),
            dict(role='user',content=[dict(type='text',text=user_prompt),
                dict(type='input_audio',input_audio=dict(data=base64.b64encode(p.read_bytes()).decode('ascii'),format=p.suffix[1:].lower()))])])

    def complete(self,messages):
        import requests
        payload=dict(model=self.model,temperature=0,max_tokens=2048,messages=messages)
        headers={'Authorization':'Bearer '+self.api_key} if self.api_key else {}
        with requests.Session() as session:
            with session.post(self.endpoint,json=payload,headers=headers,timeout=(10,self.timeout),allow_redirects=False) as response:
                if not 200<=response.status_code<300:raise RuntimeError('Audio endpoint HTTP '+str(response.status_code))
                result=response.json()
        choice=result['choices'][0]
        if choice.get('finish_reason')!='stop':raise ValueError('Truncated or incomplete audio judge response')
        return choice['message']['content']
