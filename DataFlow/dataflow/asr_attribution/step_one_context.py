"""Configurable multi-turn text-only context acquisition for step-one screening."""
import json

from .step_one import PROMPT, StepOneConfig, validate_context, windows

CONVERSATION_PROMPT = PROMPT.replace(
    '每个context_view是同一录音的一份转录视图，互不构成独立佐证；',
    '每个context_view是连续对话中的一个完整发言轮次，以turn_id、speaker和时间定位；只有目标轮次带target_range，其他轮次可以提供线索，但仍须核验来源和同一指代；')


class StepOneContextJudge:
    backend_type='TEXT_LLM'
    supports_audio_input=False

    def __init__(self, serving, config=None):
        if not callable(getattr(serving,'generate_from_input',None)):
            raise TypeError('text serving must implement generate_from_input')
        self.serving=serving
        self.config=config or StepOneConfig()

    def analyze(self, turns, target_turn_id, candidates, mapping, output_time=None):
        """Expand only on insufficient/invalid evidence; whole-turn boundaries.

        Caller must provide source/visibility metadata honestly. In streaming
        mode future/unavailable turns never enter the primary attribution call.
        No generic ASR visibility is inferred from human reference transcripts.
        """
        if set(candidates)!={'A','B'} or set(mapping)!={'A','B'} or set(mapping.values())!={'reference','hypothesis'} or any(not isinstance(v,str) for v in candidates.values()):
            raise ValueError('anonymous pair and private mapping required')
        trace=[];result=None
        for window in windows(turns,target_turn_id,self.config,output_time):
            public=[]
            for turn in window['turns']:
                item={k:turn.get(k) for k in ('turn_id','text','speaker','start_sec','end_sec','source','source_trust','asr_visible')}
                if turn['turn_id']==target_turn_id:
                    if 'target_range' not in turn:
                        raise ValueError('target character range required')
                    bounds=turn['target_range']
                    if not isinstance(bounds,(list,tuple)) or len(bounds)!=2 or any(type(v) is not int for v in bounds) or not 0<=bounds[0]<=bounds[1]<=len(turn['text']):
                        raise ValueError('invalid target character range')
                    item['target_range']=turn['target_range']
                    a,b=bounds
                    item['marked_text']=turn['text'][:a]+'【争议开始】'+turn['text'][a:b]+'【争议结束】'+turn['text'][b:]
                public.append(item)
            payload={'candidates':candidates,'context_views':public,'target_turn_id':target_turn_id,
                     'task':'target difference in continuous conversation; context turns are complete, no target-self justification'}
            raw=self.serving.generate_from_input([json.dumps(payload,ensure_ascii=False)],CONVERSATION_PROMPT)
            if not isinstance(raw,list) or len(raw)!=1:
                raise ValueError('one response per window required')
            result=validate_context(raw[0],payload,mapping)
            trace.append({'window':window,'payload':payload,'raw_response':raw[0],'result':result})
            if result['context_support']['usable_judgment']!='INSUFFICIENT':
                break
        return {'status':'ANALYZED' if trace else 'NOT_EVALUATED', 'result':result,'window_trace':trace,
                'reason':None if trace else 'No complete target-containing window fits visibility and length policy',
                'posthoc_context_included':False}
