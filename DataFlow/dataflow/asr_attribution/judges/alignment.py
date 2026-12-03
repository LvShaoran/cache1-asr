"""Reuse existing forced alignment serving with explicit raw-character anchoring."""
from .interfaces import identity


class ForcedAlignmentAdapter:
    def __init__(self,serving,revision):
        if not callable(getattr(serving,'align',None)):raise TypeError('align service required')
        self.serving=serving;self.cache_identity={'revision':revision,'adapter':'raw-char-alignment-v1'};identity(self)

    def align(self,audio,text,language):
        if not text:return []
        results=self.serving.align([audio['path']],[text],[language])
        if not isinstance(results,list) or len(results)!=1 or not isinstance(results[0],list):
            raise ValueError('Alignment service failed/rejected input')
        cursor=0;items=[]
        for item in results[0]:
            token=item['text']
            if not isinstance(token,str) or not token:raise ValueError('Empty alignment token')
            start=text.find(token,cursor)
            if start<0 or any(c.isalnum() for c in text[cursor:start]):
                raise ValueError('Cannot map aligner tokens to raw text unambiguously')
            end=start+len(token)
            items.append(dict(text=token,char_range=[start,end],time_range_sec=[item['start_seconds'],item['end_seconds']]))
            cursor=end
        if any(c.isalnum() for c in text[cursor:]):raise ValueError('Incomplete alignment text')
        return items
