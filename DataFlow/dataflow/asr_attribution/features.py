"""Cheap descriptive features. Homophony never proves acoustic correctness."""
import re


def extract_features(span, language):
    a,b=span['reference_span'],span['hypothesis_span']; text=a+' '+b
    attributes=dict(entity_type='UNKNOWN',quantitative_type='NOT_QUANTITATIVE',linguistic_functions=[],format_type=[])
    if re.search(r'[0-9零〇一二三四五六七八九十百千万亿两]',text):
        attributes['quantitative_type']='MONEY' if re.search(r'[元块]|人民币',text) else 'NUMBER'
    if any(x in text for x in ('不','没','未','无','not','never')):
        attributes['linguistic_functions'].append('NEGATION')
    result=dict(content_attributes=attributes,pronunciation_relation='UNKNOWN',phonetics={'status':'NOT_APPLICABLE'})
    if language != 'zh': return result
    try:
        from pypinyin import pinyin, Style
        import pypinyin
    except ImportError:
        result['phonetics']={'status':'UNAVAILABLE','reason':'Install the asr-attribution extra for pypinyin'}
        return result
    def phones(s):
        if not s or not all('\u3400' <= c <= '\u9fff' for c in s): return None
        readings=pinyin(s,style=Style.TONE3,heteronym=True,neutral_tone_with_five=True)
        return dict(tone3=readings,toneless=pinyin(s,style=Style.NORMAL,heteronym=True),
                    initials=pinyin(s,style=Style.INITIALS,heteronym=True),
                    finals=pinyin(s,style=Style.FINALS_TONE3,heteronym=True,neutral_tone_with_five=True))
    r,h=phones(a),phones(b)
    result['phonetics']=dict(status='AVAILABLE',reference=r,hypothesis=h,version=pypinyin.__version__,
                            representation='Mandarin pinyin initials/finals/tones; not IPA or measured speech phones')
    if r and h and all(len(x)==1 for v in (r,h) for x in v['tone3']):
        from rapidfuzz.distance import Levenshtein
        rphones=[(x[0],y[0]) for x,y in zip(r['initials'],r['finals'])]
        hphones=[(x[0],y[0]) for x,y in zip(h['initials'],h['finals'])]
        result['phonetics']['syllable_edit_distance']=Levenshtein.distance([x[0] for x in r['tone3']],[x[0] for x in h['tone3']])
        result['phonetics']['initial_final_edit_distance']=Levenshtein.distance([x for pair in rphones for x in pair],[x for pair in hphones for x in pair])
        result['phonetics']['near_rule']='same syllable count, exactly one initial/final token edit; descriptive canonical reading, not acoustic diagnosis'
        if r['tone3']==h['tone3']:result['pronunciation_relation']='IDENTICAL_PRONUNCIATION'
        elif r['toneless']==h['toneless']:result['pronunciation_relation']='TONE_ONLY_DIFFERENCE'
        elif len(rphones)==len(hphones) and result['phonetics']['initial_final_edit_distance']==1:result['pronunciation_relation']='NEAR_PRONUNCIATION'
        else:result['pronunciation_relation']='DIFFERENT_PRONUNCIATION'
    else:
        result['phonetics']['uncertainty_reason']='Polyphonic, non-Han or empty span; no arbitrary reading chosen'
    return result
