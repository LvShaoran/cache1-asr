"""Deterministic minimum-edit alignment; merged spans retain every edit once."""
from rapidfuzz.distance import Levenshtein
from .normalization import original_range

NUMERIC = set('0123456789零〇一二三四五六七八九十百千万亿两点.-+%年月日元块角分')


def extract(reference, hypothesis, ref_normalized, hyp_normalized, config):
    a, b = ref_normalized['text'], hyp_normalized['text']
    edits = [dict(operation=t, reference_range=[i,j], hypothesis_range=[k,l])
             for t,i,j,k,l in Levenshtein.opcodes(a,b) if t != 'equal']
    groups = []
    for edit in edits:
        i,j = edit['reference_range']; k,l = edit['hypothesis_range']
        # Keep a changed numerical expression together, not isolated digits.
        if any(c in NUMERIC for c in a[i:j]+b[k:l]):
            while i and a[i-1] in NUMERIC: i -= 1
            while j < len(a) and a[j] in NUMERIC: j += 1
            while k and b[k-1] in NUMERIC: k -= 1
            while l < len(b) and b[l] in NUMERIC: l += 1
        if groups and i-groups[-1]['r'][1] <= config.merge_gap_chars and k-groups[-1]['h'][1] <= config.merge_gap_chars:
            g = groups[-1]; g['r'][1] = max(j,g['r'][1]); g['h'][1] = max(l,g['h'][1]);g['edits'].append(edit)
        else:
            groups.append(dict(r=[i,j], h=[k,l], edits=[edit]))
    result = []
    for g in groups:
        i,j=g['r'];k,l=g['h']
        rr=original_range(ref_normalized['original_char_ranges'],i,j)
        hr=original_range(hyp_normalized['original_char_ranges'],k,l)
        tags={e['operation'] for e in g['edits']}
        operation={'replace':'SUBSTITUTION','insert':'INSERTION','delete':'DELETION'}.get(next(iter(tags))) if len(tags)==1 else 'COMPLEX'
        result.append(dict(reference_span=reference[rr[0]:rr[1]],hypothesis_span=hypothesis[hr[0]:hr[1]],
            reference_char_range=rr,hypothesis_char_range=hr,
            reference_normalized_range=[i,j],hypothesis_normalized_range=[k,l],
            reference_normalized_span=a[i:j],hypothesis_normalized_span=b[k:l],
            left_context=reference[max(0,rr[0]-config.context_chars):rr[0]],
            right_context=reference[rr[1]:rr[1]+config.context_chars],
            edit_operation=operation,edits=g['edits']))
    return result
