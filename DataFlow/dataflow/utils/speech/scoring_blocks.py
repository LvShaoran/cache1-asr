"""Construct the unchanged benchmark reference/ASR comparison blocks."""

def build_blocks(result):
    refs, all_refs = result['references'], result['all_references']
    segments, scopes = result['segments'], result['scopes']
    skipped = result.get('skipped_intervals', [])
    blocks = []
    for a,b in scopes:
        members = [s for s in segments if a<=s['start_sample'] and s['end_sample']<=b]
        cuts = sorted({a,b,*[t for s in members for t in (s['start_sample'],s['end_sample'])],
            *[t for s in skipped for t in (s['start_sample'],s['end_sample']) if a<=t<=b]})
        cuts = [t for t in cuts if not any(r['start_sample']<t<r['end_sample'] for r in refs)]
        for lo,hi in zip(cuts,cuts[1:]):
            rr = [r for r in refs if lo<=r['start_sample'] and r['end_sample']<=hi]
            ss = [s for s in members if lo<=s['start_sample'] and s['end_sample']<=hi]
            skip = any(s['start_sample']<hi and s['end_sample']>lo for s in skipped)
            overlap = any(x['start_sample']<y['end_sample'] and y['start_sample']<x['end_sample']
                and x.get('speaker_id') and y.get('speaker_id') and x['speaker_id']!=y['speaker_id']
                for x in rr for y in all_refs)
            bid = f'block_{len(blocks):06d}'
            blocks.append(dict(id=bid,block_id=bid,start_sample=lo,end_sample=hi,
                reference_ids=[r['id'] for r in rr],segment_ids=[s['id'] for s in ss],
                text=' '.join(r['text'] for r in rr),
                transcript=' '.join(s['transcript'] for s in ss),
                default_transcript=' '.join(s['default_transcript'] for s in ss),
                speech_score_eligible=not skip,
                score_exclusion_reason='skipped_audio_or_reference_crosses_routing_boundary' if skip else None,
                overlap_group='overlap' if overlap else 'no_overlap' if all_refs and all(r.get('speaker_id') for r in all_refs) else 'unknown'))
    for key,items in (('reference_ids',refs),('segment_ids',segments)):
        if sorted(i for b in blocks for i in b[key]) != sorted(r['id'] for r in items):
            raise ValueError('Reference/ASR block membership must be exactly once')
    return blocks

