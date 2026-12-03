"""Experiment B: deterministic agreement-region sample, no model inference."""
import base64
from collections import Counter
from pathlib import Path
import unicodedata
import math
from rapidfuzz.distance import Levenshtein
from run import SOURCE,HERE,ROOT,read,save,sha,identity,current,csv_write,now
from rules import SAMPLING

def normalized(s):
    chars=[];mapping=[]
    for i,c in enumerate(s):
        if not c.isspace() and (not unicodedata.category(c).startswith('P') or c in '.-+/%:'):
            chars.append(c);mapping.append(i)
    return ''.join(chars),mapping

def speech_text(s):
    return ''.join(c for c in s if not c.isspace() and not unicodedata.category(c).startswith('P'))

def alignment_window(record,side,text,bounds,duration):
    group='references' if side=='reference' else 'segments'
    field='reference_alignment' if side=='reference' else 'asr_alignment'
    if len(record.get(group,[]))!=1:return {'available':False,'reason':'not single complete segment'}
    unit=record[group][0]
    if unit.get('start_sample')!=0:return {'available':False,'reason':'nonzero segment offset; no inferred time base'}
    alignment=unit.get(field,{})
    if alignment.get('status')!='valid':return {'available':False,'reason':'cached alignment invalid'}
    items=alignment.get('items',[])
    if any(len(speech_text(x['text']))!=1 for x in items) or ''.join(speech_text(x['text']) for x in items)!=speech_text(text):
        return {'available':False,'reason':'not exact character-level coverage'}
    start,end=[len(speech_text(text[:x])) for x in bounds];chosen=items[start:end]
    if not chosen:return {'available':False,'reason':'no speech characters'}
    times=[(x['start_seconds'],x['end_seconds']) for x in chosen]
    if any(type(a) not in (int,float) or type(b) not in (int,float) or not math.isfinite(a+b) or not 0<=a<b<=duration+.1 for a,b in times):
        return {'available':False,'reason':'invalid cached time'}
    return {'available':True,'seconds':[max(0,min(a for a,b in times)),min(duration,max(b for a,b in times))],
            'source':'cached_forced_alignment','not_verified_acoustic_boundary':True}

def inventory(r,h,audio_sha):
    result=[]
    for tag,a,b,c,d in Levenshtein.opcodes(r,h):
        if tag=='equal' and sum(x.isalnum() for x in r[a:b])>=2:
            result.append(dict(kind='RAW_EXACT',reference_range=[a,b],hypothesis_range=[c,d],reference_text=r[a:b],hypothesis_text=h[c:d],normalized_text=normalized(r[a:b])[0]))
    rn,rm=normalized(r);hn,hm=normalized(h)
    for tag,a,b,c,d in Levenshtein.opcodes(rn,hn):
        if tag!='equal' or sum(x.isalnum() for x in rn[a:b])<2:continue
        ra,rb=rm[a],rm[b-1]+1;ha,hb=hm[c],hm[d-1]+1
        if r[ra:rb]==h[ha:hb]:continue
        result.append(dict(kind='NORMALIZED_ONLY',reference_range=[ra,rb],hypothesis_range=[ha,hb],reference_text=r[ra:rb],hypothesis_text=h[ha:hb],normalized_text=rn[a:b],normalized_reference_range=[a,b],normalized_hypothesis_range=[c,d]))
    for x in result:
        x['segment_id']=identity({'audio_sha256':audio_sha,**x})[:24]
        x['sampling_key']=identity({'seed':SAMPLING['seed'],'audio_sha256':audio_sha,**x})
    return result

def build(out):
    # Experiment A membership defines the authorized population; no score is
    # read by this sampler. Segment choice depends only on strings and seed.
    members=read(out/'experiment_A_manifest.json');cases={x['candidate_id']:x for x in read(SOURCE/'manifest.json')}
    groups={}
    for member in members:
        c=cases[member['candidate_id']];key=c['audio_sha256']
        g=groups.setdefault(key,{'case':c,'members':[],'source_paths':set()})
        assert (g['case']['reference'],g['case']['hypothesis'])==(c['reference'],c['hypothesis'])
        g['members'].append(member['candidate_id']);g['source_paths'].add(c['source_record_path'])
    records=[];all_segments=[];samples=[]
    for key,g in sorted(groups.items(),key=lambda kv:identity({'seed':SAMPLING['seed'],'audio':kv[0]})):
        c=g['case'];source=read(c['source_record_path'])
        assert sha(c['audio_path'])==key and sha(c['source_record_path'])==c['source_record_sha256']
        assert source['annotations']['sed']['status']=='valid'
        rec={'recording_key':key,'recording_id':source['recording_id'],'speaker_id':c['speaker_id'],
             'reference':c['reference'],'hypothesis':c['hypothesis'],'audio_path':c['audio_path'],
             'duration_sec':c['duration_sec'],'linked_difference_ids':g['members'],'source_paths':sorted(g['source_paths']),
             'full_audio_omission_review':True}
        items=inventory(c['reference'],c['hypothesis'],key)
        selected={min((x for x in items if x['kind']==kind),key=lambda x:x['sampling_key'])['segment_id'] for kind in ('RAW_EXACT','NORMALIZED_ONLY') if any(x['kind']==kind for x in items)}
        for item in items:
            item.update(recording_key=key,selected=item['segment_id'] in selected)
            item['audio_positions']={s:alignment_window(source,s,c[s],item[s+'_range'],c['duration_sec']) for s in ('reference','hypothesis')}
            valid=[v['seconds'] for v in item['audio_positions'].values() if v['available']]
            item['audio_union_seconds']=[min(v[0] for v in valid),max(v[1] for v in valid)] if len(valid)==2 else None
            item['audio_position_caveat']='forced-fit diagnostic only; use full recording for judgment'
            all_segments.append(item)
            if item['selected']:samples.append(item)
        rec['selected_segment_ids']=[x['segment_id'] for x in items if x['selected']]
        rec['eligible_raw_count']=sum(x['kind']=='RAW_EXACT' for x in items)
        rec['eligible_normalized_only_count']=sum(x['kind']=='NORMALIZED_ONLY' for x in items)
        records.append(rec)
    data={'version':SAMPLING['version'],'sampling_frozen_in':'protocol.json','created_at':now(),'recordings':records,'segments':all_segments}
    save(out/'agreement_inventory.json',data);save(out/'agreement_sample.json',samples)
    csv_write(out/'agreement_sample.csv',[{k:__import__('json').dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in s.items()} for s in samples])
    summary={'experiment_A_differences':len(members),'deduplicated_recordings':len(records),'unique_source_recording_ids':len({r['recording_id'] for r in records}),
             'recordings_with_samples':sum(bool(r['selected_segment_ids']) for r in records),
             'raw_eligible_segments':sum(s['kind']=='RAW_EXACT' for s in all_segments),'normalized_only_eligible_segments':sum(s['kind']=='NORMALIZED_ONLY' for s in all_segments),
             'sampled_segments':len(samples),'sampled_raw_segments':sum(s['kind']=='RAW_EXACT' for s in samples),'sampled_normalized_only_segments':sum(s['kind']=='NORMALIZED_ONLY' for s in samples),
             'sampled_with_dual_alignment':sum(s['audio_union_seconds'] is not None for s in samples),
             'human_reviewed_recordings':None,'human_reviewed_segments':None,'matches':None,'common_errors':None,'uncertain':None,'shared_omission_recordings':None,
             'status':'PENDING_BLIND_REVIEW','inference_calls':0,'scope':'preselected differences recording population only; no extrapolation to all speech'}
    save(out/'experiment_B_pending.json',summary)
    build_page(out,records,samples)
    print(__import__('json').dumps(summary,ensure_ascii=False))

def build_page(out,records,samples):
    import json
    from agreement_page import PAGE
    public=[];audio={}
    for i,r in enumerate(records):
        key=r['recording_key'];audio[key]='data:audio/wav;base64,'+base64.b64encode(Path(r['audio_path']).read_bytes()).decode()
        public.append({'id':key,'display_index':i+1,'duration':r['duration_sec'],'A':r['reference'],'B':r['hypothesis'],
            'segments':[{'id':s['segment_id'],'kind':s['kind'],'A':s['reference_text'],'B':s['hypothesis_text'],
                'A_range':s['reference_range'],'B_range':s['hypothesis_range'],'approx_seconds':s['audio_union_seconds']} for s in samples if s['recording_key']==key]})
    dataset_id=identity(public);payload={'dataset_id':dataset_id,'records':public,'audio':audio}
    save(out/'agreement_blind_manifest.json',{'dataset_id':dataset_id,'records':public,'counts':{'recordings':len(public),'segments':len(samples)},'contains_model_predictions':False,'contains_prior_gold':False})
    page=PAGE.replace('__DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c'))
    (out/'agreement_blind.html').write_text(page);(ROOT/'agreement_blind.html').write_text(page)
    (out/'agreement_blind.js').write_text(page.split('<script id="app">',1)[1].split('</script>',1)[0])

if __name__=='__main__':build(current())
