"""Prepare all local differences in two metadata-selected meetings. No inference."""
import hashlib
import json
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

BASE=Path('/data/lsr/dataflow')
ROOT=BASE/'evidence/capacity/asr_meeting_screening'
SOURCE=BASE/'evidence/capacity/production_1000h/zh_meeting_processing'
TEXT=BASE/'evidence/capacity/asr_text_context_v2'
Q0=BASE/'evidence/capacity/asr_audio_evidence_feasibility/q0_annotation_pilot/runs/38f2197be41b3186ba02'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(p)
def norm_map(text):
    positions=[i for i,c in enumerate(text) if not c.isspace() and not unicodedata.category(c).startswith('P')]
    return ''.join(text[i] for i in positions),positions
def norm(text):return norm_map(text)[0]
def raw_range(text,positions,a,b):
    if a==b:
        point=positions[a] if a<len(positions) else len(text)
        return [point,point]
    return [positions[a],positions[b-1]+1]

def find_segment(parts,a,b):
    if a<b:return [p for p in parts if p['lo']<=a<b<=p['hi']]
    return [p for i,p in enumerate(parts) if p['lo']<a<p['hi'] or
            (a==0 and i==0) or (a==parts[-1]['hi'] and i==len(parts)-1)]

def make_views(case,timeline,window_turns=8,char_budget=5000):
    order=[case['mapping']['A'],case['mapping']['B']]
    views=[];provenance={}
    for i,side in enumerate(order,1):
        text=case[side+'_full'];a,b=case[side+'_range']
        vid='view_'+str(i)
        views.append(dict(turn_id=vid,text=text,target_range=[a,b],marked_text=text[:a]+'【争议开始】'+text[a:b]+'【争议结束】'+text[b:],
                          speaker=case['speakers'],start_sec=case['block_start'],end_sec=case['block_end'],
                          asr_visible=None,source='provided_transcript_view',source_trust='UNVERIFIED_TRANSCRIPTION'))
        provenance[vid]=dict(kind=side+'_target_block',recording_id=case['recording_id'],source_path=case['source_record_path'],
                            block_id=case['block_id'],asr_visibility='UNKNOWN',is_target=True)
    before=sorted([t for t in timeline if t['kind']=='reference_turn' and t['end_sec']<=case['block_start']],key=lambda t:(t['end_sec'],t['id']))[-window_turns:] if window_turns else []
    after=sorted([t for t in timeline if t['kind']=='reference_turn' and t['start_sec']>=case['block_end']],key=lambda t:(t['start_sec'],t['id']))[:window_turns] if window_turns else []
    chosen=before+after
    if chosen:
        lo=min(t['start_sec'] for t in chosen);hi=max(t['end_sec'] for t in chosen)
        chosen += [t for t in timeline if t['kind']=='asr_segment' and
                   t['end_sec']>=lo and t['start_sec']<=hi and
                   (t['end_sec']<=case['block_start'] or t['start_sec']>=case['block_end'])]
    # Keep whole units, nearest first under budget; show them chronologically afterward.
    chosen.sort(key=lambda t:(max(case['block_start']-t['end_sec'],t['start_sec']-case['block_end'],0),t['id']))
    used=[];chars=0
    for t in chosen:
        if chars+len(t['text'])>char_budget:continue
        used.append(t);chars+=len(t['text'])
    for i,t in enumerate(sorted(used,key=lambda t:(t['start_sec'],t['end_sec'],t['id'])),1):
        vid='context_'+str(i)
        views.append(dict(turn_id=vid,text=t['text'],target_range=[0,0],speaker=t['speaker'],
                          start_sec=t['start_sec'],end_sec=t['end_sec'],asr_visible=None,
                          source='additional_transcript_view',source_trust='UNVERIFIED_TRANSCRIPTION'))
        provenance[vid]={**t,'asr_visibility':'UNKNOWN','outside_target_asr_segment':True,'is_target':False,
                        'timeline_status':'same session nominal annotation clock; cross-track physical sync not newly verified'}
    return dict(candidates={s:case[case['mapping'][s]] for s in ('A','B')},context_views=views,
                task='只判断当前高亮差异。空候选表示省略。额外文字为同会议候选转录视图，可能也有错；不预设正确侧。'),provenance

def prepare():
    from rapidfuzz.distance import Levenshtein
    import rapidfuzz
    ROOT.mkdir(parents=True,exist_ok=True)
    plan=read(SOURCE/'plan.json');groups={}
    for j in plan['jobs']:groups.setdefault((j['dataset'],j['session_id']),[]).append(j)
    selected=[]
    for dataset in ('aishell4','alimeeting'):
        key=min((k for k in groups if k[0]==dataset),key=lambda k:(groups[k][0]['seconds'],k[1]))
        selected+=groups[key]
    records=[];source_hashes={str(SOURCE/'plan.json'):sha(SOURCE/'plan.json')}
    timeline={};meetings={};segments={};cases=[];alignment_audit=[]
    for job in selected:
        paths=list((SOURCE/'jobs'/job['id']/'recordings').glob('*.json'));assert len(paths)==1
        path=paths[0];r=read(path);assert r['annotations']['sed']['status']=='valid'
        source_hashes[str(path)]=sha(path);records.append((job,path,r))
        sid=job['session_id'];timeline.setdefault(sid,[])
        meetings.setdefault(sid,dict(dataset=job['dataset'],session_id=sid,seconds=job['seconds'],recordings=[]))
        meetings[sid]['recordings'].append(dict(recording_id=r['recording_id'],normalized_audio=r['normalized_audio'],source_record_path=str(path),
                                               speaker=r['source_record'].get('target_speaker','MULTIPLE')))
        assert sha(r['normalized_audio']['path'])==r['normalized_audio']['sha256']
        refs={x['id']:x for x in r['references']};segs={x['id']:x for x in r['segments']}
        for ref in r['references']:
            timeline[sid].append(dict(id=r['recording_id']+'/'+ref['id'],kind='reference_turn',text=ref['text'],speaker=[ref['speaker_id']],
                                     start_sec=ref['start_sample']/16000,end_sec=ref['end_sample']/16000,recording_id=r['recording_id'],source_path=str(path)))
        for seg in r['segments']:
            key=r['recording_id']+'/'+seg['id'];segments[key]={**seg,'recording_id':r['recording_id'],'source_path':str(path)}
            spks=sorted({ref['speaker_id'] for ref in r['references'] if max(ref['start_sample'],seg['start_sample'])<min(ref['end_sample'],seg['end_sample'])})
            timeline[sid].append(dict(id=key,kind='asr_segment',text=seg['transcript'],speaker=spks or ['UNKNOWN'],
                                     start_sec=seg['start_sample']/16000,end_sec=seg['end_sample']/16000,recording_id=r['recording_id'],source_path=str(path),
                                     speaker_scope='annotation speakers overlapping segment, not word-level diarization'))
        for block in r['blocks']:
            rt,ht=block['text'],block['transcript'];rn,rmap=norm_map(rt);hn,hmap=norm_map(ht)
            assert rn==norm(' '.join(refs[x]['text'] for x in block['reference_ids']))
            assert hn==norm(' '.join(segs[x]['transcript'] for x in block['segment_ids']))
            parts=[];pos=0
            for segid in block['segment_ids']:
                seg=segs[segid];nn=norm(seg['transcript']);parts.append(dict(key=r['recording_id']+'/'+segid,lo=pos,hi=pos+len(nn)))
                pos+=len(nn)
            ops=Levenshtein.opcodes(rn,hn)
            alignment_audit.append(dict(recording_id=r['recording_id'],block_id=block['id'],reference_normalized=rn,hypothesis_normalized=hn,
                                        opcodes=[list(x) for x in ops],raw_equal=rt==ht,normalized_equal=rn==hn,source_record_path=str(path)))
            for oi,(tag,a,b,c,d) in enumerate(ops):
                if tag=='equal':continue
                cid=digest([r['recording_id'],block['id'],oi,a,b,c,d])[:24]
                rr=raw_range(rt,rmap,a,b);hr=raw_range(ht,hmap,c,d)
                side='reference' if int(cid[-1],16)%2 else 'hypothesis'
                row=dict(candidate_id=cid,meeting_id=sid,dataset=job['dataset'],recording_id=r['recording_id'],block_id=block['id'],
                         source_record_path=str(path),source_record_sha256=source_hashes[str(path)],
                         reference=rt[slice(*rr)],hypothesis=ht[slice(*hr)],reference_full=rt,hypothesis_full=ht,
                         reference_range=rr,hypothesis_range=hr,reference_normalized_range=[a,b],hypothesis_normalized_range=[c,d],
                         operation=tag,block_start=block['start_sample']/16000,block_end=block['end_sample']/16000,
                         overlap_group=block['overlap_group'],speakers=sorted({refs[x]['speaker_id'] for x in block['reference_ids']}),
                         mapping={'A':side,'B':'hypothesis' if side=='reference' else 'reference'},
                         q0_available=False,q0_unavailable_reason='difference spans ASR segments or ambiguous empty boundary')
                hits=find_segment(parts,c,d) if parts else []
                if len(hits)==1:
                    part=hits[0];seg=segments[part['key']];base=norm(seg['transcript']);lo,hi=c-part['lo'],d-part['lo']
                    variant=base[:lo]+rn[a:b]+base[hi:]
                    if base and variant and 0.1<=seg['duration_seconds']<=30:
                        row.update(q0_available=True,q0_unavailable_reason=None,q0_segment_key=part['key'],
                                   q0_reference_text=variant,q0_hypothesis_text=base,audio_path=seg['audio_path'],
                                   audio_start=seg['start_sample']/16000,audio_end=seg['end_sample']/16000,
                                   q0_scope='full_existing_ASR_segment; hypothesis common context; only current difference replaced')
                    else:row['q0_unavailable_reason']='empty controlled sentence or unsupported audio duration'
                cases.append(row)
    cases.sort(key=lambda c:(c['meeting_id'],c['block_start'],c['recording_id'],c['hypothesis_normalized_range'],c['candidate_id']))
    comparison_ids=set()
    for sid in meetings:
        comparison_ids.update(c['candidate_id'] for c in sorted([c for c in cases if c['meeting_id']==sid],key=lambda c:digest(['single-control',c['candidate_id']]))[:80])
    for index,c in enumerate(cases,1):
        c['page_index']=index
        if c['q0_available']:
            p=c['audio_path']
            if p not in source_hashes:source_hashes[p]=sha(p)
            c['audio_sha256']=source_hashes[p]
        c['single_context_control']=c['candidate_id'] in comparison_ids
        for scope,window in [('meeting',8)]+([('single',0)] if c['single_context_control'] else []):
            payload,provenance=make_views(c,timeline[c['meeting_id']],window)
            save(ROOT/'inputs'/scope/(c['candidate_id']+'.json'),payload)
            c[scope+'_context_provenance']=provenance
            c[scope+'_context_range']=[min(v['start_sec'] for v in payload['context_views']),max(v['end_sec'] for v in payload['context_views'])]
    prompt=(TEXT/'prompt.md').read_text()
    addition='\n【会议输入说明】\ncontext_views前两项标记同一争议，其余项是同会议相邻完整发言或已有ASR片段。不同视图可能表示同一段话，不能算独立佐证。保留说话人与时间，只有明确指向同一对象的上下文才可用于消歧；讨论主题一致或反复出现同一写法不足以确认名字用字。若引用跨发言线索，请在reason说明它如何约束本处；上下文可能含转写错误。未知ASR可见性不妨碍候选筛查，但不证明ASR当时忽略了这些信息。\n'
    (ROOT/'prompt.md').write_text(prompt+addition)
    (ROOT/'output.schema.json').write_bytes((TEXT/'output.schema.json').read_bytes())
    save(ROOT/'cases.json',cases);save(ROOT/'meetings.json',list(meetings.values()));save(ROOT/'segments.json',segments)
    save(ROOT/'alignment_audit.json',alignment_audit)
    old=read(TEXT/'runs/2865ce7d43b601cd6dc9/cost_summary.json')
    protocol=dict(version='meeting-screen-v1',created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  selection='Shortest completed production meeting by metadata duration in each of AISHELL4 and AliMeeting; all speaker tracks. No CER/NLL selection.',
                  meetings=list(meetings.values()),source_asr='Qwen3-ASR-1.7B; reuse selected transcripts, including pre-existing retry selection',
                  normalization='Remove Unicode punctuation and whitespace only; preserve original offsets. Numeric or homophone equivalence is not assumed.',
                  differences='All non-equal RapidFuzz Levenshtein opcodes in existing scoring blocks, no model-based sampling',rapidfuzz_version=rapidfuzz.__version__,
                  q0_scorer=str(Q0/'scorer_snapshot.py'),q0_scorer_sha256=sha(Q0/'scorer_snapshot.py'),
                  q0_scope='Full existing ASR clip, hypothesis common context. Different from old pilot reference common context; thresholds exploratory, no claim of calibrated transfer.',
                  q0_device='cpu',q0_workers=2,q0_threads_per_worker=2,q0_invalid='Retain unavailable separately; do not call it acoustic abstention or zero delta',
                  context=dict(neighbor_reference_turns_each_side=8,additional_text_char_budget=5000,keep_complete_units=True,
                               include_nearby_qwen_segments=True,source_views_not_independent=True,visibility='unknown unless separately verified; outside-clip/future evidence marked for audit'),
                  semantic_control='80 per meeting by SHA order, same candidates and target views, no additional context; no human/model-result selection',
                  methods=read(TEXT/'fusion_evaluation/evaluation_plan.json'),
                  metrics='No human labels yet: prediction counts and threshold sensitivity only; TP/FP/FN/TN/F1 remain null until review. Do not select best thresholds from alerts alone.',
                  prior_spend_cny=old['cumulative_charged_or_reserved_cny'],cumulative_cap_cny=70,
                  additional_cap_cny=round(70-old['cumulative_charged_or_reserved_cny'],6),budget_authorization='User async reply: 累计上限70元（推荐）',
                  source_hashes=source_hashes,case_count=len(cases),single_context_control_count=len(comparison_ids),
                  old_120_results_sha256=sha(TEXT/'fusion_evaluation/verification.json'),
                  prepare_sha256=sha(Path(__file__)),prompt_sha256=sha(ROOT/'prompt.md'),schema_sha256=sha(ROOT/'output.schema.json'))
    if (ROOT/'protocol.json').exists():
        oldp=read(ROOT/'protocol.json');protocol['created_at']=oldp['created_at'];assert protocol==oldp,'frozen preparation changed'
    else:save(ROOT/'protocol.json',protocol)
    summary=dict(meetings=2,differences=len(cases),by_meeting=dict(Counter(c['meeting_id'] for c in cases)),
                 q0_available=sum(c['q0_available'] for c in cases),q0_unavailable=dict(Counter(c['q0_unavailable_reason'] for c in cases if not c['q0_available'])),
                 single_context_control=len(comparison_ids),requests=len(cases)+len(comparison_ids),
                 q0_segments=len({c['q0_segment_key'] for c in cases if c['q0_available']}),source_files_verified=len(source_hashes))
    save(ROOT/'preparation_verification.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':prepare()
