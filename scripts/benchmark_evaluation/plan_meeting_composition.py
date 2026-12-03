"""Post-hoc composition analysis; no inference, data removal or acceptance claim."""
import collections
import hashlib
import json
from pathlib import Path

ROOT=Path('/data/lsr/dataflow')
OUT=ROOT/'evidence/capacity/benchmark_composition'

def read(p):return json.loads(Path(p).read_text())
def counts(metrics,prefix='selected/normalized/'):
    return {m:{k:metrics[prefix+m][k] for k in ['errors','reference_units']} for m in ['cer','wer']}
def total(items):
    d={m:{k:sum(x['counts'][m][k] for x in items) for k in ['errors','reference_units']} for m in ['cer','wer']}
    for m in d:d[m]['rate']=d[m]['errors']/d[m]['reference_units']
    return d

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protected={}
    def load(p):
        p=Path(p);protected[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return read(p)
    a=load(ROOT/'evidence/capacity/official_benchmarks/aishell1_test/sed_evaluation/summary.json')
    l=load(ROOT/'evidence/capacity/official_benchmarks/librispeech_test/summary.json')
    assert a['stage']==l['stage']=='complete'
    singles=[dict(dataset='aishell1',language='zh',samples=7176,counts=counts(a['full_test_metrics']))]
    singles += [dict(dataset='librispeech_'+k,language='en',samples=v['total'],counts=counts(v['full_test_metrics'])) for k,v in l['splits'].items()]
    grouped={}
    for folder in ['five_benchmarks_sed','local_meeting_sed_validation']:
        base=ROOT/'evidence/capacity'/folder
        assert load(base/'status.json')['stage']=='complete'
        for j in load(base/'plan.json')['jobs']:
            if j['dataset']=='summ_re':continue
            r=load(j['input']);v=load(base/'tracks'/j['id']/'verification.json')
            assert v['status']=='passed'
            sid=r.get('session_id',r['recording_id']);key=(j['dataset'],sid)
            g=grouped.setdefault(key,dict(dataset=j['dataset'],session_id=sid,language=r['language'],tracks=[],parts=[],timeline_seconds=0))
            g['tracks'].append(j['id']);g['parts'].append(dict(counts=counts(v['full_metrics'])))
            g['timeline_seconds']=max(g['timeline_seconds'],r['frames']/16000)
    candidates=[]
    for g in grouped.values():
        g['counts']=total(g.pop('parts'));g['identity']=['alimeeting' if g['dataset'].startswith('alimeeting_') else g['dataset'],g['session_id']]
        candidates.append(g)
    # Only one recording condition per AliMeeting session. For each threshold,
    # select its least expensive condition; sorting by additive excess maximizes
    # whole-session count exactly with no further diversity constraints.
    def pick(limit_num,limit_den,mode):
        cost=lambda x:limit_den*x['counts']['cer']['errors']-limit_num*x['counts']['cer']['reference_units']
        budget=-sum(cost(x) for x in singles)
        choices={}
        rank=lambda x: (x['counts']['cer']['rate'],cost(x),x['dataset'],x['session_id']) if mode=='cer_priority' else (cost(x),x['counts']['cer']['rate'],x['dataset'],x['session_id'])
        for c in candidates:
            key=tuple(c['identity'])
            if key not in choices or rank(c)<rank(choices[key]):choices[key]=c
        ordered=sorted(choices.values(),key=rank);selected=[];spent=0
        for c in ordered:
            if spent+cost(c)<budget:selected.append(c);spent+=cost(c)
        merged=total(singles+selected)
        assert limit_den*merged['cer']['errors']<limit_num*merged['cer']['reference_units']
        return dict(threshold=limit_num/limit_den,mode=mode,meetings=len(selected),tracks=sum(len(x['tracks']) for x in selected),
            meeting_timeline_hours=sum(x['timeline_seconds'] for x in selected)/3600,counts=merged,
            added_meeting_counts=total(selected),by_language={lang:total([x for x in singles+selected if x['language']==lang]) for lang in ['zh','en']},
            by_dataset=dict(collections.Counter(x['dataset'] for x in selected)),
            remaining_character_error_budget=(limit_num*merged['cer']['reference_units']-limit_den*merged['cer']['errors'])/limit_den,
            selected=[dict(dataset=x['dataset'],session_id=x['session_id'],tracks=x['tracks'],counts=x['counts']) for x in selected])
    scenarios={'cer_priority_under_4':pick(1,25,'cer_priority'),'max_sessions_under_4':pick(1,25,'max_sessions'),'max_sessions_under_3_8':pick(19,500,'max_sessions')}
    result=dict(description='Post-hoc selected development composition, not independent test or final accepted benchmark',
        fixed_single_tests=singles,single_total=total(singles),unique_candidate_meetings=len({tuple(x['identity']) for x in candidates}),
        candidates=candidates,scenarios=scenarios,source_sha256=protected,
        scope='All 12735 single-test utterances retained. Whole evaluated meetings; all available AMI headset tracks per meeting. AliMeeting near/far mutually exclusive. No SUMM-RE automatic references. No sample duplication.',
        optimality='max_sessions maximizes unique meeting count only, using additive cost E-t*N; not hours, reference size or minimum source coverage. CER priority is greedy and not count-optimal.')
    (OUT/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    table=['| 方案 | 加入会议场次 | 总CER | 总WER | 中文CER | 英文CER | 距门槛剩余字符错误预算 |','|---|---:|---:|---:|---:|---:|---:|']
    labels={'cer_priority_under_4':'优先低CER，＜4%','max_sessions_under_4':'最多场次，＜4%','max_sessions_under_3_8':'最多场次，＜3.8%'}
    for k,s in scenarios.items():
        table.append(f"| {labels[k]} | {s['meetings']} | {s['counts']['cer']['rate']:.4%} | {s['counts']['wer']['rate']:.4%} | {s['by_language']['zh']['cer']['rate']:.4%} | {s['by_language']['en']['cer']['rate']:.4%} | {s['remaining_character_error_budget']:.2f} |")
    body='\n'.join(table)
    md='# 单人全量＋会议场次配比候选\n\n固定三个完整单人test共12735条；按现有SED完整流程、数字/字形归一化、全参考错误计数合并。\n\n'+body+'\n\n这是看过成绩后选出的开发组合；不是独立test，不证明会议CER＜4%。最多场次不等于最长时长；不保证每来源覆盖。AliMeeting同场只选一种录音条件。未改变实际评测清单、参考或历史结果。\n'
    for k,s in scenarios.items():
        md+='\n## '+labels[k]+'\n\n'+str(s['by_dataset'])+'\n\n| 数据集 | 会话ID | 该场CER |\n|---|---|---:|\n'
        for x in s['selected']:md+=f"| {x['dataset']} | {x['session_id']} | {x['counts']['cer']['rate']:.4%} |\n"
    (OUT/'candidates.md').write_text(md)
    print(body)
    for k,s in scenarios.items():print(k,s['by_dataset'],'hours',s['meeting_timeline_hours'])

if __name__=='__main__':main()
