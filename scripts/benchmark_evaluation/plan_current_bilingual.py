"""Post-hoc duration optimization with official age tests and KeSpeech groups."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from plan_meeting_composition import ROOT, OUT, counts, total

HASHES={}
def load(path):
    path=Path(path);data=path.read_bytes();HASHES[str(path)]=hashlib.sha256(data).hexdigest()
    return json.loads(data)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def rows(path):
    path=Path(path);data=path.read_bytes();HASHES[str(path)]=hashlib.sha256(data).hexdigest()
    return [json.loads(x) for x in data.decode().splitlines()]
def item(ds,lang,hours,metric,**extra):
    return dict(dataset=ds,language=lang,hours=hours,counts=metric,**extra)


def inputs():
    old=load(OUT/'analysis.json')
    for path,h in old['source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
    HASHES.update(old['source_sha256'])
    ai=load(ROOT/'evidence/capacity/official_benchmarks/aishell1_test/sed_evaluation/integrity.json')
    lib=load(ROOT/'evidence/capacity/official_benchmarks/librispeech_test/summary.json')
    fixed=[]
    for x in old['fixed_single_tests']:
        h=ai['hours'] if x['dataset']=='aishell1' else lib['splits'][x['dataset'].removeprefix('librispeech_')]['coverage']['input_seconds']/3600
        fixed.append(dict(x,hours=h,unit='full_test',split='official_test'))
    child=ROOT/'evidence/capacity/official_benchmarks/childmandarin_test'
    c=load(child/'summary.json');cv=load(child/'verification.json');ca=load(child/'acquisition.json')
    assert c['stage']=='complete' and cv['status']=='passed' and c['completed']==4152
    fixed.append(item('childmandarin_test','zh',ca['hours'],counts(c['full_test_metrics']),samples=4152,unit='full_test',split='official_test'))
    ke=ROOT/'evidence/capacity/kespeech_mirror_test'
    ks=load(ke/'evaluation/summary.json');kv=load(ke/'evaluation/verification.json');ka=load(ke/'summary.json')
    assert ks['stage']=='complete' and kv['status']=='passed' and ks['completed']==19723
    source=rows(ke/'manifest.jsonl');assert HASHES[str(ke/'manifest.jsonl')]==ka['manifest_sha256']
    m=ks['dialect_groups']['Mandarin']
    fixed.append(item('kespeech_mandarin','zh',m['hours'],counts(m['metrics']),samples=m['samples'],unit='full_Mandarin_group',split='mirror_test'))
    mapping={r['sample_id']:r for r in source};groups={};allparts=[];seen=set()
    for i,start in enumerate(range(0,len(source),100)):
        folder=ke/'evaluation/batches'/f'{i:03d}';v=load(folder/'verification.json')
        assert v['independent_edit_distance_verified'] and v['protocol_sha256']==ks['protocol_sha256']
        parts=[]
        for r in source[start:start+100]:
            uid=r['sample_id'];assert uid not in seen;seen.add(uid)
            record=load(folder/'recordings'/(digest(['kespeech',uid])+'.json'))
            assert record['source_sha256']==r['audio_sha256'] and record['annotations']['sed']['status']=='valid'
            assert len(record['blocks'])==1 and record['blocks'][0]['text']==r['reference_text']
            block=record['blocks'][0];metric={k:{f:block['scores']['normalized'][k][f] for f in ['errors','reference_units']} for k in ['cer','wer']}
            parts.append(dict(counts=metric));allparts.append(dict(counts=metric))
            if r['dialect']=='Mandarin':continue
            g=groups.setdefault(r['speaker_id'],dict(speaker_id=r['speaker_id'],hours=0.,parts=[],samples=[],dialects=collections.defaultdict(lambda:dict(hours=0.,samples=0,parts=[]))))
            g['hours']+=r['duration_seconds']/3600;g['parts'].append(dict(counts=metric));g['samples'].append(uid)
            d=g['dialects'][r['dialect']];d['hours']+=r['duration_seconds']/3600;d['samples']+=1;d['parts'].append(dict(counts=metric))
        for metric,value in total(parts).items():
            for f in ['errors','reference_units']:assert value[f]==v['metrics']['selected/normalized/'+metric][f]
    assert len(seen)==19723
    for metric,value in total(allparts).items():
        for f in ['errors','reference_units']:assert value[f]==ks['full_scope_metrics']['selected/normalized/'+metric][f]
    candidates=[]
    for sid,g in sorted(groups.items()):
        ds={k:dict(hours=v['hours'],samples=v['samples'],counts=total(v['parts'])) for k,v in g['dialects'].items()}
        candidates.append(item('kespeech_dialect','zh',g['hours'],total(g['parts']),unit='speaker_all_non_Mandarin',
            id='kespeech/'+sid,identity=['kespeech',sid],speaker_id=sid,sample_ids=g['samples'],samples=len(g['samples']),dialects=ds,split='mirror_test'))
    # Replace previous SeniorTalk development scope with its complete official dialogue test candidates.
    senior=ROOT/'evidence/capacity/official_benchmarks/seniortalk_test/evaluation'
    ss=load(senior/'summary.json');sv=load(senior/'verification.json');sp=load(senior/'plan.json')
    assert ss['stage']=='complete' and sv['status']=='passed'
    seniors=[]
    for j in sp['jobs']:
        v=load(senior/'tracks'/j['id']/'verification.json');assert v['status']=='passed'
        assert v['plan_sha256']==HASHES[str(senior/'plan.json')]
        r=rows(j['input']);assert len(r)==1 and HASHES[j['input']]==v['input_sha256']
        x=item('seniortalk_test','zh',j['seconds']/3600,counts(v['full_metrics']),samples=v['references'],
            unit='whole_session',id='seniortalk_test/'+j['id'],session_id=j['recording_id'],identity=['seniortalk_test',j['recording_id']],split='official_test')
        seniors.append(x);candidates.append(x)
    for metric,value in total(seniors).items():
        for f in ['errors','reference_units']:assert value[f]==ss['full_test_metrics']['selected/normalized/'+metric][f]
    for c in old['candidates']:
        if c['dataset']=='seniortalk':continue
        candidates.append(dict(c,id=c['dataset']+'/'+c['session_id'],hours=c['timeline_seconds']/3600,unit='whole_session',split='previous_development'))
    # Individual memberships for the fixed mirrors are explicit as well.
    fixed[-1]['sample_ids']=[r['sample_id'] for r in source if r['dialect']=='Mandarin']
    return fixed,candidates


def summarize(fixed,chosen):
    combined=fixed+chosen;by=collections.defaultdict(list);dialects=collections.defaultdict(list)
    assert len({tuple(c['identity']) for c in chosen})==len(chosen)
    ids=[uid for x in combined for uid in x.get('sample_ids',[])]
    assert len(ids)==len(set(ids)), 'KeSpeech duplicate inclusion'
    for x in combined:
        by[x['dataset']].append(x)
        for d,g in x.get('dialects',{}).items():dialects[d].append(g)
    return dict(total_hours=sum(x['hours'] for x in combined),by_language={l:total([x for x in combined if x['language']==l]) for l in ['zh','en']},
        by_dataset={k:dict(hours=sum(x['hours'] for x in v),selected_units=len(v),samples=sum(x.get('samples',0) for x in v),counts=total(v)) for k,v in sorted(by.items())},
        dialects={k:dict(hours=sum(x['hours'] for x in v),speaker_groups=len(v),samples=sum(x['samples'] for x in v),counts=total(v)) for k,v in sorted(dialects.items())},
        selected_ids=[x['id'] for x in chosen],total_counts=total(combined),
        meetings=sum(x['unit']=='whole_session' and x['dataset']!='seniortalk_test' for x in chosen),
        senior_sessions=sum(x['dataset']=='seniortalk_test' for x in chosen))


def solve(fixed,candidates,num,den,senior_hours=0,force_all_ke=False):
    matrix=[];lo=[];hi=[]
    for lang,metric in [('zh','cer'),('en','wer')]:
        cost=lambda x:den*x['counts'][metric]['errors']-num*x['counts'][metric]['reference_units']
        matrix.append([cost(c) if c['language']==lang else 0 for c in candidates]);lo.append(-np.inf)
        hi.append(-sum(cost(x) for x in fixed if x['language']==lang)-1)
    for identity in sorted({tuple(c['identity']) for c in candidates}):
        matches=[i for i,c in enumerate(candidates) if tuple(c['identity'])==identity]
        if len(matches)>1:
            matrix.append([int(i in matches) for i in range(len(candidates))]);lo.append(0);hi.append(1)
    for ds in ['seniortalk_test','ami','aishell4','alimeeting_near','magicdata_ramc']:
        matrix.append([int(c['dataset']==ds) for c in candidates]);lo.append(1);hi.append(np.inf)
    for dialect in sorted({d for c in candidates for d in c.get('dialects',{})}):
        matrix.append([int(dialect in c.get('dialects',{})) for c in candidates]);lo.append(1);hi.append(np.inf)
    if senior_hours:
        matrix.append([c['hours'] if c['dataset']=='seniortalk_test' else 0 for c in candidates]);lo.append(senior_hours);hi.append(np.inf)
    lower=[int(force_all_ke and c['dataset']=='kespeech_dialect') for c in candidates]
    result=milp(-np.array([c['hours'] for c in candidates]),integrality=np.ones(len(candidates)),bounds=Bounds(lower,1),
        constraints=LinearConstraint(matrix,lo,hi),options={'time_limit':60,'mip_rel_gap':0.00001})
    if result.x is None:return dict(feasible=False,solver_status=int(result.status),message=result.message)
    take=np.rint(result.x).astype(int);assert np.allclose(take,result.x,atol=1e-5)
    for row,l,u in zip(matrix,lo,hi):assert l-1e-9<=sum(v*int(w) for v,w in zip(row,take))<=u+1e-9
    chosen=[c for c,t in zip(candidates,take) if t];s=summarize(fixed,chosen)
    for lang,metric in [('zh','cer'),('en','wer')]:
        m=s['by_language'][lang][metric];assert den*m['errors']<num*m['reference_units']
    s.update(feasible=True,threshold=num/den,minimum_senior_hours=senior_hours,
        optimality=dict(status=int(result.status),message=result.message,mip_gap=float(result.mip_gap),
            total_hours_upper_bound=sum(x['hours'] for x in fixed)-float(result.mip_dual_bound)))
    return s


def main():
    fixed,candidates=inputs()
    catalogue=dict(fixed=fixed,candidates=candidates,source_sha256=HASHES,
        policy='Post-hoc development selection; not independent validation. Full three official singles + all 4152 official child clips + all 5000 KeSpeech Mandarin fixed. Official SeniorTalk whole sessions; previous non-Senior meeting candidates; KeSpeech all non-Mandarin recordings per selected speaker. Minimum one session from each of SeniorTalk test/AMI/AISHELL4/AliMeeting near/RAMC and one speaker group per dialect. No partial official AMI test results or old Child/Senior development clips.')
    (OUT/'current_bilingual_catalogue.json').write_text(json.dumps(catalogue,ensure_ascii=False,indent=2)+'\n')
    allnew=fixed+[x for x in candidates if x['dataset'] in ['kespeech_dialect','seniortalk_test']]
    result=dict(policy=catalogue['policy'],all_new_test_sources=total([x for x in allnew if x['language']=='zh']),fixed=summarize(fixed,[]),scenarios={},
        catalogue_sha256=hashlib.sha256((OUT/'current_bilingual_catalogue.json').read_bytes()).hexdigest())
    for name,num,den,hours,allke in [('full_ke_check',1,25,0,True),('max_under4',1,25,0,False),('margin_under3_8',19,500,0,False),('senior2h_under3_8',19,500,2,False)]:
        print('Solving',name,'units',len(candidates),flush=True)
        s=solve(fixed,candidates,num,den,hours,allke);result['scenarios'][name]=s
        (OUT/'current_bilingual.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(name,json.dumps({k:v for k,v in s.items() if k not in ['selected_ids','by_dataset','dialects','total_counts']},ensure_ascii=False),flush=True)
    lines=['# 最新完整结果的中英文独立门槛组合试算','',
           '固定三个完整单人test、全部4,152条ChildMandarin官方test、全部5,000条KeSpeech普通话。SeniorTalk以官方test整场对话为候选，替换旧开发样本；其他会议沿用此前完成SED的开发范围。KeSpeech按同一说话人的全部非普通话录音成组选择。至少保留SeniorTalk、AMI、AISHELL-4、AliMeeting近场、RAMC各一场及全部8类官话子方言。','',
           '时长按短句音频＋完整会话时间线计，个人耳麦不重复计会话时长；CER/WER按完整参考编辑数微平均。方言选择以同一说话人的全部非普通话录音为单位，仍属看过成绩后的筛选。官方AMI test未跑完，本轮仅用既有完整开发会议。','',
           '| 方案 | 总小时 | 中文CER | 英文WER | 老年小时 | 方言小时 | 求解gap |','|---|---:|---:|---:|---:|---:|---:|']
    for name,s in result['scenarios'].items():
        if not s['feasible']:lines.append(f'| {name} | 当前约束下不可行/无解 | — | — | — | — | — |');continue
        lines.append(f"| {name} | {s['total_hours']:.4f} | {s['by_language']['zh']['cer']['rate']:.6%} | {s['by_language']['en']['wer']['rate']:.6%} | {s['by_dataset']['seniortalk_test']['hours']:.4f} | {s['by_dataset']['kespeech_dialect']['hours']:.4f} | {s['optimality']['mip_gap']:.6%} |")
    lookup={c['id']:c for c in candidates}
    for name,s in result['scenarios'].items():
        if not s['feasible']:continue
        lines+=['','## '+name,'',f"小时数上界 {s['optimality']['total_hours_upper_bound']:.6f}；仅在上述固定范围、选择单位和最低覆盖约束内优化。",'',
                '| 来源 | 选择单位数 | 小时 | CER | WER |','|---|---:|---:|---:|---:|']
        for ds,g in s['by_dataset'].items():lines.append(f"| {ds} | {g['selected_units']} | {g['hours']:.4f} | {g['counts']['cer']['rate']:.4%} | {g['counts']['wer']['rate']:.4%} |")
        lines+=['','| 方言 | 说话人组 | 条数 | 小时 | CER |','|---|---:|---:|---:|---:|']
        for d,g in s['dialects'].items():lines.append(f"| {d} | {g['speaker_groups']} | {g['samples']} | {g['hours']:.4f} | {g['counts']['cer']['rate']:.4%} |")
        lines+=['','| 对话/会议 | 场次 | 小时 |','|---|---|---:|']
        for uid in s['selected_ids']:
            c=lookup[uid]
            if c['unit']=='whole_session':lines.append(f"| {c['dataset']} | {c['session_id']} | {c['hours']:.4f} |")
        selected=OUT/(name+'_selected_units.jsonl');selected.write_text(''.join(json.dumps(lookup[uid],ensure_ascii=False)+'\n' for uid in s['selected_ids']))
    (OUT/'current_bilingual.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
