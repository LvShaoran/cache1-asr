"""Snapshot completed whole AMI test sessions and assess composition changes."""
import collections
import argparse
import hashlib
import json
from pathlib import Path
from plan_balanced_composition import solve, summarize, OUT, ROOT, load, sha
from plan_meeting_composition import counts, total

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prefix',default='ami_increment')
    parser.add_argument('--require-complete',action='store_true')
    args=parser.parse_args()
    if Path(args.prefix).name!=args.prefix:parser.error('prefix must be a filename stem')
    prefix=args.prefix
    base=ROOT/'evidence/capacity/official_benchmarks/ami_test'
    ev=base/'evaluation';plan=load(ev/'plan.json');plan_hash=sha(ev/'plan.json')
    grouped=collections.defaultdict(list);source_hashes={str(ev/'plan.json'):plan_hash}
    for job in plan['jobs']:grouped[job['id'].split('.')[0]].append(job)
    completed=[];pending={}
    for sid,jobs in grouped.items():
        paths=[ev/'tracks'/j['id']/'verification.json' for j in jobs]
        if not all(p.exists() for p in paths):pending[sid]=dict(done=sum(p.exists() for p in paths),total=len(paths));continue
        parts=[];durations=[]
        for j,p in zip(jobs,paths):
            v=load(p);assert v['status']=='passed' and v['plan_sha256']==plan_hash
            assert v['input_sha256']==sha(j['input'])
            f=ev/'tracks'/j['id'];records=list((f/'recordings').glob('*.json'));assert len(records)==1
            assert sha(records[0])==v['result_sha256'] and sha(f/'summary.json')==v['summary_sha256']
            for path in [p,Path(j['input']),records[0],f/'summary.json']:source_hashes[str(path)]=sha(path)
            a=base/'acquired'/(j['id']+'.json');receipt=load(a);assert receipt['full_decode_verified'];source_hashes[str(a)]=sha(a)
            durations.append(receipt['duration_seconds']);parts.append(dict(counts=counts(v['full_metrics'])))
        completed.append(dict(dataset='ami_official_test',id='ami_official_test/'+sid,session_id=sid,identity=['ami',sid],
            language='en',scene='multi',age='other',unit='whole_session',split='official_Full_ASR_eval',
            hours=max(durations)/3600,tracks=[j['id'] for j in jobs],samples=sum(j['references'] for j in jobs),counts=total(parts)))
    catalogue=load(OUT/'balanced_catalogue.json');fixed=catalogue['fixed'];candidates=catalogue['candidates']+completed
    old_sessions={x['session_id'] for x in catalogue['candidates'] if x['dataset']=='ami'}
    assert not old_sessions & {x['session_id'] for x in completed}
    # Exact enumeration with positive edit-budget cost pruning, preserving whole sessions.
    enfixed=[x for x in fixed if x['language']=='en'];english=[x for x in candidates if x['language']=='en'];envelope={}
    for num,den,label in [(1,25,'under4'),(19,500,'under3_8')]:
        cost=lambda x:den*x['counts']['wer']['errors']-num*x['counts']['wer']['reference_units']
        assert all(cost(x)>0 for x in english)
        budget=-sum(cost(x) for x in enfixed)-1;best=None;newbest=None;feasible=0
        def visit(start,chosen,used):
            nonlocal best,newbest,feasible
            if chosen:
                feasible+=1;s=dict(hours=sum(x['hours'] for x in chosen),sessions=[x['id'] for x in chosen],wer=total(enfixed+chosen)['wer'])
                if best is None or s['hours']>best['hours']:best=s
                if any(x['dataset']=='ami_official_test' for x in chosen) and (newbest is None or s['hours']>newbest['hours']):newbest=s
            for i in range(start,len(english)):
                if used+cost(english[i])<=budget:visit(i+1,chosen+[english[i]],used+cost(english[i]))
        visit(0,[],0);envelope[label]=dict(best=best,best_with_new_test=newbest,feasible_combinations=feasible)
    if args.require_complete:
        assert not pending and len(completed)==16 and sum(len(x['tracks']) for x in completed)==63
        assert load(ev/'status.json')['stage']=='complete'
        assert load(ev/'verification.json')['status']=='passed'
        for path in [ev/'status.json',ev/'verification.json',ev/'summary.json']:source_hashes[str(path)]=sha(path)
    snapshot=dict(source='All 16 AMI test sessions verified complete.' if args.require_complete else 'Completed whole sessions only; completion of full test not required.',
        source_hashes=source_hashes,completed_sessions=completed,pending_sessions=pending,
        original_catalogue_sha256=sha(OUT/'balanced_catalogue.json'),english_envelope=envelope)
    snapshot_path=OUT/(prefix+'_snapshot.json')
    snapshot_path.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
    print('Snapshot',len(completed),'sessions; pending',pending,flush=True)
    print('English envelope',json.dumps(envelope,ensure_ascii=False),flush=True)
    result=dict(snapshot_sha256=sha(snapshot_path),scenarios={})
    scenarios=[('same_margin_balance',dict(target=.75,multi_min=.33,threshold=.038,age_tolerance=.05)),
               ('multi_hours_margin',dict(target=.75,multi_min=.33,threshold=.038,age_tolerance=.05,objective='multi',time_limit=60)),
               ('near_half_under4',dict(target=.75,multi_min=.45,multi_max=.55,age_tolerance=.05))]
    for name,kw in scenarios:
        print('Solving',name,flush=True);s=solve(fixed,candidates,**kw);result['scenarios'][name]=s
        print(name,json.dumps({k:v for k,v in s.items() if k not in ['by_dataset','selected_ids']},ensure_ascii=False),flush=True)
        if s['feasible']:
            lookup={x['id']:x for x in candidates}
            (OUT/(prefix+'_'+name+'_selected.jsonl')).write_text(''.join(json.dumps(lookup[uid],ensure_ascii=False)+'\n' for uid in s['selected_ids']))
        (OUT/(prefix+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
