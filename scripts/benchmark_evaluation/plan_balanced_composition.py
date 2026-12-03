"""Audit language, age and scene balance under separate CER/WER constraints."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import collections
import itertools
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from plan_meeting_composition import ROOT, OUT, total
from plan_current_bilingual import digest

def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build():
    old=load(OUT/'current_bilingual_catalogue.json')
    for p,h in old['source_sha256'].items():assert sha(p)==h,p
    fixed=[dict(x,scene='single',age='other') for x in old['fixed'] if x['dataset'] in ['aishell1','librispeech_test-clean','librispeech_test-other']]
    candidates=[dict(x,scene='single' if x['dataset']=='kespeech_dialect' else 'multi',age='senior' if x['dataset']=='seniortalk_test' else 'other') for x in old['candidates']]
    sources={str(OUT/'current_bilingual_catalogue.json'):sha(OUT/'current_bilingual_catalogue.json')}
    for ds,base,inp in [('kespeech_mandarin',ROOT/'evidence/capacity/kespeech_mirror_test/evaluation','input.jsonl'),
                        ('childmandarin_test',ROOT/'evidence/capacity/official_benchmarks/childmandarin_test','input.jsonl')]:
        source=[json.loads(l) for l in (base/inp).read_text().splitlines()];sources[str(base/inp)]=sha(base/inp)
        groups={}
        for i,r in enumerate(source):
            if ds=='kespeech_mandarin' and r['dialect']!='Mandarin':continue
            path=base/'batches'/f'{i//100:03d}'/'recordings'/(digest([r['dataset'],r['recording_id']])+'.json')
            v=load(path);sources[str(path)]=sha(path)
            assert v['source_sha256']==r['source_audio_sha256'] and v['annotations']['sed']['status']=='valid'
            assert len(v['blocks'])==1 and v['blocks'][0]['text']==r['text']
            metric={m:{k:v['blocks'][0]['scores']['normalized'][m][k] for k in ['errors','reference_units']} for m in ['cer','wer']}
            sid=r['speaker_id'];g=groups.setdefault(sid,dict(parts=[],hours=0.,sample_ids=[]))
            g['parts'].append(dict(counts=metric));g['hours']+=(r['duration_seconds'] if ds=='kespeech_mandarin' else r['frames']/16000)/3600
            g['sample_ids'].append(r['recording_id'])
        items=[]
        for sid,g in groups.items():
            items.append(dict(dataset=ds,id=ds+'/'+sid,identity=[ds,sid],speaker_id=sid,unit='speaker_all_selected_variety',
                split='mirror_test' if ds=='kespeech_mandarin' else 'official_test',language='zh',scene='single',age='child' if ds=='childmandarin_test' else 'other',
                hours=g['hours'],samples=len(g['sample_ids']),sample_ids=g['sample_ids'],counts=total(g['parts'])))
        previous=next(x for x in old['fixed'] if x['dataset']==ds)
        for m,v in total(items).items():
            for k in ['errors','reference_units']:assert v[k]==previous['counts'][m][k]
        assert abs(sum(x['hours'] for x in items)-previous['hours'])<1e-9
        candidates+=items
    catalogue=dict(fixed=fixed,candidates=candidates,source_sha256=sources,
        policy='Complete AISHELL-1 and both LibriSpeech test partitions fixed. KeSpeech Mandarin optional by speaker, dialect optional by all non-Mandarin samples per speaker. ChildMandarin optional by whole speaker, with a separate all-child scenario. SeniorTalk official test and existing development meetings selected as whole sessions. All SED skips retained in original score counts. No partially completed AMI official test. Post-hoc selection only.',
        ratios='Language shares ±1 percentage point around 70/75/80% Chinese; age child/senior within [0.9,1.1]; near equal scene means multi share [0.45,0.55]. Age flexible plans require >=2 hours each child and senior.',
        coverage='All 8 dialects; >=1 English meeting (AMI or ICSI); >=1 non-senior Chinese dialogue/meeting. No requirement to include every adult meeting dataset.')
    (OUT/'balanced_catalogue.json').write_text(json.dumps(catalogue,ensure_ascii=False,indent=2)+'\n')
    return fixed,candidates

def summarize(fixed,chosen):
    a=fixed+chosen;by=collections.defaultdict(list)
    for x in a:by[x['dataset']].append(x)
    hours=sum(x['hours'] for x in a)
    languages={l:sum(x['hours'] for x in a if x['language']==l) for l in ['zh','en']}
    scene={l:sum(x['hours'] for x in a if x['scene']==l) for l in ['single','multi']}
    ages={l:sum(x['hours'] for x in a if x['age']==l) for l in ['child','senior']}
    return dict(total_hours=hours,language_hours=languages,zh_fraction=languages['zh']/hours,scene_hours=scene,multi_fraction=scene['multi']/hours,
        age_hours=ages,child_senior_ratio=ages['child']/ages['senior'] if ages['senior'] else None,
        by_language={l:total([x for x in a if x['language']==l]) for l in ['zh','en']},
        by_dataset={k:dict(units=len(v),hours=sum(x['hours'] for x in v),samples=sum(x.get('samples',0) for x in v),counts=total(v)) for k,v in by.items()},
        selected_ids=[x['id'] for x in chosen])

def solve(fixed,candidates,target=None,multi_min=None,multi_max=None,full_child=False,force_icsi=False,objective='hours',min_age=2,threshold=.04,time_limit=40,age_tolerance=.1):
    matrix=[];lo=[];hi=[]
    def add(fn,lower=-np.inf,upper=np.inf):
        baseline=sum(fn(x) for x in fixed)
        matrix.append([fn(x) for x in candidates]);lo.append(lower-baseline);hi.append(upper-baseline)
    num,den=(1,25) if threshold==.04 else (19,500)
    for lang,metric in [('zh','cer'),('en','wer')]:
        add(lambda x,l=lang,m=metric:den*x['counts'][m]['errors']-num*x['counts'][m]['reference_units'] if x['language']==l else 0,upper=-1)
    if target is not None:
        add(lambda x:x['hours']*((1 if x['language']=='zh' else 0)-(target-.01)),lower=0)
        add(lambda x:x['hours']*((1 if x['language']=='zh' else 0)-(target+.01)),upper=0)
    if multi_min is not None:add(lambda x:x['hours']*((1 if x['scene']=='multi' else 0)-multi_min),lower=0)
    if multi_max is not None:add(lambda x:x['hours']*((1 if x['scene']=='multi' else 0)-multi_max),upper=0)
    add(lambda x:x['hours']*(1 if x['age']=='child' else -(1-age_tolerance) if x['age']=='senior' else 0),lower=0)
    add(lambda x:x['hours']*(1 if x['age']=='child' else -(1+age_tolerance) if x['age']=='senior' else 0),upper=0)
    for age in ['child','senior']:add(lambda x,age=age:x['hours'] if x['age']==age else 0,lower=min_age)
    add(lambda x:int(x['scene']=='multi' and x['language']=='en'),lower=1)
    add(lambda x:int(x['scene']=='multi' and x['language']=='zh' and x['age']!='senior'),lower=1)
    if force_icsi:add(lambda x:int(x['dataset']=='icsi'),lower=1)
    for dialect in sorted({d for c in candidates for d in c.get('dialects',{})}):add(lambda x,d=dialect:int(d in x.get('dialects',{})),lower=1)
    duplicates=collections.Counter(tuple(x['identity']) for x in candidates)
    for key,n in duplicates.items():
        if n>1:add(lambda x,key=key:int(tuple(x.get('identity',[]))==key),upper=1)
    weights=np.array([x['hours'] if objective=='hours' or x['scene']=='multi' else 0 for x in candidates])
    lower=np.array([int(full_child and x['dataset']=='childmandarin_test') for x in candidates])
    # Relaxed optimization provides a valid upper bound; infeasibility can be certified faster.
    result=milp(-weights,integrality=np.ones(len(candidates)),bounds=Bounds(lower,1),constraints=LinearConstraint(matrix,lo,hi),
                options={'time_limit':time_limit,'mip_rel_gap':.00005})
    if result.x is None:return dict(feasible=False,status=int(result.status),message=result.message)
    bits=np.rint(result.x).astype(int);assert np.allclose(result.x,bits,atol=1e-5)
    for row,l,u in zip(matrix,lo,hi):assert l-1e-8<=sum(v*int(w) for v,w in zip(row,bits))<=u+1e-8
    chosen=[x for x,b in zip(candidates,bits) if b];s=summarize(fixed,chosen)
    for lang,metric in [('zh','cer'),('en','wer')]:
        c=s['by_language'][lang][metric];assert den*c['errors']<num*c['reference_units']
    ids=[(x['dataset'],uid) for x in chosen for uid in x.get('sample_ids',[])]
    assert len(ids)==len(set(ids))
    assert len({tuple(x['identity']) for x in chosen})==len(chosen)
    s.update(feasible=True,solver_status=int(result.status),message=result.message,gap=float(result.mip_gap),
        variable_objective_upper_bound=-float(result.mip_dual_bound),settings=dict(target_zh=target,multi_min=multi_min,multi_max=multi_max,
        full_child=full_child,force_icsi=force_icsi,objective=objective,min_age=min_age,threshold=threshold,age_tolerance=age_tolerance))
    return s

def main():
    fixed,candidates=build();result=dict(catalogue_sha256=sha(OUT/'balanced_catalogue.json'),scenarios={})
    def attempt(name,**kw):
        print('Solving',name,flush=True);s=solve(fixed,candidates,**kw);result['scenarios'][name]=s
        (OUT/'balanced.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(name,json.dumps({k:v for k,v in s.items() if k not in ['selected_ids','by_dataset']},ensure_ascii=False),flush=True)
        return s
    # English whole-meeting envelope, exhaustively enumerated independently of the Chinese choices.
    en=[x for x in candidates if x['language']=='en'];enfixed=[x for x in fixed if x['language']=='en'];feasible=[]
    for mask in range(1,1<<len(en)):
        chosen=[x for i,x in enumerate(en) if mask>>i&1];m=total(enfixed+chosen)['wer']
        if 25*m['errors']<m['reference_units']:feasible.append(dict(hours=sum(x['hours'] for x in chosen),ids=[x['id'] for x in chosen],wer=m))
    result['english_meetings']=dict(candidate_sessions=len(en),feasible_combinations=len(feasible),best=max(feasible,key=lambda x:x['hours']),
        with_icsi=[x for x in feasible if any(uid.startswith('icsi/') for uid in x['ids'])])
    for target in [.70,.75,.80]:attempt(f'fullchild_ratio{target}',target=target,multi_min=.45,multi_max=.55,full_child=True)
    for target in [.70,.75,.80]:attempt(f'flexchild_ratio{target}',target=target,multi_min=.45,multi_max=.55)
    # Diagnostic: can the age balance be met at all with these error caps?
    attempt('fullchild_without_scene_limit',full_child=True)
    for target in [.70,.75,.80]:attempt(f'best_duration_ratio{target}',target=target)
    # Bound the achievable multi-person fraction for each language ratio.
    for target in [.70,.75,.80]:
        low,high=0.,.45;best=None
        for _ in range(7):
            mid=(low+high)/2;s=attempt(f'fraction_probe_{target}_{mid:.6f}',target=target,multi_min=mid,time_limit=25)
            if s['feasible']:low=mid;best=s
            elif s['status']==2:high=mid
            else:break
        result.setdefault('fraction_bounds',{})[str(target)]=dict(feasible_lower=low,infeasible_upper=high,best=best)
    attempt('icsi_balanced_age',target=.75,force_icsi=True)
    (OUT/'balanced.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    lookup={x['id']:x for x in candidates}
    for name,s in result['scenarios'].items():
        if s['feasible']:
            (OUT/('balanced_'+name+'_selected.jsonl')).write_text(''.join(json.dumps(lookup[uid],ensure_ascii=False)+'\n' for uid in s['selected_ids']))
    print('DONE',flush=True)

if __name__=='__main__':main()
