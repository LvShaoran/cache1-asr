"""Whole-session maximum-duration candidates with independent zh CER / en WER limits."""
import collections
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from plan_meeting_composition import ROOT, OUT, total


def main():
    old=json.loads((OUT/'analysis.json').read_text())
    previous=json.loads((OUT/'with_childmandarin.json').read_text())
    for p,h in {**old['source_sha256'],**previous['source_sha256']}.items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    fixed=previous['fixed']; candidates=old['candidates']
    fixed_hours=sum(v['hours'] for k,v in previous['scenarios']['keep_previous_45']['ratios'].items() if k!='meetings')
    def summarize(selected):
        assert len({tuple(c['identity']) for c in selected})==len(selected)
        groups=collections.defaultdict(list)
        for c in selected:groups[c['dataset']].append(c)
        return dict(total_hours=fixed_hours+sum(x['timeline_seconds'] for x in selected)/3600,
            meeting_hours=sum(x['timeline_seconds'] for x in selected)/3600,meetings=len(selected),
            by_language={lang:total([x for x in fixed+selected if x['language']==lang]) for lang in ['zh','en']},
            by_dataset={ds:dict(meetings=len(v),hours=sum(x['timeline_seconds'] for x in v)/3600) for ds,v in sorted(groups.items())},selected=selected)

    scenarios={}
    for numerator,denominator,label in [(1,25,'under_4'),(19,500,'under_3_8')]:
        matrix=[];lower=[];upper=[]
        for lang,metric in [('zh','cer'),('en','wer')]:
            cost=lambda x:denominator*x['counts'][metric]['errors']-numerator*x['counts'][metric]['reference_units']
            matrix.append([cost(c) if c['language']==lang else 0 for c in candidates])
            lower.append(-np.inf);upper.append(-sum(cost(x) for x in fixed if x['language']==lang)-1)
        for identity in sorted({tuple(c['identity']) for c in candidates}):
            matrix.append([int(tuple(c['identity'])==identity) for c in candidates]);lower.append(0);upper.append(1)
        # Keep all previously requested scene/age source types represented.
        for ds in ['seniortalk','ami','aishell4','alimeeting_near','magicdata_ramc']:
            matrix.append([int(c['dataset']==ds) for c in candidates]);lower.append(1);upper.append(np.inf)
        result=milp(-np.array([c['timeline_seconds'] for c in candidates]),integrality=np.ones(len(candidates)),
            bounds=Bounds(0,1),constraints=LinearConstraint(matrix,lower,upper),options={'time_limit':60,'mip_rel_gap':0})
        assert result.success,result.message
        chosen=np.rint(result.x).astype(int)
        assert np.allclose(result.x,chosen,atol=1e-6)
        assert all(l<=sum(int(v)*int(w) for v,w in zip(row,chosen))<=u for row,l,u in zip(matrix,lower,upper))
        s=summarize([c for c,take in zip(candidates,chosen) if take])
        s['optimality']=dict(status=result.message,mip_gap=float(result.mip_gap),threshold=f'{numerator}/{denominator}',
            objective='Maximum sum of whole-session timeline seconds; fixed singles and all local children; minimum one session per five specified source types; one AliMeeting view per session.')
        scenarios[label]=s

    old_ami=[c for c in previous['scenarios']['keep_previous_45']['selected'] if c['dataset']=='ami']
    pairs=[]
    for pair in itertools.combinations(old_ami,2):
        metrics=total([x for x in fixed if x['language']=='en']+list(pair))
        assert 25*metrics['wer']['errors']<metrics['wer']['reference_units']
        pairs.append(dict(sessions=[c['session_id'] for c in pair],hours=sum(c['timeline_seconds'] for c in pair)/3600,metrics=metrics))
    result=dict(description='Post-hoc development candidates, not independent validation or a frozen final benchmark.',
        fixed=fixed,scenarios=scenarios,original_three_ami_pairs=pairs,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [OUT/'analysis.json',OUT/'with_childmandarin.json']})
    (OUT/'bilingual_duration.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    lines=['# 中英文独立门槛下的最大时长候选','',
        '固定完整AISHELL-1/LibriSpeech test和全部本地ChildMandarin开发短句；保留至少一场RAMC、AliMeeting近场、AISHELL-4、SeniorTalk和AMI。按完整会话时间线最大化时长，非净发声小时。看过成绩后的开发组合，不能称为独立测试。','',
        '| 门槛 | 中文CER | 英文WER | 对话/会议数 | 总小时 |','|---|---:|---:|---:|---:|']
    for key,s in scenarios.items():
        lines.append(f"| {key} | {s['by_language']['zh']['cer']['rate']:.4%} | {s['by_language']['en']['wer']['rate']:.4%} | {s['meetings']} | {s['total_hours']:.4f} |")
    lines+=['','## 原选三场AMI的两场组合','','| AMI场次 | 小时 | 加入完整LibriSpeech test后的WER |','|---|---:|---:|']
    for p in pairs:lines.append(f"| {', '.join(p['sessions'])} | {p['hours']:.4f} | {p['metrics']['wer']['rate']:.4%} |")
    for key,s in scenarios.items():
        lines+=['','## '+key,'','| 来源 | 场次 | 小时 |','|---|---:|---:|']
        for ds,g in s['by_dataset'].items():lines.append(f"| {ds} | {g['meetings']} | {g['hours']:.4f} |")
        lines+=['','| 数据集 | 场次ID | 小时 | 场次CER | 场次WER |','|---|---|---:|---:|---:|']
        for c in s['selected']:lines.append(f"| {c['dataset']} | {c['session_id']} | {c['timeline_seconds']/3600:.4f} | {c['counts']['cer']['rate']:.4%} | {c['counts']['wer']['rate']:.4%} |")
    (OUT/'bilingual_duration.md').write_text('\n'.join(lines)+'\n')
    for key,s in scenarios.items():
        print(key, s['total_hours'],s['by_language'],s['by_dataset'])


if __name__=='__main__':main()
