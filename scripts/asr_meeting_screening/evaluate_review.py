"""Evaluate frozen meeting predictions after a user exports independent review."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from prepare import ROOT,read,save,sha

def support(case,values):
    if any(values.get(k) not in ('YES','NO','UNCERTAIN') for k in ('A','B')):raise ValueError('Missing A/B answer')
    by_side={case['mapping'][k]:values[k] for k in ('A','B')}
    if 'UNCERTAIN' in by_side.values():return 'UNKNOWN'
    return 'ERROR' if by_side['hypothesis']=='NO' else 'CORRECT'

def validate_answers(export,cases):
    if export.get('schema_version')!='meeting-review-v1' or export.get('dataset_id')!=sha(ROOT/'cases.json'):
        raise ValueError('Review version or dataset does not match frozen cases')
    answers=export.get('answers',{});lookup={c['candidate_id']:c for c in cases};gold={}
    for cid,a in answers.items():
        if cid not in lookup:raise ValueError('Unknown candidate ID')
        if not (a.get('stage1',{}).get('submitted') and a.get('stage2',{}).get('submitted')):continue
        if not a.get('listened'):raise ValueError('Completed review lacks listened flag')
        s1,s2=a['stage1'],a['stage2'];c=lookup[cid]
        audio=support(c,s1);integrated=support(c,s2['integrated'])
        if s2.get('judgment') not in ('SUPPORT_A','SUPPORT_B','BOTH_EXPLAINABLE','BOTH_CONFLICT','INSUFFICIENT'):
            raise ValueError('Invalid context judgment')
        if s2['judgment'] in ('SUPPORT_A','SUPPORT_B','BOTH_CONFLICT') and not (s2.get('reason','').strip() or s2.get('audio_note','').strip()):
            raise ValueError('Context preference lacks reason')
        views={v['turn_id']:v for v in read(ROOT/'inputs/meeting'/(cid+'.json'))['context_views']}
        for e in s2.get('evidence',[]):
            v=views[e['turn_id']];start,end=e['range']
            if type(start)is not int or type(end)is not int or not 0<=start<end<=len(v['text']) or v['text'][start:end]!=e['quote']:
                raise ValueError('Human quote or offsets do not match input')
        gold[cid]=dict(integrated=integrated,audio=audio,seen_model=bool(a.get('revealed_model_results')),context=s2['judgment'])
    return gold

def metrics(predictions,gold,field,hold_seen=False):
    counts=Counter();output=Counter();reviewed=0;unknown_alarms=0;missed=[];false=[]
    for p in predictions:
        cid=p['candidate_id']
        if cid not in gold:continue
        reviewed+=1;g=gold[cid];truth='UNKNOWN' if hold_seen and g['seen_model'] else g[field]
        pred=p['prediction'];output[pred]+=1
        if truth=='UNKNOWN':
            counts['UNKNOWN']+=1;unknown_alarms+=pred=='ERROR';continue
        cell=('TP' if truth=='ERROR' else 'FP') if pred=='ERROR' else ('FN' if truth=='ERROR' else 'TN')
        counts[cell]+=1
        if cell=='FN':missed.append(int(p['page_index']));counts['FN_'+pred]+=1
        if cell=='FP':false.append(int(p['page_index']))
    tp,fp,fn,tn=(counts[k] for k in ('TP','FP','FN','TN'));ratio=lambda n,d:n/d if d else None
    return dict(reviewed=reviewed,labeled=tp+fp+fn+tn,unknown=counts['UNKNOWN'],TP=tp,FP=fp,FN=fn,TN=tn,
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),
                accuracy=ratio(tp+tn,tp+fp+fn+tn),fpr=ratio(fp,fp+tn),unknown_alarms=unknown_alarms,
                output_counts=dict(output),fn_by_output={k:v for k,v in counts.items() if k.startswith('FN_')},
                false_positive_pages=false,false_negative_pages=missed)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('annotations',type=Path);args=ap.parse_args()
    status=read(ROOT/'export_status.json')
    if not status['complete']:raise ValueError('Wait for frozen model outputs before importing human labels')
    cases=read(ROOT/'cases.json');raw=read(args.annotations);gold=validate_answers(raw,cases)
    with (ROOT/'grid_predictions.csv').open(encoding='utf-8-sig') as f:predictions=list(csv.DictReader(f))
    grouped={}
    for p in predictions:grouped.setdefault((p['method'],p['text_threshold'],p['q0_threshold']),[]).append(p)
    out=ROOT/'human_evaluation';out.mkdir(exist_ok=True)
    (out/'annotations.input.json').write_bytes(args.annotations.read_bytes())
    results=[]
    for (method,t,q),preds in grouped.items():
        results.append(dict(method=method,text_threshold=float(t),q0_threshold=float(q),
                            integrated=metrics(preds,gold,'integrated'),audio=metrics(preds,gold,'audio'),
                            integrated_hold_seen=metrics(preds,gold,'integrated',True)))
    save(out/'metrics.json',results)
    save(out/'verification.json',dict(source_sha256=sha(args.annotations),cases_sha256=sha(ROOT/'cases.json'),
                                     predictions_sha256=sha(ROOT/'grid_predictions.csv'),completed_review=len(gold),unreviewed=1167-len(gold),
                                     self_reported_seen_model=sum(g['seen_model'] for g in gold.values()),no_new_model_calls=True,thresholds_not_reselected=True))
    pct=lambda x:'null' if x is None else f'{x*100:.2f}%'
    lines=['# 两场会议人工审核后的冻结预测评价','',
           f'完整复核{len(gold)}/1167条，其余不当作正确。以下指标仅适用于已审核子集；若只审报警项，召回率不代表全会议。已看模型结果的条目另提供暂缓敏感性结果。没有依据本次金标重选阈值。','',
           '| 方法 | 文本阈值 | q0阈值 | TP | FP | FN | TN | 精确率 | 召回率 | F1 | 准确率 | 误报率 |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        m=r['integrated'];v=[r['method'],r['text_threshold'],r['q0_threshold'],*[m[k] for k in ('TP','FP','FN','TN')],*[pct(m[k]) for k in ('precision','recall','f1','accuracy','fpr')]]
        lines.append('| '+' | '.join(map(str,v))+' |')
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print('reviewed',len(gold),'settings',len(results))

if __name__=='__main__':main()
