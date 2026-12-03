"""User rule v2: accept one available direction, keep genuine conflicts separate."""
import copy
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from evaluate_consensus import ROOT,RUN,V2,sha,save,metrics,table,display_fraction

PREVIOUS=ROOT/'consensus_evaluation'
OUT=ROOT/'single_direction_evaluation'
PRED={'PREDICTED_ERROR':'预测错误','PREDICTED_CORRECT':'预测正确','CONFLICT':'两路方向冲突','BOTH_ABSTAIN':'两路均无方向','INVALID':'无有效文本输出'}
ORIGIN={'BOTH_AGREE':'两路同向','TEXT_ONLY':'仅文本有方向','Q0_ONLY':'仅q0有方向','CONFLICT':'两路反向','BOTH_ABSTAIN':'两路均无方向','INVALID':'校验失败'}

def predict(row):
    if row['status']!='VALID':return 'INVALID','INVALID'
    d=row['score_reference']-row['score_hypothesis']
    t='reference' if d>=2 else 'hypothesis' if d<=-2 else 'NONE'
    d=row['q0_hypothesis_nll']-row['q0_reference_nll']
    q='reference' if d>.03 else 'hypothesis' if d<-.03 else 'NONE'
    assert t==row['mapped_text_preference'] and q==row['q0_preference']
    if t==q=='NONE':return 'BOTH_ABSTAIN','BOTH_ABSTAIN'
    if t!='NONE' and q!='NONE' and t!=q:return 'CONFLICT','CONFLICT'
    side=t if t!='NONE' else q
    origin='BOTH_AGREE' if t==q else 'Q0_ONLY' if t=='NONE' else 'TEXT_ONLY'
    return ('PREDICTED_ERROR' if side=='reference' else 'PREDICTED_CORRECT'),origin

def export_csv(path,rows):
    fields=['page_index','reference','hypothesis','score_reference','score_hypothesis','text_delta_reference_minus_hypothesis',
      'text_preference','q0_reference_nll','q0_hypothesis_nll','q0_delta','q0_preference','prediction_cn','decision_origin_cn','previous_prediction_cn',
      'human_preference_integrated_cn','human_preference_audio_cn','human_preference_context_cn',
      'human_integrated','human_audio','human_context','human_context_source','human_context_reason','human_integrated_note',
      'clarification','clarification_category','audio_check','text_reason','candidate_id']
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)

def main():
    files=[RUN/'comparison.pretty.json',PREVIOUS/'per_difference.json',PREVIOUS/'metrics.json',PREVIOUS/'protocol.json',
      V2/'idea1_reannotation_v2_1-120.json',V2/'clarifications.json',Path(__file__)]
    hashes={str(p):sha(p) for p in files}
    model=json.loads(files[0].read_text());predictions={r['candidate_id']:predict(r) for r in model}
    # Human fields joined only after predicting every case.
    old_rows=json.loads((PREVIOUS/'per_difference.json').read_text());old_metric=json.loads((PREVIOUS/'metrics.json').read_text())
    old_protocol=json.loads((PREVIOUS/'protocol.json').read_text())
    for p in [files[0],V2/'idea1_reannotation_v2_1-120.json',V2/'clarifications.json']:
        assert sha(p)==old_protocol['sources_sha256'][str(p)]
    assert len(model)==len(old_rows)==len(predictions)==120
    rows=[]
    for old in old_rows:
        r=copy.deepcopy(old);pred,origin=predictions[r['candidate_id']]
        r.update(previous_prediction=old['consensus_prediction'],previous_prediction_cn=old['prediction_cn'],
            consensus_prediction=pred,prediction_cn=PRED[pred],decision_origin=origin,decision_origin_cn=ORIGIN[origin])
        rows.append(r)
    assert sorted(r['page_index'] for r in rows)==list(range(1,121))
    m={k:metrics(rows,k) for k in ['human_integrated','human_audio']}
    m.update({k+'_hold_clarifications':metrics(rows,k,True) for k in ['human_integrated','human_audio']})
    counts=Counter(r['consensus_prediction'] for r in rows)
    summary={'counts':dict(counts),'origins':dict(Counter(r['decision_origin'] for r in rows)),
      'origin_by_prediction':{origin:dict(Counter(r['consensus_prediction'] for r in rows if r['decision_origin']==origin)) for origin in ORIGIN},
      'classified':counts['PREDICTED_ERROR']+counts['PREDICTED_CORRECT'],
      'coverage':(counts['PREDICTED_ERROR']+counts['PREDICTED_CORRECT'])/120,
      'both_abstain_pages':[r['page_index'] for r in rows if r['consensus_prediction']=='BOTH_ABSTAIN'],
      'conflict_pages':[r['page_index'] for r in rows if r['consensus_prediction']=='CONFLICT'],
      'newly_classified_pages':[r['page_index'] for r in rows if r['decision_origin'] in ('TEXT_ONLY','Q0_ONLY')],
      'abstention_status_renamed_pages':[r['page_index'] for r in rows if r['consensus_prediction']=='BOTH_ABSTAIN'],
      'both_abstain_human_integrated':dict(Counter(r['human_integrated'] for r in rows if r['consensus_prediction']=='BOTH_ABSTAIN'))}
    OUT.mkdir(exist_ok=True)
    save(OUT/'per_difference.json',rows);save(OUT/'metrics.json',m);save(OUT/'summary.json',summary)
    export_csv(OUT/'all_120.csv',rows)
    groups=[('PREDICTED_ERROR','predicted_errors'),('PREDICTED_CORRECT','predicted_correct'),('CONFLICT','conflicts'),('BOTH_ABSTAIN','both_abstain')]
    for pred,name in groups:export_csv(OUT/(name+'.csv'),[r for r in rows if r['consensus_prediction']==pred])
    singles=[r for r in rows if r['decision_origin'] in ('TEXT_ONLY','Q0_ONLY')]
    export_csv(OUT/'single_direction_55.csv',singles)
    # Only 55 prediction changes; double-abstentions merely have a more precise status name.
    assert len(singles)==55 and counts['BOTH_ABSTAIN']==52 and counts['CONFLICT']==7
    assert all(r['consensus_prediction']==r['previous_prediction'] for r in rows if r['decision_origin'] in ('BOTH_AGREE','CONFLICT'))
    both=[r for r in rows if r['consensus_prediction']=='BOTH_ABSTAIN']
    (OUT/'both_abstain.md').write_text('\n'.join(['# 两路均无方向：52条','',
      '文本分差绝对值<2，且q0分差绝对值≤0.03。无方向仅表示未达门槛，不代表相同分数或已确认正确；人工列沿用保存的复标答案。＊表示另有用户澄清，原话见CSV。','',
      '[完整CSV（含理由及澄清）](both_abstain.csv) · [本轮报告](report.md)','']+table(both))+'\n')
    protocol=dict(version='text-q0-single-direction-v2',created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
      rule='Both agree or exactly one direction: reference => predicted error, hypothesis => predicted correct. Opposite non-NONE directions => conflict. Both NONE => separate both_abstain.',
      thresholds={'text':'>=2 absolute ordinal score difference','q0':'>0.03 absolute NLL difference'},
      labels='Reuse verified current human integrated/audio/context separately; later clarifications retained, no silent overrides',
      denominators='Same as preceding rule: integrated errors52/correct46/uncertain22; audio errors24/correct90/uncertain6. BOTH included in correct, NEITHER included in error; conflict/abstention counted as missed. Uniform hold12 sensitivity also reported.',
      model_calls=0,new_cost=0,independent_test=False,old_final_verdict_unchanged=True,source_hashes=hashes)
    save(OUT/'protocol.json',protocol)
    lines=['# 文本＋q0：允许单路方向的规则v2','',
      '更新：'+protocol['created_at']+'。按用户新规则重新统计，模型和人工原件未变，无新模型调用。','',
      '[全120条CSV](all_120.csv) · [预测错误](predicted_errors.csv) · [预测正确](predicted_correct.csv) · [冲突](conflicts.csv) · **[双侧无方向52条（表格）](both_abstain.md)** · [双侧无方向CSV](both_abstain.csv) · [新增接纳的单路55条](single_direction_55.csv) · [指标](metrics.json)','',
      '## 新规则与上一版的区别','',
      '仍沿用文本|分差|≥2、q0|分差|>0.03：两路同向沿用该方向；只有一路有方向，采用该方向；reference→预测错误，hypothesis→预测正确；两路方向相反仍待核；两路都无方向单独整理。无方向表示低于既有门槛，不必是分差为零。', '',
      '上一版107条未形成双侧一致偏向，其中20条仅文本有方向、35条仅q0有方向，合计55条本次加入预测；另外52条两路都无方向。原先6条同向和7条冲突不变。','',
      '## 数量','', '| 方向来源 | 预测错误 | 预测正确 | 其他 |','|---|---:|---:|---:|']
    for origin in ['BOTH_AGREE','TEXT_ONLY','Q0_ONLY','CONFLICT','BOTH_ABSTAIN']:
        z=summary['origin_by_prediction'][origin];lines.append(f"| {ORIGIN[origin]} | {z.get('PREDICTED_ERROR',0)} | {z.get('PREDICTED_CORRECT',0)} | {sum(v for k,v in z.items() if k not in ('PREDICTED_ERROR','PREDICTED_CORRECT'))} |")
    lines+=['',f"合计预测错误{counts['PREDICTED_ERROR']}条、预测正确{counts['PREDICTED_CORRECT']}条、冲突{counts['CONFLICT']}条、两路无方向{counts['BOTH_ABSTAIN']}条。分类覆盖{summary['classified']}/120={summary['coverage']*100:.2f}%，覆盖不是准确率。",'',
      '## 召回率及上一版对照','',
      '错误分母＝人工仅支持reference＋双方不符；正确分母＝人工仅支持hypothesis＋双方相容。人工不确定不进入真值分母，冲突和无方向样本仍作为未召回留在相应分母。综合判断与局部发音分开，不能用局部发音直接否定上下文选词错误。','',
      '| 人工口径 | 旧错误召回 | 新错误召回 | 旧正确召回 | 新正确召回 |','|---|---|---|---|---|']
    for key,title in [('human_integrated','当前综合判断'),('human_audio','当前局部发音'),('human_integrated_hold_clarifications','综合：暂缓12条澄清'),('human_audio_hold_clarifications','发音：暂缓12条澄清')]:
        a,b=old_metric[key],m[key];lines.append(f"| {title} | {display_fraction(a['error']['recall'])} | {display_fraction(b['error']['recall'])} | {display_fraction(a['correct']['recall'])} | {display_fraction(b['correct']['recall'])} |")
    lines+=['', '只看人工明确单侧偏向的补充口径：','', '| 人工口径 | 仅reference召回 | 仅hypothesis召回 |','|---|---|---|']
    for key,title in [('human_integrated','综合判断'),('human_audio','局部发音')]:
        lines.append(f"| {title} | {display_fraction(m[key]['error']['strict_one_side_recall'])} | {display_fraction(m[key]['correct']['strict_one_side_recall'])} |")
    lines+=['','## 预测中人工支持、否定与未确定','', '| 人工口径 | 预测 | 数量 | 支持 | 否定 | 不确定 | 可裁决精确率 |','|---|---|---:|---:|---:|---:|---|']
    for key,title in [('human_integrated','综合判断'),('human_audio','局部发音')]:
        for target,label in [('error','错误'),('correct','正确')]:
            z=m[key][target];lines.append(f"| {title} | {label} | {z['selected']} | {len(z['supported_pages'])} | {len(z['denied_pages'])} | {len(z['uncertain_pages'])} | {display_fraction(z['precision_decidable'])} |")
    lines+=['','## 两路均无方向','',
      f"共52条，序号：{summary['both_abstain_pages']}。",'',
      '人工综合标签分布：`'+json.dumps(summary['both_abstain_human_integrated'],ensure_ascii=False)+'`。这些条目未被规则分类，不能归为正确；完整候选、分数、q0及三层人工偏向见[both_abstain.csv](both_abstain.csv)和[52条表格](both_abstain.md)。','',
      '## 两路冲突','']+table([r for r in rows if r['consensus_prediction']=='CONFLICT'])
    lines+=['','## 解释边界','',
      '人工偏向沿用当前保存的综合判断，另列局部发音和上下文三列，并保留12条用户后续澄清。第31条原综合支持hypothesis、原发音支持reference，用户随后说明发音不确定；主表按原保存答案复现，暂缓12条口径单独展示，不自动改金标。', '',
      '规则更宽松提高覆盖，并不意味着新增预测均正确。相对NLL或文本偏好仍可能误判；两路相容或单路有方向也不能自动排除双错。该120条是开发数据，本轮规则为查看开发结果后指定，不是独立测试；这里的“错误/正确”是规则预测，不改原有final_verdict。','',
      '预测先只从模型结果生成，再关联人工列。旧同向规则报告与数据完整保留，所有输入哈希校验不变；没有重跑模型、修改阈值或产生费用。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    assert all(sha(p)==h for p,h in hashes.items())
    save(OUT/'verification.json',dict(rows=120,old_inputs_unchanged=True,predictions_before_human_join=True,
      original_agreement_and_conflict_unchanged=True,single_direction_new_predictions=55,both_abstain=52,new_model_calls=0))
    print(json.dumps(summary,ensure_ascii=False))
    for key in ['human_integrated','human_audio']:
        print(key,json.dumps({k:{f:v[f] for f in ['recall','selected','supported_pages','denied_pages','uncertain_pages']} for k,v in m[key].items() if k in ('error','correct')},ensure_ascii=False))

if __name__=='__main__':main()
