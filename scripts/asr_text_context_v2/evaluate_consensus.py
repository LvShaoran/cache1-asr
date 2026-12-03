"""User-defined consensus rule; human labels joined only after predictions."""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from pilot import ROOT,BASE,save

RUN=ROOT/'runs/2865ce7d43b601cd6dc9'
V2=BASE/'evidence/capacity/asr_audio_evidence_feasibility/reannotation_v2'
OUT=ROOT/'consensus_evaluation'
NAMES={'REFERENCE_ONLY':'仅reference','HYPOTHESIS_ONLY':'仅hypothesis','BOTH_COMPATIBLE':'双方相容',
 'NEITHER_COMPATIBLE':'双方不符','UNCERTAIN':'不确定','BOTH_EXPLAINABLE':'两者各有解释',
 'BOTH_CONFLICT':'上下文与双方冲突','INSUFFICIENT':'线索不足'}
PRED={'PREDICTED_ERROR':'预测错误（双reference）','PREDICTED_CORRECT':'预测正确（双hypothesis）',
 'CONFLICT':'两路冲突','NO_CONSENSUS':'未形成双侧一致偏向','INVALID':'无有效文本输出'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def support(case,answer):
    a,b=answer['A'],answer['B']
    r,h=(a,b) if case['a_side']=='reference' else (b,a)
    if r not in ('YES','NO') or h not in ('YES','NO'):return 'UNCERTAIN'
    return {('YES','NO'):'REFERENCE_ONLY',('NO','YES'):'HYPOTHESIS_ONLY',('YES','YES'):'BOTH_COMPATIBLE',('NO','NO'):'NEITHER_COMPATIBLE'}[(r,h)]
def context_support(case,answer):
    j=answer['judgment']
    if j=='SUPPORT_A':return 'REFERENCE_ONLY' if case['a_side']=='reference' else 'HYPOTHESIS_ONLY'
    if j=='SUPPORT_B':return 'HYPOTHESIS_ONLY' if case['a_side']=='reference' else 'REFERENCE_ONLY'
    return j

def predict(row):
    if row['status']!='VALID':return 'INVALID'
    # Use fixed thresholds, never human annotation, semantic tags or relative argmax below margin.
    delta=row['score_reference']-row['score_hypothesis']
    text='reference' if delta>=2 else 'hypothesis' if delta<=-2 else 'NONE'
    qd=row['q0_hypothesis_nll']-row['q0_reference_nll']
    audio='reference' if qd>.03 else 'hypothesis' if qd<-.03 else 'NONE'
    assert text==row['mapped_text_preference'] and audio==row['q0_preference']
    if text==audio=='reference':return 'PREDICTED_ERROR'
    if text==audio=='hypothesis':return 'PREDICTED_CORRECT'
    if text!='NONE' and audio!='NONE':return 'CONFLICT'
    return 'NO_CONSENSUS'

def truth(label):
    if label in ('REFERENCE_ONLY','NEITHER_COMPATIBLE'):return 'ERROR'
    if label in ('HYPOTHESIS_ONLY','BOTH_COMPATIBLE'):return 'CORRECT'
    return 'UNCERTAIN'

def ratio(n,d):return dict(n=n,d=d,rate=n/d if d else None)
def metrics(rows,key,hold_clarifications=False):
    labels={r['page_index']:('UNCERTAIN' if hold_clarifications and r['clarification'] else r[key]) for r in rows}
    def lab(r):return labels[r['page_index']]
    result=dict(n=len(rows),human_label_counts=dict(Counter(labels.values())),
      prediction_counts=dict(Counter(r['consensus_prediction'] for r in rows)),
      held_pages=[r['page_index'] for r in rows if hold_clarifications and r['clarification']])
    for target,pred in [('ERROR','PREDICTED_ERROR'),('CORRECT','PREDICTED_CORRECT')]:
        gold=[r for r in rows if truth(lab(r))==target]
        selected=[r for r in rows if r['consensus_prediction']==pred]
        yes=[r['page_index'] for r in selected if truth(lab(r))==target]
        no=[r['page_index'] for r in selected if truth(lab(r)) not in (target,'UNCERTAIN')]
        unknown=[r['page_index'] for r in selected if truth(lab(r))=='UNCERTAIN']
        result[target.lower()]=dict(recall=ratio(len(yes),len(gold)),selected=len(selected),
            supported_pages=yes,denied_pages=no,uncertain_pages=unknown,
            precision_decidable=ratio(len(yes),len(yes)+len(no)),
            missed_pages=[r['page_index'] for r in gold if r['consensus_prediction']!=pred],
            strict_one_side_recall=ratio(sum(r['consensus_prediction']==pred for r in rows if lab(r)==('REFERENCE_ONLY' if target=='ERROR' else 'HYPOTHESIS_ONLY')),
                sum(lab(r)==('REFERENCE_ONLY' if target=='ERROR' else 'HYPOTHESIS_ONLY') for r in rows)))
    assert sum(result['human_label_counts'].values())==len(rows)
    return result

def write_csv(path,rows):
    fields=['page_index','reference','hypothesis','score_reference','score_hypothesis','text_delta_reference_minus_hypothesis',
        'text_preference','q0_reference_nll','q0_hypothesis_nll','q0_delta','q0_preference','prediction_cn',
        'human_preference_integrated_cn','human_preference_audio_cn','human_preference_context_cn',
        'human_integrated','human_audio','human_context','human_context_source','human_context_reason','human_integrated_note',
        'clarification','clarification_category','audio_check','text_reason','candidate_id']
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def display_fraction(x):return f"{x['n']}/{x['d']}（{x['rate']*100:.2f}%）" if x['rate'] is not None else f"{x['n']}/{x['d']}（null）"
def table(rows):
    lines=['| 序号 | reference / hypothesis | 文本分 ref / hyp | 文本偏向 | q0偏向 | 人工综合偏向 | 人工发音偏向 | 人工上下文偏向 |',
           '|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['page_index']}{'＊' if r['clarification'] else ''} | {r['reference'] or '∅'} / {r['hypothesis'] or '∅'} | {r['score_reference']} / {r['score_hypothesis']} | {r['text_preference']} | {r['q0_preference']} | {r['human_preference_integrated_cn']} | {r['human_preference_audio_cn']} | {r['human_preference_context_cn']} |")
    return lines

def main():
    sources=[RUN/'comparison.pretty.json',RUN/'results.json',RUN/'protocol.json',
      V2/'idea1_reannotation_v2_1-120.json',V2/'clarifications.json',V2/'evaluation/per_difference.json',Path(__file__)]
    hashes={str(p):sha(p) for p in sources}
    model=json.loads(sources[0].read_text());predictions={r['candidate_id']:predict(r) for r in model}
    # Predictions above are constructed without reading human labels.
    raw=json.loads((V2/'idea1_reannotation_v2_1-120.json').read_text())
    clar=json.loads((V2/'clarifications.json').read_text());assert clar['source_sha256']==sha(V2/'idea1_reannotation_v2_1-120.json')
    cs={r['candidate_id']:r for r in clar['items']};cases={r['candidate_id']:r for r in raw['cases']}
    previous={r['candidate_id']:r for r in json.loads((V2/'evaluation/per_difference.json').read_text())}
    assert len(model)==len(cases)==len(predictions)==120
    rows=[]
    for m in model:
        cid=m['candidate_id'];c=cases[cid];a=raw['reannotations'][cid];p=previous[cid]
        assert c['page_index']==m['page_index'] and c['difference_id']==cid
        assert m['reference']==c['span']['reference_span'] and m['hypothesis']==c['span']['hypothesis_span']
        assert c['audio_sha256']==p['audio_sha256'] and c['a_side']==p['a_side']
        assert a['stage1']['submitted'] and a['stage2']['submitted'] and a['status']=='COMPLETE'
        s1=a['stage1']['draft'];s2=a['stage2']['draft']
        audio=support(c,s1);integrated=support(c,s2['integrated']);context=context_support(c,s2)
        assert (audio,integrated,context)==(p['audio_current'],p['integrated_current'],p['human_context_current'])
        clarification=cs.get(cid,{})
        r=dict(page_index=m['page_index'],candidate_id=cid,reference=m['reference'],hypothesis=m['hypothesis'],
          score_reference=m['score_reference'],score_hypothesis=m['score_hypothesis'],
          text_delta_reference_minus_hypothesis=m['score_reference']-m['score_hypothesis'],
          text_preference=m['mapped_text_preference'],q0_preference=m['q0_preference'],q0_delta=m['q0_delta'],
          q0_reference_nll=m['q0_reference_nll'],q0_hypothesis_nll=m['q0_hypothesis_nll'],
          consensus_prediction=predictions[cid],prediction_cn=PRED[predictions[cid]],
          human_integrated=integrated,human_audio=audio,human_context=context,
          human_preference_integrated_cn=NAMES[integrated],human_preference_audio_cn=NAMES[audio],human_preference_context_cn=NAMES[context],
          human_context_source=s2['evidence_source'],human_context_reason=s2['reason'],human_integrated_note=s2['integrated']['notes'],
          clarification=clarification.get('user_clarification_verbatim',''),clarification_category=clarification.get('interpretation_category',''),
          human_annotation_mapping={'A':c['a_side'],'B':'hypothesis' if c['a_side']=='reference' else 'reference'},
          text_mapping=m['mapping'],human_stage1_raw=s1,human_stage2_raw=s2,
          audio_check=m['audio_check'],text_reason=m['reason'],old_final_verdict_unchanged=True)
        rows.append(r)
    OUT.mkdir(exist_ok=True)
    metric={key:metrics(rows,key) for key in ['human_integrated','human_audio']}
    metric.update({key+'_hold_clarifications':metrics(rows,key,True) for key in ['human_integrated','human_audio']})
    protocol=dict(version='text-q0-consensus-v1',created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
      user_rule='Both reference => predicted error; both hypothesis => predicted correct; opposite => conflict; any abstention => no consensus',
      thresholds={'text_abs_difference':'>=2','q0_abs_difference':'>0.03'},
      metric_policy='Integrated human judgment for combined content comparison; stage1 for audio-only comparison. ERROR=REFERENCE_ONLY+NEITHER; CORRECT=HYPOTHESIS_ONLY+BOTH. UNCERTAIN excluded from truth denominators; unselected/conflicts count as missed recall. Labels and later clarifications preserved separately.',
      strict_one_side_recall='Also report REFERENCE_ONLY and HYPOTHESIS_ONLY separately, never omit BOTH from supported-ASR denominator silently',
      human_preference_column='Saved current integrated judgment, with stage1 and stage2 columns alongside; later clarifications do not silently rewrite original labels',
      sensitivity='Uniformly hold all12 clarification cases, keep predictions unchanged',
      scope='All120 development; not independent test; rule selected after observing development outputs',sources_sha256=hashes,new_model_calls=0)
    save(OUT/'protocol.json',protocol);save(OUT/'metrics.json',metric);save(OUT/'per_difference.json',rows)
    write_csv(OUT/'all_120.csv',rows)
    for pred,name in [('PREDICTED_ERROR','predicted_errors'),('PREDICTED_CORRECT','predicted_correct'),('CONFLICT','conflicts'),('NO_CONSENSUS','no_consensus')]:
        write_csv(OUT/(name+'.csv'),[r for r in rows if r['consensus_prediction']==pred])
    lines=['# 文本＋q0同向规则：120条开发数据与人工复标对照','',
      '更新：'+protocol['created_at']+'。按用户指定的新规则计算，无新模型调用，未改原始分数或人工标注。','',
      '[全120条CSV](all_120.csv) · [预测错误](predicted_errors.csv) · [预测正确](predicted_correct.csv) · [冲突清单](conflicts.csv) · [未形成一致偏向](no_consensus.csv) · [完整JSON](per_difference.json) · [指标](metrics.json) · [规则和来源](protocol.json)','',
      '## 规则与分母','',
      '文本沿用分差绝对值≥2；q0沿用整句分差绝对值>0.03。两路都偏reference记为“预测错误”，都偏hypothesis记为“预测正确”，两路方向相反记为“冲突”；任一路拒选则不自动判正确或错误。预测由模型输出独立生成，再关联人工标签。','',
      '“人工复核偏向”主列使用复标文件当前保存的综合判断，另列第一阶段局部发音、第二阶段上下文判断及后续澄清。人工页面A/B与文本请求A/B可能相反，均已还原真实来源。综合判断可能混合音频与语义，不能作为纯音频金标；局部发音支持也不能直接否定上下文选词错误。','',
      '错误召回分母＝人工仅支持reference＋双方不符；正确召回分母＝人工仅支持hypothesis＋双方相容，因为双方相容也允许ASR输出。不确定不进入真值分母，仍保留在120条中。冲突或未形成一致偏向均计为未召回，不从分母删除。另外报告只看单侧偏向的召回，便于核对。','',
      '## 预测数量','', '| 规则输出 | 数量 |','|---|---:|']
    for k,v in Counter(r['consensus_prediction'] for r in rows).items():lines.append(f'| {PRED[k]} | {v} |')
    lines+=['','## 召回率','', '| 人工对照口径 | 错误召回率 | 正确召回率（含双方相容） | 仅reference召回 | 仅hypothesis召回 |','|---|---|---|---|---|']
    for key,label in [('human_integrated','当前综合判断'),('human_audio','当前局部发音'),('human_integrated_hold_clarifications','综合判断：暂缓12条澄清'),('human_audio_hold_clarifications','局部发音：暂缓12条澄清')]:
        mm=metric[key];lines.append(f"| {label} | {display_fraction(mm['error']['recall'])} | {display_fraction(mm['correct']['recall'])} | {display_fraction(mm['error']['strict_one_side_recall'])} | {display_fraction(mm['correct']['strict_one_side_recall'])} |")
    lines+=['','主表按当前保存答案计算，后续澄清原话逐条保留。暂缓12条是统一敏感性口径，不是认定12条都标错；预测数量始终不变。第31条是唯一双hypothesis项，原发音仅支持reference、综合仅支持hypothesis，但用户后来说明发音介于两者之间、不确定。因此不能把这一条无保留地当成确定正确或确定错误。','',
      '## 被选中项与人工是否一致','', '| 人工对照 | 预测类别 | 数量 | 人工支持 | 人工否定 | 人工不确定 | 可判定项精确率 |','|---|---|---:|---:|---:|---:|---|']
    for key,label in [('human_integrated','当前综合'),('human_audio','局部发音')]:
        for target,name in [('error','预测错误'),('correct','预测正确')]:
            mm=metric[key][target];lines.append(f"| {label} | {name} | {mm['selected']} | {len(mm['supported_pages'])} | {len(mm['denied_pages'])} | {len(mm['uncertain_pages'])} | {display_fraction(mm['precision_decidable'])} |")
    for pred,title in [('PREDICTED_ERROR','两路都偏reference：预测错误'),('PREDICTED_CORRECT','两路都偏hypothesis：预测正确'),('CONFLICT','两路方向冲突：单列待核')]:
        lines+=['','## '+title,'']+table([r for r in rows if r['consensus_prediction']==pred])
    lines+=['','＊第31条的后续澄清：“类和来中间的发音，不是明确的lai2也不是明确的lei4，不确定”。保留原始综合与发音答案，不据模型偏向修改人工金标。其他澄清详见全量CSV。','',
      '## 使用范围','',
      '这些是按新组合规则产生的预测与既有人工记录的开发对照，不是已确认的错误清单。两路相对偏好一致仍可能双错，或把自然度误当内容证据。没有将分数相加、改写既有final_verdict或重跑模型。新24条独立样本和实验B未参与。','',
      '已校验120个ID、差异文字、音频哈希、人审映射、阶段提交状态；当前阶段标签与此前复标评估逐条一致。原始标注及模型来源哈希保持不变。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    assert all(sha(p)==h for p,h in hashes.items())
    save(OUT/'verification.json',dict(rows=120,source_files_unchanged=True,human_mapping_and_labels_verified=True,
        prediction_without_gold=True,new_model_calls=0,old_final_verdict_unchanged=True))
    print(json.dumps(metric,ensure_ascii=False))

if __name__=='__main__':main()
