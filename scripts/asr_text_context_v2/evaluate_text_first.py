#!/usr/bin/env python3
"""Add semantic-first evaluation at the fixed (1,.03) setting; preserve old runs."""
import json
from datetime import datetime, timezone
from pathlib import Path

import evaluate_fusion as f

OUT=f.OUT/'text_first'
NAMES={'equal':'两路平等，冲突留空','q0_first':'q0优先','text_first':'语义优先'}


def semantic_first(model):
    row=f.predict(model,'equal',1,.03)
    row['method']='text_first'
    if row['conflict']:
        row['prediction']='ERROR' if row['text_direction']=='R' else 'CORRECT'
        row['decision_origin']='CONFLICT_FOLLOW_TEXT'
    row['prediction_cn']=f.PRED[row['prediction']]
    row['alarm']=row['prediction']=='ERROR'
    return row


def table(headers,rows):
    def esc(v):return str(v).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(esc,headers))+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(esc,row))+' |' for row in rows])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    old=f.read(f.OUT/'verification.json')['output_sha256']
    assert all(f.sha(f.OUT/p)==h for p,h in old.items())
    inputs=[f.RUN/'comparison.pretty.json',f.RUN/'results.json',f.Q0/'per_case.pretty.json',
            f.OUT/'grid_predictions.json',f.OUT/'human_corrections.json',
            f.V2/'idea1_reannotation_v2_1-120.json',f.V2/'evaluation/per_difference.json',f.V2/'clarifications.json',
            Path(f.__file__),Path(__file__)]
    hashes={str(p):f.sha(p) for p in inputs}
    protocol=dict(version='text-first-fixed-threshold-v1',created_at=datetime.now(timezone.utc).isoformat(),
        scope='original120 development only',text_threshold=1,q0_threshold=.03,
        rule='text direction if available, otherwise q0 direction; R=ERROR, H=CORRECT, both NONE=EMPTY',
        comparison='same thresholds as the two annotated rows; no new threshold optimization',
        primary_gold='same human_integrated with explicit page37 correction',
        metric='ASR error positive; EMPTY is no alarm and remains in FN/TN denominators; unknown human labels excluded',
        source_sha256=hashes,new_model_calls=0,new_cost_cny=0)
    f.save(OUT/'protocol.json',protocol)
    models=f.load_models()
    predictions={method:[f.predict(row,method,1,.03) for row in models] for method in ('equal','q0_first')}
    predictions['text_first']=[semantic_first(row) for row in models]
    frozen=f.read(f.OUT/'grid_predictions.json')
    for method in ('equal','q0_first'):
        assert predictions[method]==frozen[f.setting_id(method,1,.03)]
    # Freeze all predictions without reading the human annotation loader.
    f.save(OUT/'predictions.json',predictions)
    humans=f.load_humans(models)
    metrics={method:dict(integrated=f.metric(rows,humans),audio_diagnostic=f.metric(rows,humans,'human_audio'))
             for method,rows in predictions.items()}
    assert [(metrics[k]['integrated'][x]) for k in ('equal','q0_first') for x in ('TP','FP','FN','TN')]==[31,5,22,40,32,7,21,38]
    joined=[];changes=[]
    for i,model in enumerate(models):
        ps={k:v[i] for k,v in predictions.items()};h=humans[model['candidate_id']]
        row=dict(page_index=model['page_index'],candidate_id=model['candidate_id'],reference=model['reference'],hypothesis=model['hypothesis'],
            text_delta=model['score_reference']-model['score_hypothesis'],q0_delta=model['q0_delta'],
            text_direction=ps['text_first']['text_direction'],q0_direction=ps['text_first']['q0_direction'],
            human_integrated=h['human_integrated'],human_integrated_original=h['human_integrated_original'],
            human_binary=f.binary_truth(h['human_integrated']),human_audio=h['human_audio'],
            **{k:p['prediction'] for k,p in ps.items()},text_reason=model['reason'],
            conflict=ps['text_first']['conflict'])
        joined.append(row)
        if row['conflict']:changes.append(row)
        else:assert row['equal']==row['q0_first']==row['text_first']
    assert len(changes)==12
    f.save(OUT/'metrics.json',metrics);f.save(OUT/'per_difference.json',joined);f.csv_out(OUT/'per_difference.csv',joined)
    f.save(OUT/'conflicts.json',changes);f.csv_out(OUT/'conflicts.csv',changes)
    comparison=[]
    for method in NAMES:
        m=metrics[method]['integrated']
        comparison.append(dict(method=method,name=NAMES[method],**{k:m[k] for k in ('TP','FP','FN','TN',*f.METRIC_NAMES,
            'labeled','unknown','coverage','empty_rate','unknown_alarms')},**{k:m['prediction_counts'][k] for k in f.PRED}))
    f.csv_out(OUT/'comparison.csv',comparison)
    fmt=lambda value:f'{value:.2%}' if value is not None else 'null'
    report=['# 原120条：增加语义优先方法','',
        '固定文本阈值1、q0阈值0.03。复用原模型分数和同一份人工综合标签，第37条保留用户明确更正为R。没有重新选择阈值或重跑模型。','',
        '语义有方向时按语义；语义无方向时按q0；两路都无方向留空。冲突时语义R判疑似错误，语义H预测正确。', '',
        table(['方法','TP','FP','FN','TN','精确率','召回率','F1'],
              [[r['name'],*[r[k] for k in ('TP','FP','FN','TN')],*[fmt(r[k]) for k in ('precision','recall','f1')]] for r in comparison]),'',
        '正类为ASR内容错误。人工综合有错53、无错45，共98条进入四格；另22条人工不确定不进TP/FP/FN/TN。空项按未报警进入FN/TN，不能从召回分母中删除，也不等于确认正确。','',
        table(['方法','预测错误','预测正确','空','错误报警中人工仍不确定','输出覆盖率','误报率FP/(FP+TN)'],
              [[r['name'],r['ERROR'],r['CORRECT'],r['EMPTY'],r['unknown_alarms'],fmt(r['coverage']),fmt(r['fpr'])] for r in comparison]),'',
        '语义优先相对冲突留空，多报8条：4条人工确认错误、2条人工否定报警、2条人工不确定。因此TP增加4、FP增加2，F1增加4.02个百分点。另4条由空改为预测正确，其中第79条人工仍认为有错，在二分类筛错统计里依旧是FN。','',
        '相对q0优先，12处冲突全部反转；语义优先TP增加3、FP总数不变。两者误报的具体条目不同，不能因为FP数量相同就认为误报类型相同。','',
        '## 12处冲突的去向','',
        table(['原序号','R／H','语义','q0','人工综合','冲突留空','q0优先','语义优先'],
              [[r['page_index'],(r['reference'] or '∅')+'／'+(r['hypothesis'] or '∅'),r['text_direction'],r['q0_direction'],
                f.LABELS[r['human_integrated']],f.PRED[r['equal']],f.PRED[r['q0_first']],f.PRED[r['text_first']]] for r in changes]),'',
        '新增报警中的人工真错为第51、116、117、119条；误报为47、65条；仍不确定为93、106条。语义H的第46、79、110、120条则预测正确。','',
        '**该结果是当前开发集、当前固定阈值下的比较。** 语义优先在这张表中的F1最高，不能据此证明对新会议也最好；本轮没有重调第三种方法的阈值，也没有改动两场会议的预测。','',
        '[逐条CSV](per_difference.csv) · [12处冲突CSV](conflicts.csv) · [指标JSON](metrics.json) · [协议](protocol.json) · [核验](verification.json)。',
        'metrics.json另存第一阶段发音标签诊断，主表始终用人工综合标签，不混用二者。', '',
        '原60个冻结产物哈希保持不变；两种旧方法的120条预测逐条复现，第三种预测先落盘后合入人工答案。新增模型调用0，费用0。', '',
        '[复现代码](/data/lsr/dataflow/scripts/asr_text_context_v2/evaluate_text_first.py)：在项目根运行 `PYTHONDONTWRITEBYTECODE=1 python scripts/asr_text_context_v2/evaluate_text_first.py`。','']
    (OUT/'report.md').write_text('\n'.join(report))
    assert all(f.sha(p)==h for p,h in hashes.items()) and all(f.sha(f.OUT/p)==h for p,h in old.items())
    (OUT/'evaluate_text_first.snapshot.py').write_bytes(Path(__file__).read_bytes())
    f.save(OUT/'verification.json',dict(completed_at=datetime.now(timezone.utc).isoformat(),old_frozen_files_unchanged=len(old),
        baseline_predictions_matched=240,new_predictions=120,changed_from_equal=12,
        threshold_search_performed=False,predictions_saved_before_human_join=True,
        old_human_export_unchanged=True,page37_explicit_correction_preserved=True,
        no_model_calls=True,output_sha256={p.name:f.sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='verification.json'}))
    print(json.dumps(comparison,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
