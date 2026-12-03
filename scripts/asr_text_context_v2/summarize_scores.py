"""Post-inference v2.3 score report. Inputs here never enter model requests."""
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pilot import ROOT, BASE, PREVIOUS_TRIAL, save

RUN=ROOT/'runs/515e8d84e6c0adf44550'

def main():
    rows=json.loads((RUN/'results.json').read_text())
    protocol=json.loads((RUN/'protocol.json').read_text())
    cost=json.loads((RUN/'cost_summary.json').read_text())
    old={r['page_index']:r for r in json.loads((PREVIOUS_TRIAL/'results.json').read_text())}
    requests={r['request_id']:r['request'] for r in json.loads((RUN/'requests.json').read_text())}
    q0={r['candidate_id']:r for r in json.loads((BASE/'evidence/capacity/asr_audio_evidence_feasibility/q0_annotation_pilot/runs/38f2197be41b3186ba02/per_case.pretty.json').read_text())}
    notes=json.loads((RUN/'analyst_notes.json').read_text()) if (RUN/'analyst_notes.json').exists() else {}
    comparison=[]
    for r in rows:
        p=json.loads(requests[r['request_id']]['messages'][1]['content'])
        c=json.loads(r['raw'])['context_support'];o=old[r['page_index']]['parsed']['context_support'];q=q0[r['candidate_id']]
        d=r.get('derived_scores',{}); pref=d.get('threshold_preference');mapped=r['mapping'].get(pref,'NONE') if pref is not None else None
        qp='reference' if q['full_delta']>.03 else 'hypothesis' if q['full_delta']<-.03 else 'NONE'
        # Anonymous assignments are unchanged, and are explicitly checked.
        assert r['mapping']==old[r['page_index']]['mapping']
        prior_mapped=r['mapping'].get(o['preference'],'NONE')
        prior_strong=r['mapping'].get(o['judgment'].removeprefix('SUPPORT_'),'NONE')
        x=dict(page_index=r['page_index'],candidate_id=r['candidate_id'],request_id=r['request_id'],status=r['status'],
            mapping=r['mapping'],A=p['candidates']['A'],B=p['candidates']['B'],score_A=c.get('score_A'),score_B=c.get('score_B'),
            raw_delta=c['score_A']-c['score_B'] if type(c.get('score_A')) is int and type(c.get('score_B')) is int else None,
            usable_preference=pref,mapped_preference=mapped,audio_check=c.get('audio_check'),basis=c.get('basis'),reason=c.get('reason'),
            evidence=c.get('evidence'),citation_audit=r.get('citation_audit',[]),semantic_attributes=json.loads(r['raw'])['semantic_attributes'],
            previous_preference=o['preference'],previous_judgment=o['judgment'],previous_reason=o['reason'],
            q0_reference_nll=q['full_reference_nll'],q0_hypothesis_nll=q['full_hypothesis_nll'],q0_delta=q['full_delta'],q0_preference=qp,
            previous_preference_opposes_q0=prior_mapped!='NONE' and qp!='NONE' and prior_mapped!=qp,
            previous_strong_judgment_opposes_q0=prior_strong!='NONE' and qp!='NONE' and prior_strong!=qp,
            threshold_preference_opposes_q0=None if pref is None else mapped!='NONE' and qp!='NONE' and mapped!=qp,
            context_views=p['context_views'],validation_error=r.get('error'),derived_scores=d,
            analyst_note=notes.get(str(r['page_index'])),inference_verified=False,final_verdict_updated=False)
        comparison.append(x)
    save(RUN/'comparison.pretty.json',comparison)
    fields=['page_index','A','B','status','score_A','score_B','raw_delta','usable_preference','audio_check','basis','reason',
            'previous_preference','previous_judgment','q0_delta','q0_preference','threshold_preference_opposes_q0','validation_error','analyst_note']
    with (RUN/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(comparison)
    valid=[r for r in comparison if r['status']=='VALID']
    summary=dict(planned=protocol['count'],returned=len(rows),valid=len(valid),invalid=len(rows)-len(valid),
        not_returned_pages=[p for p in protocol['pages'] if p not in {r['page_index'] for r in rows}],
        threshold=2,score_pairs=dict(Counter(f"{r['score_A']}/{r['score_B']}" for r in valid)),
        threshold_preferences=dict(Counter(r['usable_preference'] for r in valid)),
        repetition_pages=[r['page_index'] for r in valid if r['audio_check']=='REPETITION_OR_RESTART'],
        content_exception_pages=[r['page_index'] for r in valid if r['audio_check']=='REPETITION_WITH_CONTENT_CONSTRAINT'],
        previous_preference_conflicts=[r['page_index'] for r in comparison if r['previous_preference_opposes_q0']],
        previous_strong_conflicts=[r['page_index'] for r in comparison if r['previous_strong_judgment_opposes_q0']],
        new_threshold_conflicts=[r['page_index'] for r in valid if r['threshold_preference_opposes_q0']],
        citations=sum(len(r['citation_audit']) for r in valid),
        relocated=sum(a['relocated'] for r in valid for a in r['citation_audit']),
        quote_overlap=sum(a['overlaps_target'] for r in valid for a in r['citation_audit']),
        accuracy=None,independent_test=False)
    save(RUN/'summary.json',summary)
    rel='runs/'+RUN.name
    lines=['# idea1 文本上下文 v2.3：量化版试跑','',
      f"更新：{datetime.now(timezone.utc).isoformat(timespec='seconds')}。**实际返回 {len(rows)}/{protocol['count']} 条，{len(valid)} 条通过分数、字段及引文校验。分数为文本支持程度的实验性有序评分，不是正确概率。**",'',
      f'[逐条 CSV]({rel}/comparison.csv) · [完整对照]({rel}/comparison.pretty.json) · [模型原答]({rel}/results.json) · [冻结协议]({rel}/protocol.json) · [费用]({rel}/cost_summary.json) · [核验]({rel}/verification.json) · [上一版报告原文]({rel}/previous_report_v2_1.md)','',
      '## 本次怎么跑','',
      '同一批开发样本3、9、27、40、46、47、76、92，沿用gpt-5.6-sol通道、temperature=0、reasoning_effort=low、max_completion_tokens=2048。请求不含q0、人工标签、旧模型答案或候选来源；匿名A/B顺序与上一轮一致，可能不同于人工页面。新24条和其余112条不参与。', '',
      '测试前冻结v2.3 prompt、0—4分规则、|delta|>=2明显文本偏向、纯重复|delta|<=1及内容例外要求。delta=A分−B分，表中显示原分，未事后截断；无付费自动重试。机械校验通过不等于推断已获独立验证。', '',
      '## A/B得分与分差','',
      '| 原序号 | A / B（请求顺序） | A分 | B分 | 分差 | 门槛后文本偏向 | 听音标记 |',
      '|---|---|---:|---:|---:|---|---|']
    flags={'NONE':'无此类标记','REPETITION_OR_RESTART':'疑似重复／磕绊','REPETITION_WITH_CONTENT_CONSTRAINT':'重复＋独立内容约束'}
    for r in comparison:
        lines.append(f"| {r['page_index']} | {r['A'] or '∅'} / {r['B'] or '∅'} | {r['score_A']} | {r['score_B']} | {r['raw_delta']} | {r['usable_preference'] if r['usable_preference'] is not None else '校验失败'} | {flags.get(r['audio_check'],r['audio_check'])} |")
    lines += ['', 'NONE表示未达到文本强选门槛，不表示双方音频兼容。0/0、2/2、3/3分别是双侧明确冲突、线索不足、双侧合理支持，不能只用零分差代表同一种结论。', '',
      '## 每条原始理由与排查说明','']
    for r in comparison:
        lines += [f"### 第{r['page_index']}条：{r['A'] or '∅'} / {r['B'] or '∅'}",'',
          '视图A：'+r['context_views'][0]['text'],'','视图B：'+r['context_views'][1]['text'],'',
          f"模型原理由（{r['basis']}）：{r['reason']}",'']
        for e in r['evidence'] or []:lines += [f"- 引文 `{e['turn_id']}`，`{e['range']}`：“{e['quote']}”。"]
        if not r['evidence']:lines+=['无引文。']
        lines += ['',f"上一版：{r['previous_judgment']}，文本偏好{r['previous_preference']}。",'']
        if r['analyst_note']:lines += ['阅读输出后的排查说明（非新增人工金标）：'+r['analyst_note'],'']
        if r['validation_error']:lines += ['校验错误：'+r['validation_error'],'']
    lines += ['## 文本与q0的分歧','',
       'q0仅在推理后加入对照，delta_q0=hypothesis NLL−reference NLL，|delta_q0|>0.03才形成偏好。两路分数没有相加，也没有自动覆盖原始人工或最终裁决。','',
       '| 原序号 | 上版文本偏好 A/B | 本版门槛后偏好 A/B | q0偏好（真实来源） | q0分差 |','|---|---|---|---|---:|']
    for r in comparison:lines.append(f"| {r['page_index']} | {r['previous_preference']} | {r['usable_preference']} | {r['q0_preference']} | {r['q0_delta']:+.6f} |")
    lines += ['',f"在本批已返回条目中，上版包含弱倾向的文本偏好与q0冲突页为{summary['previous_preference_conflicts']}，本版达到分差门槛后的冲突页为{summary['new_threshold_conflicts']}。两种偏好定义不同；冲突计数减少不代表错误减少，也不表示音频事实得到验证。",'',
       f"若上一版只取单侧上下文强结论，其与q0冲突页为{summary['previous_strong_conflicts']}。不能只比较上版所有弱偏好与本版过滤后的偏好，然后宣称冲突减少就是改进。",'',
       '重复分差小是预先指定的评分约束，不能把模型遵守约束当成独立证明重复存在。还需局部听音核对次数、起音和说话人范围；q0只给相对偏好。第40等语义解释的可靠性也需单独检查。','',
       '## 验证与费用','',
       f"26项离线测试通过；真实输出有效{len(valid)}条，引用{summary['citations']}处，其中跨目标{summary['quote_overlap']}处、重定位{summary['relocated']}处。程序保留模型原答、映射、两侧分数及派生分差。",'',
       f"本轮新增付费请求{cost['requests']}次，费用或保守预留{cost['charged_or_reserved_cny']:.6f} CNY，待对账{cost['invoice_pending']}笔；此前11.191364元，累计{cost['cumulative_charged_or_reserved_cny']:.6f}/20 CNY。",'',
       '没有新q0、TTS、ASR或音频上传。旧8条输出和原120条来源保留。该批是挑选的开发诊断，未测独立精确率、召回率或误报率，尚未将量化分数接入冻结筛错规则。']
    (ROOT/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,ensure_ascii=False));print(json.dumps(cost,ensure_ascii=False))

if __name__=='__main__':main()
