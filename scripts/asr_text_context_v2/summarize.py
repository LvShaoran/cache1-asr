"""Read-only post-inference comparison; never used to construct model requests."""
import csv
from collections import Counter
import json
from pathlib import Path
from pilot import ROOT, OLD, BASE, save

RUN=ROOT/'runs/cb4015883b4a6d557c25'
J={'SUPPORT_A':'仅支持 A','SUPPORT_B':'仅支持 B','BOTH_EXPLAINABLE':'两者各有合理解释','BOTH_CONFLICT':'两者均冲突','INSUFFICIENT':'线索不足'}
B={'LANGUAGE_CONSTRAINT':'具体语义／搭配','EXPLICIT_CLUE':'明确消歧线索','NATURALNESS_ONLY':'仅自然度倾向','NONE':'无线索'}
SIDE={'reference':'reference','hypothesis':'hypothesis','NONE':'无'}
NOTES={
3:'“三大圣湖之”确实提供排名解释，但这是文本结论，不证明录音发了哪个字。属性 NUMBER 的作用域需抽查：目标是“首／手”，模型可能将周边“三大”也计入；本轮不据此做词类统计。',
9:'识别 PERSON，同时保留字形线索不足，符合人名不靠常见度强选的要求。',
27:'模型认为“盘形胸部”构成具体语义搭配约束。该结论不能回答实际发音是否为 yun2、或方言是否允许“圆”的读法。',
40:'原先仅支持“刘北”，现降为线索不足，但仍偏好“刘北”。“中国大飞机三剑客”通常以人物为主语这一理由仍不可靠；不能排除飞机型号或简称。保留原答，不将语义属性 PERSON 或偏好认证为正确。',
46:'区分“九位”更自然与“九月”被明确排除；当前仅保留自然度偏好。与 q0 的 reference 偏好形成弱信号冲突，不应一票覆盖 q0。',
47:'明确允许“年”重复，仍偏好较简洁版本。BOTH_EXPLAINABLE是文本上可以解释，不等于已听音确认双方兼容；“二零一四年年度”也可能涉及表达边界，不能由模型定为真实磕绊。',
76:'承认多一个“的”可能是真实重复，不再单凭流畅度排除。虽然仍偏好省略，但应保留音频核验；若下游仍用任意 preference 否决 NLL，旧漏检问题仍可能重现。',
92:'偏好 reference，但结论仍线索不足。不能据语义倾向推断发音，更不能据此认定任一候选正确或排除双错。'}

def main():
 rows=json.loads((RUN/'results.json').read_text()); cost=json.loads((RUN/'cost_summary.json').read_text()); verify=json.loads((RUN/'verification.json').read_text())
 requests_by_id={r['request_id']:r['request'] for r in json.loads((RUN/'requests.json').read_text())}
 q0=json.loads((BASE/'evidence/capacity/asr_audio_evidence_feasibility/q0_annotation_pilot/runs/38f2197be41b3186ba02/per_case.pretty.json').read_text()); q0={r['candidate_id']:r for r in q0}
 comparison=[]
 for r in rows:
  assert r['status']=='VALID'
  p=json.loads(requests_by_id[r['request_id']]['messages'][1]['content']); c=r['parsed']['context_support']; old=json.loads((OLD/'text'/f"{r['candidate_id']}.json").read_text()); o=json.loads(old['raw_response'])['context_support']; q=q0[r['candidate_id']]
  nll_pref='reference' if q['full_delta']>.03 else 'hypothesis' if q['full_delta']<-.03 else 'NONE'
  pref=r['mapping'].get(c['preference'],'NONE'); strong=r['mapping'].get(c['judgment'].removeprefix('SUPPORT_'),'NONE')
  x=dict(page_index=r['page_index'],candidate_id=r['candidate_id'],request_id=r['request_id'],
   A=p['candidates']['A'],B=p['candidates']['B'],mapping=r['mapping'],old_judgment=o['judgment'],old_reason=o['reason'],
   new_judgment=c['judgment'],preference=c['preference'],mapped_preference=pref,basis=c['basis'],reason=c['reason'],confidence=c['confidence'],
   semantic_attributes=r['parsed']['semantic_attributes'],context_views=p['context_views'],evidence=c['evidence'],citation_audit=r['citation_audit'],
   q0_reference_nll=q['full_reference_nll'],q0_hypothesis_nll=q['full_hypothesis_nll'],q0_delta=q['full_delta'],q0_preference=nll_pref,
   weak_or_strong_preference_opposes_q0=pref!='NONE' and nll_pref!='NONE' and pref!=nll_pref,
   strong_judgment_opposes_q0=strong!='NONE' and nll_pref!='NONE' and strong!=nll_pref,
   analyst_note=NOTES[r['page_index']],inference_verified=False,final_verdict_updated=False)
  comparison.append(x)
 save(RUN/'comparison.pretty.json',comparison)
 fields=['page_index','A','B','old_judgment','new_judgment','preference','mapped_preference','basis','reason','confidence','q0_delta','q0_preference','weak_or_strong_preference_opposes_q0','strong_judgment_opposes_q0','analyst_note']
 with (RUN/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
  writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(comparison)
 summary=dict(count=len(rows),judgments=dict(Counter(r['new_judgment'] for r in comparison)),basis=dict(Counter(r['basis'] for r in comparison)),
  with_preference=sum(r['preference']!='NONE' for r in comparison),strong=sum(r['new_judgment'] in ('SUPPORT_A','SUPPORT_B','BOTH_CONFLICT') for r in comparison),
  citation_count=sum(len(r['citation_audit']) for r in comparison),relocated=sum(a['relocated'] for r in comparison for a in r['citation_audit']),
  overlap_count=sum(a['overlaps_target'] for r in comparison for a in r['citation_audit']),
  judgment_changed=[r['page_index'] for r in comparison if r['old_judgment']!=r['new_judgment']],
  preference_conflicts=[r['page_index'] for r in comparison if r['weak_or_strong_preference_opposes_q0']],
  strong_conflicts=[r['page_index'] for r in comparison if r['strong_judgment_opposes_q0']],
  accuracy=None,independent_test=False)
 save(RUN/'summary.json',summary)
 rel='runs/'+RUN.name
 lines=['# idea1 文本上下文 v2.1：8 条试跑', '',
 '更新：2026-11-24。**GPT-5.6-sol 实际完成 8/8 条，结构与引文校验通过；能保留弱文本倾向而不强行选边，但理由仍存在语义误判。本轮是开发诊断，不是准确率验证。**', '',
 f'[逐条 CSV]({rel}/comparison.csv) · [完整对照 JSON]({rel}/comparison.pretty.json) · [原始模型输出]({rel}/results.json) · [冻结协议]({rel}/protocol.json) · [费用]({rel}/cost_summary.json) · [工程核验]({rel}/verification.json)', '',
 '## 试跑范围与输入', '',
 '原 120 条中，事先选定第 3、9、27、40、46、47、76、92 条，覆盖人名、搭配、重复、空候选及此前文本与 q0 冲突。选择受已知开发问题影响，不能外推到全部 120 条。其余 112 条尚未重跑，新 24 条独立样本不参与。', '',
 '使用既有配置的模型别名 `gpt-5.6-sol`（未额外认证服务端官方版本映射），temperature=0、reasoning_effort=low、max_completion_tokens=2048。提示词为已确认的 v2.1；保留旧匿名候选顺序和完整句视图。模型输入无人工答案、q0、旧模型答案或预设胜方。', '',
 '**表中的 A/B 是文本请求的匿名顺序，可能不同于人工复标页面。** 私有映射完整保存；下表明确列出文字，避免混用。', '',
 '## 核心输出与人工第二阶段的关系', '',
 '`judgment` 对应人工第二阶段五类上下文结论；`evidence`、`reason`、`confidence` 对应文字依据、理由、上下文置信度。额外的 `preference` 保存弱倾向，`basis` 表明它是具体约束还是仅自然度。模型没有音频，所以不输出听感或综合判断。', '',
 f"8 条中 {summary['with_preference']} 条有文本倾向，{summary['strong']} 条给出单侧上下文支持；5 条线索不足、1 条两者各有解释。5 条仅自然度倾向，2 条具体搭配依据，1 条无线索。没有一条被自动写成最终 ASR 错误。", '',
 '| 原序号 | A / B（本次请求） | 旧上下文结论 | 新上下文结论 | 新偏好 | 依据类型 |', '|---|---|---|---|---|---|']
 for r in comparison:lines.append(f"| {r['page_index']} | {r['A'] or '∅'} / {r['B'] or '∅'} | {J[r['old_judgment']]} | {J[r['new_judgment']]} | {r['preference']} | {B[r['basis']]} |")
 lines += ['', '所有 8 条 confidence 均为 HIGH，其中线索不足也为 HIGH。这表示模型自述对“信息不足”这一结论的把握，不能视作候选有高正确率；本轮未校准置信度。', '', '## 逐条理由与需要注意的问题', '']
 for r in comparison:
  lines += [f"### 第 {r['page_index']} 条：{r['A'] or '∅'} / {r['B'] or '∅'}",'',f"原句视图 A：{r['context_views'][0]['text']}", '',f"原句视图 B：{r['context_views'][1]['text']}", '',f"模型原理由：{r['reason']}", '']
  for e in r['evidence']: lines += [f"- 引文：`{e['turn_id']}`，字符范围 `{e['range']}`，原文“{e['quote']}”。"]
  if not r['evidence']:lines += ['无引文。']
  lines += ['',f"人工阅读模型输出后的排查说明（不是新增人工金标）：{r['analyst_note']}",'']
 lines += ['## 与 q0 冲突时，本次能说明什么', '',
 '以下 q0 信息仅在推理完成后加入报告。整句 delta=hypothesis NLL−reference NLL，沿用 |delta|>0.03 才形成偏好；它仍不表示绝对音频支持。', '',
 '| 原序号 | q0 delta | q0 偏好 | 文本偏好（映射后） | 新上下文结论 |', '|---|---:|---|---|---|']
 for r in comparison:lines.append(f"| {r['page_index']} | {r['q0_delta']:+.6f} | {SIDE[r['q0_preference']]} | {SIDE[r['mapped_preference']]} | {J[r['new_judgment']]} |")
 lines += ['',f"本小批文本偏好与 q0 方向相反的条目为 {summary['preference_conflicts']}，新单侧强结论与 q0 方向相反的条目为 {summary['strong_conflicts']}。两者应分开统计。",'',
 '第 46、47、76 条尤其说明：应保留相互冲突的信号，并区分仅自然度与具体上下文约束。不能用任何文本偏好直接否决音频报警，也不能用 NLL 大分差直接判胜。若两边都形成实质证据且冲突，应作为冲突复核项；不能凭未校准的 confidence 或 NLL 数值决定谁优先。', '',
 '**本次未修改冻结筛错规则，也未重新计算误报率、召回率或精确率。** 更好的输出结构不等于筛错规则已经改善；旧可见性门槛也不会因换 prompt 自动消失。后续应独立版本化组合规则，再用既有复标核对音频错误、单独核验上下文选词错误。', '',
 '## 工程验证、费用与限制', '',
 f"11 项离线校验测试通过；实际 8 条 JSON、字段及结论一致性校验通过。共 {summary['citation_count']} 条引文均能定位，{summary['relocated']} 条重定位，{summary['overlap_count']} 条包含或跨过目标。含目标引文均保留目标外文字；这只证明引文存在，不证明它足以支持推理。", '',
 '原120文本来源哈希、冻结提示词/请求/代码/旧账本哈希核验通过。旧产物未改写。没有新 TTS、ASR、q0、GPU 或音频上传；只发出 8 次文本请求，无付费重试。沙箱内只读计费查询连接失败，沙箱外连通后开始付费请求；相关事件保存在 billing/metadata_events.jsonl。', '',
 f"本轮费用或保守预留 **{cost['charged_or_reserved_cny']:.6f} CNY**，待对账 {cost['invoice_pending']} 笔；此前已花 11.013344 CNY，累计 **{cost['cumulative_charged_or_reserved_cny']:.6f} CNY / 20 CNY**。费用以账本为准。", '',
 '这 8 条支持继续验证字段设计，但不支持宣称准确率提高。尤其第40条的人物解释仍有问题；第3条的数量属性作用域也需核查。应先保留这些反例，决定是否需要进一步约束属性范围；若更改提示词，应另存版本，不能覆盖本批输出。', '',
 '代码：[试跑与校验](/data/lsr/dataflow/scripts/asr_text_context_v2/pilot.py) · [对照汇总](/data/lsr/dataflow/scripts/asr_text_context_v2/summarize.py) · [校验测试](/data/lsr/dataflow/scripts/asr_text_context_v2/test_pilot.py)。']
 (ROOT/'report.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps(summary,ensure_ascii=False));print(json.dumps(cost,ensure_ascii=False))

if __name__=='__main__':main()
